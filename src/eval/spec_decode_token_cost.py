#!/usr/bin/env python3
"""How expensive are tactic tokens vs feedback tokens to generate (pass@32, dynamic-k ngram speculation)?

Without speculation every output token costs one forward pass of the 8B model. With ngram speculation
a token accepted from a draft rides along in another token's forward pass, so cost depends on how
predictable the token is. This replays vLLM 0.33's ngram proposer offline over the saved outputs:
the proposer is deterministic given the context, and with a point-mass (ngram) draft vLLM's rejection
sampler keeps a draft token exactly when it equals the token the model emitted -> which tokens rode
along is recoverable from the text alone. Validated against the per-problem draft/accept counters
vLLM logged during the run.

The 32 samples of a problem are replayed in lockstep (one engine step = one verify step for every
running sample), with k from the same dynamic schedule (by number of running samples). Two costs per
token class:
  * passes/token: forward passes the token's sequence needed per token (each step's 1 pass is split
    evenly over the tokens it produced). 1.00 without speculation.
  * GPU-time share: each engine step costs the same (memory-bound decode, verified below by fitting
    measured per-problem seconds to simulated steps), split evenly over the samples running in that
    step, then over the tokens each produced. Tokens in the long tail (few samples left) cost more.
Validation caveat: vLLM 0.33 runs the async GPU ngram proposer; its scheduler books k draft slots for
every running sample each step and its draft counters count them even when the worker trims them (no
match -> nothing verified). Only the accepted-token counter is comparable; decode steps follow from
it (output tokens - accepted - 1 prefill token per sample).
Classes come from the output text: feedback blocks (/- <feedback> ... </feedback> -/), Lean code
outside them (tactics; the copied header + theorem statement is its own class), prose outside code
blocks; attempt 1 = first ```lean4 block, repairs = later blocks.

App. E.6 ("WM8's tactic tokens require 1.26 times as many forward passes per token as its feedback
tokens on miniF2F and 1.34 times as many on ProofNet") is the passes/token of the "= tactics" row
divided by that of the "= feedback" row, for WM8 after GRPO (grpo_fb):
  python3 src/eval/spec_decode_token_cost.py --dataset minif2f --provers grpo_fb
  python3 src/eval/spec_decode_token_cost.py --dataset proofnet --provers grpo_fb
Inputs: the main per_problem runs of spec_decode_grid.py in outputs/spec_decode_bench/ (grids test244 and
valid244 for miniF2F, pn_main for ProofNet, sft_main for the sft_* provers; their tags are the "fb" and
"std" runs of spec_decode_pass32_analysis.PROFILES), and each model's tokenizer in the local Hugging Face
cache (loaded offline). Needs transformers and huggingface_hub, not vLLM. Prompts are rebuilt with
src/utils/prompt_utils.py, the builder spec_decode_bench.py uses, so the n-gram index starts from the
prompt each run saw.

usage: python3 src/eval/spec_decode_token_cost.py [--dataset minif2f] [--provers grpo_fb grpo_std sft_std]
       [--max_problems N] [--workers 48]
"""
import argparse
import bisect
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spec_decode_pass32_analysis as A  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "spec_decode_bench"
DYN = [(4, 50), (8, 25), (16, 12), (1 << 30, 6)]  # running samples <= n -> k (spec_decode_grid.DYN)
LOOKUP_MIN, LOOKUP_MAX = 2, 5
PHASES, PHASE_HI = ["1-4", "5-8", "9-16", "17-32"], [4, 8, 16, 1 << 30]  # = the dynamic-k buckets
CLASSES = ["prose", "statement", "tactic_first", "tactic_repair", "feedback_first", "feedback_repair"]

CODE_BLOCK_RE = re.compile(r"```lean4?\b(.*?)(?:```|\Z)", re.S)
FEEDBACK_SPAN_RE = re.compile(r"/-\s*<feedback>.*?(?:</feedback>\s*-/|\Z)", re.S)
STATEMENT_RE = re.compile(r"\btheorem\b.*?:=\s*by", re.S)


def prover_runs(dataset):
    g, s = A.PROFILES[dataset], A.PROFILES[f"{dataset}_sft"]
    return {"grpo_fb": g["fb"], "grpo_std": g["std"], "sft_fb": s["fb"], "sft_std": s["std"]}


def k_for(running):
    return next(k for n, k in DYN if running <= n)


def char_classes(text):
    """[(start_char, class)] boundaries covering the whole text."""
    marks = [(0, "prose")]
    for b, m in enumerate(CODE_BLOCK_RE.finditer(text)):
        lo, hi = m.start(1), m.end(1)
        tac, fb = ("tactic_first", "feedback_first") if b == 0 else ("tactic_repair", "feedback_repair")
        body = text[lo:hi]
        spans = []  # (start, end, class) inside the block, absolute positions
        st = STATEMENT_RE.search(body)
        if st:
            spans.append((lo, lo + st.end(), "statement"))
        for f in FEEDBACK_SPAN_RE.finditer(body):
            spans.append((lo + f.start(), lo + f.end(), fb))
        spans.sort()
        pos = lo
        for s, e, c in spans:
            if s < pos:  # overlap (feedback inside the statement match): keep the later class from pos
                s = pos
            if s > pos:
                marks.append((pos, tac))
            if e > s:
                marks.append((s, c))
                pos = e
        if pos < hi:
            marks.append((pos, tac))
        marks.append((hi, "prose"))
    return marks


def classify(offsets, marks):
    starts = [m[0] for m in marks]
    return [marks[bisect.bisect_right(starts, s) - 1][1] for s, _ in offsets]


class NgramIndex:
    """First occurrence of every n-gram (n in [LOOKUP_MIN, LOOKUP_MAX]) of a growing token list ->
    the same draft as vLLM's _find_longest_matched_ngram_and_propose_tokens (longest suffix match,
    earliest position)."""

    def __init__(self, tokens):
        self.ctx = []
        self.first = {n: {} for n in range(LOOKUP_MIN, LOOKUP_MAX + 1)}
        for t in tokens:
            self.append(t)

    def append(self, t):
        ctx = self.ctx
        ctx.append(t)
        L = len(ctx)
        for n in range(LOOKUP_MIN, min(LOOKUP_MAX, L) + 1):
            self.first[n].setdefault(tuple(ctx[L - n:]), L - n)

    def draft(self, k):
        ctx, L = self.ctx, len(self.ctx)
        for n in range(min(LOOKUP_MAX, L), LOOKUP_MIN - 1, -1):
            s = self.first[n].get(tuple(ctx[L - n:]))
            if s is not None and s < L - n:
                start = s + n
                return ctx[start:start + k]
        return []


_TOK = {}


def tokenizer(model):
    if model not in _TOK:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import warnings
        warnings.filterwarnings("ignore")
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()  # 4.57 flags Qwen's pre-tokenizer regex (retokenization still matches)
        # a local path: transformers 4.57 otherwise calls the Hub (model_info) even when offline
        _TOK[model] = AutoTokenizer.from_pretrained(snapshot_download(model, local_files_only=True))
    return _TOK[model]


def replay(task):
    """One problem: lockstep replay of its 32 samples. Returns per-class sums and validation counters."""
    tok = tokenizer(task["model"])
    prompt_ids = tok(task["prompt"])["input_ids"]
    outs, cls = [], []
    tok_mismatch = 0
    for text, n_logged in zip(task["texts"], task["sample_tokens"]):
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        outs.append(enc["input_ids"])
        cls.append(classify(enc["offset_mapping"], char_classes(text)))
        tok_mismatch += abs(len(enc["input_ids"]) - n_logged)
    n = len(outs)
    idx = [NgramIndex(prompt_ids) for _ in range(n)]
    pos = [0] * n
    agg = {c: {"tokens": 0, "passes": 0.0, "gpu": 0.0, "gpu_nospec": 0.0} for c in CLASSES}
    # by phase = number of this problem's samples still running when the token was produced
    phase = {c: {b: [0, 0.0] for b in PHASES} for c in CLASSES}  # class -> bucket -> [tokens, gpu share]
    drafts = draft_tokens = accepted = steps = 0
    # without speculation: step s has every sample with length > s running; each token costs 1 pass
    lens = sorted(len(o) for o in outs)
    for j, o in enumerate(outs):
        for t, c in enumerate(cls[j]):
            running = n - bisect.bisect_right(lens, t)
            agg[c]["tokens"] += 1
            agg[c]["gpu_nospec"] += 1.0 / running
    while True:
        run = [j for j in range(n) if pos[j] < len(outs[j])]
        if not run:
            break
        steps += 1
        k = k_for(len(run))
        share = 1.0 / len(run)
        for j in run:
            o, t = outs[j], pos[j]
            d = idx[j].draft(k) if t > 0 else []  # token 0 comes from the prefill pass
            a = 0
            if d:
                drafts += 1
                draft_tokens += len(d)
                while a < len(d) and t + a < len(o) and d[a] == o[t + a]:
                    a += 1
                accepted += a
            produced = min(a + 1, len(o) - t)
            bucket = next(b for b, hi in zip(PHASES, PHASE_HI) if len(run) <= hi)
            for i in range(t, t + produced):
                c = agg[cls[j][i]]
                c["passes"] += 1.0 / produced
                c["gpu"] += share / produced
                ph = phase[cls[j][i]][bucket]
                ph[0] += 1
                ph[1] += share / produced
                idx[j].append(o[i])
            pos[j] = t + produced
    return {"name": task["name"], "agg": agg, "phase": phase, "steps": steps, "steps_nospec": max(lens),
            "sim": (drafts, draft_tokens, accepted), "logged": task["logged"], "seconds": task["seconds"],
            "tok_mismatch": tok_mismatch, "tokens": sum(lens)}


def tasks_for(tags, dataset, max_problems):
    rows = [json.loads(l) for l in open(REPO / A.PROFILES[dataset]["input"]) if l.strip()]
    import spec_decode_bench as B
    build = B._prompt_utils().build_prover_prompt_for_example
    out = []
    for tag in tags:
        run = json.load(open(OUT / f"{tag}.json"))
        args = run["args"]
        for q in run["per_problem"]["problems"]:
            _, prompt = build(rows[q["idx"]], use_informal_statement=False, is_deepseek=False,
                              tgat_prompt=args.get("prompt", "feedback") == "feedback")
            out.append({"model": args["model"], "name": q["name"], "prompt": prompt, "texts": q["texts"],
                        "sample_tokens": q["sample_tokens"], "seconds": q["seconds"],
                        "logged": (q.get("num_drafts", 0), q.get("num_draft_tokens", 0), q.get("num_accepted", 0))})
    out.sort(key=lambda t: t["name"])
    return out[:max_problems] if max_problems else out


def report(prover, res):
    tot = {c: {k: sum(r["agg"][c][k] for r in res) for k in ("tokens", "passes", "gpu", "gpu_nospec")} for c in CLASSES}
    T = sum(v["tokens"] for v in tot.values())
    G = sum(v["gpu"] for v in tot.values())
    G0 = sum(v["gpu_nospec"] for v in tot.values())
    sim = [sum(r["sim"][i] for r in res) for i in range(3)]
    log = [sum(r["logged"][i] for r in res) for i in range(3)]
    steps = [r["steps"] for r in res]
    secs = [r["seconds"] for r in res]
    c_fit = sum(s * t for s, t in zip(steps, secs)) / sum(s * s for s in steps)  # seconds per engine step
    ss_res = sum((t - c_fit * s) ** 2 for s, t in zip(steps, secs))
    mean = sum(secs) / len(secs)
    r2 = 1 - ss_res / sum((t - mean) ** 2 for t in secs)
    print(f"\n######## {prover}: {len(res)} problems, {T:,} output tokens "
          f"(retokenization off by {sum(r['tok_mismatch'] for r in res) / T:.2%} of logged tokens)")
    if log[2]:
        n_samp = 32 * len(res)
        st_sim, st_log = T - sim[2] - n_samp, T - log[2] - n_samp
        print(f"  replay vs vLLM's logged counters: accepted draft tokens {sim[2]:,} vs {log[2]:,} ({sim[2] / log[2]:.3f}x); "
              f"decode steps {st_sim:,} vs {st_log:,} ({st_sim / st_log:.3f}x); tokens per decode step "
              f"{(T - n_samp) / st_sim:.2f} vs {(T - n_samp) / st_log:.2f}")
    print(f"  problem seconds ~ {c_fit * 1000:.1f} ms x simulated engine steps: R^2 = {r2:.3f}; "
          f"speedup in engine steps {sum(r['steps_nospec'] for r in res) / sum(steps):.2f}x")
    print(f"  {'class':<16} {'% tokens':>8} {'passes/token':>12} {'tokens/pass':>11} {'% GPU time':>10} "
          f"{'GPU cost/token':>14} {'% GPU no-spec':>13} {'no-spec cost/token':>18}")
    groups = [(c, [c]) for c in CLASSES] + [("= tactics", ["tactic_first", "tactic_repair"]),
                                             ("= feedback", ["feedback_first", "feedback_repair"])]
    for name, cs in groups:
        tk = sum(tot[c]["tokens"] for c in cs)
        if not tk:
            continue
        ps = sum(tot[c]["passes"] for c in cs)
        g = sum(tot[c]["gpu"] for c in cs)
        g0 = sum(tot[c]["gpu_nospec"] for c in cs)
        # cost/token relative to the average output token (1.00 = average)
        print(f"  {name:<16} {100 * tk / T:>7.1f}% {ps / tk:>12.3f} {tk / ps:>11.2f} {100 * g / G:>9.1f}% "
              f"{(g / G) / (tk / T):>14.2f} {100 * g0 / G0:>12.1f}% {(g0 / G0) / (tk / T):>18.2f}")
    # GPU ms per token by phase (constant-step-time model with the fitted seconds per engine step)
    print(f"  by phase (samples of the problem still running) -- GPU ms per token at {c_fit * 1000:.1f} ms/step:")
    print(f"  {'phase':<6} {'% feedback tok':>14} {'fb ms/token':>11} {'% tactic tok':>12} {'tactic ms/token':>15}")
    fbc, tac = ["feedback_first", "feedback_repair"], ["tactic_first", "tactic_repair"]
    for b in PHASES:
        ft = sum(r["phase"][c][b][0] for r in res for c in fbc)
        fg = sum(r["phase"][c][b][1] for r in res for c in fbc)
        tt = sum(r["phase"][c][b][0] for r in res for c in tac)
        tg = sum(r["phase"][c][b][1] for r in res for c in tac)
        FT = sum(r["phase"][c][bb][0] for r in res for c in fbc for bb in PHASES)
        TT = sum(r["phase"][c][bb][0] for r in res for c in tac for bb in PHASES)
        print(f"  {b:<6} {100 * ft / max(FT, 1):>13.1f}% {1000 * c_fit * fg / max(ft, 1):>11.2f} "
              f"{100 * tt / max(TT, 1):>11.1f}% {1000 * c_fit * tg / max(tt, 1):>15.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="minif2f", choices=["minif2f", "proofnet"])
    ap.add_argument("--provers", nargs="+", default=["grpo_fb", "grpo_std", "sft_std"])
    ap.add_argument("--max_problems", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    A.set_dataset(a.dataset)
    runs = prover_runs(a.dataset)
    print(f"benchmark {a.dataset}; costs relative to the average output token of that prover (1.00 = average)")
    for prover in a.provers:
        tasks = tasks_for(runs[prover], a.dataset, a.max_problems)
        tasks.sort(key=lambda t: -sum(t["sample_tokens"]))  # big problems first (load balance)
        with Pool(a.workers) as pool:
            res = list(pool.imap_unordered(replay, tasks, chunksize=1))
        report(prover, res)


if __name__ == "__main__":
    main()
