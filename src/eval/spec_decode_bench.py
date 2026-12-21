#!/usr/bin/env python3
"""Speculative-decoding benchmark for the Lean prover models (vLLM offline API).

Builds the prover prompts of src/utils/prompt_utils.py (--prompt feedback for the world-model
provers, standard for the standard prover), then times generation for one speculative config:

  per_problem mode : problems one after another, each as ONE generate call with n=--batch_n samples.
                     A problem's GPU time ("seconds") is the wall-clock time of that call, from sending
                     the request until its last sample finishes (prefill, decoding and speculation
                     overhead included; model loading and warmup are not counted). This is the
                     protocol of Table 3 and App. E.6; spec_decode_grid.py passes the paper's settings.
  latency mode     : requests issued one at a time (batch size 1)
  batch mode       : all prompts x n samples submitted at once (eval / rollout regime)

The paper's timing runs use vLLM 0.33.0 from src/eval/setup_spec_venv.sh (--dynamic_k, ngram_gpu,
suffix and synthetic acceptance need a vLLM newer than the 0.12 of the main evaluation).
Use spec_decode_bench.sh to launch.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

TARGET = "EPFL-LARA/lean-world-model-qwen3-8b-grpo"


def _prompt_utils():
    """Load src/utils/prompt_utils.py by path, so that another top-level `utils` module on
    sys.path cannot shadow the repo's package."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "repo_prompt_utils", REPO_ROOT / "src" / "utils" / "prompt_utils.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_problems(path, n, seed, must_include=(1,), prompt="feedback", split="all", shard=None, idx_file=None):
    """prompt='feedback': the world-model (feedback) prover prompt; 'standard': the standard prover prompt.
    split='all': idx 1 + (n-1) random problems (seeded). split='valid'/'test': that split, in file
    order (all of it when n <= 0). shard='i/k' keeps every k-th problem starting at i (interleaved,
    so expensive problems spread across shards)."""
    build_prover_prompt_for_example = _prompt_utils().build_prover_prompt_for_example
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if idx_file:  # explicit list of dataset row indices
        idxs = sorted(json.load(open(idx_file)))
        n = len(idxs)
    elif split == "all":
        rest = [i for i in range(len(rows)) if i not in must_include]
        rng = random.Random(seed)
        idxs = list(must_include) + sorted(rng.sample(rest, max(0, n - len(must_include))))
    else:
        pool = [i for i, r in enumerate(rows) if r.get("split") == split]
        if 0 < n < len(pool):
            pool = sorted(random.Random(seed).sample(pool, n))
        idxs, n = pool, len(pool)
    if shard:
        i, k = (int(x) for x in shard.split("/"))
        idxs = idxs[i::k]
        n = len(idxs)
    probs = []
    feedback = prompt == "feedback"
    for i in idxs[:n]:
        _, text = build_prover_prompt_for_example(
            rows[i], use_informal_statement=False, is_deepseek=False, tgat_prompt=feedback
        )
        probs.append({"idx": i, "name": rows[i].get("name", f"ex{i}"), "prompt": text})
    return probs


def read_counters(llm):
    """Sum the spec-decode / generation counters exposed by LLM.get_metrics()."""
    c = {"drafts": 0, "draft_tokens": 0, "accepted": 0, "per_pos": None, "gen_tokens": 0}
    try:
        metrics = llm.get_metrics()
    except Exception as e:  # pragma: no cover
        print("get_metrics failed:", e, file=sys.stderr)
        return c
    for m in metrics:
        name = m.name
        if name == "vllm:spec_decode_num_drafts":
            c["drafts"] += m.value
        elif name == "vllm:spec_decode_num_draft_tokens":
            c["draft_tokens"] += m.value
        elif name == "vllm:spec_decode_num_accepted_tokens":
            c["accepted"] += m.value
        elif name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            v = list(m.values)
            c["per_pos"] = v if c["per_pos"] is None else [a + b for a, b in zip(c["per_pos"], v)]
        elif name == "vllm:generation_tokens":
            c["gen_tokens"] += m.value
    return c


def diff(after, before):
    d = {k: after[k] - before[k] for k in ("drafts", "draft_tokens", "accepted", "gen_tokens")}
    if after["per_pos"] is not None:
        b = before["per_pos"] or [0] * len(after["per_pos"])
        d["per_pos"] = [a - x for a, x in zip(after["per_pos"], b)]
    else:
        d["per_pos"] = None
    return d


def summarize_spec(d):
    if not d["drafts"]:
        return {}
    return {
        "num_drafts": d["drafts"],
        "num_draft_tokens": d["draft_tokens"],
        "num_accepted": d["accepted"],
        "acceptance_rate": d["accepted"] / max(1, d["draft_tokens"]),
        # tokens emitted per target forward pass on steps that carried a draft
        "mean_acceptance_length": 1 + d["accepted"] / d["drafts"],
        "per_pos_acceptance": [x / d["drafts"] for x in (d["per_pos"] or [])],
    }


def build_spec_config(a):
    if a.method == "none":
        return None
    sc = {"num_speculative_tokens": a.k}
    if a.method in ("ngram", "ngram_gpu"):
        sc.update(method=a.method, prompt_lookup_min=a.lookup_min, prompt_lookup_max=a.lookup_max)
    elif a.method == "suffix":
        sc.update(method="suffix")
    else:
        raise SystemExit(f"unknown method {a.method}")
    if a.synthetic_acceptance is not None:
        sc["rejection_sample_method"] = "synthetic"
        sc["synthetic_acceptance_rates"] = [a.synthetic_acceptance] * a.k
    if a.rejection_sample_method:
        sc["rejection_sample_method"] = a.rejection_sample_method
    if a.dynamic_k:
        sched = []
        for part in a.dynamic_k.split(","):
            rng, k = part.split(":")
            lo, hi = rng.split("-")
            sched.append((int(lo), int(hi), int(k)))
        sc["num_speculative_tokens_per_batch_size"] = sched
        sc["num_speculative_tokens"] = max(k for _, _, k in sched)
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=TARGET)
    ap.add_argument("--method", default="none",
                    choices=["none", "ngram", "ngram_gpu", "suffix"])
    ap.add_argument("--k", type=int, default=5, help="num_speculative_tokens")
    ap.add_argument("--lookup_min", type=int, default=2)
    ap.add_argument("--lookup_max", type=int, default=5)
    ap.add_argument("--rejection_sample_method", default=None)
    ap.add_argument("--dynamic_k", default=None,
                    help="batch-size-dependent k (vLLM >= 0.2x), e.g. '1-4:50,5-8:25,9-16:12,17-1024:6'; "
                         "--k is the maximum. Long windows only while few sequences run.")
    ap.add_argument("--synthetic_acceptance", type=float, default=None,
                    help="force this per-position acceptance (timing ceiling; outputs are not the target's)")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--input_path", default=str(REPO_ROOT / "benchmarks" / "minif2f.jsonl"))
    ap.add_argument("--split", default="all", choices=["all", "valid", "test"],
                    help="'test' = the 244 miniF2F test problems (with --n_problems 0)")
    ap.add_argument("--shard", default=None, help="i/k: run every k-th problem starting at i")
    ap.add_argument("--idx_file", default=None, help="JSON list of dataset row indices to run (overrides --split)")
    ap.add_argument("--prompt", default="feedback", choices=["feedback", "standard"],
                    help="feedback = world-model prover prompt; standard = standard prover prompt")
    ap.add_argument("--n_problems", type=int, default=24)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=8192)
    ap.add_argument("--mode", default="latency", choices=["latency", "batch", "both", "per_problem"],
                    help="per_problem: problems one after another, each as ONE generate call with "
                         "n=--batch_n samples (pass@n eval with src/evaluate_prover_model_run.py --batch_size 1)")
    ap.add_argument("--batch_n", type=int, default=8, help="samples per prompt in batch / per_problem mode")
    ap.add_argument("--batch_problems", type=int, default=None)
    ap.add_argument("--max_model_len", type=int, default=None)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--enforce_eager", action="store_true")
    ap.add_argument("--quantization", default=None, help="e.g. fp8 (online, lossy) for the target")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_text", action="store_true")
    a = ap.parse_args()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    probs = load_problems(a.input_path, a.n_problems, a.sample_seed, prompt=a.prompt, split=a.split,
                          shard=a.shard, idx_file=a.idx_file)
    spec = build_spec_config(a)
    spec_record = json.loads(json.dumps(spec))  # vLLM 0.12 mutates the dict it is given (adds ModelConfig)
    print("speculative_config:", spec, flush=True)

    kw = dict(
        model=a.model,
        tensor_parallel_size=a.tp,
        dtype="auto",
        seed=a.seed,
        gpu_memory_utilization=a.gpu_memory_utilization,
        disable_log_stats=False,
        enforce_eager=a.enforce_eager,
    )
    if a.max_model_len:
        kw["max_model_len"] = a.max_model_len
    if a.quantization:
        kw["quantization"] = a.quantization
    if spec is not None:
        kw["speculative_config"] = spec
    t_init = time.perf_counter()
    llm = LLM(**kw)
    t_init = time.perf_counter() - t_init

    def sp(n=1, max_tokens=a.max_tokens):
        return SamplingParams(max_tokens=max_tokens, temperature=a.temperature, top_p=a.top_p, n=n)

    print("sampling_params:", sp(n=a.batch_n), flush=True)
    # warmup (a short generation; CUDA graphs are captured at init)
    llm.generate([probs[0]["prompt"]], sp(max_tokens=64), use_tqdm=False)

    res = {
        "args": vars(a),
        "speculative_config": spec_record,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "init_s": t_init,
    }

    if a.mode in ("latency", "both"):
        per_req = []
        c0 = read_counters(llm)
        for p in probs:
            b = read_counters(llm)
            t0 = time.perf_counter()
            out = llm.generate([p["prompt"]], sp(), use_tqdm=False)[0]
            dt = time.perf_counter() - t0
            d = diff(read_counters(llm), b)
            o = out.outputs[0]
            rec = {
                "idx": p["idx"], "name": p["name"], "out_tokens": len(o.token_ids),
                "seconds": dt, "tok_per_s": len(o.token_ids) / dt,
                "finish_reason": o.finish_reason, **summarize_spec(d),
            }
            if a.save_text:
                rec["text"] = o.text
            per_req.append(rec)
            print(f"[lat] {p['name']:<40} {rec['out_tokens']:>6} tok {dt:7.2f}s "
                  f"{rec['tok_per_s']:7.1f} tok/s  acc_len={rec.get('mean_acceptance_length', 1):.2f}",
                  flush=True)
        tot_tok = sum(r["out_tokens"] for r in per_req)
        tot_s = sum(r["seconds"] for r in per_req)
        res["latency"] = {
            "per_request": per_req,
            "total_tokens": tot_tok,
            "total_seconds": tot_s,
            "tok_per_s": tot_tok / tot_s,
            "spec": summarize_spec(diff(read_counters(llm), c0)),
        }
        print(f"LATENCY: {tot_tok} tok in {tot_s:.1f}s -> {tot_tok / tot_s:.1f} tok/s  "
              f"{res['latency']['spec']}", flush=True)

    if a.mode in ("batch", "both"):
        bp = probs[: a.batch_problems] if a.batch_problems else probs
        c0 = read_counters(llm)
        t0 = time.perf_counter()
        outs = llm.generate([p["prompt"] for p in bp], sp(n=a.batch_n), use_tqdm=False)
        dt = time.perf_counter() - t0
        d = diff(read_counters(llm), c0)
        toks = [len(o.token_ids) for ro in outs for o in ro.outputs]
        res["batch"] = {
            "num_prompts": len(bp), "n": a.batch_n, "num_seqs": len(toks),
            "total_tokens": sum(toks), "seconds": dt, "tok_per_s": sum(toks) / dt,
            "max_seq_tokens": max(toks), "mean_seq_tokens": sum(toks) / len(toks),
            "spec": summarize_spec(d),
        }
        print(f"BATCH: {len(toks)} seqs, {sum(toks)} tok in {dt:.1f}s -> {sum(toks) / dt:.1f} tok/s "
              f"{res['batch']['spec']}", flush=True)

    if a.mode == "per_problem":
        # incremental + resumable: one JSON line per finished problem
        partial = a.out + ".partial.jsonl"
        per_prob = []
        if os.path.exists(partial):
            per_prob = [json.loads(line) for line in open(partial) if line.strip()]
            print(f"resuming: {len(per_prob)} problems already done", flush=True)
        done = {r["idx"] for r in per_prob}
        c0 = read_counters(llm)
        for p in probs:
            if p["idx"] in done:
                continue
            b = read_counters(llm)
            t0 = time.perf_counter()
            out = llm.generate([p["prompt"]], sp(n=a.batch_n), use_tqdm=False)[0]
            dt = time.perf_counter() - t0
            d = diff(read_counters(llm), b)
            toks = [len(o.token_ids) for o in out.outputs]
            rec = {"idx": p["idx"], "name": p["name"], "n": len(toks), "total_tokens": sum(toks),
                   "seconds": dt, "tok_per_s": sum(toks) / dt, "max_seq_tokens": max(toks),
                   "n_capped": sum(o.finish_reason == "length" for o in out.outputs),
                   "sample_tokens": toks, **summarize_spec(d)}
            if a.save_text:
                rec["texts"] = [o.text for o in out.outputs]
                rec["finish_reasons"] = [o.finish_reason for o in out.outputs]
            per_prob.append(rec)
            with open(partial, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
            print(f"[p{a.batch_n}] {p['name']:<40} {sum(toks):>8} tok {dt:8.1f}s {sum(toks) / dt:7.0f} tok/s "
                  f"max_seq={max(toks)} capped={rec['n_capped']} "
                  f"acc_len={rec.get('mean_acceptance_length', 1):.2f}", flush=True)
        order = {p["idx"]: i for i, p in enumerate(probs)}
        per_prob.sort(key=lambda r: order.get(r["idx"], 1 << 30))
        tot_tok = sum(r["total_tokens"] for r in per_prob)
        tot_s = sum(r["seconds"] for r in per_prob)
        # spec totals from the per-problem records (so they survive a resume)
        agg = {"drafts": sum(r.get("num_drafts", 0) for r in per_prob),
               "draft_tokens": sum(r.get("num_draft_tokens", 0) for r in per_prob),
               "accepted": sum(r.get("num_accepted", 0) for r in per_prob), "per_pos": None, "gen_tokens": 0}
        res["per_problem"] = {"problems": per_prob, "n": a.batch_n, "total_tokens": tot_tok,
                              "total_seconds": tot_s, "tok_per_s": tot_tok / tot_s,
                              "spec": summarize_spec(agg)}
        print(f"PER_PROBLEM n={a.batch_n}: {tot_tok} tok in {tot_s:.1f}s -> {tot_tok / tot_s:.1f} tok/s  "
              f"{res['per_problem']['spec']}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"  # atomic: a crash mid-dump must not leave a JSON the grid treats as done
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, default=str)
    os.replace(tmp, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
