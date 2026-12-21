#!/usr/bin/env python3
"""Equal-GPU-budget comparison of Table 3 (Matched GPU runtime) and the GPU-time numbers of App. E.6.

Joins spec_decode_bench per_problem runs (times, per-sample lengths) with the repo verifier's
per-sample verdicts (results/<model>_<tag>_lean_results.json, written by spec_decode_autoverify.py
from spec_decode_to_raw_outputs.py files) and reports, per dataset profile:
  * per prover: GPU-time (sum of per-problem wall seconds), tokens, capped samples, solved problems
  * speculation on/off on the same problems (App. E.6 speedups)
  * the equal-GPU-budget comparison with paired bootstrap CIs; --pooled gives the Table 3 leads

Profiles: "fb" (feedback) is WM8 after GRPO with its 32 samples per problem; "std" is the prover
that gets WM8's GPU budget.
  minif2f, proofnet                              S8 after GRPO      (Table 3, row 1)
  minif2f_grpofb_sftstd, proofnet_grpofb_sftstd  S8 before GRPO     (Table 3, row 2)
  minif2f_grpo_vs_nr, proofnet_grpo_vs_nr        WM8-NR after GRPO  (Table 3, row 3; needs WM8_NR_MODEL)
  minif2f_sft, proofnet_sft                      WM8 and S8 before GRPO (S8 speedups before GRPO)

How the numbers are computed:
  * GPU-s per sample = sum of a prover's per-problem seconds / (32 x problems), over its main 32-sample
    runs on all problems of the benchmark; extra seeds are charged at this average. WM8's budget per
    problem is 32 times its cost per sample; the other prover gets round(32 x t_WM8 / t_other) samples
    from the unrounded costs. Both appear in the per-benchmark output: "GPU-s per sample" and the
    "feedback pass@32 ... vs standard pass@<k>" row.
  * pass@k is the unbiased estimator (Chen et al., 2021) over a problem's samples.
  * k > n, not stated in the paper: the other prover's extra seeds run only on the problems it did not
    solve in its first 32 samples. Where k exceeds a problem's sample count n, the problem is scored 1
    if any of its n samples was verified and 0 otherwise. For a problem solved in the first 32 samples
    this is an upper bound, so it favors the other prover. Problems it did not solve need at least
    ceil((k - 32) / 32) extra seeds; the output counts those that have none yet.
  * Confidence intervals: paired percentile bootstrap over problems of the per-problem differences
    WM8 - other, 4000 resamples; one random.Random(0) serves the rows k = 1, 2, 4, 8, 16, 32 in this
    order. --pooled concatenates the differences of miniF2F (488 problems) and ProofNet (371), each at
    its own cost ratio, and resamples the 859 problems; its "feedback pass@32" row is Table 3's lead.
  * Speedups, measured on the 48-problem subsets of the nospec48 grids (not stated in the paper): per
    prover, no-speculation seconds / speculative seconds summed over the same problems ("wall
    speedup"), and the ratio of tokens per second ("tok/s speedup"), because the two runs sample
    different outputs (T=0.7).

Commands, after the grids of spec_decode_grid.py and spec_decode_autoverify.py (B = outputs/spec_decode_bench):
  unsolved sets for the extra-seed grids, once the main runs are verified:
    --dataset minif2f --write_unsolved B/std_unsolved_idx.json
    --dataset proofnet --write_unsolved B/std_unsolved_idx_proofnet.json
    --dataset minif2f_sft --write_unsolved B/sft_std_unsolved_idx_minif2f.json
    --dataset proofnet_sft --write_unsolved B/sft_std_unsolved_idx_proofnet.json
    --dataset minif2f_grpo_vs_nr --write_unsolved B/nr_unsolved_idx_minif2f.json
    --dataset proofnet_grpo_vs_nr --write_unsolved B/nr_unsolved_idx_proofnet.json
  sample counts, GPU-s per sample and speedups: --dataset <profile>, for each profile above
  Table 3 leads: --pooled minif2f proofnet; --pooled minif2f_grpofb_sftstd proofnet_grpofb_sftstd;
                 --pooled minif2f_grpo_vs_nr proofnet_grpo_vs_nr

usage: python3 src/eval/spec_decode_pass32_analysis.py [--dataset <profile>] [--pooled <profile> ...]
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "spec_decode_bench"
RESULTS = REPO / "results"  # the verifier's --output-dir (spec_decode_autoverify.py passes it)
MODELS = {"fb": "EPFL-LARA/lean-world-model-qwen3-8b-grpo", "std": "EPFL-LARA/lean-standard-prover-qwen3-8b-grpo"}


def output_model_name(model_id):
    """File-name part for a model, as src/evaluate_prover_lean_verifier.py names its results:
    ``org_name`` for a Hub ID, the directory name of a local checkpoint."""
    path = Path(model_id).expanduser()
    if path.is_absolute() or model_id.startswith((".", "~")) or path.exists():
        model_id = path.resolve().name
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id).strip("_") or "model"


def results_file(model, bench):
    """The verifier's results for the converted run verify/<bench>.json of this model."""
    return RESULTS / f"{output_model_name(model)}_{bench}_lean_results.json"


def load_bench(tags):
    """All finished problems of the given runs (final JSON, else the in-progress .partial.jsonl)."""
    probs = []
    for tag in tags:
        f = OUT / f"{tag}.json"
        partial = OUT / f"{tag}.json.partial.jsonl"
        if f.exists():
            probs += json.loads(f.read_text())["per_problem"]["problems"]
        elif partial.exists():
            probs += [json.loads(line) for line in open(partial) if line.strip()]
    return {q["idx"]: q for q in probs}


def load_verdicts(model, benches):
    """Merge the verifier's per-sample verdicts over several result files (None if none exist yet).

    The verifier's "index" is the position in ITS input file (verify/<bench>.json), not the dataset
    row, and problem names are not unique in every benchmark (ProofNet) -> map positions through the
    converter's verify/<bench>.index.json (rebuilt from the converted file if missing), and check
    that the names agree."""
    merged, found = {}, False
    for bench in benches:
        f = results_file(model, bench)
        if not f.exists():
            f = Path(str(f) + ".partial")
        if not f.exists():
            continue
        found = True
        side = OUT / "verify" / f"{bench}.index.json"
        if not side.exists():
            conv = OUT / "verify" / f"{bench}.json"
            side.write_text(json.dumps([p["index"] for p in json.loads(conv.read_text())["problems"]]))
        pos2idx = json.loads(side.read_text())
        for r in json.loads(f.read_text())["per_problem_results"]:
            idx = pos2idx[r["index"]]
            if DATASET and DATASET[idx]["name"] != r["name"]:
                raise SystemExit(f"{bench}: verifier row {r['index']} is {r['name']!r} but dataset row {idx} is "
                                 f"{DATASET[idx]['name']!r} -- wrong --dataset?")
            if idx in merged:  # seeds over the same problems must be combined with solved_union(), not merged
                raise SystemExit(f"load_verdicts: problem {idx} appears in more than one of {benches}; "
                                 "use solved_union() to combine independent seed runs")
            merged[idx] = {c["sample_id"]: bool(c.get("valid")) for c in r.get("candidate_results", [])}
    return merged if found else None


def solved_union(model, runs):
    """{dataset idx: solved in ANY sample of ANY of the runs} -- for independent seed runs."""
    out = {}
    for tag in runs:
        v = load_verdicts(model, [tag]) or {}
        for i, d in v.items():
            out[i] = out.get(i, False) or any(d.values())
    return out


DATASET = []  # rows of the benchmark JSONL, set by set_dataset()

# per-benchmark run tags (main runs, extra standard seeds, speculation-off subset)
PROFILES = {
    "minif2f": {
        "input": "benchmarks/minif2f.jsonl",
        "fb": ["t244_fb_dyn_s0", "t244_fb_dyn_s1"] + [f"v244_fb_dyn_s{i}" for i in range(4)],
        "std": ["t244_std_dyn", "v244_std_dyn_s0", "v244_std_dyn_s1"],
        "xu": [f"xu_std_dyn_seed{s}" for s in range(1, 7)],
        "ns_fb": [f"ns48_fb_base_s{i}" for i in range(3)], "ns_std": ["ns48_std_base"],
    },
    "proofnet": {
        "input": "benchmarks/proofnet.jsonl",
        "fb": [f"pn_fb_dyn_s{i}" for i in range(4)],
        "std": [f"pn_std_dyn_s{i}" for i in range(2)],
        "xu": [f"pnxu_std_dyn_seed{s}" for s in range(1, 7)],
        "ns_fb": [f"pnns_fb_base_s{i}" for i in range(3)], "ns_std": ["pnns_std_base"],
    },
}
GRPO_MODELS = dict(MODELS)
SFT_MODELS = {"fb": "EPFL-LARA/lean-world-model-qwen3-8b-sft", "std": "EPFL-LARA/lean-standard-prover-qwen3-8b-sft"}
# SFT checkpoints (pre-GRPO), same protocol (spec_decode_grid.py sft_* grids)
for _name, _b in (("minif2f", "mf"), ("proofnet", "pn")):
    PROFILES[f"{_name}_sft"] = {
        "input": PROFILES[_name]["input"], "models": SFT_MODELS,
        "fb": [f"sft_{_b}_fb_dyn_s{i}" for i in range(4)],
        "std": [f"sft_{_b}_std_dyn_s{i}" for i in range(2)],
        "xu": [f"sft_{_b}xu_std_dyn_seed{s}" for s in range(1, 11)],
        "ns_fb": [f"sft_{_b}ns_fb_base_s{i}" for i in range(3)], "ns_std": [f"sft_{_b}ns_std_base"],
    }


# cross pair: GRPO feedback prover vs SFT standard prover (reuses both families' runs; the standard
# prover's extra seeds are on ITS unsolved problems, as the equal-budget test requires)
for _name in ("minif2f", "proofnet"):
    _g, _s = PROFILES[_name], PROFILES[f"{_name}_sft"]
    PROFILES[f"{_name}_grpofb_sftstd"] = {
        "input": _g["input"], "models": {"fb": GRPO_MODELS["fb"], "std": SFT_MODELS["std"]},
        "fb": _g["fb"], "std": _s["std"], "xu": _s["xu"],
        "ns_fb": _g["ns_fb"], "ns_std": _s["ns_std"],
    }


# our GRPO feedback prover (WM8) vs WM8-NR after GRPO (feedback prover trained without repair supervision):
# "fb" = WM8, "std" = WM8-NR (the slot that gets extra seeds on its unsolved problems). The WM8-NR
# checkpoint is not released under EPFL-LARA: WM8_NR_MODEL names the checkpoint its runs used (no default).
NR_MODEL = os.environ.get("WM8_NR_MODEL")
for _name, _b in (("minif2f", "mf"), ("proofnet", "pn")):
    PROFILES[f"{_name}_grpo_vs_nr"] = {
        "input": PROFILES[_name]["input"], "models": {"fb": GRPO_MODELS["fb"], "std": NR_MODEL},
        "fb": PROFILES[_name]["fb"], "std": [f"nr_{_b}_dyn_s{i}" for i in range(4)],
        # extra seeds, whole (seedN) or split into disjoint shards (seedN_shI); missing tags are skipped
        "xu": [f"nrxu_{_b}_dyn_seed{s}{sh}" for s in range(1, 11) for sh in ["", *(f"_sh{i}" for i in range(3))]],
        "ns_fb": [], "ns_std": [],
    }


def set_dataset(name):
    """Select the benchmark (and model family: '<bench>_sft' profiles use the SFT checkpoints)."""
    global DATASET
    if None in PROFILES[name].get("models", GRPO_MODELS).values():
        raise SystemExit(f"--dataset {name} needs WM8_NR_MODEL: the WM8-NR checkpoint (Hugging Face ID or local "
                         "path) its runs used; no default, it is not released under EPFL-LARA")
    DATASET = [json.loads(line) for line in open(REPO / PROFILES[name]["input"]) if line.strip()]
    MODELS.clear()
    MODELS.update(PROFILES[name].get("models", GRPO_MODELS))
    return PROFILES[name]


def write_unsolved(path, std_tags):
    """Dataset rows the standard prover never solved in its main runs -> idx_file for the extra seeds."""
    bench, ver = load_bench(std_tags), load_verdicts(MODELS["std"], std_tags)
    if not ver or set(bench) - set(ver):
        raise SystemExit(f"standard runs not fully verified yet ({len(ver or {})} of {len(bench)} problems)")
    idx = sorted(i for i in bench if not any(ver[i].values()))
    Path(path).write_text(json.dumps(idx))
    print(f"wrote {path}: {len(idx)} of {len(bench)} problems unsolved by {MODELS['std']}")


def pass_at_k(flags, k):
    """Unbiased pass@k from n samples with c correct (Chen et al. 2021)."""
    from math import comb
    n, c = len(flags), sum(flags)
    if k > n:
        return float("nan")
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def nospec_section(data, tags_fb, tags_std):
    """Same problems with and without speculation, per prover (pass@32, problems one at a time)."""
    nf, ns = load_bench(list(tags_fb)), load_bench(list(tags_std))
    ids = sorted(set(nf) & set(ns) & set(data["fb"][0]) & set(data["std"][0]))
    if not ids:
        return
    rows = {}
    for name, base, spec in (("feedback", nf, data["fb"][0]), ("standard", ns, data["std"][0])):
        tb = sum(base[i]["seconds"] for i in ids)
        tsp = sum(spec[i]["seconds"] for i in ids)
        # outputs differ between the two runs (T=0.7); tokens/s normalizes for that
        rb = sum(base[i]["total_tokens"] for i in ids) / tb
        rs = sum(spec[i]["total_tokens"] for i in ids) / tsp
        rows[name] = (tb, tsp, rb, rs)
    print(f"\nspeculation on/off, same {len(ids)} problems (pass@32, T=0.7; no-spec runs: {', '.join(list(tags_fb) + list(tags_std))}):")
    print(f"  {'prover':<9} {'no spec':>9} {'dyn-ngram':>10} {'wall speedup':>12} {'tok/s no spec':>13} {'tok/s spec':>10} {'tok/s speedup':>13}")
    for name, (tb, tsp, rb, rs) in rows.items():
        print(f"  {name:<9} {tb / 60:>7.1f}m {tsp / 60:>9.1f}m {tb / tsp:>11.2f}x {rb:>13.0f} {rs:>10.0f} {rs / rb:>12.2f}x")
    (fb_b, fb_s, *_), (st_b, st_s, *_) = rows["feedback"], rows["standard"]
    print(f"  feedback/standard GPU-time: {fb_b / st_b:.2f}x without speculation -> {fb_s / st_s:.2f}x with it")


def bootstrap_ci(d, n_boot, rng):
    n = len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def equal_budget(title, fb_tags, std_tags, std_extra, n_boot=4000, seed=0, quiet=False):
    """Equal-GPU-budget comparison with paired bootstrap CIs.

    Feedback: pass@k from its 32 samples per problem. Standard: its 32 main samples plus any extra
    seed runs (in practice only on problems it never solved in 32). For k > a problem's sample count
    the standard prover is scored 1 if it ever solved the problem (exact at k=32, an upper bound
    beyond) -- this can only favor the standard prover. Per-sample GPU cost comes from the main runs
    over all problems."""
    fb_b, fb_v = load_bench(fb_tags), load_verdicts(MODELS["fb"], fb_tags)
    st_b, st_v = load_bench(std_tags), load_verdicts(MODELS["std"], std_tags)
    if not fb_v or not st_v:
        return
    common = sorted(set(fb_b) & set(fb_v) & set(st_b) & set(st_v))

    def flags(q, v):
        lens = q.get("sample_tokens") or [0] * 32
        return [v.get(j, False) for j in range(len(lens))]

    ff = {i: flags(fb_b[i], fb_v[i]) for i in common}
    sf = {i: flags(st_b[i], st_v[i]) for i in common}
    used = []
    for tag in std_extra:
        b1, v1 = load_bench([tag]), load_verdicts(MODELS["std"], [tag])
        if not v1:
            continue
        got = [i for i in common if i in b1 and i in v1]
        if not got:
            continue
        used.append(f"{tag}({len(got)})")
        for i in got:
            sf[i] = sf[i] + flags(b1[i], v1[i])
    t_fb = sum(fb_b[i]["seconds"] for i in common) / (32 * len(common))
    t_st = sum(st_b[i]["seconds"] for i in common) / (32 * len(common))
    ratio = t_fb / t_st
    missing = sum(1 for i in common if not any(sf[i]) and len(sf[i]) <= 32)

    def pk(fl, k):
        n, c = len(fl), sum(fl)
        if k > n:
            return 1.0 if c else 0.0
        return pass_at_k(fl, k)

    rows = {}
    for kf in (1, 2, 4, 8, 16, 32):
        ks = max(1, round(kf * ratio))
        rows[kf] = (ks, [pk(ff[i], kf) for i in common], [pk(sf[i], ks) for i in common])
    if quiet:
        return rows
    print(f"\n== equal GPU budget: {title}")
    print(f"   {len(common)} problems; GPU-s per sample feedback {t_fb:.2f} / standard {t_st:.2f} = {ratio:.2f}x; "
          f"standard samples on its unsolved problems: up to {max(len(v) for v in sf.values())}"
          + (f"; extra runs: {', '.join(used)}" if used else "; extra runs: none yet"))
    if missing:
        print(f"   ({missing} standard-unsolved problems have no extra samples yet; scored 0 beyond k=32)")
    rng = random.Random(seed)
    for kf, (ks, f, g) in rows.items():
        d = [a - b for a, b in zip(f, g)]
        n = len(d)
        lo, hi = bootstrap_ci(d, n_boot, rng)
        print(f"   {kf * t_fb:6.1f} GPU-s/problem  feedback pass@{kf:<3} {100 * sum(f) / n:5.1f}%  vs  standard pass@{ks:<4} "
              f"{100 * sum(g) / n:5.1f}%   diff {100 * sum(d) / n:+5.1f}  [95% CI {100 * lo:+5.1f}, {100 * hi:+5.1f}]")
    return rows


def pooled_equal_budget(names, n_boot=4000, seed=0):
    """Equal budget over several benchmarks at once (each at its own cost ratio, uncapped): the paired
    per-problem differences are concatenated and bootstrapped over all problems."""
    pooled, sizes = {}, []
    for name in names:
        prof = set_dataset(name)
        rows = equal_budget(name, prof["fb"], prof["std"], prof["xu"], quiet=True)
        sizes.append(f"{name} {len(next(iter(rows.values()))[1])} problems")
        for kf, (ks, f, g) in rows.items():
            pooled.setdefault(kf, []).extend(a - b for a, b in zip(f, g))
    print(f"\n== equal GPU budget POOLED over {', '.join(sizes)} (each at its own cost ratio, max_tokens 32k)")
    print("   (one problem set: per-problem differences computed inside each benchmark, averaged over all problems;")
    print("    the CI resamples problems across the combined set)")
    rng = random.Random(seed)
    for kf, d in pooled.items():
        lo, hi = bootstrap_ci(d, n_boot, rng)
        print(f"   feedback pass@{kf:<3} vs standard at equal GPU budget: diff {100 * sum(d) / len(d):+5.1f}  "
              f"[95% CI {100 * lo:+5.1f}, {100 * hi:+5.1f}]  ({len(d)} problems)")


def main():
    ap = argparse.ArgumentParser(
        description="Equal-GPU-budget comparison of Table 3 and GPU-time numbers of App. E.6 (see the module "
                    "docstring for the commands).",
        epilog="environment: WM8_NR_MODEL (required for the *_grpo_vs_nr profiles, no default) = the WM8-NR "
               "checkpoint (Hugging Face ID or local path) its runs used; it is not released under EPFL-LARA.")
    ap.add_argument("--dataset", default="minif2f", choices=sorted(PROFILES))
    ap.add_argument("--fb", nargs="+", default=None, help="feedback runs (default: the dataset profile's)")
    ap.add_argument("--std", nargs="+", default=None)
    ap.add_argument("--fb_bench", nargs="+", default=None,
                    help="stems of the converted raw-outputs files (= verifier result names); default: one per run")
    ap.add_argument("--std_bench", nargs="+", default=None)
    ap.add_argument("--write_unsolved", default=None, metavar="PATH",
                    help="only write the standard prover's unsolved dataset rows (idx_file for its extra seeds)")
    ap.add_argument("--pooled", nargs="+", default=None, metavar="DATASET",
                    help="only print the equal-budget comparison pooled over these dataset profiles")
    a = ap.parse_args()
    if a.pooled:
        return pooled_equal_budget(a.pooled)
    prof = set_dataset(a.dataset)
    if a.write_unsolved:
        return write_unsolved(a.write_unsolved, a.std or prof["std"])
    a.fb = a.fb or prof["fb"]
    a.std = a.std or prof["std"]
    print(f"benchmark: {a.dataset} ({len(DATASET)} problems in {prof['input']})")

    data = {}
    for key, tags, bench in (("fb", a.fb, a.fb_bench or a.fb), ("std", a.std, a.std_bench or a.std)):
        data[key] = (load_bench(tags), load_verdicts(MODELS[key], bench))
    common = set(data["fb"][0]) & set(data["std"][0])
    for key in ("fb", "std"):  # never count an unverified problem as unsolved
        if data[key][1] is not None:
            common &= set(data[key][1])
    common = sorted(common)
    print(f"{len(common)} problems in both runs (pass@32, one problem at a time, dynamic-k ngram, vLLM 0.33, 1 H100 each)\n")
    print(f"{'model':<10} {'GPU-time':>10} {'tokens':>11} {'tok/sample':>10} {'capped':>9} {'solved':>8} {'s/solved':>9}")
    for key in ("fb", "std"):
        bench, ver = data[key]
        qs = [bench[i] for i in common]
        t = sum(q["seconds"] for q in qs)
        ns = sum(q["n"] for q in qs)
        capped = sum(q["n_capped"] for q in qs)
        sol = sum(any(ver.get(i, {}).values()) for i in common) if ver else None
        print(f"{key:<10} {t / 60:>8.1f}min {sum(q['total_tokens'] for q in qs):>11,} {sum(q['total_tokens'] for q in qs) / ns:>10.0f} "
              f"{capped:>4}/{ns:<4} {('%d' % sol) if sol is not None else 'n/a':>8} {(t / sol if sol else float('nan')):>8.1f}s")
    fbt = sum(data["fb"][0][i]["seconds"] for i in common)
    stt = sum(data["std"][0][i]["seconds"] for i in common)
    print(f"-> feedback takes {fbt / stt:.2f}x the standard prover's GPU-time")
    for split in ("test", "valid"):
        ids = [i for i in common if DATASET[i].get("split") == split]
        if ids:
            f_ = sum(data["fb"][0][i]["seconds"] for i in ids)
            s_ = sum(data["std"][0][i]["seconds"] for i in ids)
            print(f"   {split:<5} ({len(ids):>3} problems): feedback {f_ / 60:6.1f} min, standard {s_ / 60:6.1f} min -> {f_ / s_:.2f}x")
    print()

    nospec_section(data, prof["ns_fb"], prof["ns_std"])
    xu = prof["xu"]
    equal_budget("as run (max_tokens 32k)", a.fb, a.std, xu)


if __name__ == "__main__":
    main()
