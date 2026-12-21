#!/usr/bin/env python3
"""Run the GPU-time runs of Table 3 (Matched GPU runtime) and App. E.6 on the local GPUs (resumable).

Each job runs spec_decode_bench.py through spec_decode_bench.sh in its own process: problems one at
a time on one GPU, 32 samples per problem in one vLLM request, T=0.7, top-p 0.95, n-gram speculation
(except in the nospec grids). Jobs whose result JSON already exists in outputs/spec_decode_bench/
are skipped, so re-running after a crash or restart only redoes the missing configs.

Grids (WM8 / S8 = world-model / standard prover; EPFL-LARA checkpoints after GRPO unless *_sft):
  test244, valid244        WM8 and S8 on miniF2F (244 test + 244 valid problems)
  pn_main                  WM8 and S8 on ProofNet (371 problems)
  std_unsolved_extra,      six more 32-sample S8 runs (seeds 1-6) on the problems S8 did not solve
  pn_std_unsolved_extra      in its first 32 samples (Table 3, S8 after GRPO)
  sft_main                 WM8 and S8 before GRPO on miniF2F and ProofNet
  sft_std_unsolved_extra   more 32-sample runs of S8 before GRPO on its unsolved problems
                             (Table 3, S8 before GRPO)
  nr_main                  WM8-NR after GRPO on miniF2F and ProofNet (Table 3, WM8-NR)
  nr_unsolved_extra(_sh)   more 32-sample WM8-NR runs on its unsolved problems, whole or in shards
  nospec48, pn_nospec48,   the same provers without speculation on 48-problem subsets
  sft_nospec48               (App. E.6 speedups)
The unsolved sets (idx files in outputs/spec_decode_bench/) come from
spec_decode_pass32_analysis.py --write_unsolved once the main runs are verified. The extra-seed
grids define more seeds than some sample counts need; pick seeds with --only. Order: main grids ->
spec_decode_autoverify.py -> --write_unsolved -> extra-seed grids -> autoverify -> analysis (the
commands are in the docstring of spec_decode_pass32_analysis.py).

Settings that the paper does not state:
  * max_tokens is 32,256 (MAXT), not the 32,768 of App. E.2, so that prompt and output fit the
    models' 32,768-token context.
  * The speculation speedups of App. E.6 come from 48-problem subsets (NS48, PN_NS48: dataset row 1,
    0-based, plus 47 rows drawn with random.Random(7)), not from the full benchmarks.
  * n-gram speculation looks up 2 to 5 tokens; the draft length depends on the number of samples of
    the problem still running (DYN): 50 for 1-4, 25 for 5-8, 12 for 9-16, 6 for 17 or more.

usage: VLLM_PY=<python of the venv from setup_spec_venv.sh> \\
           python3 src/eval/spec_decode_grid.py test244 valid244 pn_main sft_main [--gpus 0,1]
       WM8_NR_MODEL=<WM8-NR checkpoint> VLLM_PY=... python3 src/eval/spec_decode_grid.py nr_main
"""
import argparse
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "spec_decode_bench"
LAUNCH = REPO / "src" / "eval" / "spec_decode_bench.sh"

# max_tokens 32256 (App. E.2 states 32,768): prompt and output stay within the models' 32768-token
# context. Self-repair chains run long and are part of the workload.
MAXT = ["--max_tokens", "32256"]
STD = ["--model", "EPFL-LARA/lean-standard-prover-qwen3-8b-grpo", "--prompt", "standard"]
# k by number of running samples: keep batch*(k+1) under ~200 tokens/verify (memory-bound)
DYN = ["--dynamic_k", "1-4:50,5-8:25,9-16:12,17-1024:6"]
# pass@32 the way src/evaluate_prover_model_run.py --batch_size 1 runs it: one problem at a time, n=32
# samples per generate call, T=default_generation_temperature(32)=0.7, top_p 0.95.
# Speculative runs need sampler headroom: with n=32 the rejection sampler sorts 32 x (k+1) x 152k
# logits (~2.7 GB at k=50), which vLLM's profiling does not reserve -> OOM at 0.95. Peak KV usage in
# the pass@32 baselines is ~40%, so 0.88 does not change throughput (the runs without speculation use 0.95).
T244 = ["--mode", "per_problem", "--split", "test", "--n_problems", "0", "--batch_n", "32", "--temperature", "0.7",
        "--top_p", "0.95", "--gpu_memory_utilization", "0.88", "--save_text"] + MAXT
V244 = [("valid" if x == "test" else x) for x in T244]
PN = str(REPO / "benchmarks" / "proofnet.jsonl")
PN_ALL = ["--mode", "per_problem", "--input_path", PN, "--split", "all", "--n_problems", "371", "--batch_n", "32",
          "--temperature", "0.7", "--top_p", "0.95", "--gpu_memory_utilization", "0.88", "--save_text"] + MAXT
PN_NS48 = ["--mode", "per_problem", "--input_path", PN, "--split", "all", "--n_problems", "48", "--sample_seed", "7",
           "--batch_n", "32", "--temperature", "0.7", "--top_p", "0.95", "--gpu_memory_utilization", "0.95",
           "--save_text"] + MAXT
PN_UNSOLVED = ["--mode", "per_problem", "--input_path", PN, "--idx_file", str(OUT / "std_unsolved_idx_proofnet.json"),
               "--batch_n", "32", "--temperature", "0.7", "--top_p", "0.95", "--gpu_memory_utilization", "0.88",
               "--save_text"] + MAXT
UNSOLVED = ["--mode", "per_problem", "--idx_file", str(OUT / "std_unsolved_idx.json"), "--batch_n", "32",
            "--temperature", "0.7", "--top_p", "0.95", "--gpu_memory_utilization", "0.88", "--save_text"] + MAXT
MF_ALL = ["--mode", "per_problem", "--split", "all", "--n_problems", "488", "--batch_n", "32", "--temperature", "0.7",
          "--top_p", "0.95", "--gpu_memory_utilization", "0.88", "--save_text"] + MAXT
NS48 = ["--mode", "per_problem", "--split", "all", "--n_problems", "48", "--sample_seed", "7", "--batch_n", "32",
        "--temperature", "0.7", "--top_p", "0.95", "--gpu_memory_utilization", "0.95", "--save_text"] + MAXT
# SFT checkpoints (pre-GRPO): same prompts as the GRPO models (raw text, no chat template; see the model cards)
FB_SFT = ["--model", "EPFL-LARA/lean-world-model-qwen3-8b-sft"]
STD_SFT = ["--model", "EPFL-LARA/lean-standard-prover-qwen3-8b-sft", "--prompt", "standard"]


# WM8-NR after GRPO: world-model (feedback) prover trained without repair supervision; feedback prompt,
# same protocol as our GRPO feedback runs. Its checkpoint is not released under EPFL-LARA: the nr_* grids
# need WM8_NR_MODEL (Hugging Face ID or local path, no default).
WM8_NR = os.environ.get("WM8_NR_MODEL")
NR_MODEL = ["--model", WM8_NR or "<set WM8_NR_MODEL>"]
ENV_HELP = ("environment: VLLM_PY (required) = python of the vLLM 0.33.0 venv from src/eval/setup_spec_venv.sh; "
            "WM8_NR_MODEL (required for the nr_* grids, no default) = Hugging Face ID or local path of the "
            "WM8-NR checkpoint after GRPO, which is not released under EPFL-LARA.")


def unsolved(input_args, idx_file):
    """Swap a full-benchmark run's problem selection for an idx_file (the standard prover's unsolved set)."""
    out, it = [], iter(input_args)
    for x in it:
        if x in ("--split", "--n_problems"):
            next(it)  # drop the flag and its value
            continue
        out.append(x)
    return out + ["--idx_file", str(OUT / idx_file)]


def ngram(k, lo=2, hi=5, method="ngram"):
    return ["--method", method, "--k", str(k), "--lookup_min", str(lo), "--lookup_max", str(hi)]


# job = (tag, env, num_gpus, args); env "33" = the VLLM_PY venv (vLLM 0.33.0).
# Within a grid, jobs start in list order on the first free GPU: the slow baselines go first.
GRIDS = {
    # full miniF2F test split (244 problems), pass@32 one problem at a time, both provers with the
    # best config (dynamic-k ngram). Feedback (~3x slower) is split over 2 GPUs (interleaved shards);
    # compare the sum of per-problem seconds per model, not wall clock.
    "test244": [
        ("t244_fb_dyn_s0", "33", 1, T244 + ngram(50) + DYN + ["--shard", "0/2"]),
        ("t244_fb_dyn_s1", "33", 1, T244 + ngram(50) + DYN + ["--shard", "1/2"]),
        ("t244_std_dyn", "33", 1, T244 + STD + ngram(50) + DYN),
    ],
    # the other half of miniF2F (valid split, 244 problems), same settings; smaller shards so the
    # GPUs stay busy as the test runs finish at different times
    "valid244": [
        *[(f"v244_fb_dyn_s{i}", "33", 1, V244 + ngram(50) + DYN + ["--shard", f"{i}/4"]) for i in (0, 1)],
        ("v244_std_dyn_s0", "33", 1, V244 + STD + ngram(50) + DYN + ["--shard", "0/2"]),
        *[(f"v244_fb_dyn_s{i}", "33", 1, V244 + ngram(50) + DYN + ["--shard", f"{i}/4"]) for i in (2, 3)],
        ("v244_std_dyn_s1", "33", 1, V244 + STD + ngram(50) + DYN + ["--shard", "1/2"]),
    ],
    # same 48 random problems (idx 1 + 47, seed 7), both provers WITHOUT speculation: measures how much
    # speculation moves the feedback-vs-standard cost ratio, paired with the dyn-ngram 488 runs
    "nospec48": [
        *[(f"ns48_fb_base_s{i}", "33", 1, NS48 + ["--method", "none", "--shard", f"{i}/3"]) for i in range(3)],
        ("ns48_std_base", "33", 1, NS48 + STD + ["--method", "none"]),
    ],
    # equal-GPU-budget test: feedback pass@32 costs ~ standard pass@193, so the standard prover needs ~224
    # samples. Extra samples only matter where it found no proof in its first 32
    # (outputs/spec_decode_bench/std_unsolved_idx.json): 6 more independent 32-sample runs there.
    # (Scoring solved problems as pass@k=1 for k>=32 can only favor the standard prover.)
    "std_unsolved_extra": [
        (f"xu_std_dyn_seed{seed}", "33", 1, UNSOLVED + STD + ngram(50) + DYN + ["--seed", str(seed)])
        for seed in range(1, 7)
    ],
    # ---- ProofNet (371 problems): the same experiments as miniF2F above, same settings ----
    # standard shards first: their verified results define the unsolved set for pn_std_unsolved_extra
    "pn_main": [
        ("pn_std_dyn_s0", "33", 1, PN_ALL + STD + ngram(50) + DYN + ["--shard", "0/2"]),
        ("pn_std_dyn_s1", "33", 1, PN_ALL + STD + ngram(50) + DYN + ["--shard", "1/2"]),
        *[(f"pn_fb_dyn_s{i}", "33", 1, PN_ALL + ngram(50) + DYN + ["--shard", f"{i}/4"]) for i in range(4)],
    ],
    "pn_nospec48": [
        *[(f"pnns_fb_base_s{i}", "33", 1, PN_NS48 + ["--method", "none", "--shard", f"{i}/3"]) for i in range(3)],
        ("pnns_std_base", "33", 1, PN_NS48 + STD + ["--method", "none"]),
    ],
    "pn_std_unsolved_extra": [
        (f"pnxu_std_dyn_seed{seed}", "33", 1, PN_UNSOLVED + STD + ngram(50) + DYN + ["--seed", str(seed)])
        for seed in range(1, 7)
    ],
    # ---- SFT checkpoints (pre-GRPO), miniF2F 488 + ProofNet 371, same protocol ----
    # standard shards first: their verified results define the unsolved sets for sft_std_unsolved_extra
    "sft_main": [
        *[(f"sft_{b}_std_dyn_s{i}", "33", 1, inp + STD_SFT + ngram(50) + DYN + ["--shard", f"{i}/2"])
          for b, inp in (("mf", MF_ALL), ("pn", PN_ALL)) for i in range(2)],
        *[(f"sft_{b}_fb_dyn_s{i}", "33", 1, inp + FB_SFT + ngram(50) + DYN + ["--shard", f"{i}/4"])
          for i in range(4) for b, inp in (("mf", MF_ALL), ("pn", PN_ALL))],
    ],
    # extra standard samples on its unsolved problems (equal-budget test); run as many seeds as the
    # measured cost ratio needs (--only)
    "sft_std_unsolved_extra": [
        (f"sft_{b}xu_std_dyn_seed{seed}", "33", 1,
         unsolved(inp, f"sft_std_unsolved_idx_{name}.json") + STD_SFT + ngram(50) + DYN + ["--seed", str(seed)])
        for seed in range(1, 11) for b, name, inp in (("mf", "minif2f", MF_ALL), ("pn", "proofnet", PN_ALL))
    ],
    # speculation on/off on the same 48 problems per benchmark as the GRPO runs
    "sft_nospec48": [
        *[(f"sft_{b}ns_fb_base_s{i}", "33", 1, inp + FB_SFT + ["--method", "none", "--shard", f"{i}/3"])
          for b, inp in (("mf", NS48), ("pn", PN_NS48)) for i in range(3)],
        *[(f"sft_{b}ns_std_base", "33", 1, inp + STD_SFT + ["--method", "none"]) for b, inp in (("mf", NS48), ("pn", PN_NS48))],
    ],
    # WM8-NR vs our GRPO feedback prover at equal GPU time (both dyn-ngram)
    "nr_main": [
        *[(f"nr_{b}_dyn_s{i}", "33", 1, inp + NR_MODEL + ngram(50) + DYN + ["--shard", f"{i}/4"])
          for i in range(4) for b, inp in (("mf", MF_ALL), ("pn", PN_ALL))],
    ],
    # extra WM8-NR samples on its unsolved problems (if it is the cheaper model; seeds picked by --only)
    "nr_unsolved_extra": [
        (f"nrxu_{b}_dyn_seed{seed}", "33", 1,
         unsolved(inp, f"nr_unsolved_idx_{name}.json") + NR_MODEL + ngram(50) + DYN + ["--seed", str(seed)])
        for seed in range(1, 11) for b, name, inp in (("mf", "minif2f", MF_ALL), ("pn", "proofnet", PN_ALL))
    ],
    # the same, one seed split into disjoint shards (finishes sooner on free GPUs): miniF2F 2, ProofNet 3
    "nr_unsolved_extra_sh": [
        (f"nrxu_{b}_dyn_seed{seed}_sh{i}", "33", 1,
         unsolved(inp, f"nr_unsolved_idx_{name}.json") + NR_MODEL + ngram(50) + DYN
         + ["--seed", str(seed), "--shard", f"{i}/{n}"])
        for seed in range(1, 4) for b, name, inp, n in (("mf", "minif2f", MF_ALL, 2), ("pn", "proofnet", PN_ALL, 3))
        for i in range(n)
    ],
}


def running_elsewhere(tag):
    """True if a launcher from an earlier driver is still running this tag (pid marker alive)."""
    f = OUT / "logs" / f"{tag}.pid"
    try:
        pid = int(f.read_text().strip())
        # zombies still answer kill(pid, 0), e.g. in containers whose init does not reap orphans
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state not in ("Z", "X")
    except (OSError, ValueError, IndexError):
        return False


def gpus_in_use(threshold_mib=2000):
    """nvidia-smi indices (PCI order; the launcher sets CUDA_DEVICE_ORDER=PCI_BUS_ID) with memory in use."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return set()
    return {i.strip() for i, m in (l.split(",") for l in out.strip().splitlines()) if int(m) > threshold_mib}


def main():
    ap = argparse.ArgumentParser(
        description="Run the GPU-time grids of Table 3 and App. E.6 (see the module docstring).", epilog=ENV_HELP)
    ap.add_argument("grids", nargs="+", choices=sorted(GRIDS), help="grids to run, in priority order")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU indices; one job per GPU at a time")
    ap.add_argument("--only", default=None, help="comma-separated tags to run")
    a = ap.parse_args()
    if any(g.startswith("nr_") for g in a.grids) and not WM8_NR:
        raise SystemExit("the nr_* grids need WM8_NR_MODEL: the Hugging Face ID or local path of the WM8-NR "
                         "checkpoint after GRPO (no default; it is not released under EPFL-LARA)")

    jobs, seen = [], set()
    for grid in a.grids:  # priority order
        for j in GRIDS[grid]:
            if j[0] not in seen and not (OUT / f"{j[0]}.json").exists() and not running_elsewhere(j[0]):
                seen.add(j[0])
                jobs.append(j)
    if a.only:
        jobs = [j for j in jobs if j[0] in a.only.split(",")]
    free = a.gpus.split(",")
    running = []  # (proc, gpus, tag)
    print(f"{len(jobs)} jobs to run on GPUs {free}: {[j[0] for j in jobs]}", flush=True)
    vllm_py = os.environ.get("VLLM_PY")
    while jobs or running:
        for p, g, tag in list(running):
            if p.poll() is not None:
                running.remove((p, g, tag))
                free += g
                print(f"{time.strftime('%H:%M:%S')} done {tag} rc={p.returncode}", flush=True)
        launched = True
        while launched:
            launched = False
            idle = [g for g in free if g not in gpus_in_use()]  # skip GPUs held by other processes
            for j in list(jobs):
                tag, env, ng, args = j
                if ng <= len(idle):
                    g = idle[:ng]
                    free = [x for x in free if x not in g]
                    e = dict(os.environ)
                    if not vllm_py:
                        raise SystemExit("set VLLM_PY to the python of the vLLM 0.33.0 venv (src/eval/setup_spec_venv.sh)")
                    cmd = [str(LAUNCH), ",".join(g), tag, *args]
                    if ng > 1:
                        cmd += ["--tp", str(ng)]
                    running.append((subprocess.Popen(cmd, env=e), g, tag))
                    jobs.remove(j)
                    print(f"{time.strftime('%H:%M:%S')} start {tag} on GPU {','.join(g)}", flush=True)
                    launched = True
                    break
        time.sleep(5)


if __name__ == "__main__":
    main()
