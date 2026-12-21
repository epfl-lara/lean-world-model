#!/usr/bin/env python3
"""Verify spec_decode_bench runs as they finish (convert -> src/evaluate_prover_lean_verifier.py).

Polls for <tag>.json (finished run) and, one run at a time, converts it with
spec_decode_to_raw_outputs.py and verifies it with the repo verifier (resumable; Lean v4.15.0 and the
acceptance policy of App. E.2, the verifier's defaults). Results go to results/, where
spec_decode_pass32_analysis.py reads them. Exits when every tag has verifier results. Run it with the
Python environment that has lean-interact: the verifier runs as sys.executable. Runs without
speculation (nospec grids) need no verification.

usage: python3 src/eval/spec_decode_autoverify.py t244_fb_dyn_s0 t244_fb_dyn_s1 t244_std_dyn ... [--workers N]
       WM8_NR_MODEL=<WM8-NR checkpoint> python3 src/eval/spec_decode_autoverify.py nr_mf_dyn_s0 ...
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spec_decode_pass32_analysis import NR_MODEL, RESULTS, results_file  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "spec_decode_bench"
MODELS = {"fb": "EPFL-LARA/lean-world-model-qwen3-8b-grpo", "std": "EPFL-LARA/lean-standard-prover-qwen3-8b-grpo"}
SFT_MODELS = {"fb": "EPFL-LARA/lean-world-model-qwen3-8b-sft", "std": "EPFL-LARA/lean-standard-prover-qwen3-8b-sft"}


# WM8-NR runs: the checkpoint is not released under EPFL-LARA; WM8_NR_MODEL names it (no default)
NR_MODELS = {"nr_": NR_MODEL, "nrxu_": NR_MODEL}  # tag prefix -> model


def result_path(tag):
    models = SFT_MODELS if tag.startswith("sft_") else MODELS
    model = models["std"] if "_std_" in tag else models["fb"]
    model = next((m for pre, m in NR_MODELS.items() if tag.startswith(pre)), model)
    if model is None:
        raise SystemExit(f"{tag}: set WM8_NR_MODEL to the WM8-NR checkpoint its run used (Hugging Face ID or "
                         "local path; no default, it is not released under EPFL-LARA)")
    return results_file(model, tag)


def main():
    ap = argparse.ArgumentParser(
        description="Convert and verify finished spec_decode_bench runs (see the module docstring).",
        epilog="environment: WM8_NR_MODEL (required for nr_* and nrxu_* tags, no default) = the WM8-NR checkpoint "
               "(Hugging Face ID or local path) the runs used; it is not released under EPFL-LARA.")
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--workers", type=int, default=None,
                    help="verifier --num-workers (default: the verifier's, from the CPU count)")
    ap.add_argument("--poll", type=int, default=60, help="seconds between checks for finished runs")
    a = ap.parse_args()
    pending = [t for t in a.tags if not result_path(t).exists()]
    while pending:
        ready = [t for t in pending if (OUT / f"{t}.json").exists()]
        if not ready:
            time.sleep(a.poll)
            continue
        tag = ready[0]
        conv = OUT / "verify" / f"{tag}.json"
        print(time.strftime("%H:%M:%S"), "verifying", tag, flush=True)
        subprocess.run([sys.executable, str(REPO / "src/eval/spec_decode_to_raw_outputs.py"), "--runs", tag,
                        "--out", str(conv)], check=True, cwd=REPO)
        cmd = [sys.executable, str(REPO / "src/evaluate_prover_lean_verifier.py"), "-i", str(conv),
               "--output-dir", str(RESULTS), "--resume"]
        if a.workers:
            cmd += ["--num-workers", str(a.workers)]
        with open(OUT / "logs" / f"verify_{tag}.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO).returncode
        summary = [l for l in open(OUT / "logs" / f"verify_{tag}.log", errors="replace")
                   if l.startswith(("Num correct", "Accuracy", "Overall pass rate"))]
        print(time.strftime("%H:%M:%S"), tag, f"rc={rc}", " | ".join(l.strip() for l in summary), flush=True)
        pending.remove(tag)
    print("all verified", flush=True)


if __name__ == "__main__":
    main()
