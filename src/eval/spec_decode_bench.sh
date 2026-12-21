#!/bin/bash
# Run one spec_decode_bench.py config on the given GPU(s).
#   results -> outputs/spec_decode_bench/<tag>.json, log -> outputs/spec_decode_bench/logs/<tag>.log
#
# usage: [VLLM_PY=/path/to/venv/bin/python] src/eval/spec_decode_bench.sh <gpus> <tag> [spec_decode_bench.py args]
#   VLLM_PY: python of the vLLM 0.33.0 venv made by src/eval/setup_spec_venv.sh (default: python3).
#            PYTHONPATH is set to the repo's src only, so packages outside the venv cannot shadow its
#            torch/vllm.
#   Models load from the local Hugging Face cache (HF_HUB_OFFLINE=1 unless set): download them first.
# examples:
#   VLLM_PY=$V src/eval/spec_decode_bench.sh 0 smoke --mode per_problem --n_problems 2 --batch_n 4 --method ngram --k 50
#   spec_decode_grid.py launches the runs of Table 3 and App. E.6 through this script.
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT=$REPO_ROOT/outputs/spec_decode_bench
GPU=$1; TAG=$2; shift 2
mkdir -p "$OUT/logs"
echo $$ > "$OUT/logs/$TAG.pid"  # lets a restarted grid driver skip jobs still running
PY=${VLLM_PY:-python3}
# VLLM_PLUGINS= (empty) blocks entry-point plugins, e.g. arctic-inference's, which patches vLLM internals.
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    TOKENIZERS_PARALLELISM=false VLLM_PLUGINS= PYTHONPATH="$REPO_ROOT/src" \
    "$PY" "$REPO_ROOT/src/eval/spec_decode_bench.py" --out "$OUT/$TAG.json" "$@" > "$OUT/logs/$TAG.log" 2>&1
rc=$?
rm -f "$OUT/logs/$TAG.pid"
echo "$TAG exit=$rc" >> "$OUT/logs/_done.txt"
exit $rc
