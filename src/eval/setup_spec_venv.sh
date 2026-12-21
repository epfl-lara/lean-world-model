#!/bin/bash
# Create the isolated vLLM venv used by src/eval/spec_decode_bench.py for the GPU-time runs of Table 3
# and App. E.6: Python 3.12, vllm==0.33.0 and arctic-inference==0.1.1, the versions of the paper's
# timing runs. The main evaluation keeps its own vLLM 0.12; this venv does not touch it.
#
# usage: src/eval/setup_spec_venv.sh [DEST_DIR]     (default: ${TMPDIR:-/tmp}/spec_venvs)
#   then: export VLLM_PY=$DEST/vllm033/bin/python
#
# Notes:
#  - uv creates the venv (bootstrapped into $DEST/uv with pip if it is not there yet).
#  - arctic-inference (suffix decoding) registers a vLLM plugin; spec_decode_bench.sh sets VLLM_PLUGINS=
set -euo pipefail
DEST=${1:-${TMPDIR:-/tmp}/spec_venvs}
mkdir -p "$DEST"
if [ ! -x "$DEST/uv/bin/uv" ]; then
    python3 -m pip install -q --target "$DEST/uv" uv
fi
UV=$DEST/uv/bin/uv
"$UV" venv -q --python 3.12 "$DEST/vllm033"
"$UV" pip install -q --python "$DEST/vllm033/bin/python" "vllm==0.33.0"
"$UV" pip install -q --no-deps --python "$DEST/vllm033/bin/python" "arctic-inference==0.1.1"
echo "export VLLM_PY=$DEST/vllm033/bin/python"
