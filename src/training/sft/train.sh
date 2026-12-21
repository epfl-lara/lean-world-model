#!/usr/bin/env bash
# Run one LLaMA-Factory training stage (CPT or SFT) with torchrun over the visible GPUs.
#
#   bash src/training/sft/train.sh <config.yaml> [key=value ...]
#
# Configs: src/training/cpt/cpt_qwen3_8b.yaml and src/training/sft/*.yaml; each header
# lists its stage, data and starting checkpoint. key=value pairs override config entries,
# e.g. model_name_or_path=... output_dir=...
#
# Needs the LLaMA-Factory fork with batched FlashAttention-2 neat packing on
# transformers 4.57.3, with the DeepSpeed and Liger Kernel versions it pins, and
# FlashAttention-2:
#   pip install "llamafactory @ git+https://github.com/epfl-lara/LlamaFactory@360b8f1c7aa883e2a83b5b85d5f55579502e8558" \
#     "deepspeed<=0.18.4" "liger-kernel==0.6.4"
#   pip install flash-attn --no-build-isolation
# src/training/ds_z2_config.json is examples/deepspeed/ds_z2_config.json from that commit
# (Apache-2.0).
#
# The script runs from the repository root, so the relative paths in the configs
# (dataset_dir, deepspeed, output_dir, earlier-stage checkpoints, data/) resolve there.
#
# Environment:
#   NPROC_PER_NODE  processes per node; llamafactory-cli defaults it to the number of
#                   visible GPUs. NNODES, NODE_RANK, MASTER_ADDR and MASTER_PORT are passed
#                   to torchrun for multi-node runs.
#   LOGGER          none (default: console and <output_dir>/trainer_log.jsonl) or wandb
#                   (reads your own WANDB_ENTITY and WANDB_PROJECT).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONFIG="${1:-}"

if [[ -z "${CONFIG}" ]]; then
  echo "Usage: bash src/training/sft/train.sh <config.yaml> [key=value ...]" >&2
  exit 2
fi

if [[ ! -f "${CONFIG}" ]]; then
  echo "Config file not found: ${CONFIG}" >&2
  exit 2
fi

if ! command -v llamafactory-cli >/dev/null 2>&1; then
  echo "llamafactory-cli not found; install github.com/epfl-lara/LlamaFactory@360b8f1c" >&2
  exit 2
fi

shift
CONFIG="$(cd "$(dirname "${CONFIG}")" && pwd)/$(basename "${CONFIG}")"

case "${LOGGER:-none}" in
  none) ;;
  wandb) set -- report_to=wandb "$@" ;;
  *)
    echo "LOGGER must be none or wandb, got: ${LOGGER}" >&2
    exit 2
    ;;
esac

export FORCE_TORCHRUN="${FORCE_TORCHRUN:-1}"

cd "${REPO_ROOT}"
# llamafactory-cli splits its arguments on spaces when it starts torchrun, so pass configs
# inside the repository by their repository-relative path.
exec llamafactory-cli train "${CONFIG#"${REPO_ROOT}/"}" "$@"
