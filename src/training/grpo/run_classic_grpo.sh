#!/usr/bin/env bash
# GRPO of the 8B standard prover S8 (paper, Section 4.2; Appendix B, Table 11): the Lean
# reward of Equation 1 without the auxiliary feedback loss and without SFT replay
# (alpha = rho = 0 in Equation 3), on the standard prompt (question).
#
#   MODEL_PATH=<S8 self-distillation SFT checkpoint> bash src/training/grpo/run_classic_grpo.sh [hydra.key=value ...]
#
# MODEL_PATH is required: the self-distilled S8 SFT checkpoint, which
# src/training/sft/self_distill_s8.yaml produces (outputs/self-distill-s8).
#
# HF_TRAIN_SPLIT defaults to train_filtered_qwen3_8b of formalmathatepfl/rl_data, the GRPO
# pool filtered with WM8's attempts. Appendix A.3 filters the pool with each prover's own
# attempts (src/data/build_qwen3_grpo_splits.py); rl_data does not publish an S8 pool.
#
# Every setting below can be overridden from the environment. Documented variants:
#   S8 with SFT replay (the control run of Section 5.2):
#         SFT_REPLAY_ENABLED=1 EXPERIMENT_NAME=s8-grpo-replay
#         Replay then uses grpo.sh's settings for this arm: split sft_replay_classic of
#         formalmathatepfl/sft_classic, rho = 0.1, 128 examples per optimizer step,
#         micro-batch 1, seed 1234, at most 32,768 tokens (Table 10).
#   Informal-reasoning continuation (S8 + reasoning, Section 4.3): one further epoch from
#   the checkpoint written by src/training/sft/reasoning_sft_s8.yaml, on the same prompts
#   with the informal-reasoning instruction (REASONING=1; Appendix F.5):
#         MODEL_PATH=<reasoning SFT checkpoint> REASONING=1 TOTAL_EPOCHS=1
#         EXPERIMENT_NAME=s8-reasoning-grpo
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

: "${MODEL_PATH:?MODEL_PATH is required: the S8 self-distillation SFT checkpoint (src/training/sft/self_distill_s8.yaml)}"
export MODEL_PATH
export FEEDBACK_AUX=${FEEDBACK_AUX:-0}
export LEAN_FEEDBACK_AUX=${LEAN_FEEDBACK_AUX:-0}
export SFT_REPLAY_ENABLED=${SFT_REPLAY_ENABLED:-0}
export ACTOR_PACKING=${ACTOR_PACKING:-baseline}
# RL prompts: formalmathatepfl/rl_data at the revision of the paper's runs.
export HF_DATASET=${HF_DATASET:-formalmathatepfl/rl_data}
export HF_DATASET_REVISION=${HF_DATASET_REVISION:-55410d531e86938a231149784fb693b246b9bfc1}
export HF_TRAIN_SPLIT=${HF_TRAIN_SPLIT:-train_filtered_qwen3_8b}
export HF_VAL_SPLIT=${HF_VAL_SPLIT:-validation}
export VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-500}
export PREPARE_DATA=${PREPARE_DATA:-1}

export QUESTION_FIELD=${QUESTION_FIELD:-question}
# Split and prompt format are part of the prepared-data cache name.
export DATA_DIR=${DATA_DIR:-${REPO_ROOT}/data}
export TRAIN_FILES=${TRAIN_FILES:-${DATA_DIR}/rl_data/verl_${QUESTION_FIELD}_${HF_TRAIN_SPLIT}.parquet}
export VAL_FILES=${VAL_FILES:-${DATA_DIR}/rl_data/verl_${QUESTION_FIELD}_${HF_VAL_SPLIT}.parquet}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-s8-grpo}

# ---------------------------------------------------------------------------------------
# Reward (Equation 1; Table 11): construction 0.2 and candidate timeout 0.02 (the grpo.sh
# default); nontermination 0. The repair shaping of lean_reward.py is set explicitly off.
#
# Give-up off: it fires on an unverified response with exactly one closed block, which for
# a prover that answers once is every failure.
export LEAN_GIVE_UP_PENALTY=${LEAN_GIVE_UP_PENALTY:-0.0}
export LEAN_CONSTRUCTION_PENALTY=${LEAN_CONSTRUCTION_PENALTY:-0.2}
export LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS=${LEAN_GIVE_UP_EXEMPT_ONLY_IF_NOT_EOS:-true}

# Excess-attempt ramp off.
export LEAN_EXCESS_BLOCKS_PENALTY=${LEAN_EXCESS_BLOCKS_PENALTY:-0.0}

export LEAN_NO_TERMINATION_PENALTY=${LEAN_NO_TERMINATION_PENALTY:-0.0}
export LEAN_NO_CODE_PENALTY=${LEAN_NO_CODE_PENALTY:-0.0}

# Policy gradient on the whole response, the tail after the last closed block included.
export MASK_AFTER_LAST_LEAN_BLOCK=${MASK_AFTER_LAST_LEAN_BLOCK:-False}

# 2,048 prompt tokens, 30,720 response tokens, 32,768 in total (Table 11).
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-30720}
# ---------------------------------------------------------------------------------------

export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}

# Optimisation (Table 11): 128 prompts x 8 responses per step, two epochs, learning rate
# 3e-6 with 25 warmup steps, KL coefficient 0.1.
export ROLLOUT_N=${ROLLOUT_N:-8}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
export ACTOR_LR=${ACTOR_LR:-3e-6}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-2}
export LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-25}
export KL_LOSS_COEF=${KL_LOSS_COEF:-0.1}
# alpha = 0: no auxiliary feedback loss (FEEDBACK_AUX=0 also disables it).
export FEEDBACK_LOSS_LAMBDA=${FEEDBACK_LOSS_LAMBDA:-0.0}

export TEST_FREQ=${TEST_FREQ:-25}
export SAVE_FREQ=${SAVE_FREQ:-25}          # keep equal to TEST_FREQ
export MAX_CKPT_TO_KEEP=${MAX_CKPT_TO_KEEP:-4}
export LEAN_TIMEOUT=${LEAN_TIMEOUT:-60}
export LEAN_RETRY_ATTEMPTS=${LEAN_RETRY_ATTEMPTS:-2}
export LEAN_NUM_WORKERS=${LEAN_NUM_WORKERS:-64}
export LEAN_REWARD_DUMP_MAX=${LEAN_REWARD_DUMP_MAX:-2000}
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}

# Actor batching (Table 11): baseline is one response per GPU micro-batch with dynamic
# batching off. packed fills the actor's micro-batches by token count (32,768 per GPU)
# instead. The log-probability passes (old policy, reference) are not packed either way.
case "${ACTOR_PACKING}" in
    packed)   ACTOR_DYNAMIC=True;  ACTOR_TOKEN_BUDGET=32768 ;;
    baseline) ACTOR_DYNAMIC=False; ACTOR_TOKEN_BUDGET=16384 ;;
    *) echo "ACTOR_PACKING must be packed or baseline" >&2; exit 2 ;;
esac

exec "${SCRIPT_DIR}/grpo.sh" \
    "actor_rollout_ref.actor.use_dynamic_bsz=${ACTOR_DYNAMIC}" \
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_TOKEN_BUDGET}" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
    critic.use_dynamic_bsz=False \
    "$@"
