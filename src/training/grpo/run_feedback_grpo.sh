#!/usr/bin/env bash
# GRPO of the 8B world-model prover WM8 (paper, Section 3.3; Appendix B, Tables 10 and 11):
# the Lean reward of Equation 1 plus the auxiliary feedback loss and SFT replay. The GRPO
# loss and the KL penalty cover the whole response, predicted feedback included.
#
#   bash src/training/grpo/run_feedback_grpo.sh [hydra.key=value ...]
#
# MODEL_PATH defaults to formalmathatepfl/qwen3-sft-feedback-with-proof-repair-rl, the
# self-distilled WM8 SFT checkpoint the paper's GRPO runs start from; it is also the KL
# reference (REF_MODEL_PATH overrides that). src/training/sft/self_distill_wm8.yaml trains
# such a checkpoint. The first launch of an EXPERIMENT_NAME starts from MODEL_PATH; every
# later launch with the same name resumes its newest complete checkpoint (model, optimizer,
# RNG and data order), so a preempted job is restarted with the same command.
#
# Every setting below can be overridden from the environment. Documented variants:
#   WM4:  MODEL_PATH=<WM4 self-distillation SFT checkpoint> HF_TRAIN_SPLIT=<WM4 pool>
#         The checkpoint comes from the SFT stages run from Qwen3-4B-Base (see
#         src/training/sft/sft_wm8.yaml); the pool from the pre-RL filter of Appendix A.3
#         (src/data/build_qwen3_grpo_splits.py) applied to WM4's own attempts. rl_data
#         publishes only the pool filtered with WM8's attempts, train_filtered_qwen3_8b.
#   Without the auxiliary losses ("a separate ablation that, like S8, omits the feedback and
#   replay losses", Section 5.2):
#         FEEDBACK_AUX=0 LEAN_FEEDBACK_AUX=0 SFT_REPLAY_ENABLED=0
#   Predicted feedback masked from the policy-gradient loss (Appendix D.2):
#         MASK_GENERATED_FEEDBACK=True
#         The appendix run also used one epoch, additional reward penalties, another replay
#         pool and an older version of the training code; this switch changes only the mask.
#   Informal-reasoning continuation (WM8 + reasoning, Section 4.3): one further epoch from
#   the checkpoint written by src/training/sft/reasoning_sft_wm8.yaml, on the same prompts
#   with the informal-reasoning instruction (REASONING=1; Appendix F.5):
#         MODEL_PATH=<reasoning SFT checkpoint> REASONING=1 TOTAL_EPOCHS=1
#         EXPERIMENT_NAME=wm8-reasoning-grpo
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-wm8-grpo}
export RUN_ROOT=${RUN_ROOT:-${REPO_ROOT}/runs/${EXPERIMENT_NAME}}
export DEFAULT_LOCAL_DIR=${DEFAULT_LOCAL_DIR:-${RUN_ROOT}/checkpoints}

# World-model prover: the prompt asks for feedback blocks (question_feedback), the reward
# manager builds Lean-annotated targets, and the auxiliary feedback loss is on.
export FEEDBACK_AUX=${FEEDBACK_AUX:-1}
export LEAN_FEEDBACK_AUX=${LEAN_FEEDBACK_AUX:-1}
export MODEL_PATH=${MODEL_PATH:-formalmathatepfl/qwen3-sft-feedback-with-proof-repair-rl}

# RL prompts: formalmathatepfl/rl_data at the revision of the paper's runs.
# train_filtered_qwen3_8b is WM8's GRPO pool after the pre-RL filter (21,825 problems,
# Appendix A.3); validation is the held-out split, of which at most 500 problems are scored.
export HF_DATASET=${HF_DATASET:-formalmathatepfl/rl_data}
export HF_DATASET_REVISION=${HF_DATASET_REVISION:-55410d531e86938a231149784fb693b246b9bfc1}
export HF_TRAIN_SPLIT=${HF_TRAIN_SPLIT:-train_filtered_qwen3_8b}
export HF_VAL_SPLIT=${HF_VAL_SPLIT:-validation}
export QUESTION_FIELD=${QUESTION_FIELD:-question_feedback}
export VAL_MAX_SAMPLES=${VAL_MAX_SAMPLES:-500}
# Prepared once into the run's own directory, so a relaunch reads the same rows in the
# same order. Explicit TRAIN_FILES/VAL_FILES select the caller's prepared local inputs.
export PREPARE_DATA=${PREPARE_DATA:-auto}
export TRAIN_FILES=${TRAIN_FILES:-${RUN_ROOT}/inputs/${QUESTION_FIELD}_${HF_TRAIN_SPLIT}.parquet}
export VAL_FILES=${VAL_FILES:-${RUN_ROOT}/inputs/${QUESTION_FIELD}_${HF_VAL_SPLIT}.parquet}

# 2,048 prompt tokens, 30,720 response tokens, 32,768 in total (Table 11). A prompt over
# 2,048 tokens is dropped.
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-30720}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
export MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}

# Optimisation (Table 11): 128 prompts x 8 responses per step, two epochs, learning rate
# 3e-6 with 25 warmup steps, KL coefficient 0.1.
export ROLLOUT_N=${ROLLOUT_N:-8}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
export TOTAL_EPOCHS=${TOTAL_EPOCHS:-2}
export ACTOR_LR=${ACTOR_LR:-3e-6}
export LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-25}
export KL_LOSS_COEF=${KL_LOSS_COEF:-0.1}
export NPROC_PER_NODE=${NPROC_PER_NODE:-8}
export NNODES=${NNODES:-1}

# Auxiliary feedback loss (Table 10): alpha = 0.1. The token weights (0.3 / 0.5) and the
# payload budgets (4,000 / 16,000 characters) are set in grpo.sh.
export FEEDBACK_LOSS_LAMBDA=${FEEDBACK_LOSS_LAMBDA:-0.1}
# False: the feedback blocks the model wrote take part in the policy gradient like the
# rest of its answer. True leaves them to the auxiliary loss alone (the KL still covers
# them).
export MASK_GENERATED_FEEDBACK=${MASK_GENERATED_FEEDBACK:-False}

# SFT replay (Table 10): rho = 0.1, 128 examples per optimizer step, micro-batch 1, seed
# 1234, prompt plus target at most 32,768 tokens, from the 161,030 direct and repair
# examples of split sft_replay_feedback of formalmathatepfl/feedback_data_training. The
# pool is tokenised for MODEL_PATH into ${RUN_ROOT}/sft_replay_pool.parquet at launch.
export SFT_REPLAY_ENABLED=${SFT_REPLAY_ENABLED:-1}
export SFT_REPLAY_LAMBDA=${SFT_REPLAY_LAMBDA:-0.1}
export SFT_REPLAY_SAMPLES=${SFT_REPLAY_SAMPLES:-128}
export SFT_REPLAY_MICRO_BATCH=${SFT_REPLAY_MICRO_BATCH:-1}
export SFT_REPLAY_SEED=${SFT_REPLAY_SEED:-1234}
export SFT_REPLAY_MAX_TOKENS=${SFT_REPLAY_MAX_TOKENS:-32768}
export SFT_REPLAY_DATASET=${SFT_REPLAY_DATASET:-formalmathatepfl/feedback_data_training}
export SFT_REPLAY_SPLIT=${SFT_REPLAY_SPLIT:-sft_replay_feedback}

# Reward (Equation 1; Table 11): construction 0.2 and candidate timeout 0.02; nontermination
# 0. The other shaping terms of lean_reward.py are off.
export LEAN_CONSTRUCTION_PENALTY=${LEAN_CONSTRUCTION_PENALTY:-0.2}
export LEAN_TIMEOUT_PENALTY=${LEAN_TIMEOUT_PENALTY:-0.02}
export LEAN_NO_TERMINATION_PENALTY=${LEAN_NO_TERMINATION_PENALTY:-0.0}
export LEAN_GIVE_UP_PENALTY=${LEAN_GIVE_UP_PENALTY:-0.0}
export LEAN_EXCESS_BLOCKS_PENALTY=${LEAN_EXCESS_BLOCKS_PENALTY:-0.0}
export LEAN_GIBBERISH_PENALTY=${LEAN_GIBBERISH_PENALTY:-0.0}
export MASK_AFTER_LAST_LEAN_BLOCK=${MASK_AFTER_LAST_LEAN_BLOCK:-False}

# Lean verification: 60 s per candidate (Table 11), 64 Lean workers.
export LEAN_TIMEOUT=${LEAN_TIMEOUT:-60}
export LEAN_RETRY_ATTEMPTS=${LEAN_RETRY_ATTEMPTS:-2}
export LEAN_RETRY_SLEEP=${LEAN_RETRY_SLEEP:-0.25}
export LEAN_NUM_WORKERS=${LEAN_NUM_WORKERS:-64}
# The reward-dump cap is a per-process class-level counter, so a small value is exhausted
# inside the first step and every later reward dump is dropped.
export LEAN_REWARD_DUMP_MAX=${LEAN_REWARD_DUMP_MAX:-2000}
export REWARD_NUM_WORKERS=${REWARD_NUM_WORKERS:-1}

# A validation every 25 steps (Table 11) and a checkpoint at each one, so every validated
# policy can be reloaded. A checkpoint (model, optimizer and RNG of all ranks) is about
# 92 GB; the three newest complete ones are kept, across relaunches.
export TEST_FREQ=${TEST_FREQ:-25}
export SAVE_FREQ=${SAVE_FREQ:-25}
export MAX_CKPT_TO_KEEP=${MAX_CKPT_TO_KEEP:-3}

# Actor batching (Table 11): baseline is one response per GPU micro-batch with dynamic
# batching off. packed fills the actor's micro-batches by token count (32,768 per GPU)
# instead. The log-probability passes (old policy, reference) are not packed either way.
export ACTOR_PACKING=${ACTOR_PACKING:-baseline}
case "${ACTOR_PACKING}" in
    packed)   ACTOR_DYNAMIC=True;  ACTOR_TOKEN_BUDGET=32768 ;;
    baseline) ACTOR_DYNAMIC=False; ACTOR_TOKEN_BUDGET=16384 ;;
    *) echo "ACTOR_PACKING must be packed or baseline" >&2; exit 2 ;;
esac

# Resume: only a complete save (all ranks, optimizer included) under this run's own
# checkpoint directory is eligible. There is no fallback to another run. The fork's
# checkpoint retention reads GRPO_CHECKPOINT_SELECTOR_PATH to apply the same rule.
export GRPO_CHECKPOINT_SELECTOR_PATH=${SCRIPT_DIR}/select_feedback_resume_checkpoint.py
RESUME_CHECKPOINT=$(python3 - "${SCRIPT_DIR}" "${DEFAULT_LOCAL_DIR}" "$((NPROC_PER_NODE * NNODES))" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from select_feedback_resume_checkpoint import select_checkpoint

try:
    checkpoint, notices = select_checkpoint(Path(sys.argv[2]), None, world_size=int(sys.argv[3]))
except ValueError as exc:
    sys.exit(f"Resume preflight failed: {exc}")
for notice in notices:
    print(notice, file=sys.stderr)
print(checkpoint or "")
PY
)
RESUME_ARGS=(trainer.resume_mode=disable trainer.resume_from_path=null)
if [[ -n "${RESUME_CHECKPOINT}" ]]; then
    # A checkpoint's position in the data only means something on the rows it was saved
    # with, so they are never prepared again under a run that is being resumed, whatever
    # PREPARE_DATA says.
    for input in "${TRAIN_FILES}" "${VAL_FILES}"; do
        if [[ ! -f "${input}" || ! -s "${input}" ]]; then
            echo "Resume preflight failed: ${RESUME_CHECKPOINT} exists but ${input} is missing." >&2
            exit 2
        fi
    done
    export PREPARE_DATA=0
    RESUME_ARGS=(trainer.resume_mode=resume_path "trainer.resume_from_path=${RESUME_CHECKPOINT}")
fi

exec "${SCRIPT_DIR}/grpo.sh" \
    "algorithm.mask_generated_feedback=${MASK_GENERATED_FEEDBACK}" \
    "actor_rollout_ref.actor.use_dynamic_bsz=${ACTOR_DYNAMIC}" \
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_TOKEN_BUDGET}" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
    critic.use_dynamic_bsz=False \
    "++actor_rollout_ref.ref.model.path=${REF_MODEL_PATH:-${MODEL_PATH}}" \
    'actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]' \
    'actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]' \
    ++trainer.resume_checkpoint_retention=True \
    "${RESUME_ARGS[@]}" \
    "$@"
