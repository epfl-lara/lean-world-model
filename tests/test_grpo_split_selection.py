"""Exercise shell launchers without starting training or touching real data caches."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

GRPO = Path(__file__).resolve().parents[1] / 'src/training/grpo'
CLASSIC, FEEDBACK = 'run_classic_grpo.sh', 'run_feedback_grpo.sh'
LAUNCHERS = [CLASSIC, FEEDBACK]
# The standard-prover launcher has no default start checkpoint.
CLASSIC_MODEL = 'example/s8-self-distilled'
RL_DATA_REVISION = '5c99dce377f387bd271d726f205e69380b792a9d'
KEYS = ['HF_DATASET', 'HF_DATASET_REVISION', 'HF_TRAIN_SPLIT', 'HF_VAL_SPLIT', 'QUESTION_FIELD',
        'TRAIN_FILES', 'VAL_FILES', 'VAL_MAX_SAMPLES', 'EXPERIMENT_NAME', 'PREPARE_DATA',
        'MAX_PROMPT_LENGTH', 'MAX_RESPONSE_LENGTH', 'MAX_MODEL_LEN',
        'MASK_GENERATED_FEEDBACK', 'ACTOR_PACKING', 'RUN_ROOT', 'DEFAULT_LOCAL_DIR', 'DATA_DIR',
        'SAVE_FREQ', 'TEST_FREQ', 'MAX_CKPT_TO_KEEP', 'FEEDBACK_AUX', 'LEAN_FEEDBACK_AUX',
        'MODEL_PATH', 'REF_MODEL_PATH',
        'TRAIN_BATCH_SIZE', 'ROLLOUT_N', 'TOTAL_EPOCHS', 'ACTOR_LR', 'LR_WARMUP_STEPS',
        'KL_LOSS_COEF', 'FEEDBACK_LOSS_LAMBDA', 'THEOREM_STATEMENT_CE_ENABLED',
        'LEAN_CONSTRUCTION_PENALTY', 'LEAN_TIMEOUT_PENALTY', 'LEAN_GIVE_UP_PENALTY',
        'LEAN_NO_TERMINATION_PENALTY', 'LEAN_EXCESS_BLOCKS_PENALTY', 'LEAN_GIBBERISH_PENALTY',
        'MASK_AFTER_LAST_LEAN_BLOCK', 'LEAN_TIMEOUT', 'LEAN_NUM_WORKERS',
        'ROLLOUT_TOP_P', 'SFT_REPLAY_ENABLED', 'SFT_REPLAY_LAMBDA', 'SFT_REPLAY_SAMPLES',
        'SFT_REPLAY_MICRO_BATCH', 'SFT_REPLAY_SEED', 'SFT_REPLAY_MAX_TOKENS',
        'SFT_REPLAY_DATASET', 'SFT_REPLAY_SPLIT']


@pytest.fixture
def launch(tmp_path):
    for name in LAUNCHERS + ['select_feedback_resume_checkpoint.py']:
        shutil.copy2(GRPO / name, tmp_path / name)
    stub = tmp_path / 'grpo.sh'
    stub.write_text('#!/usr/bin/env python3\nimport json, os, sys\n'
                    f'print(json.dumps({{k: os.environ.get(k) for k in {KEYS!r}}} | {{"args":sys.argv[1:]}}))\n')
    stub.chmod(0o755)

    def invoke(name, overrides=None, args=()):
        env = {k: v for k, v in os.environ.items() if k not in KEYS}
        env.update(RUN_ROOT=str(tmp_path / 'run'), DEFAULT_LOCAL_DIR=str(tmp_path / 'checkpoints'),
                   DATA_DIR=str(tmp_path / 'data'), PYTHONDONTWRITEBYTECODE='1')
        if name == CLASSIC:
            env['MODEL_PATH'] = CLASSIC_MODEL
        env.update(overrides or {})
        result = subprocess.run(['bash', str(tmp_path / name), *args], env=env,
                                capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    return invoke


@pytest.mark.parametrize('name', LAUNCHERS)
def test_ordinary_and_repair_use_different_cache_files(launch, name):
    ordinary = launch(name, {'PREPARE_DATA': 'auto', 'HF_TRAIN_SPLIT': 'train_filtered_qwen3_8b'})
    repair = launch(name, {'PREPARE_DATA': 'auto', 'HF_TRAIN_SPLIT': 'train_filtered_qwen3_8b_repair'})
    assert ordinary['HF_TRAIN_SPLIT'] == 'train_filtered_qwen3_8b'
    assert ordinary['TRAIN_FILES'] != repair['TRAIN_FILES']
    for output in [ordinary, repair]:
        assert output['HF_TRAIN_SPLIT'] in output['TRAIN_FILES']
        assert output['QUESTION_FIELD'] in output['TRAIN_FILES']
        assert output['QUESTION_FIELD'] == ('question' if name == CLASSIC else 'question_feedback')
        assert output['MAX_PROMPT_LENGTH'] == '2048'
        assert output['MAX_RESPONSE_LENGTH'] == '30720'


@pytest.mark.parametrize('name', LAUNCHERS)
def test_explicit_frozen_inputs_take_precedence(launch, name):
    inputs = {'TRAIN_FILES': '/frozen/train.parquet', 'VAL_FILES': '/frozen/validation.parquet', 'PREPARE_DATA': '0'}
    output = launch(name, inputs)
    assert all(output[key] == value for key, value in inputs.items())


def hydra_values(output):
    return dict(arg.lstrip('+').split('=', 1) for arg in output['args'])


@pytest.mark.parametrize('name', LAUNCHERS)
def test_default_split_is_the_ordinary_pool(launch, name):
    assert launch(name)['HF_TRAIN_SPLIT'] == 'train_filtered_qwen3_8b'


@pytest.mark.parametrize('name', LAUNCHERS)
def test_rl_prompts_are_pinned_to_the_goedel_revision(launch, name):
    output = launch(name)
    assert output['HF_DATASET'] == 'Goedel-LM/RL_dataset_V2'
    assert output['HF_DATASET_REVISION'] == RL_DATA_REVISION
    assert output['HF_VAL_SPLIT'] == 'validation'
    assert output['VAL_MAX_SAMPLES'] == '500'


@pytest.mark.parametrize('name', LAUNCHERS)
@pytest.mark.parametrize('packing', ['packed', 'baseline'])
def test_packing_controls_only_actor_batching(launch, name, packing):
    output = launch(name, {'ACTOR_PACKING': packing})
    values = hydra_values(output)
    assert values['actor_rollout_ref.actor.use_dynamic_bsz'] == ('True' if packing == 'packed' else 'False')
    assert values['actor_rollout_ref.actor.ppo_max_token_len_per_gpu'] == ('32768' if packing == 'packed' else '16384')
    for part in ['ref', 'rollout']:
        assert values[f'actor_rollout_ref.{part}.log_prob_use_dynamic_bsz'] == 'False'
        assert values[f'actor_rollout_ref.{part}.log_prob_max_token_len_per_gpu'] == '16384'
    assert values['critic.use_dynamic_bsz'] == 'False'
    assert output['MAX_RESPONSE_LENGTH'] == '30720'


@pytest.mark.parametrize('name', LAUNCHERS)
def test_all_launchers_default_to_baseline_batching_and_preserve_cli_overrides(launch, name):
    """Table 11: one response per GPU micro-batch, dynamic batching off."""
    output = launch(name)
    assert output['ACTOR_PACKING'] == 'baseline'
    assert hydra_values(output)['actor_rollout_ref.actor.use_dynamic_bsz'] == 'False'
    overrides = ('actor_rollout_ref.actor.use_dynamic_bsz=True', 'trainer.test_freq=50')
    output = launch(name, args=overrides)
    assert output['args'][-2:] == list(overrides)
    assert hydra_values(output)['actor_rollout_ref.actor.use_dynamic_bsz'] == 'True'


def test_feedback_mask_follows_the_environment(launch):
    assert hydra_values(launch(FEEDBACK))['algorithm.mask_generated_feedback'] == 'False'
    for value in ['True', 'False']:
        output = launch(FEEDBACK, {'MASK_GENERATED_FEEDBACK': value})
        assert hydra_values(output)['algorithm.mask_generated_feedback'] == value


def test_resume_never_prepares_the_data_again(launch, tmp_path):
    """A complete checkpoint with its input rows gone must stop the launch, not rebuild them."""
    actor = tmp_path / 'checkpoints' / 'global_step_25' / 'actor'
    actor.mkdir(parents=True)
    import zipfile
    files = [actor.parent / 'data.pt'] + [actor / f'{part}_world_size_8_rank_{rank}.pt'
                                          for rank in range(8) for part in ('model', 'optim', 'extra_state')]
    for path in files:
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr('archive/data.pkl', b'x')
            archive.writestr('archive/version', b'3')
    with pytest.raises(subprocess.CalledProcessError) as failure:
        launch(FEEDBACK)
    assert 'Resume preflight failed' in failure.value.stderr and 'is missing' in failure.value.stderr
    inputs = tmp_path / 'run' / 'inputs'
    inputs.mkdir(parents=True)
    # A directory at the path is not the rows either (grpo.sh would prepare them again).
    (inputs / 'question_feedback_train_filtered_qwen3_8b.parquet').mkdir()
    (inputs / 'question_feedback_validation.parquet').write_bytes(b'rows')
    with pytest.raises(subprocess.CalledProcessError):
        launch(FEEDBACK)
    (inputs / 'question_feedback_train_filtered_qwen3_8b.parquet').rmdir()
    for split in ['train_filtered_qwen3_8b', 'validation']:
        (inputs / f'question_feedback_{split}.parquet').write_bytes(b'rows')
    for requested in ['auto', '1', 'true']:
        output = launch(FEEDBACK, {'PREPARE_DATA': requested})
        assert output['PREPARE_DATA'] == '0', requested
        values = hydra_values(output)
        assert values['trainer.resume_mode'] == 'resume_path'
        assert values['trainer.resume_from_path'] == str(actor.parent)


def test_fresh_feedback_run_has_no_other_run_as_checkpoint_fallback(launch):
    values = hydra_values(launch(FEEDBACK))
    assert values['trainer.resume_mode'] == 'disable'
    assert values['trainer.resume_from_path'] == 'null'
    assert values['actor_rollout_ref.actor.checkpoint.load_contents'] == '[model,optimizer,extra]'
    assert values['actor_rollout_ref.actor.checkpoint.save_contents'] == '[model,optimizer,extra]'
    assert values['trainer.resume_checkpoint_retention'] == 'True'


def test_the_kl_reference_is_the_start_checkpoint_unless_overridden(launch):
    output = launch(FEEDBACK)
    assert hydra_values(output)['actor_rollout_ref.ref.model.path'] == output['MODEL_PATH']
    output = launch(FEEDBACK, {'REF_MODEL_PATH': 'example/reference'})
    assert hydra_values(output)['actor_rollout_ref.ref.model.path'] == 'example/reference'


def test_feedback_recipe_is_the_paper_wm8_run(launch):
    """WM8 (Tables 10 and 11): the Lean reward of Equation 1 plus the auxiliary feedback
    loss and SFT replay, with the policy gradient over the whole response."""
    output = launch(FEEDBACK)
    expected = {
        'FEEDBACK_AUX': '1', 'LEAN_FEEDBACK_AUX': '1', 'QUESTION_FIELD': 'question_feedback',
        'MODEL_PATH': 'formalmathatepfl/qwen3-sft-feedback-with-proof-repair-rl',
        'MAX_PROMPT_LENGTH': '2048', 'MAX_RESPONSE_LENGTH': '30720', 'MAX_MODEL_LEN': '32768',
        'TRAIN_BATCH_SIZE': '128', 'ROLLOUT_N': '8', 'TOTAL_EPOCHS': '2',
        'ACTOR_LR': '3e-6', 'LR_WARMUP_STEPS': '25', 'KL_LOSS_COEF': '0.1',
        'FEEDBACK_LOSS_LAMBDA': '0.1', 'MASK_GENERATED_FEEDBACK': 'False',
        'SFT_REPLAY_ENABLED': '1', 'SFT_REPLAY_LAMBDA': '0.1', 'SFT_REPLAY_SAMPLES': '128',
        'SFT_REPLAY_MICRO_BATCH': '1', 'SFT_REPLAY_SEED': '1234', 'SFT_REPLAY_MAX_TOKENS': '32768',
        'SFT_REPLAY_DATASET': 'formalmathatepfl/feedback_data_training',
        'SFT_REPLAY_SPLIT': 'sft_replay_feedback',
        'LEAN_CONSTRUCTION_PENALTY': '0.2', 'LEAN_TIMEOUT_PENALTY': '0.02',
        'LEAN_GIVE_UP_PENALTY': '0.0', 'LEAN_NO_TERMINATION_PENALTY': '0.0',
        'LEAN_EXCESS_BLOCKS_PENALTY': '0.0', 'LEAN_GIBBERISH_PENALTY': '0.0',
        'MASK_AFTER_LAST_LEAN_BLOCK': 'False', 'LEAN_TIMEOUT': '60', 'LEAN_NUM_WORKERS': '64',
        'SAVE_FREQ': '25', 'TEST_FREQ': '25', 'MAX_CKPT_TO_KEEP': '3', 'ACTOR_PACKING': 'baseline',
    }
    assert {key: output[key] for key in expected} == expected
    # Left to grpo.sh: training top-p and the theorem-statement cross-entropy (off).
    assert output['ROLLOUT_TOP_P'] is None and output['THEOREM_STATEMENT_CE_ENABLED'] is None


def test_classic_recipe_is_the_paper_s8_run(launch):
    """S8 (Table 11): the same GRPO settings and reward without the auxiliary feedback loss
    or SFT replay (alpha = rho = 0), on the standard prompt."""
    output = launch(CLASSIC)
    expected = {
        'FEEDBACK_AUX': '0', 'LEAN_FEEDBACK_AUX': '0', 'QUESTION_FIELD': 'question',
        'MODEL_PATH': CLASSIC_MODEL, 'SFT_REPLAY_ENABLED': '0', 'FEEDBACK_LOSS_LAMBDA': '0.0',
        'LEAN_CONSTRUCTION_PENALTY': '0.2', 'LEAN_GIVE_UP_PENALTY': '0.0',
        'LEAN_NO_TERMINATION_PENALTY': '0.0', 'LEAN_EXCESS_BLOCKS_PENALTY': '0.0',
        'MASK_AFTER_LAST_LEAN_BLOCK': 'False', 'ACTOR_PACKING': 'baseline',
        'EXPERIMENT_NAME': 's8-grpo', 'SAVE_FREQ': '25', 'TEST_FREQ': '25',
    }
    assert {key: output[key] for key in expected} == expected
    # The candidate-timeout (0.02) and mixed-script (0) penalties are grpo.sh's defaults.
    assert output['LEAN_TIMEOUT_PENALTY'] is None and output['LEAN_GIBBERISH_PENALTY'] is None
    feedback = launch(FEEDBACK)
    for shared in ['TRAIN_BATCH_SIZE', 'ROLLOUT_N', 'TOTAL_EPOCHS', 'ACTOR_LR', 'LR_WARMUP_STEPS',
                   'KL_LOSS_COEF', 'MAX_PROMPT_LENGTH', 'MAX_RESPONSE_LENGTH', 'MAX_MODEL_LEN',
                   'HF_DATASET', 'HF_DATASET_REVISION', 'HF_TRAIN_SPLIT', 'HF_VAL_SPLIT',
                   'VAL_MAX_SAMPLES', 'LEAN_TIMEOUT', 'LEAN_NUM_WORKERS']:
        assert output[shared] == feedback[shared], shared


def test_s8_replay_control_is_one_switch(launch):
    output = launch(CLASSIC, {'SFT_REPLAY_ENABLED': '1'})
    assert output['SFT_REPLAY_ENABLED'] == '1'
    # The pool and its settings come from grpo.sh's standard-prover arm.
    assert output['SFT_REPLAY_DATASET'] is None and output['SFT_REPLAY_SPLIT'] is None


def test_the_no_aux_ablation_is_reachable_from_the_environment(launch):
    output = launch(FEEDBACK, {'FEEDBACK_AUX': '0', 'LEAN_FEEDBACK_AUX': '0', 'SFT_REPLAY_ENABLED': '0'})
    assert (output['FEEDBACK_AUX'], output['LEAN_FEEDBACK_AUX'], output['SFT_REPLAY_ENABLED']) == ('0', '0', '0')
    assert output['QUESTION_FIELD'] == 'question_feedback'


def test_classic_launcher_requires_a_start_checkpoint(tmp_path):
    shutil.copy2(GRPO / CLASSIC, tmp_path / CLASSIC)
    stub = tmp_path / 'grpo.sh'
    stub.write_text('#!/bin/sh\nexit 0\n')
    stub.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in KEYS}
    result = subprocess.run(['bash', str(tmp_path / CLASSIC)], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'MODEL_PATH is required' in result.stderr


def _hydra_keys(lines):
    keys = []
    for line in lines:
        match = re.match(r"""^\s*["']?[+~]{0,2}([A-Za-z0-9_.]+)=""", line)
        if match and '.' in match.group(1):
            keys.append(match.group(1))
    return keys


@pytest.mark.parametrize('name', LAUNCHERS)
def test_entry_scripts_do_not_repeat_a_key_grpo_sh_sets(launch, name):
    """Hydra keeps the last occurrence of a key and the entry script's arguments come after
    grpo.sh's own, so a repeated key silently replaces the value the environment asked for."""
    own = set(_hydra_keys((GRPO / 'grpo.sh').read_text().splitlines()))
    passed = set(_hydra_keys(launch(name)['args']))
    assert passed, name
    assert not (own & passed), sorted(own & passed)


# ------------------------------------------------------------------ grpo.sh, GRPO_DRY_RUN=1


def _dry_run(tmp_path, overrides=None, args=()):
    """grpo.sh with GRPO_DRY_RUN=1: (exit code, env lines, Hydra overrides, stderr)."""
    drop = set(KEYS) | {'GRPO_DRY_RUN', 'LOGGER', 'VERL_ROOT', 'REWARD_MANAGER_NAME', 'REWARD_MANAGER_PATH',
                        'GPU_MEMORY_UTILIZATION', 'PROJECT_NAME', 'WANDB_PROJECT', 'WANDB_RUN_ID'}
    env = {k: v for k, v in os.environ.items() if k not in drop and not k.startswith(('LEAN_', 'SFT_REPLAY_'))}
    env.update(RUN_ROOT=str(tmp_path / 'run'), GRPO_DRY_RUN='1', PYTHONDONTWRITEBYTECODE='1')
    env.update(overrides or {})
    result = subprocess.run(['bash', str(GRPO / 'grpo.sh'), *args], env=env, capture_output=True, text=True)
    lines = result.stdout.splitlines()
    if 'python3 -m verl.trainer.main_ppo' not in lines:
        return result.returncode, {}, {}, result.stderr
    cut = lines.index('python3 -m verl.trainer.main_ppo')
    environment = dict(line.split('=', 1) for line in lines[:cut] if '=' in line and not line.startswith('#'))
    values = dict(line.strip().lstrip('+').split('=', 1) for line in lines[cut + 1:])
    return result.returncode, environment, values, result.stderr


def test_grpo_sh_dry_run_stops_before_data_ray_and_gpus(tmp_path):
    code, environment, values, stderr = _dry_run(tmp_path, {'FEEDBACK_AUX': '1'})
    assert code == 0, stderr
    assert values and environment
    assert not (tmp_path / 'run').exists(), 'the dry run must not prepare data or create run directories'


@pytest.mark.parametrize('feedback_aux', ['1', '0'])
def test_grpo_sh_defaults_are_the_paper_settings(tmp_path, feedback_aux):
    """Tables 10 and 11 and Equation 1, for every value a launcher leaves to grpo.sh."""
    code, environment, values, stderr = _dry_run(
        tmp_path, {'FEEDBACK_AUX': feedback_aux, 'MODEL_PATH': 'example/model'})
    assert code == 0, stderr
    expected = {
        'data.train_batch_size': '128', 'actor_rollout_ref.actor.ppo_mini_batch_size': '128',
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': '1',
        'data.max_prompt_length': '2048', 'data.max_response_length': '30720',
        'actor_rollout_ref.rollout.max_model_len': '32768', 'actor_rollout_ref.rollout.n': '8',
        'actor_rollout_ref.rollout.top_p': '1.0',
        'actor_rollout_ref.rollout.val_kwargs.temperature': '0.3',
        'actor_rollout_ref.rollout.val_kwargs.top_p': '0.95',
        'actor_rollout_ref.rollout.val_kwargs.n': '1',
        'actor_rollout_ref.rollout.val_kwargs.do_sample': 'true',
        'data.val_max_samples': '500', 'trainer.test_freq': '25', 'trainer.total_epochs': '2',
        'actor_rollout_ref.actor.optim.lr': '3e-6', 'actor_rollout_ref.actor.optim.lr_warmup_steps': '25',
        'actor_rollout_ref.actor.use_kl_loss': 'True', 'actor_rollout_ref.actor.kl_loss_coef': '0.1',
        'actor_rollout_ref.actor.kl_loss_type': 'low_var_kl', 'algorithm.use_kl_in_reward': 'False',
        'actor_rollout_ref.actor.entropy_coeff': '0',
        'actor_rollout_ref.actor.loss_agg_mode': 'seq-mean-token-mean',
        'data.seed': '1234',
        'actor_rollout_ref.actor.feedback_loss.enabled': 'true' if feedback_aux == '1' else 'false',
        'actor_rollout_ref.actor.feedback_loss.feedback_weight': '0.3',
        'actor_rollout_ref.actor.feedback_loss.error_feedback_weight': '0.5',
        'actor_rollout_ref.actor.feedback_loss.theorem_statement_enabled': 'false',
        'actor_rollout_ref.actor.sft_replay.enabled': 'False',
        'actor_rollout_ref.actor.sft_replay.files': '',
        'actor_rollout_ref.actor.sft_replay.lambda_coef': '0.1',
        'actor_rollout_ref.actor.sft_replay.samples_per_step': '128',
        'actor_rollout_ref.actor.sft_replay.micro_batch_size': '1',
        'actor_rollout_ref.actor.sft_replay.seed': '1234',
        'reward.reward_manager.name': 'LeanRewardManager',
        'trainer.logger': '["console","file"]',
    }
    assert {key: values.get(key) for key in expected} == expected
    if feedback_aux == '1':
        assert values['actor_rollout_ref.actor.feedback_loss.lambda_coef'] == '0.1'
    assert values['reward.reward_manager.module.path'].endswith('src/training/grpo/lean_reward.py')
    assert math.isclose(float(values['algorithm.grpo_adv_std_floor']), (1 - 1e-6) / math.sqrt(8))
    lean = {
        'LEAN_VERSION': 'v4.15.0', 'LEAN_TIMEOUT': '60', 'LEAN_MAX_HEARTBEATS': '800000',
        'LEAN_TIMEOUT_PENALTY': '0.02', 'LEAN_CONSTRUCTION_PENALTY': '0.2',
        'LEAN_NO_TERMINATION_PENALTY': '0.0', 'LEAN_GIVE_UP_PENALTY': '0.0',
        'LEAN_GIBBERISH_PENALTY': '0.0', 'LEAN_NO_CODE_PENALTY': '0.0',
        'LEAN_FEEDBACK_MAX_BLOCK_CHARS': '4000', 'LEAN_FEEDBACK_MAX_TOTAL_CHARS': '16000',
    }
    assert {key: environment.get(key) for key in lean} == lean
    assert environment['PYTHONPATH'].split(':')[0].endswith('/src')


def test_grpo_sh_standard_arm_requires_a_start_checkpoint(tmp_path):
    code, _, values, stderr = _dry_run(tmp_path, {'FEEDBACK_AUX': '0'})
    assert code == 2 and not values
    assert 'MODEL_PATH is required' in stderr


def test_grpo_sh_logger_and_reward_manager_are_selectable(tmp_path):
    code, _, values, stderr = _dry_run(tmp_path, {'FEEDBACK_AUX': '1', 'LOGGER': 'wandb'})
    assert code == 0, stderr
    assert values['trainer.logger'] == '["console","wandb","file"]'
    custom = tmp_path / 'custom_reward.py'
    custom.write_text('')
    code, _, values, stderr = _dry_run(tmp_path, {
        'FEEDBACK_AUX': '1', 'REWARD_MANAGER_NAME': 'CustomRewardManager',
        'REWARD_MANAGER_PATH': str(custom)})
    assert code == 0, stderr
    assert values['reward.reward_manager.name'] == 'CustomRewardManager'
    assert values['reward.reward_manager.module.path'] == str(custom)


def test_grpo_sh_verl_root_is_optional_and_goes_first(tmp_path):
    verl_root = tmp_path / 'verl_checkout'
    (verl_root / 'verl').mkdir(parents=True)
    (verl_root / 'verl' / '__init__.py').write_text('')
    code, environment, _, stderr = _dry_run(tmp_path, {'FEEDBACK_AUX': '1', 'VERL_ROOT': str(verl_root)})
    assert code == 0, stderr
    assert environment['PYTHONPATH'].split(':')[:2][0] == str(verl_root)
    assert environment['PYTHONPATH'].split(':')[1].endswith('/src')
    code, _, _, stderr = _dry_run(tmp_path, {'FEEDBACK_AUX': '1', 'VERL_ROOT': str(tmp_path / 'missing')})
    assert code == 2 and 'verl source not found' in stderr


def test_grpo_sh_replay_switch_selects_the_arm_pool(tmp_path):
    code, _, values, stderr = _dry_run(tmp_path, {'FEEDBACK_AUX': '1', 'SFT_REPLAY_ENABLED': '1'})
    assert code == 0, stderr
    assert values['actor_rollout_ref.actor.sft_replay.enabled'] == 'True'
    assert values['actor_rollout_ref.actor.sft_replay.files'] == str(tmp_path / 'run' / 'sft_replay_pool.parquet')
    code, _, _, stderr = _dry_run(tmp_path, {'FEEDBACK_AUX': '1', 'SFT_REPLAY_ENABLED': 'maybe'})
    assert code == 1 and 'not a recognised boolean' in stderr


@pytest.mark.parametrize('name', LAUNCHERS)
def test_custom_dataset_does_not_inherit_the_goedel_pin(launch, name):
    output = launch(name, {'HF_DATASET': 'example/prompts'})
    assert output['HF_DATASET_REVISION'] is None
    output = launch(name, {'HF_DATASET': 'example/prompts', 'HF_DATASET_REVISION': 'v2'})
    assert output['HF_DATASET_REVISION'] == 'v2'
