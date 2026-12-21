"""Checks the LLaMA-Factory CPT and SFT configs against the paper's training settings.

The expected values are those of the paper's Appendix B (Table 8 for continued
pretraining, Table 9 for the supervised stages). The test only parses YAML and JSON;
LLaMA-Factory, torch and the datasets are not needed.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = REPO_ROOT / "src" / "training"
CPT_DIR = TRAINING_DIR / "cpt"
SFT_DIR = TRAINING_DIR / "sft"
CPT_CONFIG = CPT_DIR / "cpt_qwen3_8b.yaml"
DEEPSPEED_CONFIG = TRAINING_DIR / "ds_z2_config.json"
LAUNCHER = SFT_DIR / "train.sh"

# Table 8.
CPT_SETTINGS = {
    "model_name_or_path": "Qwen/Qwen3-8B-Base",
    "stage": "pt",
    "do_train": True,
    "finetuning_type": "full",
    "dataset": "lean_cpt",
    "template": "empty",
    "cutoff_len": 32768,
    "packing": True,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "learning_rate": 5e-6,
    "num_train_epochs": 1.0,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.03,
    "optim": "adamw_torch",
    "bf16": True,
    "tf32": True,
    "gradient_checkpointing": True,
    "flash_attn": "fa2",
    "max_grad_norm": 1.0,
    "report_to": "none",
    "output_dir": "outputs/cpt-qwen3-8b",
}

# Table 9, "All SFT" rows.
COMMON_SFT_SETTINGS = {
    "stage": "sft",
    "do_train": True,
    "finetuning_type": "full",
    "flash_attn": "fa2",
    "template": "empty",
    "cutoff_len": 32768,
    "packing": True,
    "neat_packing": True,
    "train_on_prompt": False,
    "optim": "adamw_torch_fused",
    "lr_scheduler_type": "cosine",
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 1,
    "bf16": True,
    "tf32": True,
    "max_grad_norm": 1.0,
    "seed": 42,
    "data_seed": 42,
    "report_to": "none",
}

INITIAL_SFT = {"learning_rate": 1e-5, "num_train_epochs": 1.0, "warmup_ratio": 0.05}
SELF_DISTILL = {"learning_rate": 2e-6, "num_train_epochs": 1.0, "warmup_ratio": 0.03, "weight_decay": 0.0}
REASONING_SFT = {"learning_rate": 1e-5, "num_train_epochs": 2.0, "warmup_ratio": 0.05}

# Starting checkpoint, dataset and stage settings of each SFT config.
SFT_CONFIGS = {
    "sft_wm8.yaml": ("outputs/cpt-qwen3-8b", "lean_sft_feedback", INITIAL_SFT),
    "sft_s8.yaml": ("outputs/cpt-qwen3-8b", "lean_sft", INITIAL_SFT),
    "self_distill_wm8.yaml": ("outputs/sft-wm8", "self_distill_wm8", SELF_DISTILL),
    "self_distill_s8.yaml": ("outputs/sft-s8", "self_distill_s8", SELF_DISTILL),
    "reasoning_sft_wm8.yaml": (
        "EPFL-LARA/lean-world-model-qwen3-8b-grpo",
        "lean_reasoning_sft_feedback",
        REASONING_SFT,
    ),
    "reasoning_sft_s8.yaml": (
        "EPFL-LARA/lean-standard-prover-qwen3-8b-grpo",
        "lean_reasoning_sft",
        REASONING_SFT,
    ),
}

# Hugging Face datasets of the SFT registry: (repository, prompt column, response column).
SFT_HUB_DATASETS = {
    "lean_sft_feedback": ("EPFL-LARA/lean-world-model-sft", "question", "answer"),
    "lean_sft": ("formalmathatepfl/sft_classic", "question", "answer"),
    "lean_reasoning_sft_feedback": (
        "EPFL-LARA/lean-world-model-reasoning-sft",
        "question_feedback",
        "answer_feedback",
    ),
    "lean_reasoning_sft": ("EPFL-LARA/lean-world-model-reasoning-sft", "question", "answer"),
}

# Local self-distillation targets, relative to the repository root.
SELF_DISTILL_FILES = {
    "self_distill_wm8": "data/self_distill_wm8.parquet",
    "self_distill_s8": "data/self_distill_s8.parquet",
}

# Bracketed letters keep this file free of the strings it checks for.
PRIVATE_PATTERNS = [
    r"/scr[a]tch",
    r"/ho[m]e/",
    r"/User[s]/",
    r"hf_[A-Za-z0-9]{30,}",
    r"[\w.+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}",
]


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_registry(config):
    path = REPO_ROOT / config["dataset_dir"] / "dataset_info.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def assert_settings(config, expected):
    for key, value in expected.items():
        assert key in config, key
        actual = config[key]
        # PyYAML reads unsigned exponents such as 1e-5 as strings; LLaMA-Factory reads them as floats.
        if isinstance(value, float):
            actual = float(actual)
        assert actual == value, (key, actual, value)


def all_configs():
    return [CPT_CONFIG] + [SFT_DIR / name for name in sorted(SFT_CONFIGS)]


def test_config_files_are_the_expected_ones():
    assert sorted(path.name for path in CPT_DIR.glob("*.yaml")) == [CPT_CONFIG.name]
    assert sorted(path.name for path in SFT_DIR.glob("*.yaml")) == sorted(SFT_CONFIGS)


@pytest.mark.parametrize("path", all_configs(), ids=lambda path: path.name)
def test_config_parses(path):
    config = load_yaml(path)
    assert isinstance(config, dict)
    assert config["model_name_or_path"]


def test_cpt_config_matches_paper():
    config = load_yaml(CPT_CONFIG)
    assert_settings(config, CPT_SETTINGS)
    # Neat packing is SFT-only in LLaMA-Factory; CPT packs documents into one stream.
    assert not config.get("neat_packing", False)


@pytest.mark.parametrize("name", sorted(SFT_CONFIGS))
def test_sft_config_matches_paper(name):
    config = load_yaml(SFT_DIR / name)
    start, dataset, stage_settings = SFT_CONFIGS[name]
    assert_settings(config, COMMON_SFT_SETTINGS)
    assert_settings(config, stage_settings)
    assert config["model_name_or_path"] == start
    assert config["dataset"] == dataset
    assert config["output_dir"] == "outputs/" + name[: -len(".yaml")].replace("_", "-")


@pytest.mark.parametrize("path", all_configs(), ids=lambda path: path.name)
def test_config_datasets_are_registered(path):
    config = load_yaml(path)
    assert (REPO_ROOT / config["dataset_dir"]).resolve() == path.parent
    registry = load_registry(config)
    for name in config["dataset"].split(","):
        assert name.strip() in registry, name


def test_cpt_registry():
    registry = load_registry(load_yaml(CPT_CONFIG))
    assert registry == {
        "lean_cpt": {
            "hf_hub_url": "EPFL-LARA/lean-world-model-cpt",
            "split": "train",
            "columns": {"prompt": "text"},
        }
    }


def test_sft_registry():
    registry = load_registry(load_yaml(SFT_DIR / "sft_wm8.yaml"))
    assert sorted(registry) == sorted(list(SFT_HUB_DATASETS) + list(SELF_DISTILL_FILES))
    for name, (repo, prompt, response) in SFT_HUB_DATASETS.items():
        entry = registry[name]
        assert "file_name" not in entry, name
        assert entry["hf_hub_url"] == repo
        assert entry["split"] == "train"
        assert entry["columns"] == {"prompt": prompt, "response": response}
    for name, relative_path in SELF_DISTILL_FILES.items():
        entry = registry[name]
        assert "hf_hub_url" not in entry, name
        # LLaMA-Factory joins file_name to dataset_dir (src/training/sft).
        resolved = os.path.normpath(SFT_DIR / entry["file_name"])
        assert resolved == str(REPO_ROOT / relative_path)
        assert entry["formatting"] == "alpaca"
        assert entry["columns"] == {"prompt": "question", "response": "answer"}


def test_deepspeed_config_is_zero2():
    for path in all_configs():
        config = load_yaml(path)
        assert (REPO_ROOT / config["deepspeed"]).resolve() == DEEPSPEED_CONFIG
    with open(DEEPSPEED_CONFIG, encoding="utf-8") as f:
        deepspeed = json.load(f)
    assert deepspeed["zero_optimization"]["stage"] == 2
    assert deepspeed["bf16"]["enabled"] == "auto"


def test_paths_are_repository_relative():
    output_dirs = []
    for path in all_configs():
        config = load_yaml(path)
        for key in ("model_name_or_path", "dataset_dir", "deepspeed", "output_dir"):
            assert not os.path.isabs(config[key]), (path.name, key)
        assert "cache_dir" not in config, path.name
        output_dirs.append(config["output_dir"])
    assert len(set(output_dirs)) == len(output_dirs)


def test_release_files_have_no_private_strings():
    files = sorted(CPT_DIR.iterdir()) + sorted(SFT_DIR.iterdir()) + [DEEPSPEED_CONFIG]
    for path in files:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for pattern in PRIVATE_PATTERNS:
            match = re.search(pattern, text)
            assert match is None, (path.name, match.group(0) if match else None)


def test_launcher():
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "llamafactory-cli train" in text
    assert "FORCE_TORCHRUN" in text
    assert "PYTHONPATH" not in text
    assert "WANDB_ENTITY=" not in text
    if shutil.which("bash") is None:
        pytest.skip("bash is not available")
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
