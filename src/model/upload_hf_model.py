#!/usr/bin/env python3
"""Upload a local HuggingFace model directory to HuggingFace Hub."""

import argparse
import fnmatch
import re
from pathlib import Path

from huggingface_hub import HfApi, ModelCard
from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id


DEFAULT_IGNORE_PATTERNS = [
    "checkpoint-*/**",
    "**/checkpoint-*/**",
    "global_step*/**",
    "**/global_step*/**",
    "runs/**",
    "**/runs/**",
    "wandb/**",
    "**/wandb/**",
    "events.out.tfevents.*",
    "**/events.out.tfevents.*",
]


def has_hf_model_files(model_dir: Path) -> bool:
    return (model_dir / "config.json").exists() and (
        (model_dir / "tokenizer.json").exists()
        or (model_dir / "tokenizer_config.json").exists()
    )


def step_from_name(path: Path) -> int:
    match = re.match(r"global_step_(\d+)$", path.name)
    if not match:
        return -1
    return int(match.group(1))


def find_latest_global_step_dir(base_dir: Path) -> Path | None:
    candidates = [
        p for p in base_dir.iterdir() if p.is_dir() and step_from_name(p) >= 0
    ]
    if not candidates:
        return None
    return max(candidates, key=step_from_name)


def resolve_model_dir(input_dir: str) -> Path:
    root = Path(input_dir).expanduser().resolve()
    if not root.exists():
        raise ValueError(f"Path does not exist: {root}")

    # Case 1: user already points to an HF model directory.
    if root.is_dir() and has_hf_model_files(root):
        return root

    # Case 2: user points to checkpoints root with a nested hf folder.
    hf_dir = root / "checkpoints" / "hf"
    if hf_dir.exists() and hf_dir.is_dir():
        latest = find_latest_global_step_dir(hf_dir)
        if latest and has_hf_model_files(latest):
            return latest

    # Case 3: user points directly to an hf folder containing global_step_*.
    if root.name == "hf" and root.is_dir():
        latest = find_latest_global_step_dir(root)
        if latest and has_hf_model_files(latest):
            return latest

    # Case 4: user points to a global_step_* dir that contains HF files.
    if root.is_dir() and root.name.startswith("global_step_") and has_hf_model_files(root):
        return root

    raise ValueError(
        "Could not resolve a HuggingFace model directory. "
        "Expected either a direct HF dir (config/tokenizer present), "
        "or a checkpoints path containing checkpoints/hf/global_step_*"
    )


def should_ignore(relative_path: Path, ignore_patterns: list[str]) -> bool:
    path_str = relative_path.as_posix()
    return any(fnmatch.fnmatch(path_str, pattern) for pattern in ignore_patterns)


def collect_upload_files(model_dir: Path, ignore_patterns: list[str]) -> list[Path]:
    selected_files: list[Path] = []
    for path in sorted(model_dir.rglob("*")):
        if not path.is_file():
            continue
        relative_path = path.relative_to(model_dir)
        if should_ignore(relative_path, ignore_patterns):
            continue
        selected_files.append(path)
    return selected_files


def format_bytes(num_bytes: int) -> str:
    suffixes = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for suffix in suffixes:
        if size < 1024.0 or suffix == suffixes[-1]:
            return f"{size:.2f} {suffix}"
        size /= 1024.0
    return f"{num_bytes} B"


def validate_base_model_id(base_model: str) -> None:
    """Validate that a base model looks like a Hugging Face Hub repo ID."""
    try:
        validate_repo_id(base_model)
    except HFValidationError as exc:
        raise ValueError(
            "--base must be a Hugging Face model ID such as "
            f"'Qwen/Qwen3-8B-Base', not a local path: {base_model!r}"
        ) from exc


def update_model_card_base_model(model_dir: Path, base_model: str) -> object:
    """Set README.md's base_model metadata and return its previous value."""
    readme_path = model_dir / "README.md"
    if not readme_path.is_file():
        raise ValueError(
            f"Cannot apply --base because the model card does not exist: {readme_path}"
        )

    card = ModelCard.load(readme_path)
    previous_base_model = card.data.to_dict().get("base_model")
    card.data.base_model = base_model
    card.save(readme_path)
    return previous_base_model


def print_upload_summary(model_dir: Path, selected_files: list[Path], ignore_patterns: list[str]) -> None:
    total_bytes = sum(path.stat().st_size for path in selected_files)
    print(f"Selected upload payload: {len(selected_files)} files | {format_bytes(total_bytes)}")
    if ignore_patterns:
        print("Ignoring training artifacts by default:")
        for pattern in ignore_patterns:
            print(f"  - {pattern}")

    largest_files = sorted(selected_files, key=lambda path: path.stat().st_size, reverse=True)[:10]
    if largest_files:
        print("Largest selected files:")
        for path in largest_files:
            relative_path = path.relative_to(model_dir)
            print(f"  - {relative_path} ({format_bytes(path.stat().st_size)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a local HF model directory to HuggingFace Hub")
    parser.add_argument(
        "--model_dir",
        type=str,
        required=True,
        help=(
            "Local path to model directory. Can be direct HF model folder, "
            "or a root containing checkpoints/hf/global_step_*"
        ),
    )
    parser.add_argument(
        "--repo_name",
        type=str,
        required=True,
        help="Model repo id on HuggingFace Hub (<owner>/<name>)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create/upload to a private model repo",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="HuggingFace token (if omitted, uses locally saved auth)",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default="main",
        help="Target branch/revision on the Hub (default: main)",
    )
    parser.add_argument(
        "--base",
        type=str,
        default=None,
        help=(
            "Hugging Face model ID to write to README.md's base_model metadata "
            "before upload (e.g., Qwen/Qwen3-8B-Base)"
        ),
    )
    parser.add_argument(
        "--include_training_artifacts",
        action="store_true",
        help="Upload nested training checkpoints and logs as well. Disabled by default.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the resolved directory and selected upload payload without uploading.",
    )
    args = parser.parse_args()

    resolved_model_dir = resolve_model_dir(args.model_dir)
    if args.base:
        validate_base_model_id(args.base)
    repo_name = args.repo_name
    ignore_patterns = [] if args.include_training_artifacts else DEFAULT_IGNORE_PATTERNS
    selected_files = collect_upload_files(resolved_model_dir, ignore_patterns)

    print(f"Resolved local model dir: {resolved_model_dir}")
    print(f"Target Hub repo: {repo_name}")
    print(f"Private: {args.private}")
    print(f"Revision: {args.revision}")
    if args.base:
        print(f"Base model override: {args.base}")
    print_upload_summary(resolved_model_dir, selected_files, ignore_patterns)

    if not selected_files:
        raise ValueError(f"No files selected for upload from {resolved_model_dir}")

    if args.dry_run:
        print("\nDry run requested; skipping repo creation and upload.")
        return

    if args.base:
        previous_base_model = update_model_card_base_model(
            resolved_model_dir, args.base
        )
        print(
            "\nUpdated README.md base_model metadata: "
            f"{previous_base_model!r} -> {args.base!r}"
        )

    api = HfApi(token=args.token)

    print("\nCreating repo if needed...")
    api.create_repo(repo_id=repo_name, repo_type="model", private=args.private, exist_ok=True)

    print(f"Uploading {len(selected_files)} files...")
    api.upload_folder(
        repo_id=repo_name,
        folder_path=str(resolved_model_dir),
        repo_type="model",
        revision=args.revision,
        commit_message=f"Upload model from {resolved_model_dir.name}",
        ignore_patterns=ignore_patterns or None,
    )

    print(f"\n✓ Model uploaded to https://huggingface.co/{repo_name}")


if __name__ == "__main__":
    main()
