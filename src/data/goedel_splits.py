"""Rebuild a prompt split from Goedel row indices, e.g.
python src/data/goedel_splits.py --split self_distillation --output data/problems.parquet
"""

import argparse
import gzip
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.prompt_utils import instruction_for, prompt_with_instruction  # noqa: E402

REPO = "Goedel-LM/RL_dataset_V2"
REVISION = "5c99dce377f387bd271d726f205e69380b792a9d"
INDEX = Path(__file__).with_name("goedel_splits.json.gz")
CODE = re.compile(r"```lean4\s*(.*?)```", re.DOTALL)


@lru_cache(maxsize=1)
def source():
    prompts = []
    for shard in range(3):
        path = hf_hub_download(
            REPO,
            f"data/train-{shard:05d}-of-00003.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["messages"], batch_size=1024
        ):
            prompts.extend(
                messages[0]["content"] for messages in batch.column(0).to_pylist()
            )
    return prompts


def prompt_row(index, prompt):
    match = CODE.search(prompt)
    if not match:
        raise ValueError(f"Missing Lean block in {REPO} row {index}")
    code = match[1].strip().replace("import Mathlib \n", "import Mathlib\n", 1)
    return {
        "uuid": f"{REPO}={index}",
        "data_source": REPO,
        "question": prompt_with_instruction(code, instruction_for()),
        "question_feedback": prompt_with_instruction(
            code, instruction_for(tgat_prompt=True)
        ),
    }


@lru_cache(maxsize=1)
def indices():
    with gzip.open(INDEX, "rt") as file:
        data = json.load(file)
    if data["revision"] != REVISION:
        raise ValueError("Goedel index and source revisions differ")
    return data["splits"]


def load_split(split, revision=None):
    if revision not in (None, REVISION):
        raise ValueError(f"The bundled Goedel split indices require {REVISION}")
    if split not in indices():
        raise ValueError(
            f"Unknown Goedel split {split!r}. Available splits: {sorted(indices())}"
        )
    prompts = source()
    return pa.Table.from_pylist([prompt_row(i, prompts[i]) for i in indices()[split]])


def build_index(directory: Path, output: Path):
    splits = {}
    for split in (
        "train",
        "validation",
        "train_filtered",
        "train_filtered_qwen3_8b",
        "train_hard_qwen3_8b",
        "train_easy_qwen3_8b",
        "self_distillation",
        "train_mixed",
    ):
        name = split
        if split == "validation" and any(directory.glob("validation_old-*.parquet")):
            name = "validation_old"
        shards = sorted(directory.glob(f"{name}-*.parquet"))
        if not shards:
            raise ValueError(f"Missing split {name}")
        ids = pq.read_table(shards, columns=["uuid"])["uuid"].to_pylist()
        if any(not uid.startswith(f"{REPO}=") for uid in ids) or len(ids) != len(
            set(ids)
        ):
            raise ValueError(f"Invalid or duplicate Goedel IDs in {name}")
        splits[split] = [int(uid.split("=")[1]) for uid in ids]
    payload = json.dumps(
        {"revision": REVISION, "splits": splits}, separators=(",", ":")
    )
    output.write_bytes(gzip.compress(payload.encode(), mtime=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split")
    mode.add_argument(
        "--index-from", type=Path, help="Directory of filtered prompt shards"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.index_from:
        build_index(args.index_from, args.output)
    else:
        pq.write_table(load_split(args.split), args.output, compression="zstd")
