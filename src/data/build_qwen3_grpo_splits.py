"""Build GRPO difficulty pools from eight compiled attempts per training theorem.

Reads only *_evaluated.jsonl files at a pinned Hub revision. Sources use the Hub's
accelerated download cache; compact attempt metadata supports subsequent rebuilds.
The input dataset and existing launchers are never modified or uploaded.

Pre-RL filter (paper App. A.3): p is the number of a theorem's eight compiled attempts
that are verified, divided by eight. Theorems of the dataset's train split with
0 < p <= 0.75 (1-6 of 8) form train_filtered_qwen3_8b, the GRPO pool; theorems with 0 of
8, or with missing or uncertain evaluations, form train_hard_qwen3_8b; theorems with 7-8
of 8 form train_easy_qwen3_8b. The pool names are fixed, whatever model produced the
attempts. With --timeout-policy unsuccessful (default), an attempt that
exceeds the verification time limit counts as not verified; with exclude, a theorem
with a timed-out attempt goes to hard with an unknown success fraction. The output
directory receives the three pools as parquet files, theorem_difficulty.parquet
(per-theorem counts and pool), attempt_metadata/ (per-attempt verdicts), raw_cache/ (the
downloaded attempt files, about 29 GB for the split below), sources.json and
manifest.json.

    python src/data/build_qwen3_grpo_splits.py \\
        --attempts-repo etiennebamas/rl-inference-train \\
        --attempts-revision a01af02b7c13df08df47a2d4614dba999b0f2a09 \\
        --dataset-repo Goedel-LM/RL_dataset_V2 \\
        --dataset-revision 5c99dce377f387bd271d726f205e69380b792a9d \\
        --timeout-policy unsuccessful --output-dir <output-dir>
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import goedel_splits  # noqa: E402

try:
    import orjson
except ImportError:
    orjson = json  # Optional acceleration for the large evaluated JSONL files.


VERSION = 1
ATTEMPT_SCHEMA = pa.schema([
    ("problem_id", pa.string()), ("attempt_idx", pa.int32()),
    ("num_attempts", pa.int32()), ("valid", pa.bool_()),
    ("verification_valid", pa.bool_()), ("status", pa.string()),
    ("error_kind", pa.string()), ("timed_out", pa.bool_()),
    ("retryable", pa.bool_()), ("matches_expected_declaration", pa.bool_()),
    ("errors", pa.int32()), ("sorry_count", pa.int32()),
    ("model_id", pa.string()), ("question_code_hash", pa.string()),
    ("raw_output_hash", pa.string()), ("source_file", pa.string()),
    ("source_line", pa.int64()),
])
SPLITS = (
    "train_filtered_qwen3_8b", "train_hard_qwen3_8b",
    "train_easy_qwen3_8b",
)
CODE_BLOCK = re.compile(r"```(?:lean4|lean)\s*\n(.*?)```", re.DOTALL)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def question_code_hash(question: str) -> str:
    """Ignore instruction-footer changes, preserving executable whitespace."""
    match = CODE_BLOCK.search(question.replace("\r\n", "\n"))
    if match is None:
        raise ValueError("Question has no closed Lean source block")
    return digest(match.group(1).strip())


def compact_attempt(record: dict, source_file: str, line: int) -> dict:
    if record.get("record_type") != "attempt":
        raise ValueError(f"Unexpected record type at {source_file}:{line}")
    for key in ("problem_id", "model_id", "question", "raw_output"):
        if not isinstance(record.get(key), str):
            raise ValueError(f"Missing {key} at {source_file}:{line}")
    for key in ("attempt_idx", "num_attempts"):
        if type(record.get(key)) is not int:
            raise ValueError(f"Non-integer {key} at {source_file}:{line}")
    verification = record.get("verification")
    if not isinstance(verification, dict):
        raise ValueError(f"Missing compilation results at {source_file}:{line}")
    for verdict in (record.get("valid"), verification.get("valid")):
        if verdict is not None and type(verdict) is not bool:
            raise ValueError(f"Non-boolean verdict at {source_file}:{line}")
    return {
        "problem_id": record["problem_id"], "attempt_idx": record["attempt_idx"],
        "num_attempts": record["num_attempts"], "valid": record.get("valid"),
        "verification_valid": verification.get("valid"),
        "status": verification.get("status"),
        "error_kind": verification.get("error_kind"),
        "timed_out": verification.get("timed_out"),
        "retryable": verification.get("retryable"),
        "matches_expected_declaration": verification.get("matches_expected_declaration"),
        "errors": verification.get("errors"),
        "sorry_count": len(verification.get("sorries") or []),
        "model_id": record["model_id"],
        "question_code_hash": question_code_hash(record["question"]),
        "raw_output_hash": digest(record["raw_output"]),
        "source_file": source_file, "source_line": line,
    }


def is_budget_timeout(row: dict) -> bool:
    return (
        row.get("valid") is None and row.get("verification_valid") is None
        and row.get("status") == "exception"
        and row.get("error_kind") == "timeout" and row.get("timed_out") is True
    )


def compilation_outcome(row: dict, *, timeout_policy="unsuccessful") -> str:
    """Timeouts have no verified solution within budget; infrastructure is unknown."""
    if is_budget_timeout(row) and timeout_policy == "unsuccessful":
        return "timeout"
    if row["valid"] is None or row["verification_valid"] is None or row.get("retryable"):
        return "unknown"
    if row["valid"] != row["verification_valid"]:
        return "unknown"
    if row.get("timed_out") or row.get("status") == "exception":
        return "unknown"
    if "infra" in str(row.get("error_kind", "")):
        return "unknown"
    if str(row.get("status", "")).startswith("problem_context"):
        return "unknown"
    if row["valid"]:
        if (
            row.get("matches_expected_declaration") is not True
            or row.get("errors") != 0 or row.get("sorry_count") != 0
            or row.get("status") != "ok"
        ):
            return "unknown"
        return "success"
    return "failure"


def atomic_json(path: Path, value: dict) -> None:
    pending = path.with_name(path.name + ".pending")
    with pending.open("w") as output:
        json.dump(value, output, indent=2, sort_keys=True)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    pending.replace(path)


def atomic_parquet(path: Path, table: pa.Table) -> None:
    pending = path.with_name(path.name + ".pending")
    pq.write_table(table, pending, compression="zstd")
    pending.replace(path)


def extract_file(repo: str, revision: str, entry: dict, cache: Path) -> tuple[Path, dict]:
    filename = entry["path"]
    if "_evaluated" not in filename or not filename.endswith(".jsonl"):
        raise ValueError(f"Not an evaluated JSONL file: {filename}")
    output = cache / (Path(filename).name + ".parquet")
    stamp = output.with_suffix(".manifest.json")
    identity = {
        "version": VERSION, "repo": repo, "revision": revision,
        "source_file": filename, "source_bytes": entry["size"],
        "source_sha256": entry["lfs"]["oid"],
    }
    if output.exists() and stamp.exists():
        saved = json.loads(stamp.read_text())
        if all(saved.get(k) == v for k, v in identity.items()):
            if hashlib.sha256(output.read_bytes()).hexdigest() == saved["metadata_sha256"]:
                print(f"Cached {filename}: {saved['rows']:,} attempts", flush=True)
                return output, saved
        raise ValueError(f"Cached metadata does not match its source identity: {output}")

    print(f"Downloading/caching {filename}", flush=True)
    raw_path = hf_hub_download(
        repo, filename, repo_type="dataset", revision=revision,
        cache_dir=cache.parent / "raw_cache",
    )
    rows, buffer, count, line_number = [], b"", 0, 0
    sha = hashlib.sha256()
    started = time.monotonic()
    with open(raw_path, "rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            sha.update(chunk)
            count += len(chunk)
            lines = (buffer + chunk).split(b"\n")
            buffer = lines.pop()
            for line in lines:
                line_number += 1
                if not line.strip():
                    continue
                rows.append(compact_attempt(orjson.loads(line), filename, line_number))
                if len(rows) % 10000 == 0:
                    print(f"{filename}: {len(rows):,} attempts, {count / 1e9:.2f} GB, {time.monotonic()-started:.0f}s", flush=True)
        if buffer.strip():
            rows.append(compact_attempt(orjson.loads(buffer), filename, line_number + 1))
    if count != entry["size"] or sha.hexdigest() != identity["source_sha256"]:
        raise ValueError(f"Incomplete/changed source download: {filename}")
    atomic_parquet(output, pa.Table.from_pylist(rows, schema=ATTEMPT_SCHEMA))
    saved = {
        **identity, "rows": len(rows),
        "metadata_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    atomic_json(stamp, saved)
    print(f"Verified source SHA256; retained {len(rows):,} attempts from {filename}", flush=True)
    return output, saved


def build_pools(train: pa.Table, validation: pa.Table, old: pa.Table, attempts, *, timeout_policy="unsuccessful"):
    if timeout_policy not in {"unsuccessful", "exclude"}:
        raise ValueError("timeout_policy must be unsuccessful or exclude")
    train_rows = train.to_pylist()
    ids = [row["uuid"] for row in train_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Training UUIDs are not unique")
    val_ids = set(validation.column("uuid").to_pylist())
    val_codes = {question_code_hash(q) for q in validation.column("question").to_pylist()}
    groups = defaultdict(dict)
    duplicates = 0
    models, statuses, outcomes = Counter(), Counter(), Counter()
    for row in attempts:
        if row["num_attempts"] != 8 or not 0 <= row["attempt_idx"] < 8:
            raise ValueError(f"Expected eight indexed attempts for {row['problem_id']}")
        outcome = compilation_outcome(row, timeout_policy=timeout_policy)
        models[row["model_id"]] += 1
        statuses[str(row.get("status"))] += 1
        outcomes[outcome] += 1
        key = row["attempt_idx"]
        signature = (outcome, row["raw_output_hash"], row["question_code_hash"], row["model_id"], is_budget_timeout(row))
        group = groups[row["problem_id"]]
        if key in group:
            if signature != group[key]:
                raise ValueError(f"Conflicting duplicate attempt: {row['problem_id']} index {key}")
            duplicates += 1
        group[key] = signature
    if len(models) != 1:
        raise ValueError(f"Refusing to combine evaluation models: {list(models)}")

    split_indices = {name: [] for name in SPLITS}
    manifest_rows = []
    for index, row in enumerate(train_rows):
        group = groups.get(row["uuid"], {})
        code_hash = question_code_hash(row["question"])
        n_success = sum(x[0] == "success" for x in group.values())
        n_failure = sum(x[0] == "failure" for x in group.values())
        n_unknown = sum(x[0] == "unknown" for x in group.values())
        n_timeouts = sum(x[4] for x in group.values())
        reasons = []
        if set(group) != set(range(8)):
            reasons.append("missing_attempts")
        if n_unknown:
            reasons.append("unknown_compilation_verdict")
        if any(x[2] != code_hash for x in group.values()):
            raise ValueError(f"source_theorem_mismatch: {row['uuid']}")
        if row["uuid"] in val_ids or code_hash in val_codes:
            raise ValueError(f"validation_overlap: {row['uuid']}")
        # Unresolved evaluations belong in the exploration pool, retaining their
        # observed counts and a null success fraction rather than inventing 0/8.
        if reasons or n_success == 0:
            split = SPLITS[1]
        elif n_success <= 6:
            split = SPLITS[0]
        else:
            split = SPLITS[2]
        split_indices[split].append(index)
        manifest_rows.append({
            "uuid": row["uuid"], "data_source": row["data_source"],
            "train_index": index, "split": split,
            "attempts": len(group), "successes": n_success,
            "failures": n_failure, "unknown": n_unknown,
            "timeouts": n_timeouts,
            "success_fraction": n_success / 8 if not reasons else None,
            "any_success_observed": n_success > 0,
            "reason": ";".join(reasons), "question_code_hash": code_hash,
        })
    pool_tables = {
        name: train.take(pa.array(indices, type=pa.int64()))
        for name, indices in split_indices.items()
    }
    old_ids = set(old.column("uuid").to_pylist())
    old_breakdown = Counter(r["split"] for r in manifest_rows if r["uuid"] in old_ids)
    summary = {
        "timeout_policy": timeout_policy,
        "train_rows": len(train_rows), "validation_rows": len(validation),
        "evaluation_models": dict(models), "evaluation_statuses": dict(statuses),
        "attempt_outcomes": dict(outcomes), "duplicate_attempts": duplicates,
        "evaluated_theorems": len(groups),
        "evaluation_ids_not_in_train": sorted(set(groups) - set(ids)),
        "split_counts": {k: len(v) for k, v in pool_tables.items()},
        "hard_unresolved_rows": sum(bool(r["reason"]) for r in manifest_rows),
        "success_histogram_complete": dict(sorted(Counter(
            r["successes"] for r in manifest_rows if not r["reason"]
        ).items())),
        "unresolved_reasons": dict(Counter(
            reason for r in manifest_rows for reason in r["reason"].split(";") if reason
        )),
        "old_filtered_rows": len(old), "old_filtered_breakdown": dict(old_breakdown),
        "old_filtered_ids_not_in_train": sorted(old_ids - set(ids)),
        "main_not_in_old_filtered": sum(
            r["split"] == SPLITS[0] and r["uuid"] not in old_ids for r in manifest_rows
        ),
    }
    return pool_tables, pa.Table.from_pylist(manifest_rows), summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attempts-repo", required=True,
                        help="Hub dataset with the *_evaluated.jsonl attempt files")
    parser.add_argument("--attempts-revision", required=True)
    parser.add_argument("--dataset-repo", required=True,
                        help="Goedel or a Hub dataset with train, validation and train_filtered parquet splits")
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout-policy", choices=("unsuccessful", "exclude"), default="unsuccessful",
                        help="Count timeouts as budget failures, or put their theorems in hard with an unknown success fraction")
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 4:
        parser.error("--workers must be between 1 and 4")
    api = HfApi()
    attempts_sha = api.dataset_info(args.attempts_repo, revision=args.attempts_revision).sha
    dataset_sha = api.dataset_info(args.dataset_repo, revision=args.dataset_revision).sha
    source_identity = {"version": VERSION, "attempts_repo": args.attempts_repo,
                       "attempts_revision": attempts_sha, "dataset_repo": args.dataset_repo,
                       "dataset_revision": dataset_sha}
    if args.dataset_repo == goedel_splits.REPO:
        source_identity["split_index_sha256"] = hashlib.sha256(goedel_splits.INDEX.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    identity_path = args.output_dir / "sources.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != source_identity:
        raise ValueError("Output directory belongs to different source revisions; choose a new output directory")
    atomic_json(identity_path, source_identity)
    cache = args.output_dir / "attempt_metadata"
    cache.mkdir(exist_ok=True)
    entries = []
    for entry in api.list_repo_tree(args.attempts_repo, revision=attempts_sha, repo_type="dataset", recursive=True):
        if getattr(entry, "path", "").endswith(".jsonl") and "_evaluated" in entry.path:
            entries.append({"path": entry.path, "size": entry.size, "lfs": {"oid": entry.lfs.sha256}})
    entries.sort(key=lambda e: e["path"])
    if not entries:
        raise ValueError("No evaluated JSONL files found")
    tables = {}
    upstream = {}
    for split in ("train", "validation", "train_filtered"):
        if args.dataset_repo == goedel_splits.REPO:
            tables[split] = goedel_splits.load_split(split, dataset_sha)
            upstream[split] = {"rows": len(tables[split]), "index_sha256": source_identity["split_index_sha256"]}
            continue
        filename = f"data/{split}-00000-of-00001.parquet"
        path = hf_hub_download(args.dataset_repo, filename, repo_type="dataset", revision=dataset_sha)
        tables[split] = pq.read_table(path)
        upstream[split] = {"file": filename, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    print(f"Pinned {len(entries)} evaluated files ({sum(e['size'] for e in entries)/1e9:.2f} GB); {len(tables['train']):,} train theorems", flush=True)
    extracted = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(extract_file, args.attempts_repo, attempts_sha, e, cache) for e in entries]
        for future in as_completed(futures):
            extracted.append(future.result())
    extracted.sort(key=lambda pair: pair[0].name)
    def rows():
        for path, _ in extracted:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
                yield from batch.to_pylist()
    pools, metadata, summary = build_pools(
        tables["train"], tables["validation"], tables["train_filtered"], rows(),
        timeout_policy=args.timeout_policy,
    )
    files = {}
    for name, table in {**pools, "theorem_difficulty": metadata}.items():
        path = args.output_dir / (name + ".parquet")
        atomic_parquet(path, table)
        files[path.name] = {"rows": len(table), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {
        **source_identity, "created_utc": datetime.now(timezone.utc).isoformat(),
        "timeout_policy": args.timeout_policy,
        "selection": {SPLITS[0]: "1..6 verified of 8 attempts under the selected timeout policy",
                      SPLITS[1]: "0 verified of 8 attempts, or missing/uncertain evaluations; uncertainty retained in metadata",
                      SPLITS[2]: "7..8 verified of 8 attempts under the selected timeout policy"},
        "upstream_parquets": upstream, "evaluated_files": [m for _, m in extracted],
        "outputs": files, "summary": summary,
    }
    atomic_json(args.output_dir / "manifest.json", manifest)
    # Retire the former fourth pool only after the merged hard pool is written.
    (args.output_dir / "train_unresolved_qwen3_8b.parquet").unlink(missing_ok=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Prepared local splits in {args.output_dir}; no Hub uploads or training changes.", flush=True)


if __name__ == "__main__":
    main()
