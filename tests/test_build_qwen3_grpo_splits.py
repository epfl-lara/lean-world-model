"""Uncertain evaluations join hard without becoming invented zero-success labels."""

import importlib.util
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "src/data/build_qwen3_grpo_splits.py"
SPEC = importlib.util.spec_from_file_location("qwen3_grpo_splits", SCRIPT)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def theorem(uid):
    q = f"```lean4\ntheorem {uid} : True := by sorry\n```\nSolve it.\n"
    return {"uuid": uid, "data_source": "fixture", "question": q, "question_feedback": q + "Add feedback.\n"}


def attempts(uid, successes):
    question = theorem(uid)["question"]
    for index in range(8):
        valid = index < successes
        yield builder.compact_attempt({
            "record_type": "attempt", "problem_id": uid, "attempt_idx": index,
            "num_attempts": 8, "model_id": "qwen3-8b", "question": question,
            "raw_output": f"proof {uid} {index}", "valid": valid,
            "verification": {
                "valid": valid, "status": "ok" if valid else "failed",
                "timed_out": False, "errors": 0 if valid else 1,
                "matches_expected_declaration": True, "sorries": [],
            },
        }, "fixture_evaluated.jsonl", index + 1)


def build(counts, mutate=None, validation=None, old=None):
    train = pa.Table.from_pylist([theorem(uid) for uid in counts])
    rows = [row for uid, successes in counts.items() for row in attempts(uid, successes)]
    if mutate:
        mutate(rows)
    val = pa.Table.from_pylist([theorem(uid) for uid in (validation or ["heldout"])])
    old_table = pa.Table.from_pylist([theorem(uid) for uid in (old or list(counts))])
    return builder.build_pools(train, val, old_table, rows)


def test_all_nine_success_counts_have_exhaustive_disjoint_pools():
    counts = {f"p{k}": k for k in range(9)}
    pools, meta, summary = build(counts)
    assert pools[builder.SPLITS[0]].column("uuid").to_pylist() == [f"p{k}" for k in range(1, 7)]
    assert pools[builder.SPLITS[1]].column("uuid").to_pylist() == ["p0"]
    assert pools[builder.SPLITS[2]].column("uuid").to_pylist() == ["p7", "p8"]
    assert len(pools) == 3
    assert sum(map(len, pools.values())) == len(counts)
    assert summary["success_histogram_complete"] == {k: 1 for k in range(9)}
    assert len(meta) == 9
    assert pools[builder.SPLITS[0]].to_pylist()[0] == theorem("p1")


@pytest.mark.parametrize("damage", ["missing", "null", "timeout", "mismatched_verdict", "bad_declaration", "sorry"])
def test_uncertain_outcomes_join_hard_with_diagnostics_preserved(damage):
    def mutate(rows):
        if damage == "missing":
            rows.pop()
        elif damage == "null":
            rows[0]["valid"] = rows[0]["verification_valid"] = None
        elif damage == "timeout":
            rows[0]["timed_out"] = True
        elif damage == "mismatched_verdict":
            rows[0]["verification_valid"] = False
        elif damage == "bad_declaration":
            rows[0]["matches_expected_declaration"] = False
        else:
            rows[0]["sorry_count"] = 1
    pools, meta, summary = build({"p": 1}, mutate)
    assert len(pools) == 3
    assert len(pools[builder.SPLITS[1]]) == 1
    assert len(pools[builder.SPLITS[0]]) == len(pools[builder.SPLITS[2]]) == 0
    row = meta.to_pylist()[0]
    assert row["success_fraction"] is None
    assert row["reason"]
    assert summary["hard_unresolved_rows"] == 1
    if damage == "missing":
        assert row["successes"] == 1
        assert row["any_success_observed"] is True
        assert row["reason"] == "missing_attempts"


def test_heldout_theorem_is_rejected_instead_of_entering_hard():
    with pytest.raises(ValueError, match="validation_overlap"):
        build({"p": 4}, validation=["p"])


def test_source_mismatch_is_rejected_instead_of_entering_hard():
    with pytest.raises(ValueError, match="source_theorem_mismatch"):
        build({"p": 1}, lambda rows: rows[0].update(question_code_hash="different-theorem"))


def test_duplicate_attempt_does_not_change_denominator():
    pools, meta, summary = build({"p": 3}, lambda rows: rows.append(dict(rows[0])))
    assert len(pools[builder.SPLITS[0]]) == 1
    assert summary["duplicate_attempts"] == 1
    assert meta.to_pylist()[0]["successes"] == 3
    assert meta.to_pylist()[0]["attempts"] == 8


def test_conflicting_duplicate_is_rejected():
    def mutate(rows):
        rows.append({**rows[0], "raw_output_hash": "different-generation"})
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        build({"p": 3}, mutate)


def test_attempts_from_different_models_are_never_pooled():
    with pytest.raises(ValueError, match="combine evaluation models"):
        build({"p": 3}, lambda rows: rows[0].update(model_id="different-model"))


def test_wrong_attempt_count_is_rejected():
    with pytest.raises(ValueError, match="eight indexed"):
        build({"p": 3}, lambda rows: rows[0].update(num_attempts=16))


def test_prompt_footer_changes_are_allowed_but_lean_indentation_is_preserved():
    q = theorem("p")["question"]
    assert builder.question_code_hash(q) == builder.question_code_hash(q + "Different instructions.")
    indented = q.replace("theorem", "  theorem")
    # Initial outer whitespace is stripped, internal proof indentation is retained.
    proof = "```lean4\ntheorem p : True := by\n  trivial\n```"
    assert builder.question_code_hash(proof) != builder.question_code_hash(proof.replace("  trivial", "trivial"))
    assert builder.question_code_hash(indented) == builder.question_code_hash(q)


def test_old_filtered_overlap_is_measured_by_uuid():
    _, _, summary = build({"p0": 0, "p1": 1, "p2": 2, "p8": 8}, old=["p0", "p1"])
    assert summary["old_filtered_breakdown"] == {builder.SPLITS[0]: 1, builder.SPLITS[1]: 1}
    assert summary["main_not_in_old_filtered"] == 1


def test_missing_compilation_payload_is_rejected():
    record = {"record_type": "attempt", "problem_id": "p", "model_id": "qwen3",
              "attempt_idx": 0, "num_attempts": 8, "question": theorem("p")["question"],
              "raw_output": "proof"}
    with pytest.raises(ValueError, match="Missing compilation"):
        builder.compact_attempt(record, "file_evaluated.jsonl", 1)


def test_extraction_checks_raw_hash_and_reuses_compact_cache(tmp_path, monkeypatch):
    record = {"record_type": "attempt", "problem_id": "p", "model_id": "qwen3-8b",
              "attempt_idx": 0, "num_attempts": 8, "question": theorem("p")["question"],
              "raw_output": "proof", "valid": False,
              "verification": {"valid": False, "status": "failed", "errors": 1}}
    payload = (json.dumps(record) + "\n").encode()
    raw = tmp_path / "source.jsonl"
    raw.write_bytes(payload)
    monkeypatch.setattr(builder, "hf_hub_download", lambda *args, **kwargs: str(raw))
    cache = tmp_path / "metadata"
    cache.mkdir()
    entry = {"path": "file_evaluated.jsonl", "size": len(payload),
             "lfs": {"oid": hashlib.sha256(payload).hexdigest()}}
    path, manifest = builder.extract_file("repo", "revision", entry, cache)
    assert manifest["rows"] == 1
    assert builder.pq.read_table(path).to_pylist()[0]["problem_id"] == "p"
    # Once cached, rebuilding needs neither raw proofs nor another download.
    raw.unlink()
    assert builder.extract_file("repo", "revision", entry, cache) == (path, manifest)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Cached metadata"):
        builder.extract_file("repo", "revision", entry, cache)


def test_wrong_download_digest_does_not_publish_metadata(tmp_path, monkeypatch):
    raw = tmp_path / "source.jsonl"
    raw.write_bytes(b"\n")
    monkeypatch.setattr(builder, "hf_hub_download", lambda *args, **kwargs: str(raw))
    entry = {"path": "file_evaluated.jsonl", "size": 1, "lfs": {"oid": "wrong"}}
    with pytest.raises(ValueError, match="Incomplete/changed"):
        builder.extract_file("repo", "revision", entry, tmp_path)
    assert not (tmp_path / "file_evaluated.jsonl.parquet").exists()


@pytest.mark.parametrize("successes,expected", [(0, builder.SPLITS[1]), (2, builder.SPLITS[0])])
def test_timeout_policy_is_explicit_and_does_not_erase_timeout_metadata(successes, expected):
    train = pa.Table.from_pylist([theorem("p")])
    val = pa.Table.from_pylist([theorem("heldout")])
    rows = list(attempts("p", successes))
    rows[-1].update(valid=None, verification_valid=None, status="exception",
                    error_kind="timeout", timed_out=True)
    pools, metadata, _ = builder.build_pools(train, val, train, rows, timeout_policy="unsuccessful")
    assert len(pools[expected]) == 1
    assert metadata.to_pylist()[0]["timeouts"] == 1
    assert metadata.to_pylist()[0]["success_fraction"] == successes / 8
    strict, strict_metadata, _ = builder.build_pools(train, val, train, rows, timeout_policy="exclude")
    assert len(strict[builder.SPLITS[1]]) == 1
    assert strict_metadata.to_pylist()[0]["timeouts"] == 1
    assert strict_metadata.to_pylist()[0]["success_fraction"] is None


@pytest.mark.parametrize("error_kind", ["infrastructure_error", "memory_limit"])
def test_infrastructure_is_unknown_even_when_timeouts_count_as_unsuccessful(error_kind):
    def mutate(rows):
        rows[-1].update(valid=None, verification_valid=None, status="exception", error_kind=error_kind)
    pools, metadata, _ = build({"p": 0}, mutate)
    assert len(pools[builder.SPLITS[1]]) == 1
    row = metadata.to_pylist()[0]
    assert row["unknown"] == 1
    assert row["reason"] == "unknown_compilation_verdict"
    assert row["success_fraction"] is None
