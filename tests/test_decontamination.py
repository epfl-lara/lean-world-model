import csv
import json
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data import decontaminate as dc
from src.data import goedel_splits as goedel


@pytest.fixture(scope="module")
def index():
    return dc.BenchmarkFilter()


def test_benchmark_coverage(index):
    assert sum(map(len, index.formal.values())) == 859
    for path in dc.BENCHMARKS.glob("*.jsonl"):
        for i, row in enumerate(map(json.loads, path.read_text().splitlines()), 1):
            ref = f"{path.stem}:{row['split']}:{i}"
            assert ("statement", ref) in index.check(row)[1]


def test_exclusion_list(index):
    with dc.EXCLUSIONS.open() as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    covered, followup = set(), set()
    for row in rows:
        uid = row["uuid"]
        assert index.check({"uuid": uid})[1]
        if row["reason"] not in ("issue_computed", "variant"):
            covered.add((row["benchmark"], int(row["line"])))
        if row["reason"] == "followup":
            followup.add((row["benchmark"], int(row["line"])))
    assert sum(b == "minif2f" for b, _ in followup) == 47
    assert sum(b == "proofnet" for b, _ in followup) == 10
    assert sum(b == "minif2f" for b, _ in covered) == 158
    assert sum(b == "proofnet" for b, _ in covered) == 26
    assert ("minif2f", 302) in covered


ALIAS = """theorem renamed {u : Int} {v : ℤ} (ha : 0 < v)
    (hb : v < u) (hc : u+v+u*v=80) : u = 26"""
CLEAN = ALIAS.replace("26", "27")


@pytest.mark.parametrize(
    "column", dc.QUESTION_FIELDS + ("lean_code", "text", "formal_statement")
)
def test_renamed_binders_and_comments(index, column):
    text = "/- ignore /- nested -/ block --/\n" + ALIAS + " := by sorry"
    assert ("statement", "minif2f:valid:2") in index.check({column: text})[1]
    assert not index.check({column: CLEAN + " := by sorry"})[1]


def test_extra_clause_and_repair_context(index):
    prompt = f"```lean4\n{ALIAS} ∧ v = 2 := by sorry\n```\n```lean4\n{CLEAN}\n```"
    assert ("extra_clause", "minif2f:valid:2") in index.check({"question": prompt})[1]


def test_extended_statement_without_exclusions():
    index = dc.BenchmarkFilter(exclusions=None)
    decl = """theorem renamed {a b : ℤ} (h : a > 0 ∧ b > 0)
        (h' : a > b) (h'' : a + b + a * b = 80) : """
    for goal in ("a = 26", "√3 ≠ 4 ∧ (a = 26)", "a = 26 ↔ √3 ≠ 4"):
        assert ("extended_statement", "minif2f:valid:2") in index.match(decl + goal)
    assert not index.match(decl + "a = 27")
    assert not index.match(decl.replace("80", "81") + "a = 26")
    assert not index.match(decl + "a = 26 ∧ b = 2 → True")
    assert not index.match(decl.replace("a + b + a", "(a + b + a)") + "a = 26")


def test_followup_alias_and_repair(index):
    code = "theorem renamed (m : ℕ) (hm : 2 ≤ m) : Nat.Prime (2 ^ m - 1) → Nat.Prime m"
    assert ("alias", "minif2f:test:330") in index.match(code)
    code = "theorem renamed {x : ℤ} {q : ℕ} (hq : Nat.Prime q) : x ^ q ≡ x [ZMOD q]"
    assert ("alias", "proofnet:test:222") in index.match(code)
    uid = "Goedel-LM/SFT_dataset_v2=2849::repair::7"
    assert ("followup", "minif2f:valid:13") in index.check({"uuid": uid})[1]


def test_mixed_proof_components_do_not_blacklist_rl_ids(index):
    row = dict(uuid=f"{goedel.REPO}=123", data_source=goedel.REPO, question=CLEAN)
    assert not index.check(row)[1]
    row["target_kind"] = "full_annotated_proof"
    assert ("benchmark_component", "mixed") in index.check(row)[1]
    row["uuid"] += "::attempt::2::123"
    assert not index.check(row)[1]


def test_filter_preserves_order_repeats_schema_and_holdouts(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    out = tmp_path / "out"
    table = pa.table({"question": [CLEAN, ALIAS, CLEAN], "answer": [None, "b", "c"]})
    table = table.replace_schema_metadata({"foo": "bar"})
    train = "train-00000-of-00001.parquet"
    heldout = "validation-00000-of-00001.parquet"
    for name in [train, heldout]:
        pq.write_table(table, source / name)
    lines = [json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in [ALIAS, CLEAN]]
    (source / "cpt.jsonl").write_text("".join(lines))
    subprocess.run(
        [
            sys.executable,
            str(Path(dc.__file__)),
            "--input",
            str(source),
            "--output",
            str(out),
            "--keep-split",
            "validation",
        ],
        check=True,
    )
    filtered = out / "filtered"
    assert pq.read_table(filtered / train).equals(
        table.take([0, 2]), check_metadata=True
    )
    assert (filtered / heldout).read_bytes() == (source / heldout).read_bytes()
    assert (filtered / "cpt.jsonl").read_text() == lines[1]
    assert len((out / "exclusions.jsonl").read_text().splitlines()) == 2


def test_goedel_partition():
    splits = goedel.indices()
    train = set(splits["train"])
    groups = [splits[f"train_{key}_qwen3_8b"] for key in ("filtered", "easy", "hard")]
    assert sorted(i for pool in groups for i in pool) == sorted(train)
    assert set(splits["train_filtered"]) <= train
    assert set(splits["train_mixed"]) <= train
    assert train.isdisjoint(splits["validation"])
    assert set(splits["self_distillation"]).isdisjoint(
        train.union(splits["validation"])
    )
    assert all(
        len(ids) == len(set(ids)) and 0 <= min(ids) <= max(ids) < 98632
        for ids in splits.values()
    )


def test_goedel_prompts_are_indexed_and_pinned(monkeypatch):
    monkeypatch.setattr(goedel, "indices", lambda: {"train": [1]})
    monkeypatch.setattr(
        goedel, "source", lambda: ["unused", f"Task\n```lean4\n{CLEAN}\n```"]
    )
    [row] = goedel.load_split("train").to_pylist()
    assert row["uuid"] == f"{goedel.REPO}=1"
    assert row["question"].endswith(goedel.instruction_for() + "\n")
    assert row["question_feedback"].endswith(goedel.instruction_for(True) + "\n")
    with pytest.raises(ValueError, match="revision|indices"):
        goedel.load_split("train", "other")


def test_goedel_messages(index):
    messages = [{"role": "user", "content": f"```lean4\n{ALIAS} := by sorry```"}]
    assert ("statement", "minif2f:valid:2") in index.check({"messages": messages})[1]
