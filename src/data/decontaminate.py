"""Filter Lean training shards against the repository's miniF2F and ProofNet files.

    python src/data/decontaminate.py --input snapshot/data --output filtered --workers 8

Accepts a single Parquet/JSONL file or a directory of shards. The output directory
must be new. Only pass training data, never the benchmark files themselves.
The audit uses one-based benchmark lines (ProofNet names are not unique) and
zero-based row offsets within the original shards. No Hub writes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rapidfuzz import fuzz, process

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
EXCLUSIONS = Path(__file__).with_name("benchmark_exclusions.tsv")
FENCE = re.compile(r"```lean4?\s*(.*?)```", re.DOTALL)
DECL = re.compile(r"\b(?:theorem|lemma|def)\s+(«[^»]+»|[^\s:({\[]+)|\bexample(?=\s|:)")
DELIMITER = re.compile(r"[(){}\[\]]|:=")
COMMENT = re.compile(r"/-|--")
BLOCK = re.compile(r"/-|-/")
TOKEN = re.compile(r"[A-Za-z_α-ωΑ-Ω][\w'₀-₉]*|[0-9]+|:=|=>|->|<=|>=|!=|\S")
ALIASES = {
    "->": "→",
    "=>": "↦",
    ">=": "≥",
    "<=": "≤",
    "!=": "≠",
    "Nat": "ℕ",
    "Int": "ℤ",
    "Real": "ℝ",
    "Rat": "ℚ",
    "Complex": "ℂ",
}
QUESTION_FIELDS = (
    "question",
    "question_feedback",
    "source_question",
    "source_question_feedback",
)
FIELDS = (
    "uuid",
    "id",
    "data_source",
    "target_kind",
    "messages",
    "text",
    "formal_statement",
    "lean_code",
    *QUESTION_FIELDS,
)


def strip_comments(code: str) -> tuple[str, list[str]]:
    """Track nested Lean block comments, including '/-- ... --/' docstrings."""
    if "/-" not in code and "--" not in code:
        return code, []
    parts, comments = [], []
    start = pos = depth = 0
    while m := (BLOCK if depth else COMMENT).search(code, pos):
        pos = m.end()
        if not depth:
            parts.append(code[start : m.start()])
        if m[0] == "--":
            pos = code.find("\n", pos)
            if pos == -1:
                return " ".join(parts), comments
            start = pos
        elif m[0] == "/-":
            if not depth:
                start = pos
            depth += 1
        else:
            depth -= 1
            if not depth:
                comments.append(code[start : m.start()])
                start = pos
    if not depth:
        parts.append(code[start:])
    return " ".join(parts), comments


def declarations(code: str):
    """Yield names and types, stopping at the outer proof assignment."""
    for match in DECL.finditer(code):
        # Ignore binder defaults and assignments in nested expressions.
        start = match.end()
        depth = 0
        end = len(code)
        for item in DELIMITER.finditer(code, start):
            if item[0] == ":=":
                if depth == 0:
                    end = item.start()
                    break
            elif item[0] in "({[":
                depth += 1
            else:
                depth = max(0, depth - 1)
        tail = code[start:end]
        if ":" in tail:
            yield match[1] or "", tail


def signature(statement: str) -> tuple[str, ...]:
    """Normalize names of bound variables, binder grouping and notation."""
    tokens = [ALIASES.get(t, t) for t in TOKEN.findall(statement)]
    rename, out = {}, []
    i = 0
    while i < len(tokens) and tokens[i] in ("(", "{", "["):
        start = i + 1
        i = start
        depth = 1
        while i < len(tokens) and depth:
            if tokens[i] in ("(", "{", "["):
                depth += 1
            elif tokens[i] in (")", "}", "]"):
                depth -= 1
            i += 1
        if depth:
            return tuple(tokens)
        binder = tokens[start : i - 1]
        if ":" not in binder:
            out.extend(rename.get(t, t) for t in tokens[start - 1 : i])
            continue
        colon = binder.index(":")
        ty = [rename.get(t, t) for t in binder[colon + 1 :]]
        for name in binder[:colon]:
            rename[name] = f"@{len(rename)}"
            out.extend(("(", ":", *ty, ")"))
    out.extend(rename.get(t, t) for t in tokens[i:])
    return tuple(out)


def informal(text: str) -> str:
    text = text.lower().replace(r"\left", "").replace(r"\right", "")
    return re.sub(r"[\s\\{}$]", "", text.strip(" /-\n\t"))


def compact(tokens):
    # Ignore redundant parentheses, coercions and notation differences. Formal
    # similarity is computed over tokens so long identifiers don't dominate.
    return tuple(
        "∈" if t == "in" else t for t in tokens if t not in {"(", ")", "↑", ":"}
    )


def outer_tokens(tokens):
    """Yield tokens outside parentheses, including each closing delimiter."""
    depth = 0
    for i, token in enumerate(tokens):
        if token in ("(", "{", "["):
            depth += 1
        elif token in (")", "}", "]"):
            depth -= 1
        if depth == 0:
            yield i, token


def ungroup(tokens):
    while (
        tokens[:1] == ("(",)
        and tokens[-1] == ")"
        and next(outer_tokens(tokens), None) == (len(tokens) - 1, ")")
    ):
        tokens = tokens[1:-1]
    return tokens


def clauses(tokens, separators):
    tokens = ungroup(tokens)
    start = 0
    for i, token in outer_tokens(tokens):
        if token in separators:
            yield ungroup(tokens[start:i])
            start = i + 1
    yield ungroup(tokens[start:])


def predicate(tokens):
    # Normalize simple comparisons without discarding any constants or
    # parentheses inside arithmetic expressions.
    if "in" in tokens:
        tokens = tuple("∈" if t == "in" else t for t in tokens)
    if any(t in {"∀", "∃", "→", "∧", "∨", "↔"} for t in tokens):
        return tokens
    ops = [
        (i, t) for i, t in outer_tokens(tokens) if t in {"<", ">", "≤", "≥", "=", "≠"}
    ]
    if len(ops) != 1:
        return tokens
    i, op = ops[0]
    left, right = ungroup(tokens[:i]), ungroup(tokens[i + 1 :])
    if op in (">", "≥"):
        return right + ("<" if op == ">" else "≤",) + left
    return left + (op,) + right


def context_and_goal(sig):
    # signature() emits one (: type) group per binder.
    context = []
    start = 0
    for i, token in outer_tokens(sig):
        if token == ":":
            return context, ungroup(sig[i + 1 :])
        if token not in (")", "}", "]"):
            break
        binder = sig[start : i + 1]
        if binder[:2] == ("(", ":"):
            context.extend(predicate(c) for c in clauses(binder[2:-1], {"∧"}))
        else:
            context.append(binder)
        start = i + 1
    return (), ()


def numerals(tokens):
    return tuple(sorted(t for t in tokens if t.isdecimal()))


def digest_type(sig):
    return hashlib.sha256(" ".join(sig).encode()).hexdigest()


def problem_id(uid: str) -> str:
    if uid.startswith("april-feedback-"):
        return re.split(r"-repair-|-normal$", uid, maxsplit=1)[0]
    return re.split(r"_repair_\d+|::(?:attempt|repair|oversample)::", uid, maxsplit=1)[
        0
    ]


class BenchmarkFilter:
    def __init__(self, benchmarks=BENCHMARKS, exclusions=EXCLUSIONS):
        self.formal = defaultdict(set)
        self.names = defaultdict(set)
        self.informal = defaultdict(set)
        self.ids = defaultdict(set)
        self.aliases = {}
        self.types_by_number = defaultdict(dict)
        self.text_by_number = defaultdict(dict)
        self.prefixes = defaultdict(list)
        self.goals = defaultdict(list)
        targets = {}
        for path in sorted(benchmarks.glob("*.jsonl")):
            for line, raw in enumerate(path.read_text().splitlines(), 1):
                row = json.loads(raw)
                ref = f"{path.stem}:{row['split']}:{line}"
                targets[path.stem, line] = ref
                self.names[row["name"]].add(ref)
                code, _ = strip_comments(row["formal_statement"])
                [(name, statement)] = declarations(code)
                if name != row["name"]:
                    raise ValueError(f"Benchmark declaration mismatch at {ref}")
                sig = signature(statement)
                self.formal[sig].add(ref)
                key = compact(sig)
                self.types_by_number[numerals(key)][ref] = key
                if len(key) >= 10:
                    self.prefixes[key[:8]].append((key, ref))
                    context, goal = context_and_goal(sig)
                    if goal:
                        self.goals[predicate(goal)].append((context, ref))
                text = informal(row.get("informal_prefix", ""))
                if len(text) >= 32:
                    self.informal[text].add(ref)
                    self.text_by_number[numerals(re.findall(r"[0-9]+", text))][ref] = (
                        text
                    )
        if not targets:
            raise ValueError(f"No benchmarks found in {benchmarks}")
        if exclusions:
            with exclusions.open() as f:
                for entry in csv.DictReader(f, delimiter="\t"):
                    ref = targets[entry["benchmark"], int(entry["line"])]
                    self.ids[problem_id(entry["uuid"])].add((entry["reason"], ref))
                    if (alias := entry.get("signature")) and alias != "-":
                        self.aliases[alias] = ref

    @lru_cache(maxsize=32768)
    def match_type(self, sig):
        hits = {("statement", ref) for ref in self.formal.get(sig, ())}
        if ref := self.aliases.get(digest_type(sig)):
            hits.add(("alias", ref))
        key = compact(sig)
        for prefix, ref in self.prefixes.get(key[:8], ()):
            if key[: len(prefix)] == prefix and key[len(prefix) : len(prefix) + 1] in (
                ("∧",),
                ("↔",),
            ):
                hits.add(("extra_clause", ref))
        # Extra assumptions and sibling clauses can introduce new numerals.
        # Require the entire goal and each original premise in binder order.
        if len(key) >= 10 and sig not in self.formal:
            context, goal = context_and_goal(sig)
            candidates = [goal]
            if ("∧" in goal or "↔" in goal) and not any(
                token == "→" for _, token in outer_tokens(goal)
            ):
                candidates.extend(clauses(goal, {"∧", "↔"}))
            for claim in candidates:
                for required, ref in self.goals.get(predicate(claim), ()):
                    remaining = iter(context)
                    if all(premise in remaining for premise in required):
                        hits.add(("extended_statement", ref))
        if len(key) >= 6:
            numbers = numerals(key)
            choices = self.types_by_number.get(numbers)
            if choices:
                # Require matching constants, and higher similarity on short
                # or number-free statements. Catch reordered terms as well.
                cutoff = 85 if len(key) >= 12 and numbers else 93
                for other, score, ref in process.extract_iter(
                    key, choices, scorer=fuzz.ratio, score_cutoff=cutoff
                ):
                    if score >= 93 or fuzz.ratio(sorted(key), sorted(other)) >= 94:
                        if ref not in self.formal.get(sig, ()):
                            hits.add(("near_statement", ref))
        return hits

    @lru_cache(maxsize=4096)
    def match(self, source: str):
        code, comments = strip_comments(source)
        hits = set()
        for name, statement in declarations(code):
            hits.update(("name", ref) for ref in self.names.get(name, ()))
            hits.update(self.match_type(signature(statement)))
        for comment in comments:
            if len(comment) >= 32:
                text = informal(comment)
                hits.update(("informal", ref) for ref in self.informal.get(text, ()))
                if 45 <= len(text) <= 4096:
                    numbers = numerals(re.findall(r"[0-9]+", text))
                    choices = self.text_by_number.get(numbers)
                    if choices:
                        for other, _, ref in process.extract_iter(
                            text, choices, scorer=fuzz.ratio, score_cutoff=91
                        ):
                            if other != text:
                                hits.add(("near_informal", ref))
        return hits

    def check(self, row: dict):
        uid = problem_id(str(row.get("uuid") or row.get("id") or ""))
        hits = set(self.ids.get(uid, ()))
        # Bare Goedel IDs in this proof component are reused across unrelated
        # prompts. Scope this rule to annotated proofs, never to RL prompts.
        if (
            row.get("target_kind") == "full_annotated_proof"
            and row.get("data_source")
            in {"Goedel-LM/RL_dataset_V2", "etiennebamas/rl-self-distill"}
            and re.fullmatch(r"Goedel-LM/RL_dataset_V2=\d+", row.get("uuid") or "")
        ):
            hits.add(("benchmark_component", "mixed"))
        sources = set()
        if messages := row.get("messages"):
            for message in messages:
                if message.get("role") == "user":
                    sources.update(
                        FENCE.findall(message["content"]) or [message["content"]]
                    )
        for key in QUESTION_FIELDS:
            if text := row.get(key):
                # The first block specifies the original theorem even in repair histories.
                block = FENCE.search(text)
                sources.add(block[1] if block else text)
        for key in ("text", "formal_statement", "lean_code"):
            if text := row.get(key):
                sources.add(text)
        for source in sources:
            hits.update(self.match(source))
        return uid, sorted(hits)


def rows(path: Path):
    if path.suffix == ".jsonl":
        with path.open() as f:
            for line in f:
                yield json.loads(line)
    else:
        pf = pq.ParquetFile(path)
        columns = [c for c in FIELDS if c in pf.schema_arrow.names]
        if not set(columns) - {"uuid", "id", "data_source", "target_kind"}:
            raise ValueError(f"No Lean text or question column in {path}")
        for batch in pf.iter_batches(
            columns=columns, batch_size=2048, use_threads=False
        ):
            yield from batch.to_pylist()


def scan(path: Path):
    dropped = {}
    count = 0
    for i, row in enumerate(rows(path)):
        uid, hits = FILTER.check(row)
        if hits:
            dropped[i] = (uid, hits)
        count += 1
    return count, dropped


def init_worker(benchmarks, exclusions):
    global FILTER
    FILTER = BenchmarkFilter(benchmarks, exclusions)


def write_shard(task):
    path, output, dropped = task
    output.parent.mkdir(parents=True, exist_ok=True)
    if not dropped:
        shutil.copyfile(path, output)
    elif path.suffix == ".jsonl":
        with path.open("rb") as src, output.open("wb") as dst:
            for i, line in enumerate(src):
                if i not in dropped:
                    dst.write(line)
    else:
        pf = pq.ParquetFile(path)
        offset = 0
        with pq.ParquetWriter(output, pf.schema_arrow, compression="zstd") as writer:
            for batch in pf.iter_batches(batch_size=4096, use_threads=False):
                keep = pa.array([offset + j not in dropped for j in range(len(batch))])
                writer.write_batch(batch.filter(keep))
                offset += len(batch)
        if pq.ParquetFile(output).metadata.num_rows != offset - len(dropped):
            raise ValueError(f"Unexpected row count for {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--keep-split",
        action="append",
        default=[],
        help="Copy an evaluation split unchanged, e.g. --keep-split validation",
    )
    parser.add_argument("--benchmarks", type=Path, default=BENCHMARKS)
    parser.add_argument("--exclusions", type=Path, default=EXCLUSIONS)
    args = parser.parse_args()
    root = args.input
    if root.is_file():
        paths = [root]
        root = root.parent
    else:
        paths = sorted(p for p in root.rglob("*") if p.suffix in {".parquet", ".jsonl"})
    if not paths or any(p.suffix not in {".parquet", ".jsonl"} for p in paths):
        parser.error("No data files found")
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True)
    paths.sort(key=lambda p: -p.stat().st_size)
    keep = {p for p in paths if p.stem.split("-")[0] in args.keep_split}
    with ProcessPoolExecutor(
        args.workers,
        initializer=init_worker,
        initargs=(args.benchmarks, args.exclusions),
    ) as pool:
        scans = pool.map(scan, [p for p in paths if p not in keep])
        jobs, summary = [], {}
        with (args.output / "exclusions.jsonl").open("w") as audit:
            for path in paths:
                if path in keep:
                    n = (
                        pq.ParquetFile(path).metadata.num_rows
                        if path.suffix == ".parquet"
                        else sum(1 for _ in rows(path))
                    )
                    dropped = {}
                else:
                    n, dropped = next(scans)
                name = str(path.relative_to(root))
                summary[name] = {"rows": n, "removed": len(dropped)}
                for i, (uid, hits) in dropped.items():
                    print(
                        json.dumps(dict(file=name, row=i, id=uid, matches=hits)),
                        file=audit,
                    )
                jobs.append((path, args.output / "filtered" / name, set(dropped)))
        list(pool.map(write_shard, jobs))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Removed {sum(info['removed'] for info in summary.values()):,} of {sum(info['rows'] for info in summary.values()):,} rows."
    )


if __name__ == "__main__":
    main()
