#!/usr/bin/env python3
"""Verify saved prover responses, including every internal attempt and its feedback.

No inference/GPU is needed. The ordinary verifier supplies proof verdicts; its Lean
commands additionally request tactic traces, used by the existing feedback renderer.

Input: raw outputs JSON of evaluate_prover_model_run.py, run with --raw_outputs so that
the internal attempts of each response can be recovered (without the response text,
only the saved final candidate is evaluated). Output, per input file, in
<output-dir>/<input file name without .json>/: manifest.json (input hash, settings and
code hashes, which --resume requires unchanged), details.jsonl (one problem per line,
with every attempt, its predicted and Lean blocks, Lean messages and verdict),
summary.json (statistics "overall" and per split in "by_split") and report.md;
<output-dir>/comparison.csv has one row per input file.

Attempts. Every Lean code block that a response opens is an attempt, including blocks
left unfinished (never closed, or cut off by a new ```lean4 fence); the final candidate
is the saved lean_code (the last complete block), as in the ordinary evaluation. Every
attempt is checked with the verifier's acceptance policy: "valid" is True if it is
accepted, False if it is rejected, and None (unresolved) if the check timed out or
failed.

Feedback reference. A feedback block is a complete /- <feedback> ... </feedback> -/
comment (tags matched regardless of case and surrounding whitespace). The reference of
an attempt is the attempt with its predicted blocks removed, compiled by Lean and
annotated with Lean's states and messages in the training format, stopping at the first
error. Both sides get the same benchmark header, so the header does not shift anchors.

Metrics. Each attempt is one program; F(G, P) = 2 |G & P| / (|G| + |P|) is the multiset
F1 between reference items G and predicted items P, and 1 if both are empty.
- block_f1: F over block contents, with whitespace runs collapsed to one space.
- anchored_block_f1 (position-anchored F1): F over (anchor, content) pairs, where the
  anchor is the number of nonempty code lines before the block, counted with earlier
  feedback blocks removed.
- token_f1: F over the tokens of all block contents pooled, split by \\w+|[^\\w\\s].
  The three scores are averaged over programs, each with equal weight, for all, valid
  and invalid programs (feedback.<scope>.by_validity.{all,valid,invalid}, where <scope>
  is all_attempts, completed_attempts, unfinished_attempts, initial_attempts,
  repair_attempts or final_selected).
- Error presence (feedback.<scope>.error_prediction): an attempt is a reference positive
  if Lean reports an error for it and a predicted positive if one of its predicted
  blocks matches --\\s*type\\s*:\\s*error\\b (any case); precision, recall, accuracy and
  F1 over all labeled attempts. error_prediction_annotation_tags uses the error entries
  of Lean's annotation as the reference instead.
- Repair: a response repairs if it has at least two attempts, counting an unfinished
  one (repair_started); attempts per response counts unfinished attempts as well. A
  problem is solved only through repair if a later complete attempt is accepted while
  every first attempt of its responses has a known invalid verdict (and every response
  has its raw text); problems that fail only this last condition are counted separately
  (questions_with_uncertain_repair_only_status).

Exclusions. Attempts rejected by the verifier's prechecks (sorry, admit, axiom, constant,
opaque, unsafe, too long, no declaration, wrong imports) are not compiled, so they have
no reference: they are excluded from the feedback and error-presence metrics
(feedback_status "precheck_failed", listed under "exclusions"), as are unresolved and
empty attempts. They still count as invalid ("valid" False) in the proof and repair
statistics, including the condition that every first attempt is known to be invalid.
An attempt that compiles but whose declaration does not match the benchmark statement
(status "wrong_declaration") is scored and counts as invalid; its error-presence label
still comes from Lean's messages. An attempt whose Lean output cannot be annotated
(feedback_status "annotation_failed") has no F1 scores but keeps its error-presence
label.

Paper tables, from summary.json["overall"] (rates are fractions; the paper reports
percentages):
- Table 4 (predicted feedback and repair): Val. and Inv. =
  feedback.all_attempts.by_validity.valid.block_f1 and ...invalid.block_f1; Rec. =
  feedback.all_attempts.error_prediction.recall. Rep. and Only come from the separate
  run with eight samples per problem: Rep. = repair.repair_started_rate and Only =
  repair.repair_only_share_of_any_solved_questions, that is
  repair.questions_solved_only_after_repair over
  repair.questions_solved_by_any_completed_attempt. This denominator can exceed
  regular.questions_solved (problems with an accepted final candidate) when a response
  keeps writing after an accepted attempt.
- Table 16 (feedback accuracy): feedback.all_attempts.by_validity.{all,valid,invalid}
  .{block_f1, anchored_block_f1, token_f1} for Block, Position and Token.
- Table 17 (error presence): feedback.all_attempts.error_prediction.{precision, recall,
  accuracy, f1}.
- Table 18 (repair, eight samples per problem): Repair = repair.repair_started_rate,
  Attempts = repair.mean_attempts_started_all_responses, Only repair as in Table 4.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from statistics import mean

from lean_interact import LeanREPLConfig, LeanServerPool, TempRequireProject
from lean_interact.interface import LeanError

import evaluate_prover_lean_verifier as verifier
from data.annotate_lean_feedback import _build_annotated_lean
from training.grpo.lean_code_utils import _LEAN_FENCE_OPEN_RE, _LEAN_FENCE_RE
from training.grpo.lean_feedback_quality import (
    FEEDBACK_BLOCK_RE,
    feedback_entries,
    feedback_quality,
)
from utils.feedback_utils import remove_feedback_and_state_blocks
from utils.lean_cache_utils import ensure_max_heartbeats, split_lean_context_and_declaration

SCHEMA_VERSION = 1
ERROR_RE = re.compile(r"--\s*type\s*:\s*error\b", re.IGNORECASE)
SCORE_KEYS = ("block_f1", "anchored_block_f1", "token_f1")


def ratio(n: float, d: float) -> float | None:
    return n / d if d else None


def average(values: list) -> float | None:
    return mean(values) if values else None


def extract_attempts(text: str) -> list[dict]:
    """Use the training scanner's fence rules, retaining abandoned/truncated drafts."""
    attempts = []
    pos = 0
    while (opener := _LEAN_FENCE_OPEN_RE.search(text, pos)) is not None:
        closer = _LEAN_FENCE_RE.search(text, opener.end())
        end = closer.start() if closer else len(text)
        closed = closer is not None and _LEAN_FENCE_OPEN_RE.match(text, end) is None
        attempts.append({
            "attempt_index": len(attempts),
            "closed": closed,
            "source": "raw_text",
            "body_start": opener.end(),
            "body_end": end,
            "code": text[opener.end():end].strip(),
        })
        if closer is None:
            break
        pos = closer.end() if closed else closer.start()
    return attempts


def blocks_with_text(code: str) -> list[dict]:
    return [
        {**entry, "text": match.group(0)}
        for entry, match in zip(feedback_entries(code), FEEDBACK_BLOCK_RE.finditer(code))
    ]


def has_error_tag(blocks: list[dict]) -> bool:
    return any(ERROR_RE.search(block["content"]) for block in blocks)


def command_source(problem: dict, code: str, max_heartbeats: int) -> str:
    """Same source construction as verify_problem_candidates; also works with annotations."""
    context, theorem, _ = split_lean_context_and_declaration(code.strip())
    merged = verifier.merge_headers(verifier.resolve_problem_header(problem), context)
    return ensure_max_heartbeats(f"{merged}\n{theorem}", max_heartbeats)


class FeedbackPool:
    """Per-problem adapter; reuse the ordinary verifier without compiling twice.

    Only candidate batch commands need tactic traces. Statement elaboration uses
    run() unchanged. Capture results by exact command, including sequential fallback.
    The verifier still evicts each one-shot environment from the shared replay cache.
    """

    def __init__(self, pool):
        self.pool = pool
        self.session_cache = pool.session_cache
        self.candidate_sources: set[str] = set()
        self.captures: dict[str, tuple[str | None, list[dict], str | None]] = {}

    def capture(self, command, response):
        if isinstance(response, (Exception, LeanError)):
            return
        messages = [
            {"severity": str(m.severity), "data": str(m.data)}
            for m in (getattr(response, "messages", None) or [])
        ]
        try:
            annotated = _build_annotated_lean(command.cmd, response)
            self.captures[command.cmd] = (annotated, messages, None)
        except Exception as exc:
            self.captures[command.cmd] = (None, messages, f"{type(exc).__name__}: {exc}")

    def run(self, command, timeout):
        if command.cmd not in self.candidate_sources:
            return self.pool.run(command, timeout=timeout)
        traced = command.model_copy(update={"all_tactics": True})
        response = self.pool.run(traced, timeout=timeout)
        self.capture(traced, response)
        return response

    def run_batch(self, commands, timeout_per_cmd, show_progress=False):
        self.candidate_sources.update(command.cmd for command in commands)
        traced = [command.model_copy(update={"all_tactics": True}) for command in commands]
        responses = self.pool.run_batch(
            traced, timeout_per_cmd=timeout_per_cmd, show_progress=show_progress
        )
        if len(responses) != len(traced):
            raise RuntimeError("Lean returned the wrong number of candidate results")
        for command, response in zip(traced, responses):
            self.capture(command, response)
        return responses


def prepare_responses(problem: dict) -> tuple[list[dict], list[dict]]:
    responses, candidates = [], []
    outputs = problem.get("outputs", [])
    if not isinstance(outputs, list) or any(not isinstance(o, dict) for o in outputs):
        raise ValueError(f"{problem.get('name')}: outputs must be a list of objects")
    for response_index, output in enumerate(outputs):
        raw_available = isinstance(output.get("raw_text"), str)
        attempts = extract_attempts(output["raw_text"]) if raw_available else []
        saved = output.get("lean_code")
        saved = saved.strip() if isinstance(saved, str) and saved.strip() else None
        if not raw_available and saved is not None:
            attempts = [{"attempt_index": 0, "closed": True,
                         "source": "lean_code_only", "code": saved}]
        selected = None
        for attempt in attempts:
            if saved is not None and attempt["closed"] and attempt["code"] == saved:
                selected = attempt  # last identical occurrence, not the first
        # Preserve regular evaluation exactly, including historical parser differences.
        selected_only = None
        if saved is not None and selected is None:
            selected_only = {"attempt_index": None, "closed": True,
                             "source": "saved_selection", "code": saved}
            selected = selected_only
        for candidate in attempts + ([selected_only] if selected_only else []):
            candidate.update({
                "valid": None, "status": "not_evaluated", "error_kind": None,
                "feedback_status": "not_evaluated", "scores": None,
                "predicted_blocks": blocks_with_text(candidate["code"]),
                "actual_blocks": None, "actual_has_error": None,
                "annotated_has_error": None,
            })
            candidate["predicted_has_error"] = has_error_tag(candidate["predicted_blocks"])
            if candidate["code"]:
                candidate["candidate_index"] = len(candidates)
                candidates.append(candidate)
            else:
                candidate.update(status="empty_attempt", feedback_status="empty_attempt")
        responses.append({
            "response_index": response_index, "sample_id": output.get("sample_id"),
            "raw_text_available": raw_available,
            "generated_token_count": verifier.generated_token_count(output),
            "attempts_started": len(attempts),
            "attempts_completed": sum(a["closed"] for a in attempts),
            "repair_started": len(attempts) >= 2,
            "repair_completed": sum(a["closed"] for a in attempts) >= 2,
            "attempts": attempts, "selected_attempt_index": selected["attempt_index"] if selected else None,
            "selected": selected,
        })
    return responses, candidates


def evaluate_problem(problem: dict, position: int, pool, args) -> dict:
    responses, candidates = prepare_responses(problem)
    if not args.structure_only and candidates:
        capture = FeedbackPool(pool)
        synthetic = {**problem, "outputs": [
            {"sample_id": i, "lean_code": a["code"]} for i, a in enumerate(candidates)
        ]}
        checked = verifier.verify_problem_candidates(
            synthetic, capture, max_attempts=len(candidates), batch_size=args.batch_size,
            timeout_per_cmd=args.timeout_per_cmd, candidate_header_mode=args.candidate_header_mode,
            max_heartbeats=args.max_heartbeats, max_verify_chars=args.max_verify_chars,
        )
        for diagnostic in checked["candidate_results"]:
            attempt = candidates[diagnostic["candidate_index"]]
            attempt.update({k: v for k, v in diagnostic.items() if k != "sample_id"})
            attempt["feedback_status"] = diagnostic["status"]
            source = command_source(
                problem, remove_feedback_and_state_blocks(attempt["code"]).strip(), args.max_heartbeats
            )
            captured = capture.captures.get(source)
            # A policy rejection or infrastructure failure has no compiler ground truth.
            if captured is None or diagnostic["status"] in {"precheck_failed", "not_run", "exception"}:
                continue
            annotated, messages, annotation_error = captured
            attempt["messages"] = messages
            attempt["actual_has_error"] = any(m["severity"] == "error" for m in messages)
            if annotated is None:
                attempt.update(feedback_status="annotation_failed", annotation_error=annotation_error)
                continue
            # Add the SAME authoritative context on both sides. Its extra imports/options
            # must not shift gold anchors relative to the model's blocks.
            predicted = command_source(problem, attempt["code"], args.max_heartbeats)
            attempt["predicted_blocks"] = blocks_with_text(predicted)
            attempt["actual_blocks"] = blocks_with_text(annotated)
            attempt["actual_annotated_code"] = annotated
            attempt["annotated_has_error"] = has_error_tag(attempt["actual_blocks"])
            attempt["scores"] = feedback_quality(predicted, annotated)
            attempt["feedback_status"] = "scored"
    return {
        "problem_position": position, "index": problem.get("index", position),
        "name": problem.get("name"),
        "split": problem.get("split", (problem.get("raw_example") or {}).get("split")),
        "responses": responses,
    }


def compact_problem(problem: dict) -> dict:
    """Keep only statistics in RAM; the JSONL on disk contains the full evidence."""
    def compact_attempt(a):
        if a is None:
            return None
        return {k: v for k, v in a.items() if k not in {
            "code", "predicted_blocks", "actual_blocks", "actual_annotated_code", "messages"
        }}
    return {**problem, "responses": [
        {**r, "attempts": [compact_attempt(a) for a in r["attempts"]],
         "selected": compact_attempt(r["selected"])} for r in problem["responses"]
    ]}


def confusion(attempts: list[dict], label: str) -> dict:
    scored = [a for a in attempts if isinstance(a.get(label), bool)]
    tp = sum(a[label] and a["predicted_has_error"] for a in scored)
    fp = sum(not a[label] and a["predicted_has_error"] for a in scored)
    fn = sum(a[label] and not a["predicted_has_error"] for a in scored)
    tn = len(scored) - tp - fp - fn
    return {"scored": len(scored), "unscored": len(attempts) - len(scored),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": ratio(tp + tn, len(scored)), "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn)}


def feedback_summary(attempts: list[dict]) -> dict:
    scored = [a for a in attempts if a["scores"] is not None]
    groups = {}
    for label, rows in (
        ("all", scored), ("valid", [a for a in scored if a["valid"] is True]),
        ("invalid", [a for a in scored if a["valid"] is False]),
    ):
        groups[label] = {
            "count": len(rows), "fraction_of_scored": ratio(len(rows), len(scored)),
            **{k: average([a["scores"][k] for a in rows]) for k in SCORE_KEYS},
            "predicted_blocks": sum(a["scores"]["predicted_blocks"] for a in rows),
            "actual_blocks": sum(a["scores"]["gold_blocks"] for a in rows),
        }
    return {
        "total_attempts": len(attempts), "scored": len(scored),
        "unscored": len(attempts) - len(scored),
        "exclusions": dict(Counter(a["feedback_status"] for a in attempts if a["scores"] is None)),
        "by_validity": groups,
        "error_prediction": confusion(attempts, "actual_has_error"),
        "error_prediction_annotation_tags": confusion(attempts, "annotated_has_error"),
        "compiler_error_missing_from_annotation": sum(
            a.get("actual_has_error") is True and a.get("annotated_has_error") is False for a in scored
        ),
    }


def first_success(response: dict) -> int | None:
    return next((i for i, a in enumerate(response["attempts"]) if a["closed"] and a["valid"] is True), None)


def pass_at_k(n: int, c: int, k: int) -> float | None:
    if n < k:
        return None
    failure = 1.0
    for j in range(k):
        failure *= max(0, n - c - j) / (n - j)
    return 1.0 - failure


def summarize(problems: list[dict], verified: bool = True) -> dict:
    responses = [r for p in problems for r in p["responses"]]
    attempts = [a for r in responses for a in r["attempts"]]
    repaired = [r for r in responses if r["repair_started"]]
    completed_repairs = [r for r in responses if r["repair_completed"]]
    rescued = [r for r in repaired if r["attempts"][0]["valid"] is False and first_success(r) is not None]
    def selected_pass(r):
        return r["selected"] is not None and r["selected"]["valid"] is True
    solved = [p for p in problems if any(selected_pass(r) for r in p["responses"])]
    repaired_finals_only = [p for p in solved if all(
        r["repair_completed"] for r in p["responses"] if selected_pass(r)
    )]
    initial = [p for p in problems if any(r["attempts"] and r["attempts"][0]["closed"] and
                                       r["attempts"][0]["valid"] is True for r in p["responses"])]
    any_solved = [p for p in problems if any(first_success(r) is not None for r in p["responses"])]
    repair_only, repair_only_selected, unknown_repair_only = [], [], []
    for p in problems:
        firsts = [r["attempts"][0] for r in p["responses"] if r["attempts"]]
        later_success = any((first_success(r) or 0) > 0 for r in p["responses"])
        initial_success = any(a["closed"] and a["valid"] is True for a in firsts)
        if not later_success or initial_success:
            continue
        # Empty responses contain no proof; missing histories and unknown first verdicts
        # cannot establish that this question was solved *only* through repair.
        known = all(r["raw_text_available"] for r in p["responses"]) and all(
            a["valid"] is False for a in firsts
        )
        if known:
            repair_only.append(p)
            if any(selected_pass(r) for r in p["responses"]):
                repair_only_selected.append(p)
        else:
            unknown_repair_only.append(p)
    n, q = len(responses), len(problems)
    ks = sorted({1, 2, 4, 8} | {len(p["responses"]) for p in problems if p["responses"]})
    pass_k = {}
    for k in ks:
        values = [pass_at_k(len(p["responses"]), sum(selected_pass(r) for r in p["responses"]), k)
                  for p in problems]
        eligible = [v for v in values if v is not None]
        pass_k[str(k)] = {"value": average(eligible), "eligible_questions": len(eligible)}
    selected_attempts = [r["selected"] for r in responses if r["selected"] is not None]
    summary = {
        "questions": q, "responses": n, "attempts": len(attempts),
        "regular": {
            "successful_responses": sum(selected_pass(r) for r in responses),
            "response_success_rate": ratio(sum(selected_pass(r) for r in responses), n),
            "questions_solved": len(solved), "question_success_rate": ratio(len(solved), q),
            "responses_without_selected_code": n - len(selected_attempts),
            "responses_with_unknown_verdict": sum(a["valid"] is None for a in selected_attempts),
            "pass_at_k": pass_k,
        },
        "repair": {
            "responses_with_raw_text": sum(r["raw_text_available"] for r in responses),
            "responses_with_repair_started": len(repaired), "repair_started_rate": ratio(len(repaired), n),
            "responses_with_repair_completed": len(completed_repairs),
            "repair_completed_rate": ratio(len(completed_repairs), n),
            "mean_attempts_started_all_responses": average([r["attempts_started"] for r in responses]),
            "mean_attempts_completed_all_responses": average([r["attempts_completed"] for r in responses]),
            "mean_attempts_started_when_repairing": average([r["attempts_started"] for r in repaired]),
            "mean_attempts_completed_when_repairing": average([r["attempts_completed"] for r in repaired]),
            "mean_completed_attempts_when_repair_completed": average([r["attempts_completed"] for r in completed_repairs]),
            "mean_retries_when_repairing": average([r["attempts_started"] - 1 for r in repaired]),
            "attempts_started_histogram": dict(sorted(Counter(r["attempts_started"] for r in responses).items())),
            "responses_rescued_after_failed_first_attempt": len(rescued),
            "rescue_rate_among_repairing_responses": ratio(len(rescued), len(repaired)),
            "mean_attempts_to_first_success_among_rescued": average([first_success(r) + 1 for r in rescued]),
            "mean_retries_to_first_success_among_rescued": average([first_success(r) for r in rescued]),
            "repairing_responses_with_final_success": sum(selected_pass(r) for r in repaired),
            "questions_solved_on_first_attempt": len(initial),
            "questions_solved_by_any_completed_attempt": len(any_solved),
            "questions_solved_only_after_repair": len(repair_only),
            "questions_solved_only_after_repair_rate": ratio(len(repair_only), q),
            "repair_only_share_of_any_solved_questions": ratio(len(repair_only), len(any_solved)),
            "questions_solved_only_after_repair_with_final_success": len(repair_only_selected),
            "questions_solved_only_by_repaired_final_responses": len(repaired_finals_only),
            "repaired_final_only_question_names": [p["name"] for p in repaired_finals_only],
            "questions_with_uncertain_repair_only_status": len(unknown_repair_only),
            "repair_only_question_names": [p["name"] for p in repair_only],
            "repair_only_final_question_names": [p["name"] for p in repair_only_selected],
        },
        "feedback": {
            "all_attempts": feedback_summary(attempts),
            "completed_attempts": feedback_summary([a for a in attempts if a["closed"]]),
            "unfinished_attempts": feedback_summary([a for a in attempts if not a["closed"]]),
            "initial_attempts": feedback_summary([r["attempts"][0] for r in responses if r["attempts"]]),
            "repair_attempts": feedback_summary([a for r in responses for a in r["attempts"][1:]]),
            "final_selected": feedback_summary(selected_attempts),
        },
    }
    if not verified:
        for key in ("successful_responses", "response_success_rate", "questions_solved", "question_success_rate"):
            summary["regular"][key] = None
        for row in summary["regular"]["pass_at_k"].values():
            row["value"] = None
        for key in summary["repair"]:
            if any(word in key for word in ("rescued", "rescue_rate", "success", "solved", "repair_only", "repaired_final_only")):
                summary["repair"][key] = None
    return summary


def render_report(report: dict) -> str:
    s = report["overall"]
    def fmt(value):
        return "n/a" if value is None else f"{value:.4f}"
    lines = [f"# {report['model_id']} / {report['benchmark']}", "",
             f"Input: `{report['input_path']}`", "",
             f"Mode: **{report['mode']}**. {s['questions']} questions, {s['responses']} responses, "
             f"{s['attempts']} internal attempts.", "",
             "Rates and F1 are on a 0–1 scale. See the docstring of `evaluate_prover_feedback.py` for definitions.", "",
             "## Proof verification and repairs", "", "| Metric | Value |", "|---|---:|"]
    for key, value in s["regular"].items():
        if not isinstance(value, dict):
            lines.append(f"| {key} | {fmt(value) if isinstance(value, float) or value is None else value} |")
    for key, value in s["repair"].items():
        if not isinstance(value, (list, dict)):
            lines.append(f"| {key} | {fmt(value) if isinstance(value, float) or value is None else value} |")
    lines.extend(["", "## Feedback (macro averages over scorable attempts)", "",
                  "| Scope | Programs | Count | Fraction of scored | Block F1 | Position-anchored F1 | Token F1 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for scope, metrics in s["feedback"].items():
        for group, row in metrics["by_validity"].items():
            lines.append(f"| {scope} | {group} | {row['count']} | {fmt(row['fraction_of_scored'])} | "
                         + " | ".join(fmt(row[k]) for k in SCORE_KEYS) + " |")
    lines.extend(["", "## Error prediction (compiler-message labels)", "",
                  "| Scope | Scored | Unscored | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for scope, metrics in s["feedback"].items():
        row = metrics["error_prediction"]
        lines.append(f"| {scope} | " + " | ".join(str(row[k]) for k in ("scored", "unscored", "tp", "fp", "fn", "tn"))
                     + " | " + " | ".join(fmt(row[k]) for k in ("accuracy", "precision", "recall", "f1")) + " |")
    lines.extend(["", "## Feedback exclusions", ""])
    for scope, metrics in s["feedback"].items():
        lines.append(f"- {scope}: {metrics['unscored']} excluded; `{json.dumps(metrics['exclusions'])}`.")
    lines.extend(["", "Per-split summaries, pass@k, annotation-tag error labels and repair-only question names "
                  "are in `summary.json`. Predicted/actual block texts, positions, messages and proof verdicts "
                  "are in `details.jsonl` (one question per line).", ""])
    return "\n".join(lines)


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_checkpoint(path: Path) -> list[dict]:
    """Recover complete records; only an interrupted final write may be discarded."""
    rows, seen = [], set()
    with path.open("rb+") as f:
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith(b"\n") and not f.read(1):
                    f.truncate(start)
                    break
                raise ValueError(f"Corrupt checkpoint record at byte {start}: {path}")
            position = row["problem_position"]
            if position in seen:
                raise ValueError(f"Duplicate checkpoint problem {position}: {path}")
            seen.add(position)
            rows.append(compact_problem(row))
            if not line.endswith(b"\n"):
                f.write(b"\n")
    return rows


def evaluate_file(path: Path, args, get_pool) -> dict:
    with path.open() as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("problems"), list):
        raise ValueError(f"Expected a model-run JSON object with a problems list: {path}")
    problems = data["problems"]
    if args.split:
        problems = [p for p in problems if p.get("split", (p.get("raw_example") or {}).get("split")) == args.split]
    if args.limit_problems is not None:
        problems = problems[:args.limit_problems]
    if args.limit_responses is not None:
        problems = [{**p, "outputs": p["outputs"][:args.limit_responses]} for p in problems]
    if not problems:
        raise ValueError(f"No problems selected from {path}")
    output = args.output_dir / path.name.removesuffix(".json")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path, detail_path = output / "manifest.json", output / "details.jsonl"
    manifest = {
        "schema_version": SCHEMA_VERSION, "input_path": str(path), "input_sha256": file_hash(path),
        "settings": {k: getattr(args, k) for k in (
            "lean_version", "timeout_per_cmd", "max_heartbeats", "max_verify_chars",
            "candidate_header_mode", "memory_hard_limit_mb", "structure_only", "split", "limit_problems", "limit_responses",
        )},
        "implementation_sha256": {str(p.relative_to(Path(__file__).parent)): file_hash(p) for p in (
            Path(__file__), Path(verifier.__file__),
            Path(__file__).parent / "training/grpo/lean_feedback_quality.py",
            Path(__file__).parent / "training/grpo/lean_code_utils.py",
            Path(__file__).parent / "data/annotate_lean_feedback.py",
            Path(__file__).parent / "utils/feedback_utils.py",
            Path(__file__).parent / "utils/lean_cache_utils.py",
            Path(__file__).parent / "utils/prompt_utils.py",
        )},
    }
    rows = []
    if manifest_path.exists() or detail_path.exists():
        if not args.resume:
            raise ValueError(f"Output already exists: {output}. Use --resume or another --output-dir.")
        if not manifest_path.exists() or json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"Resume input, settings or implementation changed: {output}. Use another output directory.")
        if detail_path.exists():
            rows = load_checkpoint(detail_path)
    else:
        verifier.write_json_atomic(manifest_path, manifest)
    done = {p["problem_position"] for p in rows}
    if any(i < 0 or i >= len(problems) for i in done):
        raise ValueError(f"Checkpoint contains out-of-range problem positions: {output}")
    pending = iter((i, p) for i, p in enumerate(problems) if i not in done)
    pool = None if args.structure_only or len(done) == len(problems) else get_pool()
    print(f"{path.name}: {len(problems)} questions, {len(done)} resumed; output {output}", flush=True)
    with detail_path.open("a") as writer, ThreadPoolExecutor(max_workers=args.problem_workers) as executor:
        futures = {}
        def submit_one():
            item = next(pending, None)
            if item is not None:
                i, problem = item
                futures[executor.submit(evaluate_problem, problem, i, pool, args)] = i
        for _ in range(args.problem_workers):
            submit_one()
        while futures:
            completed, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in completed:
                futures.pop(future)
                row = future.result()
                writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                writer.flush()
                rows.append(compact_problem(row))
                if len(rows) % 10 == 0 or len(rows) == len(problems):
                    print(f"  {path.name}: {len(rows)}/{len(problems)} questions", flush=True)
                submit_one()
    rows.sort(key=lambda p: p["problem_position"])
    report = {
        "schema_version": SCHEMA_VERSION, "input_path": str(path), "output_dir": str(output),
        "model_id": data.get("model_id"), "benchmark": Path(data.get("input_path", path.stem)).stem,
        "mode": "structure_only" if args.structure_only else "lean_verified",
        "input_is_partial": path.name.endswith(".partial"), "settings": manifest["settings"],
        "overall": summarize(rows, verified=not args.structure_only),
        "by_split": {split: summarize([p for p in rows if (p["split"] or "unspecified") == split],
                                     verified=not args.structure_only)
                     for split in sorted({p["split"] or "unspecified" for p in rows})},
    }
    verifier.write_json_atomic(output / "summary.json", report)
    (output / "report.md").write_text(render_report(report))
    print(f"Wrote {output / 'report.md'}", flush=True)
    return report


def write_comparison(reports: list[dict], output: Path):
    rows = []
    for report in reports:
        s = report["overall"]
        f = s["feedback"]["all_attempts"]
        rows.append({
            "model_id": report["model_id"], "benchmark": report["benchmark"], "mode": report["mode"],
            "input_path": report["input_path"], "questions": s["questions"], "responses": s["responses"],
            "question_success_rate": s["regular"]["question_success_rate"],
            "repair_started_rate": s["repair"]["repair_started_rate"],
            "repair_completed_rate": s["repair"]["repair_completed_rate"],
            "mean_attempts_when_repairing": s["repair"]["mean_attempts_started_when_repairing"],
            "repair_only_questions": s["repair"]["questions_solved_only_after_repair"],
            "scored_attempts": f["scored"],
            **{k: f["by_validity"]["all"][k] for k in SCORE_KEYS},
            **{f"error_{k}": f["error_prediction"][k] for k in ("accuracy", "precision", "recall", "f1")},
        })
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-path", "--input_path", "-i", nargs="+", required=True,
                        help="Raw JSON files, quoted globs, or directories (completed *_raw.json only).")
    parser.add_argument("--output-dir", type=Path, default=Path("results/feedback_evaluation"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--structure-only", action="store_true", help="Count attempts/repairs without Lean; proof/feedback verdicts stay unknown.")
    parser.add_argument("--lean-version", "--lean_version", default="v4.15.0")
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--problem-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timeout-per-cmd", type=int, default=verifier.DEFAULT_TIMEOUT_PER_CMD)
    parser.add_argument("--max-heartbeats", type=int, default=verifier.DEFAULT_MAX_HEARTBEATS)
    parser.add_argument("--max-verify-chars", type=int, default=verifier.DEFAULT_MAX_VERIFY_CHARS)
    parser.add_argument("--candidate-header-mode", choices=("authoritative", "allow"), default="authoritative")
    parser.add_argument("--memory-hard-limit-mb", type=int, default=16384)
    parser.add_argument("--split", help="Optional raw_example.split / problem.split filter (e.g. test).")
    parser.add_argument("--limit-problems", type=int)
    parser.add_argument("--limit-responses", type=int)
    args = parser.parse_args(argv)
    for key in ("num_workers", "problem_workers", "batch_size", "timeout_per_cmd", "max_heartbeats",
                "memory_hard_limit_mb", "limit_problems", "limit_responses"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.max_verify_chars < 0:
        parser.error("--max-verify-chars must be nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    paths = []
    for value in args.input_path:
        matches = sorted(Path(value).glob("*_raw.json")) if Path(value).is_dir() else [Path(p) for p in glob.glob(value)]
        if not matches:
            raise ValueError(f"No input files matched {value!r}")
        for match in matches:
            path = match.resolve()
            if path not in paths:
                paths.append(path)
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Input basenames must be unique (used for output directories)")
    pool = None
    def get_pool():
        nonlocal pool
        if pool is None:
            project = TempRequireProject(lean_version=args.lean_version, require="mathlib")
            config = LeanREPLConfig(project=project, memory_hard_limit_mb=args.memory_hard_limit_mb,
                                    enable_incremental_optimization=True, enable_parallel_elaboration=False)
            pool = LeanServerPool(config, num_workers=args.num_workers)
        return pool
    reports = []
    try:
        for path in paths:
            reports.append(evaluate_file(path, args, get_pool))
            write_comparison(reports, args.output_dir / "comparison.csv")
    finally:
        if pool is not None:
            pool.close()


if __name__ == "__main__":
    main()
