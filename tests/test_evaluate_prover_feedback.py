import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate_prover_feedback as evaluator
from training.grpo.lean_code_utils import closed_lean_block_count, lean_block_opener_count


ERROR = "/- <feedback>\n-- type: error, msg: unknown identifier 'bad'\n</feedback> -/"
STATE = "/- <feedback>\n-- proof state:\n⊢ True\n</feedback> -/"


def proof(tactic="trivial", feedback=""):
    return f"theorem t : True := by\n  {tactic}\n{feedback}".strip()


def fence(code, closed=True):
    return f"```lean4\n{code}\n" + ("```\n" if closed else "")


def output(*codes, saved=True):
    return {"raw_text": "\nRetry\n".join(fence(code) for code in codes),
            "lean_code": codes[-1] if saved else None}


def problem(*outputs, name="t"):
    return {"name": name, "header": "import Mathlib", "theorem_statement": proof("sorry"),
            "outputs": list(outputs), "raw_example": {"split": "test"}}


def args(*extra):
    return evaluator.parse_args(["-i", "unused.json", *extra])


class FakePool:
    def __init__(self):
        self.session_cache = SimpleNamespace(remove=lambda env: None)
        self.commands = []

    def response(self, command):
        if "timeout_tactic" in command.cmd:
            return TimeoutError("worker timed out")
        invalid = "  bad" in command.cmd
        messages = [SimpleNamespace(severity="error", data="unknown identifier 'bad'",
                                    end_pos=SimpleNamespace(line=len(command.cmd.splitlines())))] if invalid else []
        return SimpleNamespace(
            env=-7, declarations=[SimpleNamespace(signature=SimpleNamespace(pp="theorem t : True"))],
            lean_code_is_valid=lambda allow_sorry: not invalid,
            messages=messages, tactics=[], sorries=[],
        )

    def run(self, command, timeout):
        self.commands.append(command)
        return self.response(command)

    def run_batch(self, commands, timeout_per_cmd, show_progress):
        self.commands.extend(commands)
        return [self.response(c) for c in commands]


@pytest.mark.parametrize("text,closed,started", [
    ("no proof", 0, 0), (fence(proof()), 1, 1),
    (fence(proof()) + fence(proof("bad"), False), 1, 2),
    (fence(proof("bad"), False) + fence(proof()), 1, 2),
    ("```Lean4\ntheorem t : True := by trivial\n```", 1, 1),
    ("```lean4something\nnot a proof\n```", 0, 0),
])
def test_attempt_scanner_matches_training_and_keeps_unfinished(text, closed, started):
    attempts = evaluator.extract_attempts(text)
    assert len(attempts) == started == lean_block_opener_count(text)
    assert sum(a["closed"] for a in attempts) == closed == closed_lean_block_count(text)
    assert all("```" not in a["code"] for a in attempts)


def test_all_attempt_error_metrics_include_successful_internal_prediction():
    pool = FakePool()
    row = evaluator.evaluate_problem(problem(output(proof("bad", ERROR), proof("bad"))), 0, pool, args())
    report = evaluator.summarize([row])
    all_errors = report["feedback"]["all_attempts"]["error_prediction"]
    assert (all_errors["tp"], all_errors["fn"]) == (1, 1)
    assert all_errors["accuracy"] == .5
    assert all_errors["precision"] == 1
    assert all_errors["recall"] == .5
    assert all_errors["f1"] == pytest.approx(2 / 3)
    assert report["feedback"]["final_selected"]["error_prediction"]["recall"] == 0
    assert len(pool.commands) == 3  # expected statement once, both attempts once
    assert all(c.all_tactics for c in pool.commands[1:])
    actual_block = row["responses"][0]["attempts"][0]["actual_blocks"][0]
    assert " ".join(actual_block["text"].split()) == " ".join(ERROR.split())
    assert row["responses"][0]["attempts"][0]["scores"]["anchored_block_f1"] == 1


def test_real_error_without_annotation_position_is_still_an_error_label():
    class NoPosition(FakePool):
        def response(self, command):
            response = super().response(command)
            for m in response.messages:
                m.end_pos = None
            return response
    row = evaluator.evaluate_problem(problem(output(proof("bad", ERROR))), 0, NoPosition(), args())
    summary = evaluator.summarize([row])["feedback"]["all_attempts"]
    assert summary["error_prediction"]["tp"] == 1
    assert summary["error_prediction_annotation_tags"]["fp"] == 1
    assert summary["compiler_error_missing_from_annotation"] == 1


def test_repair_only_questions_require_all_first_attempts_to_fail():
    p1 = problem(output(proof("bad", ERROR), proof()), output(proof("bad")), name="repair_only")
    p2 = problem(output(proof()), output(proof("bad"), proof()), name="also_initial")
    p3 = problem({"raw_text": "no answer", "lean_code": None}, name="empty")
    rows = [evaluator.evaluate_problem(p, i, FakePool(), args()) for i, p in enumerate((p1, p2, p3))]
    s = evaluator.summarize(rows)
    assert s["responses"] == 5
    assert s["regular"]["questions_solved"] == 2
    assert s["regular"]["response_success_rate"] == 3 / 5
    assert s["repair"]["repair_started_rate"] == 2 / 5  # all responses, including empty
    assert s["repair"]["mean_attempts_started_all_responses"] == 6 / 5
    assert s["repair"]["mean_attempts_started_when_repairing"] == 2
    assert s["repair"]["mean_retries_when_repairing"] == 1
    assert s["repair"]["questions_solved_only_after_repair"] == 1
    assert s["repair"]["repair_only_question_names"] == ["repair_only"]
    assert s["repair"]["questions_solved_only_by_repaired_final_responses"] == 1
    assert s["regular"]["pass_at_k"]["2"] == {"value": 1, "eligible_questions": 2}
    assert s["repair"]["mean_attempts_to_first_success_among_rescued"] == 2


def test_unfinished_final_does_not_replace_regular_selected_answer():
    out = output(proof())
    out["raw_text"] += fence(proof("bad"), False)
    row = evaluator.evaluate_problem(problem(out), 0, FakePool(), args())
    summary = evaluator.summarize([row])
    assert summary["regular"]["questions_solved"] == 1
    assert summary["repair"]["repair_started_rate"] == 1
    assert summary["repair"]["repair_completed_rate"] == 0
    assert summary["feedback"]["all_attempts"]["total_attempts"] == 2
    assert summary["feedback"]["unfinished_attempts"]["error_prediction"]["fn"] == 1


def test_repairing_final_responses_are_distinct_from_verified_rescues():
    row = evaluator.evaluate_problem(problem(output(proof(), proof())), 0, FakePool(), args())
    s = evaluator.summarize([row])["repair"]
    assert s["questions_solved_only_by_repaired_final_responses"] == 1
    assert s["questions_solved_only_after_repair"] == 0


def test_unknown_first_verdict_does_not_claim_repair_only_success():
    row = evaluator.evaluate_problem(problem(output(proof("timeout_tactic"), proof())), 0, FakePool(), args())
    s = evaluator.summarize([row])
    assert s["repair"]["questions_solved_only_after_repair"] == 0
    assert s["repair"]["questions_with_uncertain_repair_only_status"] == 1
    assert s["feedback"]["all_attempts"]["error_prediction"]["unscored"] == 1
    assert s["feedback"]["all_attempts"]["exclusions"] == {"exception": 1}


def test_missing_raw_history_keeps_saved_answer_but_reports_coverage():
    row = evaluator.evaluate_problem(problem({"lean_code": proof()}), 0, FakePool(), args())
    s = evaluator.summarize([row])
    assert s["regular"]["questions_solved"] == 1
    assert s["repair"]["responses_with_raw_text"] == 0
    assert s["repair"]["repair_started_rate"] == 0


def test_saved_selection_mismatch_does_not_count_as_an_extra_internal_attempt():
    out = output(proof("bad"))
    out["lean_code"] = proof()
    row = evaluator.evaluate_problem(problem(out), 0, FakePool(), args())
    s = evaluator.summarize([row])
    assert s["attempts"] == 1
    assert s["regular"]["questions_solved"] == 1
    assert s["repair"]["questions_solved_by_any_completed_attempt"] == 0


def test_false_error_flags_and_undefined_precision():
    row = evaluator.evaluate_problem(problem(output(proof("trivial", ERROR))), 0, FakePool(), args())
    e = evaluator.summarize([row])["feedback"]["all_attempts"]["error_prediction"]
    assert e["fp"] == 1 and e["precision"] == 0 and e["recall"] is None
    row = evaluator.evaluate_problem(problem(output(proof())), 0, FakePool(), args())
    e = evaluator.summarize([row])["feedback"]["all_attempts"]["error_prediction"]
    assert e["accuracy"] == 1 and e["precision"] is None and e["recall"] is None and e["f1"] is None


def test_multiset_scores_position_and_missing_blocks():
    gold = "theorem t : True := by\n" + STATE + "\n  trivial\n"
    misplaced = "theorem t : True := by\n  trivial\n" + STATE
    scores = evaluator.feedback_quality(misplaced, gold)
    assert scores["block_f1"] == 1
    assert scores["anchored_block_f1"] == 0
    assert scores["token_f1"] == 1
    duplicate = gold + "\n" + STATE
    scores = evaluator.feedback_quality(duplicate, gold)
    assert scores["block_precision"] == .5
    assert scores["block_f1"] == pytest.approx(2 / 3)
    assert evaluator.feedback_quality(proof(), gold)["block_f1"] == 0


def test_policy_precheck_does_not_invent_compiler_ground_truth():
    row = evaluator.evaluate_problem(problem(output(proof("sorry", ERROR))), 0, FakePool(), args())
    a = row["responses"][0]["attempts"][0]
    assert a["valid"] is False and a["actual_has_error"] is None
    assert a["scores"] is None and a["feedback_status"] == "precheck_failed"


def test_checkpoint_recovers_only_torn_last_record(tmp_path):
    p = tmp_path / "details.jsonl"
    row = evaluator.evaluate_problem(problem(output(proof())), 0, None, args("--structure-only"))
    p.write_text(json.dumps(row) + '\n{"problem_position":')
    assert len(evaluator.load_checkpoint(p)) == 1
    assert p.read_text() == json.dumps(row) + "\n"
    p.write_text("invalid\n" + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Corrupt checkpoint"):
        evaluator.load_checkpoint(p)


def test_structure_only_cli_resume_and_input_fingerprint(tmp_path):
    path = tmp_path / "run_raw.json"
    path.write_text(json.dumps({"model_id": "test", "input_path": "minif2f.jsonl", "problems": [problem(output(proof()))]}))
    argv = ["-i", str(path), "--structure-only", "--output-dir", str(tmp_path / "eval")]
    evaluator.main(argv)
    evaluator.main(argv + ["--resume"])
    s = json.loads((tmp_path / "eval/run_raw/summary.json").read_text())
    assert s["overall"]["regular"]["questions_solved"] is None
    assert s["overall"]["repair"]["questions_solved_only_after_repair"] is None
    assert s["overall"]["feedback"]["all_attempts"]["scored"] == 0
    assert s["by_split"]["test"]["responses"] == 1
    assert len((tmp_path / "eval/run_raw/details.jsonl").read_text().splitlines()) == 1
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="Resume input"):
        evaluator.main(argv + ["--resume"])
