"""The RL prompt must reproduce the SFT prompt distribution exactly.

The checkpoint was trained by LlamaFactory with `template: empty`: the raw question
text, then the answer, then <|endoftext|>, with no role markers anywhere. Two halves
have to hold for RL to start on that same distribution.

The first is that no chat template wraps the prompt; grpo.sh pins that with
EMPTY_CHAT_TEMPLATE, which verl applies to every tokenizer it builds.

The second is the trailing newline, and it is the one that actually broke. Every SFT
question ended with one, so the model learned to begin its answer at column zero.
The RL questions did not carry it, and the first run produced 128/128 rollouts that
opened with a space and drifted into prose ("Use `norm_num` to prove numerical
inequalities...") before reaching the real opening. The newline is added where the
question is built, so the prompt text is the single definition of the format.
"""

import importlib.util
import re
from pathlib import Path

GRPO = Path(__file__).resolve().parents[1] / "src" / "training" / "grpo"

_spec = importlib.util.spec_from_file_location("prepare_rl_data", GRPO / "prepare_rl_data.py")
prd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prd)

QUESTION = "Solve the problem.\n\n```lean4\ntheorem t : True := by sorry\n```\n\nReplace every sorry."


def _content(question: str) -> str:
    row = {"data_source": "d", "uuid": "u", "question_feedback": question}
    return prd.convert_row(row, "question_feedback", False)["prompt"][0]["content"]


def test_prompt_ends_with_a_newline():
    """Without it the model resumes the instruction sentence instead of answering."""
    assert _content(QUESTION).endswith("\n")


def test_the_newline_is_not_doubled():
    assert _content(QUESTION) == _content(QUESTION + "\n")


def test_prompt_is_otherwise_the_question_verbatim():
    assert _content(QUESTION).startswith(QUESTION)
    assert _content(QUESTION) == QUESTION + "\n"


def test_extra_info_question_matches_the_prompt():
    """The reward manager reads extra_info; a drift here would grade a different string."""
    row = {"data_source": "d", "uuid": "u", "question_feedback": QUESTION}
    out = prd.convert_row(row, "question_feedback", False)
    assert out["extra_info"]["question"] == out["prompt"][0]["content"]


def test_launcher_applies_no_chat_markers():
    """grpo.sh must keep passing the raw text through, with no role wrapping."""
    line = next(
        l
        for l in (GRPO / "grpo.sh").read_text().splitlines()
        if l.startswith("EMPTY_CHAT_TEMPLATE=")
    )
    for marker in ("im_start", "im_end", "<|User|>", "<|Assistant|>"):
        assert marker not in line, f"{marker} appeared in the prompt template"
    assert 'message["content"]' in line and re.search(r'role.*==.*"user"', line)


def test_reasoning_prompts_swap_only_the_instruction():
    """REASONING=1 (GRPO after reasoning SFT) gives the reasoning-SFT prompt of each statement."""
    import pytest
    from utils.prompt_utils import (
        prompt_template,
        prompt_template_feedback,
        prompt_template_reasoning,
        prompt_template_reasoning_feedback,
    )

    statement = "theorem t : True := by sorry"
    for field, plain, reasoning in (
        ("question", prompt_template, prompt_template_reasoning),
        ("question_feedback", prompt_template_feedback, prompt_template_reasoning_feedback),
    ):
        row = {"data_source": "d", "uuid": "u", field: plain(statement)}
        out = prd.to_reasoning_prompts([prd.convert_row(row, field, False)])[0]
        assert out["prompt"][0]["content"] == reasoning(statement)
        assert out["extra_info"]["question"] == reasoning(statement)
    with pytest.raises(ValueError):
        prd.to_reasoning_prompts([prd.convert_row({"data_source": "d", "uuid": "u", "question": QUESTION}, "question", False)])
