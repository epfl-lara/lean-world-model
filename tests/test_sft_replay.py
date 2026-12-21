"""SFT replay: the things that fail silently.

A wrong CE mask trains the model to reproduce the problem statement, and nothing would
report it -- actor/sft_replay_ce would still fall, because predicting a prompt you were just
handed is easy. A wrong chunk scaling makes the effective lambda depend on micro_batch_size,
so tuning that knob for memory would quietly retune the loss.

Tests assert on OBSERVABLE outputs (returned metrics, accumulated gradients) rather than on
which torch function is called, so they survive a change of CE implementation -- the CE was
in fact rewritten from F.cross_entropy to logprobs_from_logits for memory reasons after these
were first written, and an implementation-coupled test would have gone green while testing
nothing.

The actor is built with __new__, setting only the attributes _sft_replay_step touches, so a
numerical test does not need a distributed process group.
"""

from __future__ import annotations

import random
import sys
import types
import unittest
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import verl.workers.actor.dp_actor as _dp_actor_mod  # noqa: E402
from verl.workers.actor.dp_actor import DataParallelPPOActor  # noqa: E402
from verl.utils.torch_functional import logprobs_from_logits_v2  # noqa: E402

VOCAB = 64
_REAL_GET_DEVICE_ID = _dp_actor_mod.get_device_id


_REAL_LOGPROBS = _dp_actor_mod.logprobs_from_logits


def setUpModule():
    # _sft_replay_step places tensors with get_device_id(), matching how update_policy moves
    # its own micro-batches. Right in production, wrong for a CPU test, so patch the module
    # symbol rather than teaching the method a second device convention.
    _dp_actor_mod.get_device_id = lambda: "cpu"
    # logprobs_from_logits dispatches to a Triton flash-attn cross-entropy when one is
    # available, which requires CUDA pointers and raises on CPU tensors. Production takes
    # that path; this pins the documented pure-torch fallback so the masking and scaling
    # arithmetic can be tested at all. The two are the same function mathematically -- what
    # is NOT covered here is the flash kernel itself.
    _dp_actor_mod.logprobs_from_logits = logprobs_from_logits_v2


def tearDownModule():
    _dp_actor_mod.get_device_id = _REAL_GET_DEVICE_ID
    _dp_actor_mod.logprobs_from_logits = _REAL_LOGPROBS


class _FlatModel(torch.nn.Module):
    """Uniform logits that depend on a parameter, so backward() has something to fill."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(VOCAB))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, use_cache=False):
        b, t = input_ids.shape
        return types.SimpleNamespace(logits=self.w.view(1, 1, VOCAB).expand(b, t, VOCAB).contiguous())


class _PositionalModel(torch.nn.Module):
    """Predicts the correct next token only at positions >= correct_from.

    With input_ids = [1, 2, ..., n] the target at position t is input_ids[t+1] = t + 2. This
    model puts a large logit on t+2 from correct_from onward and on a deliberately wrong token
    before it. A correctly masked CE therefore reads ~0, while a mask that leaks even one
    prompt position reads large -- a distinction a token COUNT assertion cannot make, since an
    off-by-one mask has exactly the same count.
    """

    def __init__(self, correct_from: int):
        super().__init__()
        self.correct_from = correct_from
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, use_cache=False):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, VOCAB)
        for pos in range(t):
            good = (pos + 2) % VOCAB
            bad = (pos + 7) % VOCAB
            logits[:, pos, good if pos >= self.correct_from else bad] = 30.0
        return types.SimpleNamespace(logits=logits * self.scale)


class _InputSensitiveModel(torch.nn.Module):
    """Logits determined by the INPUT token at each position.

    _FlatModel cannot detect a mask leak: uniform logits make the CE log(VOCAB) whichever
    positions are scored, so an assertion like "the pad filler cannot change the loss" passes
    vacuously against it. Here the loss at position t depends on input_ids[t], so scoring a
    pad position -- where input_ids is pad_token_id -- changes the reported CE.
    """

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, use_cache=False):
        b, t = input_ids.shape
        logits = torch.zeros(b, t, VOCAB)
        logits.scatter_(2, (input_ids % VOCAB).unsqueeze(-1), 12.0)
        return types.SimpleNamespace(logits=logits * self.scale)


class _RecordingModel(_FlatModel):
    """Captures what the replay path actually hands the model."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, use_cache=False):
        self.seen.append(
            {
                "input_ids": input_ids.clone(),
                "attention_mask": attention_mask.clone(),
                "position_ids": position_ids.clone(),
            }
        )
        return super().forward(input_ids=input_ids, attention_mask=attention_mask)


def _make_actor(pool, *, lam=0.1, samples=4, micro_bs=2, has_optimizer=True, model=None):
    actor = DataParallelPPOActor.__new__(DataParallelPPOActor)
    actor.actor_module = model if model is not None else _FlatModel()
    actor.actor_optimizer = object() if has_optimizer else None
    actor.scaler = None
    actor.device_name = "cpu"
    actor.param_dtype = torch.float32
    actor._sft_replay_pool = pool
    actor._sft_replay_rng = random.Random(0)
    actor.config = {
        "sft_replay": types.SimpleNamespace(
            enabled=True,
            lambda_coef=lam,
            files="unused-pool-is-preloaded",
            samples_per_step=samples,
            micro_batch_size=micro_bs,
            seed=0,
        )
    }
    return actor


def _pool(n=8):
    # prompt_len deliberately varies: a mask bug that hard-codes one boundary passes on a
    # uniform pool.
    return [{"input_ids": list(range(1, 9 + i)), "prompt_len": 3 + (i % 3)} for i in range(n)]


class SftReplayGradientPropagationTests(unittest.TestCase):
    """The loss must actually reach the parameters -- backward() called, into the SAME grads.

    Every other test here reads the returned metrics, and the live run cannot tell either:
    on a converged pool the CE sits at its floor whether or not the gradient flows. A
    detached graph, a stray no_grad, or a zero_grad inside the loop would all leave the
    metric identical and the anchor silently absent. So these pin the .grad tensors.
    """

    POOL = [{"input_ids": list(range(1, 11)), "prompt_len": 4}]  # one row: sampling is total

    def test_backward_populates_nonzero_grads(self):
        model = _FlatModel()
        actor = _make_actor(self.POOL, samples=1, micro_bs=1, model=model)
        self.assertIsNone(model.w.grad)
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertTrue(out)
        self.assertIsNotNone(model.w.grad)
        self.assertGreater(model.w.grad.abs().max().item(), 0.0)

    def test_the_grad_matches_an_independent_autograd_reference(self):
        """Same math, written twice. λ · (masked CE sum) / total_target_tokens, differentiated
        by plain log_softmax autograd with no replay code involved, must yield the identical
        gradient -- so the backward is not merely nonzero but the RIGHT nonzero."""
        lam = 0.1
        model = _FlatModel()
        actor = _make_actor(self.POOL, lam=lam, samples=1, micro_bs=1, model=model)
        actor._sft_replay_step(pad_token_id=0)
        got = model.w.grad.clone()

        ref = _FlatModel()
        row = self.POOL[0]
        ids = torch.tensor([row["input_ids"]])
        logits = ref(input_ids=ids).logits[:, :-1, :]
        target = ids[:, 1:]
        logp = torch.log_softmax(logits, dim=-1).gather(2, target.unsqueeze(-1)).squeeze(-1)
        n_resp = len(row["input_ids"]) - row["prompt_len"]
        loss = lam * -logp[:, row["prompt_len"] - 1 :].sum() / float(n_resp)
        loss.backward()
        torch.testing.assert_close(got, ref.w.grad)

    def test_grads_accumulate_across_calls(self):
        """update_policy runs PPO micro-batch backwards, THEN the replay step, then one
        optimizer step: the replay grads must add into what is already there, not replace it.
        With a one-row pool both calls draw the same row, so the second must exactly double."""
        model = _FlatModel()
        actor = _make_actor(self.POOL, samples=1, micro_bs=1, model=model)
        actor._sft_replay_step(pad_token_id=0)
        g1 = model.w.grad.clone()
        actor._sft_replay_step(pad_token_id=0)
        torch.testing.assert_close(model.w.grad, 2 * g1)


class SftReplayMaskBoundaryTests(unittest.TestCase):
    """Where the CE window starts and stops, pinned by VALUE not by count."""

    POOL = [{"input_ids": list(range(1, 11)), "prompt_len": 4}]  # 10 tokens, 6 of them response

    def test_the_window_starts_at_prompt_len_minus_one(self):
        """target[j] = input_ids[j+1], so the first response token (index 4) is the target of
        position 3 = prompt_len - 1. A model correct from exactly there must score ~0."""
        actor = _make_actor(self.POOL, samples=1, micro_bs=1, model=_PositionalModel(correct_from=3))
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertAlmostEqual(out["actor/sft_replay_ce"], 0.0, places=4)

    def test_a_window_starting_one_token_early_is_detected(self):
        """If the mask began at prompt_len - 2 it would score a prompt position. A model that
        is wrong at exactly that position must produce a large CE, proving the window does not
        extend left."""
        actor = _make_actor(self.POOL, samples=1, micro_bs=1, model=_PositionalModel(correct_from=4))
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertGreater(out["actor/sft_replay_ce"], 1.0)

    def test_the_window_covers_exactly_the_response_tokens(self):
        actor = _make_actor(self.POOL, samples=1, micro_bs=1)
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertEqual(out["actor/sft_replay_tokens"], 6.0)

    def test_padding_never_becomes_a_target(self):
        """Rows of different length share a padded width. A pad scored as a target is free
        loss the model can drive to zero, which would look like the term working."""
        pool = [
            {"input_ids": list(range(1, 21)), "prompt_len": 5},  # 15 response tokens
            {"input_ids": list(range(1, 9)), "prompt_len": 3},  # 5 response tokens
        ]
        actor = _make_actor(pool, samples=2, micro_bs=2)
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertEqual(out["actor/sft_replay_tokens"], 20.0)

    def test_the_pad_token_id_cannot_change_the_loss(self):
        """Padding is excluded by the mask, so the filler value must be irrelevant.

        Uses _InputSensitiveModel deliberately: against _FlatModel this assertion is vacuous,
        because uniform logits give CE = log(VOCAB) whatever is scored.
        """
        pool = [
            {"input_ids": list(range(1, 21)), "prompt_len": 5},
            {"input_ids": list(range(1, 9)), "prompt_len": 3},
        ]
        a = _make_actor(pool, samples=2, micro_bs=2, model=_InputSensitiveModel())._sft_replay_step(
            pad_token_id=0
        )
        b = _make_actor(pool, samples=2, micro_bs=2, model=_InputSensitiveModel())._sft_replay_step(
            pad_token_id=17
        )
        self.assertAlmostEqual(a["actor/sft_replay_ce"], b["actor/sft_replay_ce"], places=6)

    def test_the_model_sees_correct_padding_and_positions(self):
        """Pins the input contract the CE arithmetic assumes: RIGHT padding, attention_mask 0
        on pads, and position_ids 0..len-1 over the real tokens. None of this crashes if wrong
        -- it silently conditions every replay row on garbage."""
        pool = [
            {"input_ids": list(range(1, 21)), "prompt_len": 5},
            {"input_ids": list(range(1, 9)), "prompt_len": 3},
        ]
        model = _RecordingModel()
        _make_actor(pool, samples=2, micro_bs=2, model=model)._sft_replay_step(pad_token_id=7)
        self.assertEqual(len(model.seen), 1)
        got = model.seen[0]
        self.assertEqual(tuple(got["input_ids"].shape), (2, 20))
        # Rows are sampled, so the chunk order is not the pool order; identify by real length.
        lengths = got["attention_mask"].sum(-1).tolist()
        self.assertEqual(sorted(lengths), [8, 20])
        short = lengths.index(8)
        # right padding: real tokens first, filler after, mask 0 over the filler
        self.assertEqual(got["attention_mask"][short].tolist(), [1] * 8 + [0] * 12)
        self.assertTrue((got["input_ids"][short][8:] == 7).all(), "tail must be pad_token_id")
        # positions run 0..len-1 over real tokens and do not advance through padding
        self.assertEqual(got["position_ids"][short][:8].tolist(), list(range(8)))
        self.assertTrue(
            (got["position_ids"][short][8:] == 7).all(), "pad positions must not advance"
        )


class SftReplayScalingTests(unittest.TestCase):
    def _grad(self, micro_bs, samples=8, lam=0.1):
        actor = _make_actor(_pool(8), lam=lam, samples=samples, micro_bs=micro_bs)
        actor.actor_module.zero_grad()
        actor._sft_replay_step(pad_token_id=0)
        return actor.actor_module.w.grad.clone()

    def test_micro_batch_size_does_not_change_the_gradient(self):
        """The knob exists for memory. If it also scaled the loss, tuning it for a longer pool
        would silently retune lambda. 8 does not divide evenly by 3, which is the case that
        broke the first implementation."""
        g1 = self._grad(micro_bs=1)
        g3 = self._grad(micro_bs=3)
        g8 = self._grad(micro_bs=8)
        self.assertTrue(torch.allclose(g1, g3, atol=1e-5), f"{g1[:3]} vs {g3[:3]}")
        self.assertTrue(torch.allclose(g1, g8, atol=1e-5), f"{g1[:3]} vs {g8[:3]}")

    def test_micro_batch_size_does_not_change_the_reported_ce(self):
        outs = []
        for mb in (1, 3, 8):
            actor = _make_actor(_pool(8), samples=8, micro_bs=mb)
            outs.append(actor._sft_replay_step(pad_token_id=0))
        for o in outs[1:]:
            self.assertAlmostEqual(o["actor/sft_replay_ce"], outs[0]["actor/sft_replay_ce"], places=6)
            self.assertEqual(o["actor/sft_replay_tokens"], outs[0]["actor/sft_replay_tokens"])

    def test_lambda_scales_the_gradient_linearly(self):
        g1 = self._grad(micro_bs=2, lam=0.1)
        g2 = self._grad(micro_bs=2, lam=0.2)
        self.assertTrue(torch.allclose(2 * g1, g2, atol=1e-5))

    def test_lambda_zero_contributes_nothing(self):
        actor = _make_actor(_pool(4), lam=0.0, samples=4, micro_bs=2)
        actor.actor_module.zero_grad()
        self.assertEqual(actor._sft_replay_step(pad_token_id=0), {})
        self.assertIsNone(actor.actor_module.w.grad)


class SftReplayGatingTests(unittest.TestCase):
    def test_disabled_is_a_no_op(self):
        actor = _make_actor(_pool(), samples=4)
        actor.config["sft_replay"].enabled = False
        actor.actor_module.zero_grad()
        self.assertEqual(actor._sft_replay_step(pad_token_id=0), {})
        self.assertIsNone(actor.actor_module.w.grad)

    def test_the_reference_policy_never_updates(self):
        """DataParallelPPOActor is also the ref worker (actor_optimizer is None). Replay there
        would drag the KL reference toward the policy, quietly collapsing the KL term."""
        actor = _make_actor(_pool(), samples=4, has_optimizer=False)
        actor.actor_module.zero_grad()
        self.assertEqual(actor._sft_replay_step(pad_token_id=0), {})
        self.assertIsNone(actor.actor_module.w.grad)

    def test_an_empty_pool_is_a_no_op_not_a_crash(self):
        self.assertEqual(_make_actor([], samples=4)._sft_replay_step(pad_token_id=0), {})

    def test_a_pool_smaller_than_samples_per_step_is_clamped(self):
        """random.sample raises ValueError if k > population. A pool that ends up short must
        degrade, not kill a multi-hour run at the first optimizer step."""
        actor = _make_actor(_pool(3), samples=16, micro_bs=2)
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertGreater(out["actor/sft_replay_tokens"], 0)

    def test_metrics_are_emitted_when_it_runs(self):
        out = _make_actor(_pool(), samples=4, micro_bs=2)._sft_replay_step(pad_token_id=0)
        for key in ("actor/sft_replay_ce", "actor/sft_replay_loss", "actor/sft_replay_tokens"):
            self.assertIn(key, out)
        self.assertGreater(out["actor/sft_replay_tokens"], 0)
        # loss is the reported CE times lambda, so a lambda change is visible in W&B.
        self.assertAlmostEqual(out["actor/sft_replay_loss"], out["actor/sft_replay_ce"] * 0.1, places=6)




class SftReplayConfigPlumbingTests(unittest.TestCase):
    """The overrides grpo.sh actually emits, merged onto the real shipped yaml.

    This class exists because of a launch-killing bug: `files` was typed `str = ""`, and an
    empty Hydra override (files=, which is what SFT_REPLAY_FILES="" expands to on the disabled
    branch) parses as None. OmegaConf then raised
        ValidationError: Incompatible value 'None' for field of type 'str'
    at config load -- so EVERY run with replay off, including the entire classic arm, would
    have died before touching a GPU. Unit-testing the dataclass alone missed it; only merging
    the real yaml with the real override strings surfaces it.
    """

    @staticmethod
    def _node():
        from omegaconf import OmegaConf

        # Resolve from the imported module, not a hard-coded path: a literal checkout
        # path would validate a DIFFERENT checkout than the one under test.
        import verl

        return OmegaConf.load(
            Path(verl.__file__).parent / "trainer" / "config" / "actor" / "actor.yaml"
        ).sft_replay

    def _instantiate(self, enabled, files):
        from omegaconf import OmegaConf

        from verl.utils.config import omega_conf_to_dataclass

        cfg = OmegaConf.merge(
            self._node(),
            OmegaConf.from_dotlist([f"enabled={enabled}", f"files={files}"]),
        )
        return omega_conf_to_dataclass(cfg)

    def test_disabled_with_empty_files_loads(self):
        dc = self._instantiate("False", "")
        self.assertIs(dc.enabled, False)
        self.assertFalse(dc.files)

    def test_enabled_with_a_path_loads(self):
        dc = self._instantiate("True", "runs/example/sft_replay_pool.parquet")
        self.assertIs(dc.enabled, True)
        self.assertTrue(dc.files)

    def test_enabled_is_a_real_bool_not_a_truthy_string(self):
        """grpo.sh emits the literal strings True/False. A str-typed field would make
        "False" truthy and silently enable replay on every run that asked for it off."""
        self.assertIsInstance(self._instantiate("False", "").enabled, bool)

    def test_enabled_without_files_is_refused(self):
        with self.assertRaises(Exception):
            self._instantiate("True", "")


class SftReplayNumericalSafetyTests(unittest.TestCase):
    """A single -inf in the masked-out positions must not poison the step.

    Masked positions carry the log-prob of filler index 0. At vocab 151,936 in bfloat16 that
    can underflow to -inf, and `-inf * False` is NaN rather than 0 -- one such position turns
    the whole step's loss, and the gradient, into NaN. Multiplying by the mask looked correct
    and was not.
    """

    class _NegInfModel(torch.nn.Module):
        """Assigns -inf log-prob to token id 0, which is exactly the mask filler."""

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, input_ids=None, attention_mask=None, position_ids=None, use_cache=False):
            b, t = input_ids.shape
            logits = torch.zeros(b, t, VOCAB)
            logits[:, :, 0] = -float("inf")
            return types.SimpleNamespace(logits=logits * self.scale)

    def test_a_neg_inf_at_a_masked_position_does_not_produce_nan(self):
        # prompt_len 4 of 10 leaves 6 targets; the other positions are masked and gather id 0.
        pool = [{"input_ids": list(range(1, 11)), "prompt_len": 4}]
        actor = _make_actor(pool, samples=1, micro_bs=1, model=self._NegInfModel())
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertFalse(
            out["actor/sft_replay_ce"] != out["actor/sft_replay_ce"],  # NaN != itself
            f"CE is NaN: {out['actor/sft_replay_ce']}",
        )
        self.assertTrue(torch.isfinite(torch.tensor(out["actor/sft_replay_ce"])))

    # NOT asserted: that the gradient is finite. This model puts -inf in the LOGITS, and
    # log_softmax's backward through -inf is undefined whatever the masking does. That is a
    # model pathology, not something the replay term can or should defend against. The
    # defensible property -- and the one the bug violated -- is that the FORWARD loss stays
    # finite when a masked-out position carries -inf, which is what the test above pins.


class SftReplayPoolLoaderTests(unittest.TestCase):
    """The loader must fail loudly, never degrade to a silent no-op.

    An enabled run whose pool cannot be read, or whose rows are all unusable, previously
    returned [] and trained with no replay while every logged config said it was on. That is
    invisible until someone notices actor/sft_replay_ce was never emitted.
    """

    def _actor_with_files(self, path):
        actor = _make_actor([], samples=4)
        actor._sft_replay_pool = None  # force the loader to run
        actor.config["sft_replay"].files = str(path)
        return actor

    def test_an_unreadable_pool_raises(self):
        actor = self._actor_with_files("/nonexistent/definitely-not-here.parquet")
        with self.assertRaises(RuntimeError) as cm:
            actor._sft_replay_step(pad_token_id=0)
        self.assertIn("could not be read", str(cm.exception))

    def test_a_pool_with_no_usable_rows_raises(self):
        import tempfile

        import pandas as pd

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.parquet"
            # prompt_len >= len(input_ids): no CE targets anywhere.
            pd.DataFrame(
                [{"input_ids": [1, 2, 3], "prompt_len": 3, "proof_repair": False}]
            ).to_parquet(p, index=False)
            with self.assertRaises(RuntimeError) as cm:
                self._actor_with_files(p)._sft_replay_step(pad_token_id=0)
            self.assertIn("silently inert", str(cm.exception))

    def test_prompt_len_zero_rows_are_rejected(self):
        """prompt_len 0 makes the denominator over-count by one (the shift drops position 0),
        silently underweighting the row."""
        import tempfile

        import pandas as pd

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "zero.parquet"
            pd.DataFrame(
                [{"input_ids": [1, 2, 3, 4], "prompt_len": 0, "proof_repair": False}]
            ).to_parquet(p, index=False)
            with self.assertRaises(RuntimeError):
                self._actor_with_files(p)._sft_replay_step(pad_token_id=0)




class SftReplayResumeSamplingTests(unittest.TestCase):
    """The draw stream must be keyed on training progress, not on process lifetime.

    The RNG built in __init__ rewinds to draw zero on every resume, and this pipeline resumes
    often (resume_mode=auto, SAVE_FREQ=25, both prior runs died mid-flight). verl already
    checkpoints the RL dataloader stream, so a process-lifetime RNG would be the only sampler
    that rewinds -- silently re-training the same draws each segment while every metric looks
    normal. Keying on AdamW's restored `step` fixes it with no new plumbing.
    """

    POOL = [
        {"input_ids": [1 + ((i * 3 + j) % 40) for j in range(9 + (i % 5))], "prompt_len": 3}
        for i in range(24)
    ]

    class _FakeOpt:
        def __init__(self, step):
            self.state = {"p": {"step": torch.tensor(float(step))}}

    def _draws(self, step, seed=1234):
        actor = _make_actor(self.POOL, samples=4, micro_bs=1)
        actor.actor_optimizer = self._FakeOpt(step)
        actor._sft_replay_seed = seed
        seen = []
        real = actor.actor_module.forward

        def spy(**kw):
            seen.append(tuple(kw["input_ids"][0].tolist()))
            return real(**kw)

        actor.actor_module.forward = spy
        actor._sft_replay_step(pad_token_id=0)
        return seen

    def test_the_stream_advances_with_the_optimizer_step(self):
        self.assertNotEqual(self._draws(10), self._draws(11))

    def test_the_same_step_replays_identically_after_a_resume(self):
        self.assertEqual(self._draws(10), self._draws(10))

    def test_ranks_draw_different_rows(self):
        """Identical streams across ranks would turn an N-sample step into one sample's
        gradient replicated N times."""
        self.assertNotEqual(self._draws(10, seed=1234), self._draws(10, seed=1235))

    def test_it_falls_back_before_the_first_optimizer_step(self):
        """AdamW state is empty until after step 1; replay must still run."""

        class _Empty:
            state = {}

        actor = _make_actor(self.POOL, samples=4, micro_bs=1)
        actor.actor_optimizer = _Empty()
        actor._sft_replay_seed = 1234
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertGreater(out["actor/sft_replay_tokens"], 0)


class SftReplayGlobalSamplesTests(unittest.TestCase):
    """samples_per_step is GLOBAL: each rank draws samples // world_size.

    Per-rank semantics made the replay:rollout ratio scale with the GPU count -- the same
    config meant 16 sequences on one GPU and 128 on eight. Global semantics pin the ratio to
    the config. Every rank computes the same n from the same (config, world), so the number
    of forward/backward calls stays identical across ranks and FSDP collectives cannot skew.
    """

    def _draws_with_world(self, world, samples):
        actor = _make_actor(_pool(24), samples=samples, micro_bs=1)
        calls = []
        real = actor.actor_module.forward

        def spy(**kw):
            calls.append(1)
            return real(**kw)

        actor.actor_module.forward = spy
        import torch.distributed as dist

        real_init, real_ws = dist.is_initialized, dist.get_world_size
        real_ar = dist.all_reduce
        dist.is_initialized = lambda: True
        dist.get_world_size = lambda: world
        # The global-token denominator all-reduces the per-rank token count;
        # with one real process the identity stub makes global == local, which is the
        # correct single-rank semantics for these draw-count assertions.
        dist.all_reduce = lambda tensor, op=None: tensor
        try:
            actor._sft_replay_step(pad_token_id=0)
        finally:
            dist.is_initialized, dist.get_world_size = real_init, real_ws
            dist.all_reduce = real_ar
        return len(calls)

    def test_eight_ranks_split_the_global_budget(self):
        self.assertEqual(self._draws_with_world(world=8, samples=64), 8)

    def test_one_rank_takes_the_whole_budget(self):
        self.assertEqual(self._draws_with_world(world=1, samples=64), 24)  # capped by pool

    def test_more_ranks_than_samples_still_draws_one_each(self):
        """max(requested // world, 1): a rank drawing zero would run zero forwards while its
        peers run one -- a collective-count mismatch, the highest-severity failure class."""
        self.assertEqual(self._draws_with_world(world=16, samples=8), 1)


if __name__ == "__main__":
    unittest.main()


class SftReplayClassSplitTests(unittest.TestCase):
    """The pool-mean CE cannot see a 5.9-nat
    transition flip, so per-class token-mean CE splits are the in-training
    replacement. FlatModel gives CE = log(VOCAB) on every target token, so every
    populated class must report exactly that, and empty classes omit their key."""

    POOL = [
        {"input_ids": list(range(1, 11)), "prompt_len": 4, "proof_repair": True},
        {"input_ids": list(range(1, 9)), "prompt_len": 3, "proof_repair": False},
    ]

    def test_class_splits_report_token_means(self):
        import math
        actor = _make_actor(self.POOL, samples=2, micro_bs=2)
        out = actor._sft_replay_step(pad_token_id=0)
        for key in ("actor/sft_replay_ce_repair", "actor/sft_replay_ce_oneshot",
                    "actor/sft_replay_ce_short"):
            self.assertIn(key, out)
            self.assertAlmostEqual(out[key], math.log(VOCAB), places=4)
        self.assertNotIn("actor/sft_replay_ce_long", out)  # no >6144-token rows here

    def test_class_means_are_token_weighted_not_mean_of_row_means(self):
        """Global class CE must be sum(ce)/sum(tok), not an average of per-row means.

        Two repair rows with different lengths and different per-token CE: the
        token-weighted mean differs from the unweighted mean of the two row means, so
        an aggregation bug is visible. _InputSensitiveModel makes CE depend on the
        token pattern (predicting the NEXT token while peaked on the CURRENT one)."""
        row_a = {"input_ids": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], "prompt_len": 2, "proof_repair": True}
        row_b = {"input_ids": [1, 2, 3, 4, 5, 6], "prompt_len": 2, "proof_repair": True}

        def run(pool):
            actor = _make_actor(pool, samples=len(pool), micro_bs=1, model=_InputSensitiveModel())
            return actor._sft_replay_step(pad_token_id=0)

        tok_a = len(row_a["input_ids"]) - row_a["prompt_len"]
        tok_b = len(row_b["input_ids"]) - row_b["prompt_len"]
        ce_a = run([row_a])["actor/sft_replay_ce_repair"]
        ce_b = run([row_b])["actor/sft_replay_ce_repair"]
        expected = (ce_a * tok_a + ce_b * tok_b) / (tok_a + tok_b)
        self.assertNotAlmostEqual(ce_a, ce_b, places=2)  # else the test is vacuous
        combined = run([row_a, row_b])["actor/sft_replay_ce_repair"]
        self.assertAlmostEqual(combined, expected, places=5)
        wrong_mean_of_means = (ce_a + ce_b) / 2
        self.assertNotAlmostEqual(combined, wrong_mean_of_means, places=3)


class SftReplayClassSplitLoaderTests(unittest.TestCase):
    """The complete parquet -> loader -> metric path (codex round-2 P2).

    The first class-split commit tested prebuilt pool dicts carrying proof_repair,
    while the real loader dropped the column -- every loaded row silently reported
    as one-shot. These tests go through pd.read_parquet like production."""

    def _actor_from_parquet(self, rows, columns=None):
        import tempfile

        import pandas as pd

        self._tmp = tempfile.TemporaryDirectory()
        p = Path(self._tmp.name) / "pool.parquet"
        df = pd.DataFrame(rows)
        if columns is not None:
            df = df[columns]
        df.to_parquet(p, index=False)
        actor = _make_actor([], samples=len(rows), micro_bs=1)
        actor._sft_replay_pool = None  # force the real loader
        actor.config["sft_replay"].files = str(p)
        return actor

    def tearDown(self):
        if hasattr(self, "_tmp"):
            self._tmp.cleanup()

    ROWS = [
        {"input_ids": list(range(1, 11)), "prompt_len": 4, "proof_repair": True},
        {"input_ids": list(range(1, 9)), "prompt_len": 3, "proof_repair": False},
    ]

    def test_loader_preserves_proof_repair(self):
        actor = self._actor_from_parquet(self.ROWS)
        pool = actor._load_sft_replay_pool(actor.config["sft_replay"])
        flags = sorted(r.get("proof_repair") for r in pool)
        self.assertEqual(flags, [False, True])

    def test_parquet_with_column_reports_both_classes(self):
        import math

        actor = self._actor_from_parquet(self.ROWS)
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertAlmostEqual(out["actor/sft_replay_ce_repair"], math.log(VOCAB), places=4)
        self.assertAlmostEqual(out["actor/sft_replay_ce_oneshot"], math.log(VOCAB), places=4)
        self.assertNotIn("actor/sft_replay_ce_unknown", out)

    def test_parquet_without_column_reports_unknown_never_oneshot(self):
        actor = self._actor_from_parquet(self.ROWS, columns=["input_ids", "prompt_len"])
        pool = actor._load_sft_replay_pool(actor.config["sft_replay"])
        self.assertTrue(all("proof_repair" not in r for r in pool))
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertIn("actor/sft_replay_ce_unknown", out)
        self.assertNotIn("actor/sft_replay_ce_oneshot", out)
        self.assertNotIn("actor/sft_replay_ce_repair", out)

    def test_null_proof_repair_is_unknown(self):
        rows = [dict(self.ROWS[0], proof_repair=None), self.ROWS[1]]
        actor = self._actor_from_parquet(rows)
        pool = actor._load_sft_replay_pool(actor.config["sft_replay"])
        by_len = {len(r["input_ids"]): r for r in pool}
        self.assertNotIn("proof_repair", by_len[10])
        self.assertIs(by_len[8]["proof_repair"], False)
        out = actor._sft_replay_step(pad_token_id=0)
        self.assertIn("actor/sft_replay_ce_unknown", out)
        self.assertIn("actor/sft_replay_ce_oneshot", out)
        self.assertNotIn("actor/sft_replay_ce_repair", out)
