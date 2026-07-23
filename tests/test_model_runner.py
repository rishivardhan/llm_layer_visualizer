"""Integration tests against tiny real checkpoints, one per supported
architecture. Skipped automatically if a checkpoint can't be fetched (e.g.
no network on first run) since these are the only tests in the suite that
need one.

Every test below runs once per architecture in TINY_MODELS via fixture
parametrization - a new architecture is exercised by every existing test
just by adding its tiny checkpoint to that list, not by writing new tests.
"""
import numpy as np
import pytest

from llm_viz.architectures import Qwen2Adapter
from llm_viz.model_runner import ModelRunner, UnsupportedModelError

TINY_MODELS = {
    "gpt2": "sshleifer/tiny-gpt2",
    "qwen2": "yujiepan/qwen2-tiny-random",
}

QWEN2_TINY_MODEL = TINY_MODELS["qwen2"]


@pytest.fixture(scope="module", params=list(TINY_MODELS.values()), ids=list(TINY_MODELS.keys()))
def runner(request):
    model_name = request.param
    try:
        return ModelRunner(model_name)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"could not load {model_name} (likely no network): {e}")


@pytest.fixture(scope="module")
def qwen2_runner():
    try:
        return ModelRunner(QWEN2_TINY_MODEL)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"could not load {QWEN2_TINY_MODEL} (likely no network): {e}")


def test_analyze_produces_one_layercapture_per_block(runner):
    run = runner.analyze("hello world")
    assert len(run.layers) == runner.num_layers
    assert len(run.tokens) == len(run.token_ids)


def test_analyze_rejects_empty_prompt(runner):
    with pytest.raises(ValueError):
        runner.analyze("   ")


def test_hidden_state_shapes_match_hidden_size(runner):
    run = runner.analyze("The quick brown fox")
    seq_len = len(run.tokens)
    for layer in run.layers:
        assert layer.input_hidden.shape == (seq_len, runner.hidden_size)
        assert layer.output_hidden.shape == (seq_len, runner.hidden_size)
        assert layer.attn_weights.shape == (runner.num_heads, seq_len, seq_len)


def test_attention_weights_are_valid_probabilities(runner):
    run = runner.analyze("hello there")
    for layer in run.layers:
        row_sums = layer.attn_weights.sum(axis=-1)
        # causal attention: every query position's weights sum to ~1
        assert np.allclose(row_sums, 1.0, atol=1e-3)
        assert (layer.attn_weights >= -1e-6).all()


def test_topk_predictions_are_normalized_probabilities(runner):
    run = runner.analyze("hello world")
    for layer in run.layers:
        probs = [p.prob for p in layer.topk_tokens]
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert probs == sorted(probs, reverse=True)


def test_final_topk_present(runner):
    run = runner.analyze("hello world")
    assert len(run.final_topk) > 0


def test_generate_stream_yields_growing_text(runner):
    captures = list(runner.generate_stream("hi", max_new_tokens=3))
    assert len(captures) == 3
    assert len(captures[0].prompt) <= len(captures[-1].prompt)


def test_hooks_do_not_modify_weights(runner):
    attn_module = runner.arch.get_attn(runner.blocks[0])
    param = next(attn_module.parameters())
    before = param.detach().clone()
    runner.analyze("hello world")
    after = param.detach()
    assert (before == after).all()


def test_unsupported_model_raises():
    with pytest.raises((UnsupportedModelError, OSError, ValueError)):
        ModelRunner("hf-internal-testing/tiny-random-bert")


def test_runner_picks_matching_architecture(runner):
    expected = "gpt2" if "gpt2" in runner.model_name else "qwen2"
    assert runner.arch.name == expected


# ------------------------------------------------------------------------ #
# Qwen2-only: GQA metadata, RoPE capture, gated-MLP capture. GPT-2 has none
# of this structure, so these run only against the tiny Qwen2 checkpoint
# rather than being parametrized across TINY_MODELS.
# ------------------------------------------------------------------------ #
def test_qwen2_runner_uses_qwen2_adapter(qwen2_runner):
    assert isinstance(qwen2_runner.arch, Qwen2Adapter)


def test_qwen2_gqa_capture_present_and_consistent(qwen2_runner):
    run = qwen2_runner.analyze("hello world")
    for layer in run.layers:
        assert layer.gqa is not None
        assert layer.gqa.num_heads == qwen2_runner.num_heads
        assert layer.gqa.num_kv_heads == qwen2_runner.arch.get_num_kv_heads(qwen2_runner.model.config)
        assert layer.gqa.num_kv_groups == layer.gqa.num_heads // layer.gqa.num_kv_heads


def test_qwen2_gqa_num_kv_heads_le_num_heads(qwen2_runner):
    run = qwen2_runner.analyze("hello world")
    layer = run.layers[0]
    assert layer.gqa.num_kv_heads <= layer.gqa.num_heads


def test_qwen2_rope_capture_present_with_expected_shape(qwen2_runner):
    run = qwen2_runner.analyze("The quick brown fox")
    seq_len = len(run.tokens)
    head_dim = qwen2_runner.arch.get_head_dim(qwen2_runner.model.config)
    assert run.rope is not None
    assert run.rope.cos.shape == (seq_len, head_dim)
    assert run.rope.sin.shape == (seq_len, head_dim)
    assert run.rope.theta > 0


def test_qwen2_rope_cos_sin_are_unit_circle(qwen2_runner):
    run = qwen2_runner.analyze("hello world")
    norm_sq = run.rope.cos**2 + run.rope.sin**2
    assert np.allclose(norm_sq, 1.0, atol=1e-3)


def test_qwen2_gated_mlp_capture_matches_formula(qwen2_runner):
    run = qwen2_runner.analyze("hello world")
    for layer in run.layers:
        gm = layer.gated_mlp
        assert gm is not None
        expected_product = gm.activated_gate * gm.up_output
        assert np.allclose(gm.gated_product, expected_product, atol=1e-4)
        assert gm.down_output.shape == layer.mlp_output.shape
        assert np.allclose(gm.down_output, layer.mlp_output, atol=1e-4)


def test_gpt2_runs_have_no_qwen2_specific_captures(runner):
    if runner.arch.name != "gpt2":
        pytest.skip("gpt2-only check")
    run = runner.analyze("hello world")
    assert run.rope is None
    for layer in run.layers:
        assert layer.gqa is None
        assert layer.gated_mlp is None
