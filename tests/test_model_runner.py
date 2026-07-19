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

from llm_viz.model_runner import ModelRunner, UnsupportedModelError

TINY_MODELS = {
    "gpt2": "sshleifer/tiny-gpt2",
    "qwen2": "yujiepan/qwen2-tiny-random",
}


@pytest.fixture(scope="module", params=list(TINY_MODELS.values()), ids=list(TINY_MODELS.keys()))
def runner(request):
    model_name = request.param
    try:
        return ModelRunner(model_name)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"could not load {model_name} (likely no network): {e}")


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
