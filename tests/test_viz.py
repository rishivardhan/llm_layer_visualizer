import matplotlib
import numpy as np

matplotlib.use("Agg")

from llm_viz.state import LayerCapture, RunCapture, TensorStats, TokenPrediction
from llm_viz.viz import (
    build_transform_steps,
    pipeline_html,
    plot_attention_heatmap,
    plot_hidden_state_evolution,
    plot_most_changed_tokens,
    plot_topk_tokens,
    plot_transform_step,
    transform_step_description,
)


def _make_run(seq_len=3, hidden=4, heads=2, n_layers=2):
    tokens = [f"tok{i}" for i in range(seq_len)]
    embeddings = np.random.randn(seq_len, hidden).astype(np.float32)
    layers = []
    h_in = embeddings
    for i in range(n_layers):
        # attn_output/mlp_output are the raw (pre-residual-add) sub-layer
        # outputs, matching what the real hooks capture: h_in + attn_output
        # -> mid, mid + mlp_output -> h_out, chained layer to layer.
        attn_delta = 0.1 * np.random.randn(seq_len, hidden).astype(np.float32)
        mid = h_in + attn_delta
        mlp_delta = 0.1 * np.random.randn(seq_len, hidden).astype(np.float32)
        h_out = mid + mlp_delta
        attn = np.random.rand(heads, seq_len, seq_len).astype(np.float32)
        attn = attn / attn.sum(axis=-1, keepdims=True)
        layers.append(
            LayerCapture(
                index=i,
                input_hidden=h_in,
                output_hidden=h_out,
                attn_weights=attn,
                attn_output=attn_delta,
                mlp_output=mlp_delta,
                input_stats=TensorStats.from_array(h_in),
                output_stats=TensorStats.from_array(h_out),
                token_change_norms=np.linalg.norm(h_out - h_in, axis=-1),
                topk_tokens=[TokenPrediction("a", 0.6, 1), TokenPrediction("b", 0.4, 2)],
                explanation="test layer",
            )
        )
        h_in = h_out
    return RunCapture(
        prompt="test",
        model_name="tiny",
        tokens=tokens,
        token_ids=list(range(seq_len)),
        embeddings=embeddings,
        embed_stats=TensorStats.from_array(embeddings),
        layers=layers,
        final_topk=[TokenPrediction("a", 0.6, 1), TokenPrediction("b", 0.4, 2)],
        num_heads=heads,
        hidden_size=hidden,
        intermediate_size=hidden * 4,
    )


def test_plot_attention_heatmap_runs():
    run = _make_run()
    fig = plot_attention_heatmap(run.layers[0], run.tokens, head="mean")
    assert fig is not None


def test_plot_attention_heatmap_specific_head():
    run = _make_run()
    fig = plot_attention_heatmap(run.layers[0], run.tokens, head="0")
    assert fig is not None


def test_plot_most_changed_tokens_runs():
    run = _make_run()
    fig = plot_most_changed_tokens(run.layers[0], run.tokens)
    assert fig is not None


def test_plot_hidden_state_evolution_runs():
    run = _make_run()
    fig = plot_hidden_state_evolution(run, token_idx=0)
    assert fig is not None


def test_plot_topk_tokens_runs():
    run = _make_run()
    fig = plot_topk_tokens(run.layers[0].topk_tokens, "title")
    assert fig is not None


def test_build_transform_steps_has_embed_plus_two_per_layer():
    run = _make_run(n_layers=3)
    steps = build_transform_steps(run)
    assert len(steps) == 2 * 3 + 1
    assert steps[0]["kind"] == "embed"
    assert [s["kind"] for s in steps[1:]] == ["attention", "mlp"] * 3


def test_build_transform_steps_chain_is_contiguous():
    """Each step's 'after' must equal the next step's 'before' - it's the
    same residual stream, just watched at a finer granularity."""
    run = _make_run(n_layers=2)
    steps = build_transform_steps(run)
    for prev_step, next_step in zip(steps, steps[1:]):
        assert np.allclose(prev_step["after"], next_step["before"])


def test_build_transform_steps_last_after_matches_final_layer_output():
    run = _make_run(n_layers=2)
    steps = build_transform_steps(run)
    assert np.allclose(steps[-1]["after"], run.layers[-1].output_hidden)


def test_transform_step_description_mentions_layer_for_non_embed_steps():
    run = _make_run(n_layers=1)
    steps = build_transform_steps(run)
    assert "embeddings" in transform_step_description(steps[0], run.tokens).lower()
    assert "Layer 0" in transform_step_description(steps[1], run.tokens)
    assert "Layer 0" in transform_step_description(steps[2], run.tokens)


def test_plot_transform_step_runs_for_every_step():
    run = _make_run(n_layers=2)
    for step in build_transform_steps(run):
        fig = plot_transform_step(step, run.tokens)
        assert fig is not None


def test_pipeline_html_contains_layer_markers():
    run = _make_run(n_layers=3)
    html = pipeline_html(run, current_layer=1)
    assert "Layer 0" in html
    assert "Layer 1" in html
    assert "Layer 2" in html
    assert "Prompt" in html and "LM Head" in html
