import matplotlib
import numpy as np

matplotlib.use("Agg")

from llm_viz.state import GatedMlpCapture, GqaCapture, LayerCapture, RopeCapture, RunCapture, TensorStats, TokenPrediction
from llm_viz.viz import (
    build_transform_steps,
    pipeline_html,
    plot_attention_heatmap,
    plot_gated_mlp,
    plot_gqa_diagram,
    plot_hidden_state_evolution,
    plot_most_changed_tokens,
    plot_rope_rotation,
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


def test_plot_gqa_diagram_runs():
    gqa = GqaCapture(num_heads=8, num_kv_heads=2, num_kv_groups=4)
    fig = plot_gqa_diagram(gqa)
    assert fig is not None


def test_plot_gqa_diagram_runs_for_plain_mha():
    gqa = GqaCapture(num_heads=4, num_kv_heads=4, num_kv_groups=1)
    fig = plot_gqa_diagram(gqa)
    assert fig is not None


def test_plot_rope_rotation_runs():
    seq_len, head_dim = 5, 8
    positions = np.arange(seq_len)[:, None]
    freqs = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2) / head_dim))
    angles = positions * freqs
    angles = np.concatenate([angles, angles], axis=-1)
    rope = RopeCapture(
        cos=np.cos(angles).astype(np.float32),
        sin=np.sin(angles).astype(np.float32),
        theta=10000.0,
        head_dim=head_dim,
    )
    fig = plot_rope_rotation(rope, dim_pair=0)
    assert fig is not None


def test_plot_gated_mlp_runs():
    seq_len, intermediate, hidden = 3, 6, 4
    gate = np.random.randn(seq_len, intermediate).astype(np.float32)
    up = np.random.randn(seq_len, intermediate).astype(np.float32)
    activated = gate * (1 / (1 + np.exp(-gate)))  # silu-ish, doesn't need to be exact for a smoke test
    product = activated * up
    down = np.random.randn(seq_len, hidden).astype(np.float32)
    gated_mlp = GatedMlpCapture(
        gate_output=gate, up_output=up, activated_gate=activated, gated_product=product, down_output=down
    )
    fig = plot_gated_mlp(gated_mlp, [f"tok{i}" for i in range(seq_len)])
    assert fig is not None


def test_pipeline_html_contains_layer_markers():
    run = _make_run(n_layers=3)
    html = pipeline_html(run, current_layer=1)
    assert "Layer 0" in html
    assert "Layer 1" in html
    assert "Layer 2" in html
    assert "Prompt" in html and "LM Head" in html
