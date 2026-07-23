"""Matplotlib figure builders for the Gradio UI.

Kept separate from app.py so figures can be unit tested without spinning up
Gradio, and separate from model_runner.py so plotting concerns never touch
the model/hook code.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless; Gradio embeds the figure image itself

import matplotlib.pyplot as plt
import numpy as np

from .state import LayerCapture, RunCapture

_FACE = "#111318"
_GRID = "#2a2d36"
_TEXT = "#e6e6e6"


def _style(ax, fig):
    fig.patch.set_facecolor(_FACE)
    ax.set_facecolor(_FACE)
    ax.tick_params(colors=_TEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(_GRID)
    ax.xaxis.label.set_color(_TEXT)
    ax.yaxis.label.set_color(_TEXT)
    ax.title.set_color(_TEXT)


def _short(tokens, max_len=8):
    out = []
    for t in tokens:
        t = t.strip() or "·"
        out.append(t if len(t) <= max_len else t[: max_len - 1] + "…")
    return out


def plot_attention_heatmap(layer: LayerCapture, tokens: list, head: str = "mean") -> plt.Figure:
    """head: 'mean' to average over heads, or an int head index."""
    weights = layer.attn_weights  # (heads, seq, seq)
    if head == "mean":
        mat = weights.mean(axis=0)
        title = f"Layer {layer.index} attention (averaged over {weights.shape[0]} heads)"
    else:
        h = int(head)
        h = max(0, min(h, weights.shape[0] - 1))
        mat = weights[h]
        title = f"Layer {layer.index} attention (head {h})"

    n = len(tokens)
    size = max(3.5, min(0.45 * n + 1.5, 9))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=max(mat.max(), 1e-6))
    labels = _short(tokens)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("key (attended-to token)")
    ax.set_ylabel("query (attending token)")
    ax.set_title(title, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=_TEXT, labelsize=7)
    _style(ax, fig)
    fig.tight_layout()
    return fig


def plot_most_changed_tokens(layer: LayerCapture, tokens: list) -> plt.Figure:
    delta = layer.token_change_norms
    order = np.argsort(-delta)
    labels = [_short([tokens[i]])[0] for i in order]
    values = delta[order]

    fig, ax = plt.subplots(figsize=(6, max(2.2, 0.3 * len(labels))))
    colors = plt.cm.magma(values / (values.max() + 1e-9))
    ax.barh(range(len(labels)), values, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("‖Δ hidden state‖ this layer")
    ax.set_title(f"Layer {layer.index}: how much each token changed", fontsize=9)
    _style(ax, fig)
    fig.tight_layout()
    return fig


def plot_hidden_state_evolution(run: RunCapture, token_idx: int) -> plt.Figure:
    """Track one token's representation norm and per-layer change across
    the whole stack: embeddings -> layer 1 -> ... -> layer N."""
    norms = [float(np.linalg.norm(run.embeddings[token_idx]))]
    deltas = [0.0]
    for layer in run.layers:
        norms.append(float(np.linalg.norm(layer.output_hidden[token_idx])))
        deltas.append(float(layer.token_change_norms[token_idx]))

    xs = list(range(len(norms)))
    xlabels = ["embed"] + [f"L{i}" for i in range(len(run.layers))]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.2), sharex=True, height_ratios=[2, 1])
    ax1.plot(xs, norms, marker="o", color="#7dd3fc", linewidth=1.5, markersize=4)
    ax1.set_ylabel("‖hidden state‖")
    ax1.set_title(f"Token '{run.tokens[token_idx].strip() or '·'}' through the network", fontsize=9)

    ax2.bar(xs, deltas, color="#f472b6")
    ax2.set_ylabel("Δ this layer")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(xlabels, rotation=90, fontsize=7)

    for ax in (ax1, ax2):
        _style(ax, fig)
    fig.tight_layout()
    return fig


def plot_topk_tokens(topk, title: str) -> plt.Figure:
    labels = [p.token.strip() or "·" for p in topk][::-1]
    probs = [p.prob for p in topk][::-1]

    fig, ax = plt.subplots(figsize=(5, max(1.8, 0.35 * len(labels))))
    colors = plt.cm.cool(np.array(probs) / (max(probs) + 1e-9))
    ax.barh(range(len(labels)), probs, color=colors)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("probability")
    ax.set_xlim(0, 1)
    ax.set_title(title, fontsize=9)
    for i, p in enumerate(probs):
        ax.text(min(p + 0.02, 0.9), i, f"{p:.1%}", va="center", fontsize=7, color=_TEXT)
    _style(ax, fig)
    fig.tight_layout()
    return fig


def build_transform_steps(run: RunCapture) -> list:
    """Break the whole forward pass into atomic residual-stream updates:
    embeddings, then (attention-add, mlp-add) for every layer. This is the
    finest granularity the model actually computes at, so it's what "the
    exact transformation happening" means here - each step's "after" state
    is exactly the next step's "before" state.
    """
    steps = [
        {
            "label": "Embeddings",
            "kind": "embed",
            "layer": None,
            "before": run.embeddings,
            "after": run.embeddings,
        }
    ]
    for layer in run.layers:
        mid = layer.input_hidden + layer.attn_output
        steps.append(
            {
                "label": f"Layer {layer.index}: Attention",
                "kind": "attention",
                "layer": layer.index,
                "before": layer.input_hidden,
                "after": mid,
            }
        )
        steps.append(
            {
                "label": f"Layer {layer.index}: MLP",
                "kind": "mlp",
                "layer": layer.index,
                "before": mid,
                "after": layer.output_hidden,
            }
        )
    return steps


def transform_step_description(step: dict, tokens: list) -> str:
    delta = step["after"] - step["before"]
    norms = np.linalg.norm(delta, axis=-1)
    idx = int(np.argmax(norms))
    tok = tokens[idx].strip() or "·"

    if step["kind"] == "embed":
        return (
            "Starting point: token embeddings + positional embeddings, before any "
            "transformer layer has run. Nothing has been transformed yet."
        )
    if step["kind"] == "attention":
        return (
            f"Layer {step['layer']}, attention sub-layer: each token looked back at "
            f"earlier tokens (and itself) and pulled in a weighted mix of their "
            f"representations, which was added back into the residual stream. "
            f"Token '{tok}' moved the most (||delta||={norms[idx]:.2f})."
        )
    return (
        f"Layer {step['layer']}, MLP sub-layer: each token's vector was transformed "
        f"independently (no cross-token mixing) through a wider hidden layer, and the "
        f"result was added back into the residual stream. Token '{tok}' moved the most "
        f"(||delta||={norms[idx]:.2f})."
    )


TRANSFORM_MAX_DIMS = 48  # cap on hidden dims shown, to keep the figure light/readable


def plot_transform_step(step: dict, tokens: list, max_dims: int = TRANSFORM_MAX_DIMS) -> plt.Figure:
    """Show the residual stream immediately before and after one atomic
    transformation, plus the delta, truncated to the first `max_dims`
    hidden dimensions to keep the figure light and readable."""
    before = np.asarray(step["before"])[:, :max_dims]
    after = np.asarray(step["after"])[:, :max_dims]
    delta = after - before

    vmax = max(float(np.abs(before).max()), float(np.abs(after).max()), 1e-6)
    dmax = max(float(np.abs(delta).max()), 1e-6)

    labels = _short(tokens)
    n = len(tokens)
    fig, axes = plt.subplots(1, 3, figsize=(12, max(2.4, 0.32 * n + 1.0)))
    panels = [
        (before, "Before", "RdBu_r", vmax),
        (after, "After", "RdBu_r", vmax),
        (delta, "Change (after - before)", "PuOr", dmax),
    ]
    for ax, (mat, title, cmap, lim) in zip(axes, panels):
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel(f"hidden dim (first {mat.shape[1]})", fontsize=7)
        ax.set_title(title, fontsize=9)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors=_TEXT, labelsize=6)
        _style(ax, fig)
    fig.suptitle(step["label"], color=_TEXT, fontsize=11)
    fig.tight_layout()
    return fig


def plot_gqa_diagram(gqa, title: str = "Grouped-query attention") -> plt.Figure:
    """Grid showing which query heads share each KV head: one column per
    query head, colored by its KV-head group index, with the shared KV
    head labeled below. For num_kv_heads == num_heads (plain MHA) every
    group has size 1 and each query head gets its own color/column."""
    n_heads = gqa.num_heads
    n_kv = gqa.num_kv_heads
    group_size = gqa.num_kv_groups

    fig, ax = plt.subplots(figsize=(max(4, 0.6 * n_heads), 2.6))
    cmap = plt.cm.tab20
    for h in range(n_heads):
        kv_idx = h // group_size
        color = cmap((kv_idx % 20) / 20)
        ax.add_patch(plt.Rectangle((h, 1), 0.9, 0.9, color=color))
        ax.text(h + 0.45, 1.45, f"Q{h}", ha="center", va="center", fontsize=7, color=_FACE)
    for k in range(n_kv):
        color = cmap((k % 20) / 20)
        cx = (k * group_size) + group_size / 2 - 0.5
        ax.add_patch(plt.Rectangle((cx, 0), 0.9, 0.9, color=color))
        ax.text(cx + 0.45, 0.45, f"KV{k}", ha="center", va="center", fontsize=7, color=_FACE)

    ax.set_xlim(-0.2, n_heads + 0.2)
    ax.set_ylim(-0.2, 2.2)
    ax.set_xticks([])
    ax.set_yticks([0.45, 1.45])
    ax.set_yticklabels(["KV heads", "Query heads"], fontsize=8)
    ax.set_title(
        f"{title}: {n_heads} query heads -> {n_kv} KV heads (group size {group_size})", fontsize=9
    )
    _style(ax, fig)
    fig.tight_layout()
    return fig


def plot_rope_rotation(rope, dim_pair: int = 0) -> plt.Figure:
    """Plot how one (cos, sin) frequency pair of the rotary embedding
    rotates across sequence positions - the angle `atan2(sin, cos)` at a
    given frequency index, which is what actually gets applied to a
    query/key vector's corresponding 2D subspace via `rotate_half`. Lower
    dim_pair indices rotate faster (higher frequency); higher indices are
    almost static across a short prompt, which is expected RoPE behaviour."""
    seq_len, head_dim = rope.cos.shape
    dim_pair = max(0, min(dim_pair, head_dim // 2 - 1))
    cos = rope.cos[:, dim_pair]
    sin = rope.sin[:, dim_pair]
    angles = np.unwrap(np.arctan2(sin, cos))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.2))
    ax1.plot(range(seq_len), angles, marker="o", color="#7dd3fc", markersize=4, linewidth=1.5)
    ax1.set_xlabel("sequence position")
    ax1.set_ylabel("rotation angle (rad)")
    ax1.set_title(f"Angle vs. position (freq pair {dim_pair})", fontsize=9)

    ax2.plot(cos, sin, marker="o", color="#f472b6", markersize=4, linewidth=1)
    for p in range(seq_len):
        ax2.annotate(str(p), (cos[p], sin[p]), fontsize=6, color=_TEXT)
    ax2.set_xlim(-1.1, 1.1)
    ax2.set_ylim(-1.1, 1.1)
    ax2.set_aspect("equal")
    ax2.set_xlabel("cos")
    ax2.set_ylabel("sin")
    ax2.set_title("Unit-circle position", fontsize=9)

    fig.suptitle(
        f"RoPE (theta={rope.theta:.0f}, head_dim={rope.head_dim}): rotation applied to "
        f"Q/K at this frequency pair",
        color=_TEXT,
        fontsize=10,
    )
    for ax in (ax1, ax2):
        _style(ax, fig)
    fig.tight_layout()
    return fig


GATED_MLP_MAX_DIMS = 48  # cap on intermediate dims shown, matching TRANSFORM_MAX_DIMS's intent


def plot_gated_mlp(gated_mlp, tokens: list, max_dims: int = GATED_MLP_MAX_DIMS) -> plt.Figure:
    """Show the gated-MLP path stage by stage: gate_proj -> activation
    -> elementwise product with up_proj -> down_proj, analogous in style
    to plot_transform_step's before/after/delta panels."""
    labels = _short(tokens)
    n = len(tokens)

    gate = np.asarray(gated_mlp.gate_output)[:, :max_dims]
    activated = np.asarray(gated_mlp.activated_gate)[:, :max_dims]
    up = np.asarray(gated_mlp.up_output)[:, :max_dims]
    product = np.asarray(gated_mlp.gated_product)[:, :max_dims]
    down = np.asarray(gated_mlp.down_output)[:, :max_dims]

    panels = [
        (gate, "gate_proj(x)"),
        (activated, "act_fn(gate_proj(x))"),
        (up, "up_proj(x)"),
        (product, "activated * up"),
        (down, "down_proj(...)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16, max(2.4, 0.32 * n + 1.0)))
    for ax, (mat, title) in zip(axes, panels):
        lim = max(float(np.abs(mat).max()), 1e-6)
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_xlabel(f"dim (first {mat.shape[1]})", fontsize=6)
        ax.set_title(title, fontsize=8)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors=_TEXT, labelsize=6)
        _style(ax, fig)
    fig.suptitle("Gated MLP: gate_proj -> activation -> (x up_proj) -> down_proj", color=_TEXT, fontsize=11)
    fig.tight_layout()
    return fig


def pipeline_html(run: RunCapture, current_layer: int) -> str:
    """Small inline HTML diagram: Prompt -> Tokens -> Embeddings -> Layer i..N -> LM Head -> Output."""
    def node(label, active=False):
        bg = "#7dd3fc" if active else "#2a2d36"
        fg = "#111318" if active else "#e6e6e6"
        return (
            f"<span style='background:{bg};color:{fg};padding:4px 10px;"
            f"border-radius:6px;font-size:12px;font-family:monospace;white-space:nowrap;'>"
            f"{label}</span>"
        )

    arrow = "<span style='color:#666;padding:0 4px;'>&rarr;</span>"
    n = len(run.layers)
    parts = [node("Prompt"), arrow, node(f"Tokens ({len(run.tokens)})"), arrow, node("Embeddings")]
    for i in range(n):
        parts.append(arrow)
        parts.append(node(f"Layer {i}", active=(i == current_layer)))
    parts.append(arrow)
    parts.append(node("LM Head"))
    parts.append(arrow)
    parts.append(node("Output"))
    return "<div style='display:flex;flex-wrap:wrap;align-items:center;gap:2px;'>" + "".join(parts) + "</div>"
