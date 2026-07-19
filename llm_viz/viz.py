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
