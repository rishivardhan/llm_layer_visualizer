"""Plain data containers for a single captured forward pass.

Kept dependency-free (only numpy) so they are cheap to pass around Gradio
callbacks and easy to unit test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TensorStats:
    """Summary statistics for a tensor, used instead of shipping raw values
    around the UI. Raw values remain available on request (see
    LayerCapture.output_hidden / input_hidden)."""

    shape: tuple
    mean: float
    std: float
    min: float
    max: float
    norm: float

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "TensorStats":
        arr = np.asarray(arr, dtype=np.float32)
        return cls(
            shape=tuple(arr.shape),
            mean=float(arr.mean()) if arr.size else 0.0,
            std=float(arr.std()) if arr.size else 0.0,
            min=float(arr.min()) if arr.size else 0.0,
            max=float(arr.max()) if arr.size else 0.0,
            norm=float(np.linalg.norm(arr)) if arr.size else 0.0,
        )


@dataclass
class TokenPrediction:
    token: str
    prob: float
    token_id: int = -1


@dataclass
class GatedMlpCapture:
    """Qwen2-style gated MLP intermediate values for one layer:
    `down_proj(act_fn(gate_proj(x)) * up_proj(x))`. `None` for architectures
    without a gated MLP (e.g. GPT-2)."""

    gate_output: np.ndarray  # (seq, intermediate) pre-activation gate_proj output
    up_output: np.ndarray  # (seq, intermediate) up_proj output
    activated_gate: np.ndarray  # (seq, intermediate) act_fn(gate_output)
    gated_product: np.ndarray  # (seq, intermediate) activated_gate * up_output
    down_output: np.ndarray  # (seq, hidden) down_proj(gated_product), == mlp_output


@dataclass
class GqaCapture:
    """Qwen2-style grouped-query-attention metadata for one layer: how many
    query heads share each KV head. `None` for architectures with plain
    multi-head attention (e.g. GPT-2, where num_kv_heads == num_heads)."""

    num_heads: int
    num_kv_heads: int
    num_kv_groups: int  # num_heads // num_kv_heads


@dataclass
class RopeCapture:
    """Qwen2-style rotary position embedding cache for one forward pass:
    the cos/sin tables `Qwen2RotaryEmbedding` produces from position ids,
    shared across all layers. `None` for architectures without RoPE."""

    cos: np.ndarray  # (seq, head_dim)
    sin: np.ndarray  # (seq, head_dim)
    theta: float
    head_dim: int


@dataclass
class LayerCapture:
    """Everything captured for a single transformer block during one
    forward pass, for one input sequence (batch size 1)."""

    index: int
    input_hidden: np.ndarray  # (seq, hidden) residual stream entering the layer
    output_hidden: np.ndarray  # (seq, hidden) residual stream leaving the layer
    attn_weights: np.ndarray  # (heads, seq, seq) softmax attention probabilities
    attn_output: np.ndarray  # (seq, hidden) attention sub-layer output (pre-residual-add)
    mlp_output: np.ndarray  # (seq, hidden) MLP sub-layer output (pre-residual-add)
    input_stats: TensorStats
    output_stats: TensorStats
    token_change_norms: np.ndarray  # (seq,) L2 norm of per-token delta this layer
    topk_tokens: list  # list[TokenPrediction] via logit-lens on this layer's output
    explanation: str
    gated_mlp: "GatedMlpCapture | None" = None  # Qwen2-only, see GatedMlpCapture
    gqa: "GqaCapture | None" = None  # Qwen2-only, see GqaCapture


@dataclass
class RunCapture:
    """Full record of tokenizing + forward-passing one prompt."""

    prompt: str
    model_name: str
    tokens: list  # list[str] decoded token pieces
    token_ids: list  # list[int]
    embeddings: np.ndarray  # (seq, hidden) input embeddings (wte + wpe)
    embed_stats: TensorStats
    layers: list = field(default_factory=list)  # list[LayerCapture]
    final_topk: list = field(default_factory=list)  # list[TokenPrediction], last position
    num_heads: int = 0
    hidden_size: int = 0
    intermediate_size: int = 0
    rope: "RopeCapture | None" = None  # Qwen2-only, see RopeCapture; shared across layers


@dataclass
class ComparisonResult:
    """Result of running one prompt through two models (one GPT-2-family,
    one Qwen2-family, in principle any two supported models) for the
    Model Comparison tab. Kept model-agnostic and Gradio-free so it's
    testable via `llm_viz.comparison.compare_models` alone."""

    prompt: str
    run_a: RunCapture
    run_b: RunCapture
    latency_a: float  # seconds, wall-clock around analyze()
    latency_b: float
    peak_memory_a: float  # bytes, see llm_viz/comparison.py for measurement method
    peak_memory_b: float
