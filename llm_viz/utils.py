"""Small stateless helpers: tensor summarization and display formatting."""
from __future__ import annotations

import numpy as np


def clean_token(tok) -> str:
    """Make a BPE token piece readable (GPT-2 uses 'Ġ' for a leading space).
    `convert_ids_to_tokens` can return None for an id outside what a given
    tokenizer actually covers (some tiny/test checkpoints declare a larger
    vocab_size than their tokenizer has entries for), so that's handled
    explicitly rather than left to crash `.replace()`."""
    if tok is None:
        return "<unk>"
    return tok.replace("Ġ", " ").replace("Ċ", "\\n").replace("ĉ", "\\t") or "<empty>"


def per_token_delta_norms(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """L2 norm of the change at each sequence position between two
    (seq, hidden) tensors of identical shape."""
    before = np.asarray(before, dtype=np.float32)
    after = np.asarray(after, dtype=np.float32)
    if before.shape != after.shape:
        raise ValueError(f"shape mismatch: {before.shape} vs {after.shape}")
    return np.linalg.norm(after - before, axis=-1)


def most_changed_indices(delta_norms: np.ndarray, top_n: int = 5) -> list:
    order = np.argsort(-delta_norms)
    return [int(i) for i in order[:top_n]]


def softmax_topk(logits: np.ndarray, tokenizer, k: int = 5) -> list:
    """logits: 1D array over vocab for a single position. Returns
    list[(token_id, token_str, prob)] sorted by probability descending."""
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max()
    probs = np.exp(logits)
    probs = probs / probs.sum()
    top_idx = np.argsort(-probs)[:k]
    out = []
    for idx in top_idx:
        tok = tokenizer.convert_ids_to_tokens(int(idx))
        out.append((int(idx), clean_token(tok), float(probs[idx])))
    return out


def format_stats(stats) -> str:
    return (
        f"shape={tuple(stats.shape)}  "
        f"mean={stats.mean:.4f}  std={stats.std:.4f}  "
        f"min={stats.min:.4f}  max={stats.max:.4f}  L2-norm={stats.norm:.3f}"
    )


def downcast(arr: np.ndarray) -> np.ndarray:
    """Store activations as float32 numpy (not float64) to keep memory low."""
    return np.asarray(arr, dtype=np.float32)
