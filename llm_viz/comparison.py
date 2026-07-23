"""Runs one prompt through two loaded models and packages the results for
side-by-side comparison - kept Gradio-free (plain function + dataclass) so
it's directly testable, matching the pattern of model_runner.py/viz.py.

Latency is wall-clock around `ModelRunner.analyze()` via
`time.perf_counter()`. Peak memory uses `tracemalloc` for a CPU/Python-level
number always; if CUDA is available, `torch.cuda.max_memory_allocated()`
(reset via `torch.cuda.reset_peak_memory_stats()` before each run) is added
on top, since tracemalloc alone can't see GPU allocations. On a CPU-only
box this degrades gracefully to tracemalloc-only numbers - never an error.
"""
from __future__ import annotations

import time
import tracemalloc

import torch

from .model_runner import ModelRunner
from .state import ComparisonResult


def _measure(runner: ModelRunner, prompt: str, top_k: int):
    has_cuda = torch.cuda.is_available()
    if has_cuda:
        torch.cuda.reset_peak_memory_stats(runner.device)

    tracemalloc.start()
    start = time.perf_counter()
    try:
        run = runner.analyze(prompt, top_k=top_k)
    finally:
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    peak_memory = float(peak)
    if has_cuda:
        peak_memory += float(torch.cuda.max_memory_allocated(runner.device))

    return run, elapsed, peak_memory


def compare_models(
    prompt: str,
    runner_a: ModelRunner,
    runner_b: ModelRunner,
    top_k: int = 5,
) -> ComparisonResult:
    """Run `prompt` through two already-loaded ModelRunners and return a
    ComparisonResult. Callers (app.py) own the ModelRunner cache so
    switching to comparison mode doesn't needlessly reload a model already
    loaded for the Layer Inspector tab."""
    if not prompt or not prompt.strip():
        raise ValueError("Prompt must not be empty.")

    run_a, latency_a, peak_a = _measure(runner_a, prompt, top_k)
    run_b, latency_b, peak_b = _measure(runner_b, prompt, top_k)

    return ComparisonResult(
        prompt=prompt,
        run_a=run_a,
        run_b=run_b,
        latency_a=latency_a,
        latency_b=latency_b,
        peak_memory_a=peak_a,
        peak_memory_b=peak_b,
    )


def architecture_metadata_rows(runner_a: ModelRunner, runner_b: ModelRunner) -> list:
    """Rows of (metric, value_a, value_b) for a side-by-side metadata
    table. GPT-2 has no separate KV-head count (plain multi-head
    attention, not GQA) - shown as 'n/a (MHA)' rather than a wrong number
    or a crash."""

    def kv_heads(runner: ModelRunner) -> str:
        get_kv = getattr(runner.arch, "get_num_kv_heads", None)
        if get_kv is None:
            return "n/a (MHA)"
        return str(get_kv(runner.model.config))

    return [
        ("Architecture", runner_a.arch.name, runner_b.arch.name),
        ("Model", runner_a.model_name, runner_b.model_name),
        ("Layers", str(runner_a.num_layers), str(runner_b.num_layers)),
        ("Hidden size", str(runner_a.hidden_size), str(runner_b.hidden_size)),
        ("Intermediate size", str(runner_a.intermediate_size), str(runner_b.intermediate_size)),
        ("Attention heads", str(runner_a.num_heads), str(runner_b.num_heads)),
        ("KV heads", kv_heads(runner_a), kv_heads(runner_b)),
    ]


def final_topk_agreement(result: ComparisonResult) -> float:
    """Fraction of the smaller model's top-k predicted tokens (by decoded
    string) that also appear in the other model's top-k, for the final
    position. A rough, vocab-agnostic divergence signal - the two models
    use different tokenizers, so token *ids* aren't comparable, only the
    decoded strings are."""
    tokens_a = {p.token.strip() for p in result.run_a.final_topk}
    tokens_b = {p.token.strip() for p in result.run_b.final_topk}
    if not tokens_a or not tokens_b:
        return 0.0
    shared = tokens_a & tokens_b
    smaller = min(len(tokens_a), len(tokens_b))
    return len(shared) / smaller if smaller else 0.0
