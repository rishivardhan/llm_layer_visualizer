"""Thin client for a locally running Ollama server.

This is deliberately a *black box* integration: Ollama serves GGUF models
through its own C++ runtime, not as a `torch.nn.Module`, so there is no
Python model object to attach forward hooks to and no way to recover
per-layer hidden states or attention weights. This module only ever
surfaces what Ollama's HTTP API actually exposes - generated text and its
own performance diagnostics (and, best-effort, next-token alternatives if
the server version supports it) - and is intentionally kept separate from
`model_runner.py`, which does real layer-by-layer introspection against a
`transformers` model.
"""
from __future__ import annotations

import json
from typing import Iterator, Optional

import requests

DEFAULT_BASE_URL = "http://localhost:11434"
_LIST_TIMEOUT = 5  # seconds; local daemon, should answer instantly if up
_CONNECT_TIMEOUT = 5


class OllamaError(RuntimeError):
    """Raised for anything that stops us talking to the Ollama server:
    it isn't running, the URL is wrong, or it returned an error."""


def list_models(base_url: str = DEFAULT_BASE_URL) -> list:
    """Equivalent of `ollama list`, via the REST API (more robust than
    shelling out to the CLI and parsing table output)."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        resp = requests.get(url, timeout=_LIST_TIMEOUT)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(
            f"Could not reach Ollama at {base_url}. Is the Ollama app / "
            f"`ollama serve` running?"
        ) from e
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Ollama returned an error: {e}") from e

    try:
        data = resp.json()
    except ValueError as e:
        raise OllamaError("Ollama returned a response that wasn't valid JSON.") from e

    names = sorted(m["name"] for m in data.get("models", []))
    return names


def generate_stream(
    model: str,
    prompt: str,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.7,
    max_tokens: int = 60,
) -> Iterator[dict]:
    """Stream generation from Ollama's native /api/generate endpoint.
    Yields one dict per NDJSON line Ollama sends; the final one has
    done=True plus timing fields (load_duration, eval_count,
    eval_duration, ...) used for the diagnostics panel."""
    url = base_url.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    try:
        resp = requests.post(url, json=payload, stream=True, timeout=(_CONNECT_TIMEOUT, None))
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise OllamaError(
            f"Could not reach Ollama at {base_url}. Is the Ollama app / `ollama serve` running?"
        ) from e
    except requests.exceptions.RequestException as e:
        raise OllamaError(f"Ollama returned an error: {e}") from e

    for line in resp.iter_lines():
        if not line:
            continue
        try:
            chunk = json.loads(line)
        except ValueError:
            continue
        if "error" in chunk:
            raise OllamaError(f"Ollama error: {chunk['error']}")
        yield chunk


def try_top_alternatives(
    model: str,
    prompt: str,
    base_url: str = DEFAULT_BASE_URL,
    top_k: int = 5,
) -> Optional[list]:
    """Best-effort: ask the OpenAI-compatible /v1/completions endpoint for
    next-token logprobs. Returns list[(token_str, prob)] if this Ollama
    version supports it, or None if the field is simply absent - callers
    must treat None as "unavailable", not an error, since most Ollama
    builds today don't return logprobs here."""
    url = base_url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 1,
        "temperature": 0,
        "logprobs": top_k,
        "echo": False,
    }
    try:
        resp = requests.post(url, json=payload, timeout=(_CONNECT_TIMEOUT, 30))
        resp.raise_for_status()
        data = resp.json()
    except (requests.exceptions.RequestException, ValueError):
        return None

    try:
        logprobs = data["choices"][0]["logprobs"]["top_logprobs"][0]
    except (KeyError, IndexError, TypeError):
        return None

    import math

    return sorted(((tok, math.exp(lp)) for tok, lp in logprobs.items()), key=lambda kv: -kv[1])
