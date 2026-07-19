"""Unit tests for the Ollama client, mocked so the suite doesn't depend on
an actual Ollama server being installed or running."""
import json
from unittest.mock import MagicMock, patch

import pytest
import requests

from llm_viz import ollama_client


def _fake_response(json_data=None, status_code=200, lines=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data
    resp.iter_lines.return_value = lines or []
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(f"{status_code} error")
    else:
        resp.raise_for_status.side_effect = None
    return resp


def test_list_models_returns_sorted_names():
    payload = {"models": [{"name": "b:latest"}, {"name": "a:latest"}]}
    with patch("llm_viz.ollama_client.requests.get", return_value=_fake_response(payload)):
        names = ollama_client.list_models()
    assert names == ["a:latest", "b:latest"]


def test_list_models_empty_is_not_an_error():
    with patch("llm_viz.ollama_client.requests.get", return_value=_fake_response({"models": []})):
        assert ollama_client.list_models() == []


def test_list_models_connection_error_raises_ollama_error():
    with patch(
        "llm_viz.ollama_client.requests.get",
        side_effect=requests.exceptions.ConnectionError("refused"),
    ):
        with pytest.raises(ollama_client.OllamaError):
            ollama_client.list_models()


def test_list_models_non_json_response_raises_ollama_error():
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.side_effect = None
    resp.json.side_effect = ValueError("not json")
    with patch("llm_viz.ollama_client.requests.get", return_value=resp):
        with pytest.raises(ollama_client.OllamaError):
            ollama_client.list_models()


def test_generate_stream_yields_parsed_chunks_and_stops_at_done():
    lines = [
        json.dumps({"response": "Paris", "done": False}).encode(),
        json.dumps({"response": "", "done": True, "eval_count": 3, "eval_duration": 1_000_000_000}).encode(),
    ]
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.side_effect = None
    resp.iter_lines.return_value = lines
    with patch("llm_viz.ollama_client.requests.post", return_value=resp):
        chunks = list(ollama_client.generate_stream("some-model", "hi"))
    assert len(chunks) == 2
    assert chunks[0]["response"] == "Paris"
    assert chunks[-1]["done"] is True
    assert chunks[-1]["eval_count"] == 3


def test_generate_stream_raises_on_error_field():
    lines = [json.dumps({"error": "model not found"}).encode()]
    resp = MagicMock()
    resp.status_code = 200
    resp.raise_for_status.side_effect = None
    resp.iter_lines.return_value = lines
    with patch("llm_viz.ollama_client.requests.post", return_value=resp):
        with pytest.raises(ollama_client.OllamaError):
            list(ollama_client.generate_stream("missing-model", "hi"))


def test_generate_stream_connection_error_raises_ollama_error():
    with patch(
        "llm_viz.ollama_client.requests.post",
        side_effect=requests.exceptions.ConnectionError("refused"),
    ):
        with pytest.raises(ollama_client.OllamaError):
            list(ollama_client.generate_stream("some-model", "hi"))


def test_try_top_alternatives_returns_none_when_field_absent():
    payload = {"choices": [{"text": "Paris", "index": 0}]}
    with patch("llm_viz.ollama_client.requests.post", return_value=_fake_response(payload)):
        assert ollama_client.try_top_alternatives("some-model", "hi") is None


def test_try_top_alternatives_returns_none_on_request_failure():
    with patch(
        "llm_viz.ollama_client.requests.post",
        side_effect=requests.exceptions.ConnectionError("refused"),
    ):
        assert ollama_client.try_top_alternatives("some-model", "hi") is None


def test_try_top_alternatives_parses_and_sorts_by_probability():
    import math

    payload = {
        "choices": [
            {
                "logprobs": {
                    "top_logprobs": [{"low": math.log(0.1), "high": math.log(0.7)}],
                }
            }
        ]
    }
    with patch("llm_viz.ollama_client.requests.post", return_value=_fake_response(payload)):
        alts = ollama_client.try_top_alternatives("some-model", "hi")
    assert alts[0][0] == "high"
    assert alts[0][1] == pytest.approx(0.7)
    assert alts[1][0] == "low"
