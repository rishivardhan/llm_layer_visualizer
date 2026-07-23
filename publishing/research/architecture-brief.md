# Architecture Brief: LLM Layer Visualizer

Generated: 2026-07-21. Source: `publishing/research/project-analysis.md`.
Structured for direct consumption by the Diagram Generator.

## Components

1. **User (browser)** — interacts with the Gradio UI at
   `http://127.0.0.1:7860`.
2. **`app.py`** — Gradio UI: layout, callbacks, event wiring for both tabs
   (Layer Inspector, Ollama Quick Test).
3. **`llm_viz/model_runner.py` (`ModelRunner`)** — loads a `transformers`
   causal LM, registers forward hooks, runs forward passes, produces a
   `RunCapture`.
4. **`llm_viz/architectures.py` (`Architecture` adapters)** — per-family
   accessors (`GPT2`, `QWEN2`) telling `ModelRunner` where decoder blocks,
   attention/MLP submodules, final norm, and LM head live.
5. **Hugging Face Transformers model** (`AutoModelForCausalLM`) — the
   actual PyTorch model object; loaded with `attn_implementation="eager"`,
   `dtype=torch.float32`.
6. **`llm_viz/state.py`** — plain dataclasses (`TensorStats`,
   `LayerCapture`, `RunCapture`) that carry captured data between
   components.
7. **`llm_viz/viz.py`** — builds Matplotlib figures (attention heatmap, bar
   charts, hidden-state evolution, pipeline diagram, transform-step viewer)
   from a `RunCapture`.
8. **`llm_viz/utils.py`** — pure helper functions: tensor stats, token
   cleanup, softmax/top-k.
9. **`llm_viz/ollama_client.py`** — REST client for a locally running (or
   remote, user-specified) Ollama server; separate code path, no
   `ModelRunner` involvement.
10. **Ollama server** (external process) — serves GGUF models via its own
    C++ runtime; reached only over HTTP.
11. **Hugging Face Hub** (external) — one-time source of model checkpoint
    downloads for `ModelRunner`.

## Directional flow — Layer Inspector path

1. User enters a prompt and clicks Analyze in the browser → `app.py`
   callback fires.
2. `app.py` calls `get_runner(model_name)`, which constructs (or reuses a
   cached) `ModelRunner`.
3. `ModelRunner.__init__` calls `AutoModelForCausalLM.from_pretrained(...)`
   → downloads/loads weights from the Hugging Face Hub (first run only,
   then cached locally) and calls `get_architecture(model)` in
   `architectures.py` to select the matching `Architecture` adapter
   (`GPT2` or `QWEN2`), keyed on `model.config.model_type`.
4. `ModelRunner.analyze(prompt)` tokenizes the prompt and calls `_run()`.
5. `_run()` registers forward hooks (via the `Architecture` adapter's
   `get_attn`/`get_mlp`) on every decoder block, then calls the model with
   `output_hidden_states=True, output_attentions=True`.
6. Hooks capture attention-output and MLP-output tensors (`.detach()`,
   read-only) into a local dict; handles are removed immediately after the
   forward pass completes.
7. `_run()` combines the hook captures with `outputs.hidden_states` and
   `outputs.attentions` to build one `LayerCapture` per block — including
   per-token delta norms (`llm_viz/utils.py::per_token_delta_norms`) and
   logit-lens top-k predictions (via the `Architecture`'s
   `get_final_norm`/`get_lm_head`).
8. All `LayerCapture`s plus embeddings and final-layer top-k predictions
   are assembled into one `RunCapture` (`llm_viz/state.py`).
9. `app.py` passes the `RunCapture` to `llm_viz/viz.py` functions to build
   the pipeline diagram, attention heatmap, bar charts, and hidden-state
   evolution plot for the currently selected layer/token/head.
10. Gradio renders the resulting figures and text back to the user's
    browser.
11. For live generation, steps 4–10 repeat once per new token
    (`generate_stream`), re-running the full forward pass each time.

## Directional flow — Ollama Quick Test path

1. User selects a server URL and clicks refresh → `app.py` calls
   `ollama_client.list_models(base_url)` → `GET {base_url}/api/tags` on the
   Ollama server → populates the model dropdown.
2. User enters a prompt and starts generation → `app.py` calls
   `ollama_client.generate_stream(model, prompt, base_url, ...)` →
   `POST {base_url}/api/generate` (streamed NDJSON) → tokens are yielded
   back to `app.py` and rendered live in the browser as they arrive, along
   with Ollama's own timing fields on the final chunk (load/eval
   durations).
3. Optionally, `app.py` calls `ollama_client.try_top_alternatives(...)` →
   `POST {base_url}/v1/completions` with `logprobs` requested — returns
   parsed alternatives if the server version supports it, `None`
   (surfaced honestly in the UI) if not.
4. This path never touches `ModelRunner`, `architectures.py`, or any
   forward hooks — there is no PyTorch model object involved at all.

## Key decisions to visualize

- The `Architecture` adapter as the single seam between
  architecture-agnostic code (`model_runner.py`, everything downstream) and
  the two registered families (GPT-2, Qwen2).
- The hook lifecycle: register → forward pass → capture → remove,
  emphasizing "read-only, no weight mutation."
- The hard separation between the Layer Inspector path (full internals via
  `transformers` + hooks) and the Ollama Quick Test path (HTTP-only black
  box, no internals).
