"""One-command Gradio app: live, layer-by-layer visualization of how a
local transformer LLM processes a prompt.

Run with:  python app.py
"""
from __future__ import annotations

import os
import time

from dotenv import load_dotenv

load_dotenv()  # picks up HUGGINGFACE_TOKEN from a local .env, if present
if os.environ.get("HUGGINGFACE_TOKEN") and not os.environ.get("HF_TOKEN"):
    # huggingface_hub / transformers read HF_TOKEN automatically; this just
    # lets .env use the more readable HUGGINGFACE_TOKEN name.
    os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_TOKEN"]

import gradio as gr

from llm_viz import ollama_client
from llm_viz.comparison import architecture_metadata_rows, compare_models, final_topk_agreement
from llm_viz.model_runner import SUPPORTED_MODELS, LowMemoryError, ModelRunner, UnsupportedModelError
from llm_viz.utils import format_stats
from llm_viz.viz import (
    TRANSFORM_MAX_DIMS,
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

DEFAULT_MODEL = "distilgpt2"
DEFAULT_COMPARISON_MODEL_A = "distilgpt2"
DEFAULT_COMPARISON_MODEL_B = "Qwen/Qwen2.5-0.5B"
RAW_DIMS_SHOWN = 16  # cap raw-tensor table width to keep it readable/light

# Keyed by (model_name, load_in_4bit) so toggling quantization doesn't
# silently reuse a differently-loaded model under the same name.
_runner_cache: dict[tuple, ModelRunner] = {}


def get_runner(model_name: str, load_in_4bit: bool = False) -> ModelRunner:
    key = (model_name, bool(load_in_4bit))
    if key not in _runner_cache:
        try:
            _runner_cache[key] = ModelRunner(model_name, load_in_4bit=load_in_4bit)
        except (UnsupportedModelError, LowMemoryError) as e:
            raise gr.Error(str(e)) from e
        except Exception as e:  # noqa: BLE001 - surface any load failure to the UI
            raise gr.Error(f"Could not load model '{model_name}': {e}") from e
    return _runner_cache[key]


def token_choice_label(i: int, tok: str) -> str:
    return f"{i}: {tok.strip() or chr(183)}"


def parse_token_index(choice: str) -> int:
    try:
        return int(choice.split(":", 1)[0])
    except (ValueError, AttributeError, IndexError):
        return 0


def head_choices(num_heads: int) -> list:
    return ["mean"] + [str(h) for h in range(num_heads)]


# ---------------------------------------------------------------------- #
# Core callbacks (Layer Inspector tab - transformers models, full internals)
# ---------------------------------------------------------------------- #
def on_analyze(prompt, model_name, top_k, load_in_4bit):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a non-empty prompt first.")
    runner = get_runner(model_name, load_in_4bit=bool(load_in_4bit))
    try:
        run = runner.analyze(prompt, top_k=int(top_k))
    except LowMemoryError as e:
        raise gr.Error(str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"Forward pass failed: {e}") from e

    n_layers = len(run.layers)
    token_choices = [token_choice_label(i, t) for i, t in enumerate(run.tokens)]
    heads = head_choices(run.num_heads)
    n_transform_steps = 2 * n_layers + 1
    is_qwen2 = runner.arch.name == "qwen2"

    return (
        run,
        gr.update(minimum=0, maximum=max(n_layers - 1, 0), value=0, interactive=True),
        gr.update(choices=token_choices, value=token_choices[-1]),
        gr.update(choices=heads, value="mean"),
        pipeline_html(run, 0),
        f"Tokenized into {len(run.tokens)} tokens: " + " | ".join(t.strip() or "·" for t in run.tokens),
        gr.update(minimum=0, maximum=max(n_transform_steps - 1, 0), value=0, interactive=True),
        gr.update(visible=is_qwen2),
    )


def render_qwen2_internals(run, layer_choice):
    """Populate the Qwen2-only accordion (GQA diagram, RoPE plot, gated-MLP
    panel) for the currently-selected layer. Returns empty updates for
    GPT-2 runs (or no run yet) so the accordion just shows nothing rather
    than stale data from a previous Qwen2 run."""
    empty = gr.update(value=None)
    if run is None or not run.layers:
        return empty, empty, empty

    layer_idx = int(layer_choice or 0)
    layer_idx = max(0, min(layer_idx, len(run.layers) - 1))
    layer = run.layers[layer_idx]

    if layer.gqa is None or run.rope is None or layer.gated_mlp is None:
        return empty, empty, empty

    gqa_fig = plot_gqa_diagram(layer.gqa, title=f"Layer {layer_idx} grouped-query attention")
    rope_fig = plot_rope_rotation(run.rope, dim_pair=0)
    mlp_fig = plot_gated_mlp(layer.gated_mlp, run.tokens)
    return gqa_fig, rope_fig, mlp_fig


def render_layer(run, layer_choice, token_choice, head_choice, show_raw):
    if run is None or not run.layers:
        empty = gr.update(value=None)
        return ("Run an analysis first.", empty, empty, empty, empty, "", "", gr.update(visible=False, value=None))

    layer_idx = int(layer_choice)
    layer_idx = max(0, min(layer_idx, len(run.layers) - 1))
    layer = run.layers[layer_idx]
    token_idx = parse_token_index(token_choice) if token_choice else len(run.tokens) - 1
    token_idx = max(0, min(token_idx, len(run.tokens) - 1))

    stats_text = (
        f"Input residual stream:  {format_stats(layer.input_stats)}\n"
        f"Output residual stream: {format_stats(layer.output_stats)}"
    )

    most_changed_fig = plot_most_changed_tokens(layer, run.tokens)
    attn_fig = plot_attention_heatmap(layer, run.tokens, head=head_choice or "mean")
    evo_fig = plot_hidden_state_evolution(run, token_idx)
    topk_fig = plot_topk_tokens(layer.topk_tokens, f"Layer {layer_idx} logit-lens: top next-token guesses")
    pipeline = pipeline_html(run, layer_idx)

    raw_update = gr.update(visible=False, value=None)
    if show_raw:
        vec_len = min(RAW_DIMS_SHOWN, layer.output_hidden.shape[1])
        headers = ["token"] + [f"d{d}" for d in range(vec_len)]
        rows = []
        for i, tok in enumerate(run.tokens):
            row = [tok.strip() or "·"] + [round(float(v), 3) for v in layer.output_hidden[i, :vec_len]]
            rows.append(row)
        raw_update = gr.update(visible=True, value=rows, headers=headers)

    return stats_text, most_changed_fig, attn_fig, evo_fig, topk_fig, layer.explanation, pipeline, raw_update


def transform_total_steps(run) -> int:
    if run is None or not run.layers:
        return 1
    return 2 * len(run.layers) + 1


def render_transform_step(run, step_choice):
    """Render the exact residual-stream update happening at one atomic
    step of the forward pass (embeddings, or one layer's attention-add /
    MLP-add), so the input-to-output transformation can be watched in
    real time instead of only comparing whole-layer input/output."""
    if run is None or not run.layers:
        return gr.update(value=None), "Run an analysis first.", ""

    steps = build_transform_steps(run)
    idx = int(step_choice or 0)
    idx = max(0, min(idx, len(steps) - 1))
    step = steps[idx]

    fig = plot_transform_step(step, run.tokens)
    desc = transform_step_description(step, run.tokens)
    label = f"**Step {idx} / {len(steps) - 1} - {step['label']}**"
    return fig, desc, label


def step_transform(run, current, delta):
    if run is None or not run.layers:
        return gr.update()
    total = transform_total_steps(run)
    new_val = int(current or 0) + delta
    new_val = max(0, min(new_val, total - 1))
    return gr.update(value=new_val)


def toggle_transform_play(playing):
    new_playing = not playing
    label = "⏸ Pause" if new_playing else "▶ Play"
    return new_playing, label, gr.update(active=new_playing)


def advance_transform_tick(run, current):
    if run is None or not run.layers:
        return gr.update(), False, gr.update(active=False)
    total = transform_total_steps(run)
    new_val = int(current or 0) + 1
    if new_val > total - 1:
        return gr.update(value=total - 1), False, gr.update(active=False)
    return gr.update(value=new_val), True, gr.update(active=True)


def step_layer(run, current, delta):
    if run is None or not run.layers:
        return gr.update()
    new_val = int(current or 0) + delta
    new_val = max(0, min(new_val, len(run.layers) - 1))
    return gr.update(value=new_val)


def toggle_play(playing):
    new_playing = not playing
    label = "⏸ Pause" if new_playing else "▶ Play"
    return new_playing, label, gr.update(active=new_playing)


def advance_on_tick(run, current):
    if run is None or not run.layers:
        return gr.update(), False, gr.update(active=False)
    n = len(run.layers)
    new_val = int(current or 0) + 1
    if new_val > n - 1:
        return gr.update(value=n - 1), False, gr.update(active=False)
    return gr.update(value=new_val), True, gr.update(active=True)


def update_timer_speed(speed):
    return gr.update(value=speed)


# ---------------------------------------------------------------------- #
# Live generation (Layer Inspector tab)
# ---------------------------------------------------------------------- #
def do_generate(prompt, model_name, max_new_tokens, do_sample, temperature, speed):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a non-empty prompt first.")
    runner = get_runner(model_name)
    try:
        last_run = None
        for capture in runner.generate_stream(
            prompt,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
        ):
            last_run = capture
            n_layers = len(capture.layers)
            n_transform_steps = 2 * n_layers + 1
            token_choices = [token_choice_label(i, t) for i, t in enumerate(capture.tokens)]
            yield (
                capture,
                capture.prompt,
                gr.update(minimum=0, maximum=max(n_layers - 1, 0), value=n_layers - 1),
                gr.update(choices=token_choices, value=token_choices[-1]),
                gr.update(minimum=0, maximum=max(n_transform_steps - 1, 0), value=n_transform_steps - 1),
            )
            time.sleep(max(0.0, float(speed)))
        if last_run is None:
            raise gr.Error("Generation produced no tokens.")
    except gr.Error:
        raise
    except LowMemoryError as e:
        raise gr.Error(str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"Generation failed: {e}") from e


# ---------------------------------------------------------------------- #
# Model Comparison tab
# ---------------------------------------------------------------------- #
def do_compare(prompt, model_a_name, model_b_name):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a non-empty prompt first.")
    runner_a = get_runner(model_a_name)
    runner_b = get_runner(model_b_name)
    try:
        result = compare_models(prompt, runner_a, runner_b)
    except LowMemoryError as e:
        raise gr.Error(str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"Comparison failed: {e}") from e

    rows = architecture_metadata_rows(runner_a, runner_b)
    agreement = final_topk_agreement(result)

    summary = (
        f"**{model_a_name}**: {result.latency_a:.3f}s, "
        f"{result.peak_memory_a / 1e6:.1f} MB peak  |  "
        f"**{model_b_name}**: {result.latency_b:.3f}s, "
        f"{result.peak_memory_b / 1e6:.1f} MB peak\n\n"
        f"Final-position top-k token overlap (by decoded string, not token id, since the "
        f"two models use different tokenizers): **{agreement:.0%}**"
    )

    tokens_a_md = "**Model A tokens:** " + " | ".join(t.strip() or "·" for t in result.run_a.tokens)
    tokens_b_md = "**Model B tokens:** " + " | ".join(t.strip() or "·" for t in result.run_b.tokens)

    topk_a_fig = plot_topk_tokens(result.run_a.final_topk, f"{model_a_name}: final top-k")
    topk_b_fig = plot_topk_tokens(result.run_b.final_topk, f"{model_b_name}: final top-k")
    evo_a_fig = plot_hidden_state_evolution(result.run_a, len(result.run_a.tokens) - 1)
    evo_b_fig = plot_hidden_state_evolution(result.run_b, len(result.run_b.tokens) - 1)

    return (
        summary,
        rows,
        tokens_a_md,
        tokens_b_md,
        topk_a_fig,
        topk_b_fig,
        evo_a_fig,
        evo_b_fig,
    )


# ---------------------------------------------------------------------- #
# Ollama Quick Test tab - black-box diagnostics against any pulled model
# ---------------------------------------------------------------------- #
def format_ollama_diagnostics(final_chunk: dict) -> str:
    ns = 1e9
    total = final_chunk.get("total_duration", 0) / ns
    load = final_chunk.get("load_duration", 0) / ns
    p_count = final_chunk.get("prompt_eval_count", 0)
    p_dur = final_chunk.get("prompt_eval_duration", 0) / ns
    e_count = final_chunk.get("eval_count", 0)
    e_dur = final_chunk.get("eval_duration", 0) / ns
    p_rate = p_count / p_dur if p_dur > 0 else 0.0
    e_rate = e_count / e_dur if e_dur > 0 else 0.0
    return (
        f"Model load time:   {load:.2f}s\n"
        f"Prompt processing: {p_count} tokens in {p_dur:.2f}s ({p_rate:.1f} tok/s)\n"
        f"Generation:        {e_count} tokens in {e_dur:.2f}s ({e_rate:.1f} tok/s)\n"
        f"Total wall time:   {total:.2f}s"
    )


def format_alternatives(alts) -> str:
    if alts is None:
        return (
            "_Next-token alternatives aren't shown: this Ollama server/version doesn't "
            "return logprobs. Only generated text and timing stats are available in "
            "black-box mode._"
        )
    lines = ["**Top next-token alternatives (for the prompt, from Ollama):**"]
    for tok, prob in alts[:5]:
        lines.append(f"- `{tok!r}` — {prob:.1%}")
    return "\n".join(lines)


def refresh_ollama_models(base_url):
    try:
        models = ollama_client.list_models(base_url)
    except ollama_client.OllamaError as e:
        return gr.update(choices=[], value=None), f"⚠️ {e}"
    if not models:
        return (
            gr.update(choices=[], value=None),
            f"⚠️ Connected to {base_url}, but no models are pulled yet. Run `ollama pull <model>` first.",
        )
    return gr.update(choices=models, value=models[0]), f"✅ Connected — {len(models)} model(s) found."


def do_ollama_generate(base_url, model, prompt, max_tokens, temperature):
    if not model:
        raise gr.Error("No Ollama model selected. Click 'Refresh model list' first.")
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a non-empty prompt first.")

    text = ""
    final_chunk = None
    try:
        for chunk in ollama_client.generate_stream(
            model,
            prompt,
            base_url=base_url,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
        ):
            text += chunk.get("response", "")
            if chunk.get("done"):
                final_chunk = chunk
            yield text, gr.update(), gr.update()
    except ollama_client.OllamaError as e:
        raise gr.Error(str(e)) from e

    diagnostics = format_ollama_diagnostics(final_chunk) if final_chunk else "(no timing data returned)"
    alts = ollama_client.try_top_alternatives(model, prompt, base_url=base_url)
    yield text, diagnostics, format_alternatives(alts)


# ---------------------------------------------------------------------- #
# UI
# ---------------------------------------------------------------------- #
def build_app() -> gr.Blocks:
    with gr.Blocks(title="LLM Layer Visualizer") as demo:
        run_state = gr.State(None)
        playing_state = gr.State(False)
        transform_playing_state = gr.State(False)

        gr.Markdown(
            "# LLM Layer Visualizer\n"
            "Watch a small local transformer process a prompt, layer by layer — tokenization, "
            "embeddings, attention, MLP, residual updates, and next-token predictions. "
            "Everything runs locally; no data leaves your machine."
        )

        with gr.Tabs():
            with gr.Tab("🔬 Layer Inspector"):
                gr.Markdown(
                    "Full layer-by-layer internals via Hugging Face Transformers + forward "
                    "hooks — attention, MLP, residual stream, logit lens."
                )
                with gr.Row():
                    model_dd = gr.Dropdown(SUPPORTED_MODELS, value=DEFAULT_MODEL, label="Model")
                    top_k_slider = gr.Slider(1, 10, value=5, step=1, label="Top-k predictions to show")
                load_4bit_cb = gr.Checkbox(
                    value=False,
                    label="Load in 4-bit (requires CUDA GPU + bitsandbytes; off by default)",
                )

                prompt_box = gr.Textbox(
                    label="Prompt", value="The capital of France is", lines=2, placeholder="Type a prompt…"
                )
                analyze_btn = gr.Button("Analyze ▸", variant="primary")
                token_summary = gr.Markdown(visible=True)

                pipeline_view = gr.HTML()

                gr.Markdown("## Layer inspector")
                with gr.Row():
                    prev_btn = gr.Button("◀ Prev layer")
                    layer_slider = gr.Slider(0, 1, value=0, step=1, label="Layer", interactive=False)
                    next_btn = gr.Button("Next layer ▶")
                with gr.Row():
                    play_btn = gr.Button("▶ Play")
                    speed_slider = gr.Slider(0.2, 3.0, value=0.8, step=0.1, label="Play speed (sec/layer)")
                    token_dd = gr.Dropdown(choices=[], label="Token to trace")
                    head_dd = gr.Dropdown(choices=["mean"], value="mean", label="Attention head")

                timer = gr.Timer(0.8, active=False)

                stats_box = gr.Textbox(label="Input / output tensor shape & statistics", lines=2, interactive=False)
                explanation_box = gr.Textbox(label="What this layer consumed & produced", lines=3, interactive=False)

                with gr.Row():
                    attn_plot = gr.Plot(label="Attention heatmap")
                    changed_plot = gr.Plot(label="Most-changed tokens")
                with gr.Row():
                    evo_plot = gr.Plot(label="Hidden-state evolution (selected token)")
                    topk_plot = gr.Plot(label="Top predicted next tokens (logit lens)")

                raw_toggle = gr.Checkbox(label="Show raw hidden-state values (first dims, this layer)", value=False)
                raw_table = gr.Dataframe(visible=False, label="Raw output hidden state (truncated)")

                with gr.Accordion("🔬 Visualize Internal Transformation (optional)", open=False):
                    gr.Markdown(
                        "Watch the *exact* update happening to the residual stream at each atomic "
                        "step of the forward pass: embeddings, then attention-add and MLP-add for "
                        "every layer. Each step's *After* is the next step's *Before* — this is the "
                        "real, un-summarized input-to-output transformation, truncated to the first "
                        f"{TRANSFORM_MAX_DIMS} hidden dimensions so it stays readable."
                    )
                    with gr.Row():
                        transform_prev_btn = gr.Button("◀ Prev step")
                        transform_step_slider = gr.Slider(
                            0, 1, value=0, step=1, label="Transformation step", interactive=False
                        )
                        transform_next_btn = gr.Button("Next step ▶")
                    with gr.Row():
                        transform_play_btn = gr.Button("▶ Play")
                        transform_speed_slider = gr.Slider(
                            0.2, 3.0, value=0.6, step=0.1, label="Play speed (sec/step)"
                        )
                    transform_timer = gr.Timer(0.6, active=False)
                    transform_label = gr.Markdown()
                    transform_plot = gr.Plot(label="Residual stream: before / after / change")
                    transform_desc = gr.Textbox(label="What just happened", lines=3, interactive=False)

                with gr.Accordion(
                    "🧩 Qwen2 internals (GQA / RoPE / gated MLP)", open=False, visible=False
                ) as qwen2_accordion:
                    gr.Markdown(
                        "Qwen2-specific structure GPT-2 doesn't have: **grouped-query attention** "
                        "(fewer key/value heads than query heads, shared in groups), **RoPE** "
                        "(rotary position embeddings applied to queries/keys instead of learned "
                        "positional embeddings), and a **gated MLP** "
                        "(`down_proj(act_fn(gate_proj(x)) * up_proj(x))` instead of a single dense "
                        "MLP). This section only appears for Qwen2-family models."
                    )
                    with gr.Row():
                        qwen2_gqa_plot = gr.Plot(label="Grouped-query attention (this layer)")
                        qwen2_rope_plot = gr.Plot(label="RoPE rotation (frequency pair 0, whole prompt)")
                    qwen2_mlp_plot = gr.Plot(label="Gated MLP path (this layer)")

                gr.Markdown("## Live generation")
                with gr.Row():
                    max_new_tokens_slider = gr.Slider(1, 60, value=15, step=1, label="Max new tokens")
                    do_sample_cb = gr.Checkbox(value=False, label="Sample (unchecked = greedy)")
                    temperature_slider = gr.Slider(0.1, 2.0, value=1.0, step=0.1, label="Temperature")
                generate_btn = gr.Button("Generate ▸ (live)")
                generated_box = gr.Textbox(label="Generated text", lines=3, interactive=False)

                # -- wiring (Layer Inspector) ---------------------------------
                layer_outputs = [
                    stats_box,
                    changed_plot,
                    attn_plot,
                    evo_plot,
                    topk_plot,
                    explanation_box,
                    pipeline_view,
                    raw_table,
                ]
                layer_inputs = [run_state, layer_slider, token_dd, head_dd, raw_toggle]
                transform_outputs = [transform_plot, transform_desc, transform_label]
                transform_inputs = [run_state, transform_step_slider]
                qwen2_outputs = [qwen2_gqa_plot, qwen2_rope_plot, qwen2_mlp_plot]
                qwen2_inputs = [run_state, layer_slider]

                analyze_btn.click(
                    fn=on_analyze,
                    inputs=[prompt_box, model_dd, top_k_slider, load_4bit_cb],
                    outputs=[
                        run_state,
                        layer_slider,
                        token_dd,
                        head_dd,
                        pipeline_view,
                        token_summary,
                        transform_step_slider,
                        qwen2_accordion,
                    ],
                ).then(fn=render_layer, inputs=layer_inputs, outputs=layer_outputs).then(
                    fn=render_transform_step, inputs=transform_inputs, outputs=transform_outputs
                ).then(fn=render_qwen2_internals, inputs=qwen2_inputs, outputs=qwen2_outputs)

                layer_slider.change(fn=render_layer, inputs=layer_inputs, outputs=layer_outputs).then(
                    fn=render_qwen2_internals, inputs=qwen2_inputs, outputs=qwen2_outputs
                )
                token_dd.change(fn=render_layer, inputs=layer_inputs, outputs=layer_outputs)
                head_dd.change(fn=render_layer, inputs=layer_inputs, outputs=layer_outputs)
                raw_toggle.change(fn=render_layer, inputs=layer_inputs, outputs=layer_outputs)

                prev_btn.click(fn=step_layer, inputs=[run_state, layer_slider, gr.State(-1)], outputs=layer_slider)
                next_btn.click(fn=step_layer, inputs=[run_state, layer_slider, gr.State(1)], outputs=layer_slider)

                play_btn.click(fn=toggle_play, inputs=[playing_state], outputs=[playing_state, play_btn, timer])
                speed_slider.change(fn=update_timer_speed, inputs=speed_slider, outputs=timer)
                timer.tick(
                    fn=advance_on_tick,
                    inputs=[run_state, layer_slider],
                    outputs=[layer_slider, playing_state, timer],
                )

                transform_step_slider.change(
                    fn=render_transform_step, inputs=transform_inputs, outputs=transform_outputs
                )
                transform_prev_btn.click(
                    fn=step_transform,
                    inputs=[run_state, transform_step_slider, gr.State(-1)],
                    outputs=transform_step_slider,
                )
                transform_next_btn.click(
                    fn=step_transform,
                    inputs=[run_state, transform_step_slider, gr.State(1)],
                    outputs=transform_step_slider,
                )
                transform_play_btn.click(
                    fn=toggle_transform_play,
                    inputs=[transform_playing_state],
                    outputs=[transform_playing_state, transform_play_btn, transform_timer],
                )
                transform_speed_slider.change(
                    fn=update_timer_speed, inputs=transform_speed_slider, outputs=transform_timer
                )
                transform_timer.tick(
                    fn=advance_transform_tick,
                    inputs=[run_state, transform_step_slider],
                    outputs=[transform_step_slider, transform_playing_state, transform_timer],
                )

                generate_btn.click(
                    fn=do_generate,
                    inputs=[
                        prompt_box,
                        model_dd,
                        max_new_tokens_slider,
                        do_sample_cb,
                        temperature_slider,
                        speed_slider,
                    ],
                    outputs=[run_state, generated_box, layer_slider, token_dd, transform_step_slider],
                ).then(fn=render_layer, inputs=layer_inputs, outputs=layer_outputs).then(
                    fn=render_transform_step, inputs=transform_inputs, outputs=transform_outputs
                ).then(fn=render_qwen2_internals, inputs=qwen2_inputs, outputs=qwen2_outputs)

            with gr.Tab("⚖️ Model Comparison"):
                gr.Markdown(
                    "Run one prompt through a GPT-2-family model and a Qwen2-family model "
                    "side by side: tokenization, architecture metadata, top-token predictions "
                    "per layer, and timing/memory. Reuses the same model cache as the Layer "
                    "Inspector tab, so a model already loaded there won't be reloaded here."
                )
                with gr.Row():
                    compare_model_a_dd = gr.Dropdown(
                        SUPPORTED_MODELS, value=DEFAULT_COMPARISON_MODEL_A, label="Model A (GPT-2 family)"
                    )
                    compare_model_b_dd = gr.Dropdown(
                        SUPPORTED_MODELS, value=DEFAULT_COMPARISON_MODEL_B, label="Model B (Qwen2 family)"
                    )
                compare_prompt_box = gr.Textbox(
                    label="Prompt", value="The capital of France is", lines=2, placeholder="Type a prompt…"
                )
                compare_btn = gr.Button("Compare ▸", variant="primary")

                compare_summary_md = gr.Markdown()
                compare_metadata_df = gr.Dataframe(
                    label="Architecture metadata", headers=["Metric", "Model A", "Model B"], interactive=False
                )
                with gr.Row():
                    compare_tokens_a_md = gr.Markdown(label="Model A tokens")
                    compare_tokens_b_md = gr.Markdown(label="Model B tokens")
                with gr.Row():
                    compare_topk_a_plot = gr.Plot(label="Model A: final-position top-k predictions")
                    compare_topk_b_plot = gr.Plot(label="Model B: final-position top-k predictions")
                with gr.Row():
                    compare_evo_a_plot = gr.Plot(label="Model A: hidden-state evolution (last token)")
                    compare_evo_b_plot = gr.Plot(label="Model B: hidden-state evolution (last token)")

                # -- wiring (Model Comparison) --------------------------------
                compare_btn.click(
                    fn=do_compare,
                    inputs=[compare_prompt_box, compare_model_a_dd, compare_model_b_dd],
                    outputs=[
                        compare_summary_md,
                        compare_metadata_df,
                        compare_tokens_a_md,
                        compare_tokens_b_md,
                        compare_topk_a_plot,
                        compare_topk_b_plot,
                        compare_evo_a_plot,
                        compare_evo_b_plot,
                    ],
                )

            with gr.Tab("🦙 Ollama Quick Test"):
                gr.Markdown(
                    "**Black-box mode.** Talks directly to a locally running "
                    "[Ollama](https://ollama.com) server, so you can sanity-check *any* "
                    "model you've pulled with `ollama pull` — including large Llama / "
                    "Qwen / Mistral / Gemma models the Layer Inspector tab can't load. "
                    "The trade-off: Ollama serves models through its own runtime, not as "
                    "a Python object, so there is nothing to attach a forward hook to "
                    "here. You get generated text and Ollama's own performance "
                    "diagnostics — no attention heatmaps, no hidden states, no per-layer "
                    "breakdown. For that, use the Layer Inspector tab with a GPT-2-family "
                    "model."
                )
                with gr.Row():
                    ollama_url_box = gr.Textbox(value=ollama_client.DEFAULT_BASE_URL, label="Ollama server URL")
                    refresh_models_btn = gr.Button("🔄 Refresh model list (ollama list)")
                ollama_status_md = gr.Markdown()
                ollama_model_dd = gr.Dropdown(choices=[], label="Model")

                ollama_prompt_box = gr.Textbox(label="Prompt", value="The capital of France is", lines=2)
                with gr.Row():
                    ollama_max_tokens_slider = gr.Slider(1, 200, value=40, step=1, label="Max tokens")
                    ollama_temp_slider = gr.Slider(0.0, 2.0, value=0.7, step=0.1, label="Temperature")
                ollama_generate_btn = gr.Button("Generate ▸ (live)", variant="primary")

                ollama_output_box = gr.Textbox(label="Generated text", lines=4, interactive=False)
                ollama_diagnostics_box = gr.Textbox(
                    label="Diagnostics (from Ollama)", lines=5, interactive=False
                )
                ollama_alts_md = gr.Markdown()

                # -- wiring (Ollama Quick Test) --------------------------------
                refresh_models_btn.click(
                    fn=refresh_ollama_models,
                    inputs=[ollama_url_box],
                    outputs=[ollama_model_dd, ollama_status_md],
                )
                demo.load(
                    fn=refresh_ollama_models,
                    inputs=[ollama_url_box],
                    outputs=[ollama_model_dd, ollama_status_md],
                )
                ollama_generate_btn.click(
                    fn=do_ollama_generate,
                    inputs=[
                        ollama_url_box,
                        ollama_model_dd,
                        ollama_prompt_box,
                        ollama_max_tokens_slider,
                        ollama_temp_slider,
                    ],
                    outputs=[ollama_output_box, ollama_diagnostics_box, ollama_alts_md],
                )

    return demo


DEFAULT_PORT = 7862  # deliberately not Gradio's default 7860


def main():
    demo = build_app()
    port = int(os.environ.get("GRADIO_SERVER_PORT", DEFAULT_PORT))
    demo.queue().launch(server_port=port, theme=gr.themes.Base())


if __name__ == "__main__":
    main()
