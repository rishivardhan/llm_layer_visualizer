"""One-command Gradio app: live, layer-by-layer visualization of how a
local transformer LLM processes a prompt.

Run with:  python app.py
"""
from __future__ import annotations

import os
import time

import gradio as gr

from llm_viz import ollama_client
from llm_viz.model_runner import SUPPORTED_MODELS, ModelRunner
from llm_viz.utils import format_stats
from llm_viz.viz import (
    TRANSFORM_MAX_DIMS,
    build_transform_steps,
    pipeline_html,
    plot_attention_heatmap,
    plot_hidden_state_evolution,
    plot_most_changed_tokens,
    plot_topk_tokens,
    plot_transform_step,
    transform_step_description,
)

DEFAULT_MODEL = "distilgpt2"
RAW_DIMS_SHOWN = 16  # cap raw-tensor table width to keep it readable/light

_runner_cache: dict[str, ModelRunner] = {}


def get_runner(model_name: str) -> ModelRunner:
    if model_name not in _runner_cache:
        try:
            _runner_cache[model_name] = ModelRunner(model_name)
        except Exception as e:  # noqa: BLE001 - surface any load failure to the UI
            raise gr.Error(f"Could not load model '{model_name}': {e}") from e
    return _runner_cache[model_name]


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
def on_analyze(prompt, model_name, top_k):
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a non-empty prompt first.")
    runner = get_runner(model_name)
    try:
        run = runner.analyze(prompt, top_k=int(top_k))
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"Forward pass failed: {e}") from e

    n_layers = len(run.layers)
    token_choices = [token_choice_label(i, t) for i, t in enumerate(run.tokens)]
    heads = head_choices(run.num_heads)
    n_transform_steps = 2 * n_layers + 1

    return (
        run,
        gr.update(minimum=0, maximum=max(n_layers - 1, 0), value=0, interactive=True),
        gr.update(choices=token_choices, value=token_choices[-1]),
        gr.update(choices=heads, value="mean"),
        pipeline_html(run, 0),
        f"Tokenized into {len(run.tokens)} tokens: " + " | ".join(t.strip() or "·" for t in run.tokens),
        gr.update(minimum=0, maximum=max(n_transform_steps - 1, 0), value=0, interactive=True),
    )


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
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"Generation failed: {e}") from e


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

                analyze_btn.click(
                    fn=on_analyze,
                    inputs=[prompt_box, model_dd, top_k_slider],
                    outputs=[
                        run_state,
                        layer_slider,
                        token_dd,
                        head_dd,
                        pipeline_view,
                        token_summary,
                        transform_step_slider,
                    ],
                ).then(fn=render_layer, inputs=layer_inputs, outputs=layer_outputs).then(
                    fn=render_transform_step, inputs=transform_inputs, outputs=transform_outputs
                )

                layer_slider.change(fn=render_layer, inputs=layer_inputs, outputs=layer_outputs)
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
