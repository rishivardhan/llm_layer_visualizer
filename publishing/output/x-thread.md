1/ Most of the time a transformer is a black box: text in, text out.
Wanted to actually see what happens between those — attention, MLP,
residual stream, per-layer predictions. Built a local tool for it.

2/ LLM Layer Visualizer: a Gradio app that runs a real forward pass through
a small model (GPT-2 family or Qwen2) and lets you step through every
layer live. Attention heatmaps, most-changed tokens, logit lens, all
grounded in the actual hidden states.

3/ The core design: one small "Architecture" adapter per model family
(GPT-2 vs Qwen2 store their blocks/attention/MLP in different places).
Everything else — hooks, capture, logit lens, generation — is written
once and works for both.

4/ Lesson: if you're pulling attention weights from a modern HF model and
getting None back despite output_attentions=True, check your attention
impl. sdpa/flash silently drop them. Only eager attention actually returns
per-head weights.

5/ Limitation, stated plainly: only GPT-2 and Qwen2 get full internals
capture today. There's also an Ollama "black box" tab for other models —
no hidden states there, since Ollama runs its own C++ runtime, not a
Python model object.

6/ Runs entirely locally via Hugging Face Transformers — no API keys, no
network calls beyond the one-time model download.

7/ {{ARTICLE_URL}} / {{REPO_URL}}
