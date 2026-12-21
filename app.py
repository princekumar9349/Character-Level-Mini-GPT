# app.py
# -----------------------------------------------------------------------------
# Gradio front end for the Hugging Face Space (SDK: gradio).
#
# Same trained model as the Django demo, same NumPy inference code
# (model/numpy_gpt.py) -- this file only replaces the web layer, so the Space
# needs nothing but NumPy and Gradio: no Django, no PyTorch, no Docker.
#
# Run locally:  pip install gradio numpy && python app.py
# -----------------------------------------------------------------------------
import html
import json

import gradio as gr
import numpy as np

from model import config as model_config
from model.numpy_gpt import NumpyGPT, generate_with_details

# ZeroGPU hardware refuses to start a Space that declares no GPU function.
# This model runs on CPU, so declare an empty one and never call it.
try:
    import spaces

    @spaces.GPU
    def _zero_gpu_placeholder():
        pass
except ImportError:
    pass


MODEL, META = NumpyGPT.load()
STOI = META["vocab"]["stoi"]
ITOS = {int(k): v for k, v in META["vocab"]["itos"].items()}


def _read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


LOSS_HISTORY = _read_json(model_config.LOSS_HISTORY_PATH, [])
SAMPLES = _read_json(model_config.SAMPLES_PATH, {})


def show_char(c):
    """Make whitespace visible in labels and chips."""
    return {"\n": "\\n", " ": "␣", "\t": "\\t"}.get(c, c)


def token_chips(text):
    chips = "".join(
        f'<span class="chip"><b>{html.escape(show_char(c))}</b><small>{STOI[c]}</small></span>'
        for c in text if c in STOI
    )
    return f'<div class="chips">{chips}</div>'


def attention_table(matrix, tokens):
    """Last block's attention, averaged over heads, as a coloured grid."""
    m = np.asarray(matrix)
    peak = float(m.max()) or 1.0
    head = "".join(f"<th>{html.escape(show_char(t))}</th>" for t in tokens)
    rows = []
    for i, tok in enumerate(tokens):
        cells = "".join(
            f'<td style="background:rgba(37,99,235,{m[i, j] / peak:.3f})" '
            f'title="{html.escape(show_char(tok))} -> {html.escape(show_char(tokens[j]))}: {m[i, j]:.3f}"></td>'
            for j in range(len(tokens))
        )
        rows.append(f"<tr><th>{html.escape(show_char(tok))}</th>{cells}</tr>")
    return (
        '<div class="attn-wrap"><table class="attn">'
        f"<tr><th></th>{head}</tr>{''.join(rows)}</table></div>"
        '<p class="hint">Row = query character, column = key character. Darker = more '
        "attention. The empty upper triangle is the causal mask: no character can "
        "look at what comes after it.</p>"
    )


def generate(prompt, temperature, top_k, length):
    prompt = "".join(c for c in (prompt or "")[: MODEL.block_size] if c in STOI) or "\n"
    text, steps = generate_with_details(
        MODEL, STOI, ITOS, prompt,
        max_new_tokens=int(length),
        temperature=float(temperature),
        top_k=int(top_k),
    )
    first = steps[0]
    probs = {show_char(p["char"]): p["prob"] for p in first["top_probs"]}
    return (
        text,
        token_chips(prompt),
        probs,
        attention_table(first["attention"], first["attention_tokens"]),
    )


def loss_chart_svg(history, w=720, h=260, pad=44):
    """Train/validation loss as a small inline SVG line chart."""
    if not history:
        return ""
    steps = [r["iter"] for r in history]
    series = {"train": [r["train_loss"] for r in history],
              "validation": [r["val_loss"] for r in history]}
    lo = min(min(v) for v in series.values())
    hi = max(max(v) for v in series.values())
    x0, x1 = min(steps), max(steps) or 1

    def px(step, loss):
        x = pad + (step - x0) / (x1 - x0) * (w - 2 * pad)
        y = h - pad + (loss - lo) / (hi - lo) * -(h - 2 * pad)
        return f"{x:.1f},{y:.1f}"

    colors = {"train": "#2563eb", "validation": "#f97316"}
    lines = "".join(
        f'<polyline fill="none" stroke="{colors[name]}" stroke-width="2.5" '
        f'points="{" ".join(px(s, l) for s, l in zip(steps, vals))}"/>'
        for name, vals in series.items()
    )
    ticks = "".join(
        f'<text x="{pad - 8}" y="{h - pad - (v - lo) / (hi - lo) * (h - 2 * pad) + 4:.1f}" '
        f'text-anchor="end">{v:.1f}</text>'
        for v in np.linspace(lo, hi, 4)
    )
    legend = "".join(
        f'<span style="color:{c}">&#9632; {n} (final {series[n][-1]:.2f})</span>'
        for n, c in colors.items()
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" class="loss" role="img" aria-label="Training loss curve">'
        f'<line x1="{pad}" y1="{h - pad}" x2="{w - pad}" y2="{h - pad}" class="axis"/>'
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{h - pad}" class="axis"/>'
        f"{ticks}{lines}"
        f'<text x="{w / 2}" y="{h - 10}" text-anchor="middle">training step (0 to {x1})</text>'
        f'</svg><div class="legend">{legend}</div>'
        '<p class="hint">Cross-entropy loss on train and held-out validation text. '
        "A falling curve is the evidence that the model is learning.</p>"
    )


CSS = """
.chips {display:flex; flex-wrap:wrap; gap:6px}
.chip {display:inline-flex; flex-direction:column; align-items:center; min-width:2.2em;
       padding:4px 6px; border-radius:6px; background:var(--block-background-fill);
       border:1px solid var(--border-color-primary); font-family:monospace}
.chip small {opacity:.6}
.attn-wrap {overflow-x:auto}
.attn {border-collapse:collapse; font-family:monospace; font-size:13px}
.attn th {padding:0 3px; font-weight:normal; opacity:.75}
.attn td {width:22px; height:22px; border:1px solid rgba(128,128,128,.15)}
.hint {opacity:.7; font-size:.9em}
#output textarea {font-family:monospace}
.loss {width:100%; max-width:760px; font-size:12px; fill:currentColor}
.loss .axis {stroke:currentColor; opacity:.3}
.legend {display:flex; gap:1.5em; font-size:.9em}
"""

with gr.Blocks(title="Character-Level Mini-GPT") as demo:
    gr.Markdown(
        "# Character-Level Mini-GPT, built from scratch\n"
        "A small GPT-style transformer written from scratch in PyTorch (no `transformers`, "
        "no pretrained weights) and trained on Tiny Shakespeare. It predicts text one "
        "character at a time. This page runs it with a pure-NumPy forward pass.\n\n"
        f"`vocab_size={len(STOI)}` · `block_size={MODEL.block_size}` · "
        f"`n_embd={MODEL.n_embd}` · `n_head={MODEL.n_head}` · `n_layer={MODEL.n_layer}` · "
        "[Source code on GitHub](https://github.com/princekumar9349/Character-Level-Mini-GPT)"
    )

    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="Prompt", value="ROMEO:", lines=2,
                                info="Characters the model never saw in training are dropped.")
            temperature = gr.Slider(0.1, 2.0, value=0.8, step=0.05, label="Temperature",
                                    info="Lower = safer, higher = more adventurous.")
            top_k = gr.Slider(1, len(STOI), value=20, step=1, label="Top-k",
                              info="Sample only from the k most likely next characters.")
            length = gr.Slider(10, 300, value=200, step=10, label="Characters to generate")
            run = gr.Button("Generate", variant="primary")
        with gr.Column(scale=2):
            output = gr.Textbox(label="Generated text", lines=14, elem_id="output")

    gr.Examples(
        examples=[["ROMEO:"], ["KING RICHARD III:\n"], ["To be, or not"], ["First Citizen:\n"]],
        inputs=[prompt],
    )

    with gr.Tab("Next-character probabilities"):
        gr.Markdown('<p class="hint">Top 10 candidates for the first character after your '
                    "prompt, straight from the softmax over the model's logits.</p>")
        probs = gr.Label(num_top_classes=10, show_label=False)
    with gr.Tab("Attention heatmap"):
        attention = gr.HTML()
    with gr.Tab("Tokenization"):
        gr.Markdown('<p class="hint">Each character is one token with its own integer id. '
                    "No sub-word merging.</p>")
        tokens = gr.HTML(token_chips("hello gpt"))
    with gr.Tab("Training"):
        gr.HTML(loss_chart_svg(LOSS_HISTORY))
        with gr.Row():
            gr.Textbox(SAMPLES.get("before_training", ""), label="Before training (random weights)",
                       lines=8, interactive=False)
            gr.Textbox(SAMPLES.get("after_training", ""),
                       label=f"After training ({SAMPLES.get('max_iters', '?')} steps)",
                       lines=8, interactive=False)

    outputs = [output, tokens, probs, attention]
    run.click(generate, [prompt, temperature, top_k, length], outputs)
    prompt.submit(generate, [prompt, temperature, top_k, length], outputs)
    demo.load(generate, [prompt, temperature, top_k, length], outputs)


if __name__ == "__main__":
    demo.launch(css=CSS, theme=gr.themes.Soft())
