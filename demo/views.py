# demo/views.py
# -----------------------------------------------------------------------------
# Two views:
#   index()    - GET  - renders the single demo page with everything that can
#                        be computed ahead of time (tokenization demo, loss
#                        curve, before/after samples).
#   generate()  - POST - AJAX endpoint the "Generate" button calls. Runs the
#                        already-loaded model and returns JSON: the generated
#                        text, the prompt's tokenization, the next-character
#                        probability distribution and the attention heatmap
#                        for the FIRST generated character (the step right
#                        after the prompt -- the simplest one to reason about
#                        live in a viva).
# -----------------------------------------------------------------------------
import json

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from . import model_loader
from .models import GenerationLog
from model import config as model_config


@require_GET
def index(request):
    context = {
        "model_ready": model_loader.is_ready(),
        "load_error": model_loader.get_error(),
        "block_size": model_config.BLOCK_SIZE,
        "n_embd": model_config.N_EMBD,
        "n_head": model_config.N_HEAD,
        "n_layer": model_config.N_LAYER,
    }

    vocab = model_loader.tokenizer_vocab()
    context["vocab_size"] = vocab.get("vocab_size", 0)

    # Tokenization demo panel: encode a fixed sample string so the page has
    # something to show even before the user types anything.
    demo_prompt = "hello gpt"
    context["demo_tokenization"] = model_loader.encode_prompt(demo_prompt) if model_loader.is_ready() else []
    context["demo_prompt"] = demo_prompt

    # Loss curve (produced by model/train.py).
    loss_history = []
    if model_config.LOSS_HISTORY_PATH.exists():
        loss_history = json.loads(model_config.LOSS_HISTORY_PATH.read_text(encoding="utf-8"))
    context["loss_history_json"] = loss_history

    # Before/after training samples (also produced by model/train.py).
    samples = {"before_training": "", "after_training": ""}
    if model_config.SAMPLES_PATH.exists():
        samples = json.loads(model_config.SAMPLES_PATH.read_text(encoding="utf-8"))
    context["samples"] = samples

    return render(request, "demo/index.html", context)


@require_POST
def generate(request):
    if not model_loader.is_ready():
        return JsonResponse({"error": model_loader.get_error() or "Model not loaded"}, status=503)

    try:
        data = json.loads(request.body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid request body"}, status=400)

    raw_prompt = str(data.get("prompt", ""))[:model_config.BLOCK_SIZE]  # cap to context window
    prompt = model_loader.sanitize_prompt(raw_prompt)  # drop characters outside the trained vocab
    # clamp() keeps user-supplied slider values inside sane, CPU-friendly ranges.
    temperature = max(0.1, min(2.0, float(data.get("temperature", 0.8))))
    top_k = max(1, min(model_config.N_EMBD, int(data.get("top_k", 20))))
    max_new_tokens = max(1, min(300, int(data.get("max_new_tokens", 150))))

    generated_text, steps = model_loader.run_generation(prompt, max_new_tokens, temperature, top_k)
    first_step = steps[0] if steps else None

    GenerationLog.objects.create(
        prompt=prompt,
        temperature=temperature,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
        output=generated_text,
    )

    return JsonResponse({
        "generated_text": generated_text,
        "prompt_used": prompt,  # what was actually fed to the model, after sanitizing
        "prompt_tokenization": model_loader.encode_prompt(prompt),
        "first_step": first_step,  # {"context", "generated_char", "top_probs", "attention", "attention_tokens"}
    })
