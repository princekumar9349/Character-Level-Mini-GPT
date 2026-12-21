# demo/model_loader.py
# -----------------------------------------------------------------------------
# SINGLETON MODEL LOADER.
#
# Loading a PyTorch checkpoint takes real time (deserializing tensors,
# building the module graph). Django's default dev server handles each
# HTTP request independently, so if we naively loaded the model inside a
# view function, it would be re-loaded from disk on every single "Generate"
# click. Instead we load it ONCE into module-level globals when the app
# starts (see demo/apps.py -> DemoConfig.ready()), and every request just
# reuses the same in-memory model.
# -----------------------------------------------------------------------------
from model import config as model_config
from model.generate import build_model_from_config, generate_with_details
from model.tokenizer import CharTokenizer

import torch

_model = None
_tokenizer = None
_load_error = None


def load():
    """Load the checkpoint into the module-level globals. Safe to call more
    than once (it's a no-op after the first successful load)."""
    global _model, _tokenizer, _load_error

    if _model is not None:
        return  # already loaded -- nothing to do

    try:
        ckpt = torch.load(model_config.CHECKPOINT_PATH, map_location=model_config.DEVICE)
        tokenizer = CharTokenizer.from_dict(ckpt["vocab"])
        model = build_model_from_config(tokenizer.vocab_size)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(model_config.DEVICE)
        model.eval()

        _model = model
        _tokenizer = tokenizer
        _load_error = None
        print(f"[demo.model_loader] Loaded checkpoint from {model_config.CHECKPOINT_PATH} "
              f"(vocab_size={tokenizer.vocab_size})")
    except FileNotFoundError:
        _load_error = (
            "No checkpoint found at "
            f"{model_config.CHECKPOINT_PATH}. Train the model first: "
            "python -m model.train"
        )
        print(f"[demo.model_loader] {_load_error}")


def is_ready():
    return _model is not None


def get_error():
    return _load_error


def sanitize_prompt(prompt):
    """A char-level tokenizer has no <UNK> token -- it can only encode
    characters it saw during training. Drop anything else so the view never
    crashes on a KeyError just because the user typed an emoji or a
    character that isn't in data/input.txt."""
    if _tokenizer is None:
        return prompt
    cleaned = "".join(ch for ch in prompt if ch in _tokenizer.stoi)
    return cleaned or "\n"


def run_generation(prompt, max_new_tokens, temperature, top_k):
    """Thin wrapper the views call. Keeps all PyTorch specifics out of views.py."""
    if _model is None:
        raise RuntimeError(_load_error or "Model not loaded")
    prompt = sanitize_prompt(prompt)
    return generate_with_details(
        _model, _tokenizer, prompt,
        max_new_tokens=max_new_tokens,
        block_size=model_config.BLOCK_SIZE,
        temperature=temperature,
        top_k=top_k,
    )


def tokenizer_vocab():
    if _tokenizer is None:
        return {}
    return {"stoi": _tokenizer.stoi, "vocab_size": _tokenizer.vocab_size}


def encode_prompt(prompt):
    """[{"char": c, "id": n}, ...] for the tokenization panel."""
    if _tokenizer is None:
        return []
    return [{"char": ch, "id": _tokenizer.stoi[ch]} for ch in prompt if ch in _tokenizer.stoi]
