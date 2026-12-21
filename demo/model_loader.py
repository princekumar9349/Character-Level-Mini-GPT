# demo/model_loader.py
# -----------------------------------------------------------------------------
# SINGLETON MODEL LOADER.
#
# Loading the model takes real time (deserializing weights, building the
# layer structure). Django's server handles each HTTP request independently,
# so if we naively loaded inside a view function it would be re-loaded from
# disk on every single "Generate" click. Instead we load it ONCE into
# module-level globals when the app starts (see demo/apps.py ->
# DemoConfig.ready()), and every request reuses the same in-memory model.
#
# TWO BACKENDS, same maths, picked automatically:
#
#   1. NumPy (model/numpy_gpt.py) -- used when checkpoints/model_weights.npz
#      exists. This is the deployment path: ~45MB resident instead of
#      ~700MB, because PyTorch never gets imported. tests/test_numpy_parity.py
#      asserts it produces the same logits as PyTorch.
#
#   2. PyTorch (model/generate.py) -- the fallback, used when only
#      checkpoints/model.pt is present. This is what you get straight after
#      training, before running `python -m model.export_weights`.
#
# Both expose the same functions to views.py, so the view does not know or
# care which one is running.
# -----------------------------------------------------------------------------
from model import config as model_config

_model = None
_tokenizer_stoi = None
_tokenizer_itos = None
_backend = None          # "numpy" or "torch"
_generate_fn = None
_load_error = None


def _try_load_numpy():
    """Returns True if the exported NumPy weights were found and loaded."""
    from model.numpy_gpt import NPZ_PATH, META_PATH

    if not (NPZ_PATH.exists() and META_PATH.exists()):
        return False

    from model.numpy_gpt import NumpyGPT, generate_with_details

    global _model, _tokenizer_stoi, _tokenizer_itos, _backend, _generate_fn

    model, meta = NumpyGPT.load()
    _model = model
    _tokenizer_stoi = meta["vocab"]["stoi"]
    _tokenizer_itos = {int(k): v for k, v in meta["vocab"]["itos"].items()}
    _generate_fn = generate_with_details
    _backend = "numpy"
    return True


def _try_load_torch():
    """Fallback: read checkpoints/model.pt directly with PyTorch."""
    import torch

    from model.generate import build_model_from_config, generate_with_details
    from model.tokenizer import CharTokenizer

    global _model, _tokenizer_stoi, _tokenizer_itos, _backend, _generate_fn

    ckpt = torch.load(model_config.CHECKPOINT_PATH, map_location=model_config.DEVICE)
    tokenizer = CharTokenizer.from_dict(ckpt["vocab"])
    model = build_model_from_config(tokenizer.vocab_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(model_config.DEVICE)
    model.eval()

    _model = model
    _tokenizer = tokenizer
    _tokenizer_stoi = tokenizer.stoi
    _tokenizer_itos = tokenizer.itos
    _generate_fn = generate_with_details
    _backend = "torch"
    # The torch generate_with_details takes a tokenizer object, not two dicts,
    # so keep it around for run_generation to hand back.
    globals()["_torch_tokenizer"] = tokenizer
    return True


def load():
    """Load the model into module-level globals. Safe to call more than once
    (it's a no-op after the first successful load)."""
    global _load_error

    if _model is not None:
        return

    try:
        if _try_load_numpy():
            print(f"[demo.model_loader] Loaded NumPy weights "
                  f"(backend=numpy, vocab_size={len(_tokenizer_stoi)})")
            _load_error = None
            return
    except Exception as exc:  # a corrupt export should fall through to torch
        print(f"[demo.model_loader] NumPy load failed ({exc}); trying PyTorch")

    try:
        _try_load_torch()
        print(f"[demo.model_loader] Loaded checkpoint from "
              f"{model_config.CHECKPOINT_PATH} "
              f"(backend=torch, vocab_size={len(_tokenizer_stoi)})")
        _load_error = None
    except FileNotFoundError:
        _load_error = (
            f"No model found. Expected either "
            f"checkpoints/model_weights.npz (run: python -m model.export_weights) "
            f"or {model_config.CHECKPOINT_PATH} (run: python -m model.train)."
        )
        print(f"[demo.model_loader] {_load_error}")
    except ModuleNotFoundError:
        _load_error = (
            "checkpoints/model_weights.npz is missing and PyTorch is not "
            "installed, so there is no way to load the model. Run "
            "`python -m model.export_weights` locally and commit the result."
        )
        print(f"[demo.model_loader] {_load_error}")


def is_ready():
    return _model is not None


def get_error():
    return _load_error


def backend():
    """Which implementation is serving requests -- shown on the demo page."""
    return _backend


def sanitize_prompt(prompt):
    """A char-level tokenizer has no <UNK> token -- it can only encode
    characters it saw during training. Drop anything else so the view never
    crashes on a KeyError just because the user typed an emoji or a
    character that isn't in data/input.txt."""
    if _tokenizer_stoi is None:
        return prompt
    cleaned = "".join(ch for ch in prompt if ch in _tokenizer_stoi)
    return cleaned or "\n"


def run_generation(prompt, max_new_tokens, temperature, top_k):
    """Thin wrapper the views call. Keeps backend specifics out of views.py."""
    if _model is None:
        raise RuntimeError(_load_error or "Model not loaded")

    prompt = sanitize_prompt(prompt)

    if _backend == "numpy":
        return _generate_fn(
            _model, _tokenizer_stoi, _tokenizer_itos, prompt,
            max_new_tokens=max_new_tokens,
            block_size=model_config.BLOCK_SIZE,
            temperature=temperature,
            top_k=top_k,
        )

    return _generate_fn(
        _model, globals()["_torch_tokenizer"], prompt,
        max_new_tokens=max_new_tokens,
        block_size=model_config.BLOCK_SIZE,
        temperature=temperature,
        top_k=top_k,
    )


def tokenizer_vocab():
    if _tokenizer_stoi is None:
        return {}
    return {"stoi": _tokenizer_stoi, "vocab_size": len(_tokenizer_stoi)}


def encode_prompt(prompt):
    """[{"char": c, "id": n}, ...] for the tokenization panel."""
    if _tokenizer_stoi is None:
        return []
    return [{"char": ch, "id": _tokenizer_stoi[ch]}
            for ch in prompt if ch in _tokenizer_stoi]
