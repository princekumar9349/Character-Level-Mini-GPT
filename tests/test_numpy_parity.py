# tests/test_numpy_parity.py
# -----------------------------------------------------------------------------
# Proves that model/numpy_gpt.py computes the same function as model/gpt.py.
#
# The deployed app runs the NumPy implementation; training and this test run
# the PyTorch one. Without this check the two could drift apart -- a wrong
# LayerNorm epsilon or the tanh GELU approximation instead of the exact erf
# form would still produce plausible-looking text, so the bug would not be
# visible by reading the output.
#
# Run with:   python -m tests.test_numpy_parity
# -----------------------------------------------------------------------------
import numpy as np
import torch

from model import config as model_config
from model.generate import build_model_from_config
from model.numpy_gpt import NumpyGPT
from model.tokenizer import CharTokenizer

# float32 matmuls accumulate in a different order in the two libraries, so the
# results agree to within rounding error rather than bit-for-bit.
TOLERANCE = 2e-4


def load_both():
    ckpt = torch.load(model_config.CHECKPOINT_PATH, map_location="cpu")
    tokenizer = CharTokenizer.from_dict(ckpt["vocab"])

    torch_model = build_model_from_config(tokenizer.vocab_size)
    torch_model.load_state_dict(ckpt["model_state_dict"])
    torch_model.eval()  # turns dropout off -- NumpyGPT has no dropout at all

    numpy_model, _ = NumpyGPT.load()
    return torch_model, numpy_model, tokenizer


def main():
    torch_model, numpy_model, tokenizer = load_both()

    failures = []
    rng = np.random.default_rng(0)

    # A short prompt, a longer one, and one that fills the whole context.
    lengths = [1, 4, 17, model_config.BLOCK_SIZE]

    for T in lengths:
        ids = rng.integers(0, tokenizer.vocab_size, size=T)

        with torch.no_grad():
            t_logits, _, t_attn = torch_model(
                torch.tensor(ids).unsqueeze(0), return_attention=True
            )
        t_logits = t_logits[0].numpy()

        n_logits, n_attn = numpy_model.forward(ids, return_attention=True)

        logit_diff = np.max(np.abs(t_logits - n_logits))
        status = "ok" if logit_diff < TOLERANCE else "FAIL"
        if status == "FAIL":
            failures.append(f"logits at T={T}: max diff {logit_diff:.2e}")
        print(f"  T={T:<3} logits   max abs diff {logit_diff:.3e}  [{status}]")

        # Attention is what the heatmap panel draws, so check it too.
        for layer, (t_layer, n_layer) in enumerate(zip(t_attn, n_attn)):
            attn_diff = np.max(np.abs(t_layer[0].numpy() - n_layer))
            if attn_diff >= TOLERANCE:
                failures.append(f"attention layer {layer} at T={T}: {attn_diff:.2e}")
        print(f"       attention max abs diff "
              f"{max(np.max(np.abs(t[0].numpy() - n)) for t, n in zip(t_attn, n_attn)):.3e}")

        # The causal mask must hold: no position may attend to its future.
        for layer, n_layer in enumerate(n_attn):
            upper = np.triu(np.ones((T, T), dtype=bool), k=1)
            if T > 1 and np.any(n_layer[:, upper] > 1e-9):
                failures.append(f"causal mask leaks at layer {layer}, T={T}")

    print()
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(1)
    print(f"PASS: NumPy and PyTorch agree within {TOLERANCE:g}, causal mask intact.")


if __name__ == "__main__":
    main()
