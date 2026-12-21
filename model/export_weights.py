# model/export_weights.py
# -----------------------------------------------------------------------------
# Exports a trained checkpoint to a plain .npz of NumPy arrays + a JSON sidecar
# holding the vocab and the architecture it was trained with.
#
# Why: checkpoints/model.pt can only be read by PyTorch, and PyTorch is a
# ~700MB-resident dependency that exists purely to run 813k parameters'
# worth of matrix multiplies at inference time. Exporting the weights lets
# the web demo run the same forward pass on NumPy alone (see
# model/numpy_gpt.py), which is what makes the app deployable on a free tier.
#
# Training still uses PyTorch -- nothing in model/train.py changes. This is
# an inference-only export step, run once after training:
#
#     python -m model.export_weights
# -----------------------------------------------------------------------------
import json

import numpy as np
import torch

from model import config as model_config

NPZ_PATH = model_config.CHECKPOINT_DIR / "model_weights.npz"
META_PATH = model_config.CHECKPOINT_DIR / "model_meta.json"


def main():
    ckpt = torch.load(model_config.CHECKPOINT_PATH, map_location="cpu")
    state = ckpt["model_state_dict"]

    # The causal mask buffers are recomputed in NumPy from block_size, so
    # there is no reason to ship them. Everything else is a real parameter.
    arrays = {
        name: tensor.detach().cpu().numpy().astype(np.float32)
        for name, tensor in state.items()
        if not name.endswith("tril")
    }

    np.savez(NPZ_PATH, **arrays)

    vocab = ckpt["vocab"]
    meta = {
        "vocab": vocab,
        "block_size": model_config.BLOCK_SIZE,
        "n_embd": model_config.N_EMBD,
        "n_head": model_config.N_HEAD,
        "n_layer": model_config.N_LAYER,
    }
    META_PATH.write_text(json.dumps(meta), encoding="utf-8")

    total = sum(a.size for a in arrays.values())
    print(f"Exported {len(arrays)} arrays ({total:,} parameters) to {NPZ_PATH}")
    print(f"Wrote vocab + architecture to {META_PATH}")
    print(f"Size on disk: {NPZ_PATH.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
