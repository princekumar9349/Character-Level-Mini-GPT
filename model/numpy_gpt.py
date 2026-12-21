# model/numpy_gpt.py
# -----------------------------------------------------------------------------
# THE SAME FORWARD PASS AS model/gpt.py, WRITTEN IN PURE NUMPY.
#
# Training needs autograd, so model/gpt.py stays in PyTorch. Inference does
# not: a forward pass through this model is a fixed sequence of matrix
# multiplies, two LayerNorms per block, a softmax and a GELU. All of that is
# ~15 lines of NumPy each, and running it here instead of in PyTorch takes the
# deployed app's memory from roughly 700MB to under 100MB -- the difference
# between needing paid hosting and not.
#
# Correctness is not assumed. tests/test_numpy_parity.py asserts that the
# logits this file produces match PyTorch's to within float32 tolerance for
# the same input, so the two implementations cannot silently drift apart.
#
# Layer-for-layer mapping to model/gpt.py:
#   layer_norm()       <-> nn.LayerNorm
#   linear()           <-> nn.Linear  (PyTorch stores weight as (out, in),
#                                      so the forward is x @ W.T + b)
#   attention_head()   <-> Head.forward
#   multi_head()       <-> MultiHeadAttention.forward
#   feed_forward()     <-> FeedForward.forward
#   block()            <-> Block.forward
#   NumpyGPT.forward() <-> GPTLanguageModel.forward
#
# Dropout appears in model/gpt.py but not here: dropout is an identity
# function in eval mode, and this file only ever runs inference.
# -----------------------------------------------------------------------------
import json
from math import erf, sqrt

import numpy as np

from model import config as model_config

NPZ_PATH = model_config.CHECKPOINT_DIR / "model_weights.npz"
META_PATH = model_config.CHECKPOINT_DIR / "model_meta.json"

# nn.LayerNorm's default
LAYER_NORM_EPS = 1e-5

_erf = np.vectorize(erf)


def layer_norm(x, weight, bias, eps=LAYER_NORM_EPS):
    """nn.LayerNorm over the last axis.

    Note the biased variance (no Bessel correction): PyTorch normalises by N,
    not N-1. Using np.var's default matches it.
    """
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * weight + bias


def linear(x, weight, bias=None):
    """nn.Linear. PyTorch keeps weight as (out_features, in_features)."""
    out = x @ weight.T
    if bias is not None:
        out = out + bias
    return out


def gelu(x):
    """nn.GELU() with its default approximate='none' -- the exact erf form.

    Using the tanh approximation here instead would shift the outputs enough
    to fail the parity test, which is the point of having the test.
    """
    return 0.5 * x * (1.0 + _erf(x / sqrt(2.0)))


def softmax(x, axis=-1):
    """Numerically stable softmax: subtracting the max changes nothing
    mathematically but keeps exp() from overflowing."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


class NumpyGPT:
    """Inference-only twin of GPTLanguageModel."""

    def __init__(self, weights, meta):
        self.w = weights
        self.block_size = meta["block_size"]
        self.n_embd = meta["n_embd"]
        self.n_head = meta["n_head"]
        self.n_layer = meta["n_layer"]
        self.head_size = self.n_embd // self.n_head
        self.vocab_size = self.w["token_embedding_table.weight"].shape[0]

        # Lower-triangular causal mask, rebuilt rather than shipped.
        self._tril = np.tril(np.ones((self.block_size, self.block_size), dtype=bool))

    @classmethod
    def load(cls, npz_path=NPZ_PATH, meta_path=META_PATH):
        with np.load(npz_path) as data:
            weights = {name: data[name] for name in data.files}
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(weights, meta), meta

    # -- the layers ---------------------------------------------------------

    def attention_head(self, x, layer, head):
        """One causal self-attention head. x is (T, n_embd)."""
        prefix = f"blocks.{layer}.sa.heads.{head}"
        T = x.shape[0]

        k = linear(x, self.w[f"{prefix}.key.weight"])
        q = linear(x, self.w[f"{prefix}.query.weight"])
        v = linear(x, self.w[f"{prefix}.value.weight"])

        # Scaled dot-product scores, then the causal mask: a position may
        # only attend to itself and what came before it.
        wei = q @ k.T * (self.head_size ** -0.5)
        wei = np.where(self._tril[:T, :T], wei, -np.inf)
        wei = softmax(wei, axis=-1)

        return wei @ v, wei

    def multi_head(self, x, layer):
        outs, attns = [], []
        for head in range(self.n_head):
            out, attn = self.attention_head(x, layer, head)
            outs.append(out)
            attns.append(attn)

        out = np.concatenate(outs, axis=-1)
        out = linear(
            out,
            self.w[f"blocks.{layer}.sa.proj.weight"],
            self.w[f"blocks.{layer}.sa.proj.bias"],
        )
        return out, np.stack(attns, axis=0)  # (n_head, T, T)

    def feed_forward(self, x, layer):
        h = linear(
            x,
            self.w[f"blocks.{layer}.ffwd.net.0.weight"],
            self.w[f"blocks.{layer}.ffwd.net.0.bias"],
        )
        h = gelu(h)
        return linear(
            h,
            self.w[f"blocks.{layer}.ffwd.net.2.weight"],
            self.w[f"blocks.{layer}.ffwd.net.2.bias"],
        )

    def block(self, x, layer):
        """Pre-norm block: normalise, sub-layer, add back to the input."""
        normed = layer_norm(
            x,
            self.w[f"blocks.{layer}.ln1.weight"],
            self.w[f"blocks.{layer}.ln1.bias"],
        )
        attn_out, attn_weights = self.multi_head(normed, layer)
        x = x + attn_out

        normed = layer_norm(
            x,
            self.w[f"blocks.{layer}.ln2.weight"],
            self.w[f"blocks.{layer}.ln2.bias"],
        )
        x = x + self.feed_forward(normed, layer)

        return x, attn_weights

    def forward(self, ids, return_attention=False):
        """ids: a 1-D sequence of token ids, at most block_size long.
        Returns (logits (T, vocab_size), per-layer attention or None)."""
        ids = np.asarray(ids, dtype=np.int64)
        T = ids.shape[0]
        if T > self.block_size:
            raise ValueError(f"context of {T} exceeds block_size {self.block_size}")

        # "What the token is" + "where it sits".
        tok_emb = self.w["token_embedding_table.weight"][ids]
        pos_emb = self.w["position_embedding_table.weight"][:T]
        x = tok_emb + pos_emb

        all_attn = [] if return_attention else None
        for layer in range(self.n_layer):
            x, attn = self.block(x, layer)
            if return_attention:
                all_attn.append(attn)

        x = layer_norm(x, self.w["ln_f.weight"], self.w["ln_f.bias"])
        logits = linear(x, self.w["lm_head.weight"], self.w["lm_head.bias"])

        return logits, all_attn


def filter_top_k(logits, top_k):
    """Keep only the top_k highest-scoring characters; the rest get -inf so
    softmax assigns them zero probability. Mirrors _filter_top_k in
    model/generate.py."""
    if not top_k or top_k >= logits.shape[-1]:
        return logits
    cutoff = np.partition(logits, -top_k)[-top_k]
    return np.where(logits < cutoff, -np.inf, logits)


def generate(model, encode, decode, prompt, max_new_tokens,
             temperature=1.0, top_k=None, rng=None):
    """Autoregressive sampling: predict the next character, append it, repeat.

    The context is cropped to the last block_size characters each step, which
    is the model's entire memory -- it cannot condition on anything older.
    """
    rng = rng or np.random.default_rng()
    ids = list(encode(prompt))

    for _ in range(max_new_tokens):
        context = ids[-model.block_size:]
        logits, _ = model.forward(context)
        next_logits = logits[-1] / max(temperature, 1e-8)
        next_logits = filter_top_k(next_logits, top_k)
        probs = softmax(next_logits)
        ids.append(int(rng.choice(len(probs), p=probs)))

    return decode(ids)


def generate_with_details(model, stoi, itos, prompt, max_new_tokens, block_size=None,
                          temperature=1.0, top_k=None, top_n_probs=10,
                          detail_steps=1, rng=None):
    """NumPy twin of generate_with_details() in model/generate.py, returning
    the same (generated_text, steps) shape the Django view already expects.

    One deliberate difference: attention is captured for the first
    `detail_steps` steps only, not all of them. The demo page reads
    steps[0] and nothing else, and capturing a (T, T) matrix per head per
    layer on every step is the most expensive thing in the loop -- for a
    200-character generation it is ~800k floats computed and serialised so
    that the page can throw all but the first away.
    """
    rng = rng or np.random.default_rng()
    block_size = block_size or model.block_size

    encode = lambda s: [stoi[c] for c in s if c in stoi]
    decode = lambda ids: "".join(itos[int(i)] for i in ids)

    ids = encode(prompt)
    steps = []

    for step in range(max_new_tokens):
        context = ids[-block_size:]
        want_detail = step < detail_steps

        logits, all_attn = model.forward(context, return_attention=want_detail)

        last_logits = logits[-1] / max(temperature, 1e-6)
        filtered = filter_top_k(last_logits, top_k)
        probs = softmax(filtered)

        next_id = int(rng.choice(len(probs), p=probs))

        if want_detail:
            order = np.argsort(probs)[::-1][:min(top_n_probs, len(probs))]
            top_probs = [
                {"char": decode([int(i)]), "prob": round(float(probs[i]), 4)}
                for i in order
            ]

            # Last block, averaged over heads -> (T, T), the heatmap panel.
            avg_attn = all_attn[-1].mean(axis=0)

            steps.append({
                "context": decode(context),
                "generated_char": decode([next_id]),
                "top_probs": top_probs,
                "attention": [[round(float(v), 4) for v in row] for row in avg_attn],
                "attention_tokens": [decode([i]) for i in context],
            })

        ids.append(next_id)

    return decode(ids), steps
