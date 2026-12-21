# model/generate.py
# -----------------------------------------------------------------------------
# AUTOREGRESSIVE GENERATION
#
# "Autoregressive" means: predict one character, append it to the context,
# then feed the NEW (longer) context back into the model to predict the
# next one. This loop is exactly what happens when ChatGPT streams a reply
# token by token.
# -----------------------------------------------------------------------------
import torch
from torch.nn import functional as F

from . import config
from .gpt import GPTLanguageModel
from .tokenizer import CharTokenizer


def build_model_from_config(vocab_size):
    return GPTLanguageModel(
        vocab_size=vocab_size,
        n_embd=config.N_EMBD,
        n_head=config.N_HEAD,
        n_layer=config.N_LAYER,
        block_size=config.BLOCK_SIZE,
        dropout=config.DROPOUT,
    )


def load_checkpoint(path=None, device="cpu"):
    """Loads model weights + the exact tokenizer vocab used at training time.
    Returns (model, tokenizer)."""
    path = path or config.CHECKPOINT_PATH
    ckpt = torch.load(path, map_location=device)

    tokenizer = CharTokenizer.from_dict(ckpt["vocab"])
    model = build_model_from_config(tokenizer.vocab_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()  # disables dropout for deterministic-ish inference
    return model, tokenizer


def _filter_top_k(logits, top_k):
    """Zero out (set to -inf) every logit except the top_k largest, so
    sampling can never pick a very-low-probability / nonsensical character.
    logits: (vocab_size,)"""
    if top_k is None or top_k <= 0 or top_k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, top_k)
    min_kept = values[-1]
    return logits.masked_fill(logits < min_kept, float("-inf"))


@torch.no_grad()
def generate(model, idx, max_new_tokens, block_size, temperature=1.0, top_k=None):
    """Plain autoregressive sampling loop (no extra bookkeeping). Used for the
    quick "before/after training" samples saved during training.

    idx: (1, T) starting context (can be a single newline/zero token).
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]  # crop context to the last block_size tokens
        logits, _, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-6)  # only need the last position's prediction
        logits = _filter_top_k(logits.squeeze(0), top_k).unsqueeze(0)
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)  # sample, not argmax -> adds variety
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


@torch.no_grad()
def generate_with_details(model, tokenizer, prompt, max_new_tokens, block_size,
                           temperature=1.0, top_k=None, top_n_probs=10):
    """Same generation loop as `generate`, but records, at EVERY step:
      - the top-N most likely next characters and their probabilities
      - the causal self-attention weights of the last Transformer block
    This is what powers the "next-char probability" bar chart and the
    attention heatmap in the web demo.

    Returns:
      generated_text : full text (prompt + newly generated chars)
      steps          : list of per-step dicts:
          {
            "context": str,                 # text seen by the model at this step
            "generated_char": str,          # the character actually sampled
            "top_probs": [{"char": c, "prob": p}, ...],   # sorted desc
            "attention": [[float, ...], ...],  # (T, T) last-layer attention,
                                                # averaged over heads
            "attention_tokens": [str, ...],    # the T characters these rows/cols refer to
          }
    """
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    steps = []

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _, all_attn = model(idx_cond, return_attention=True)

        last_logits = logits[0, -1, :] / max(temperature, 1e-6)
        filtered = _filter_top_k(last_logits, top_k)
        probs = F.softmax(filtered, dim=-1)

        idx_next = torch.multinomial(probs, num_samples=1)  # (1,)
        next_char = tokenizer.decode([idx_next.item()])

        # Top-N candidate characters with their probabilities, for the bar chart.
        topk_probs, topk_ids = torch.topk(probs, min(top_n_probs, probs.size(-1)))
        top_probs = [
            {"char": tokenizer.decode([tid.item()]), "prob": round(p.item(), 4)}
            for p, tid in zip(topk_probs, topk_ids)
        ]

        # Attention of the LAST Transformer block, averaged across heads,
        # for the current (cropped) context -> a (T, T) matrix.
        last_layer_attn = all_attn[-1][0]           # (n_head, T, T), batch item 0
        avg_attn = last_layer_attn.mean(dim=0)      # (T, T) averaged over heads
        context_chars = [tokenizer.decode([i]) for i in idx_cond[0].tolist()]

        steps.append({
            "context": tokenizer.decode(idx_cond[0].tolist()),
            "generated_char": next_char,
            "top_probs": top_probs,
            "attention": [[round(v, 4) for v in row] for row in avg_attn.tolist()],
            "attention_tokens": context_chars,
        })

        idx = torch.cat((idx, idx_next.view(1, 1)), dim=1)

    generated_text = tokenizer.decode(idx[0].tolist())
    return generated_text, steps


if __name__ == "__main__":
    # Quick manual test: `python -m model.generate` from the project root
    # (requires a checkpoint to already exist -- run train.py first).
    model, tokenizer = load_checkpoint()
    text, steps = generate_with_details(
        model, tokenizer, prompt="\n", max_new_tokens=5,
        block_size=config.BLOCK_SIZE, temperature=0.8, top_k=10,
    )
    print("Generated:", repr(text))
    print("First step top-probs:", steps[0]["top_probs"])
