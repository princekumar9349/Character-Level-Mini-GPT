# model/gpt.py
# -----------------------------------------------------------------------------
# THE GPT MODEL, BUILT FROM SCRATCH.
#
# This is a minimal decoder-only Transformer, the same family of architecture
# that powers GPT-2/3/4 and ChatGPT (just far smaller). Reading order for a
# viva walkthrough:
#   1. Head                    -> one attention head (Q, K, V, causal mask)
#   2. MultiHeadAttention       -> several Heads run in parallel, concatenated
#   3. FeedForward              -> per-token MLP applied after attention
#   4. Block                    -> LayerNorm + Attention + residual,
#                                   LayerNorm + FeedForward + residual
#   5. GPTLanguageModel          -> embeddings + N stacked Blocks + output head
# -----------------------------------------------------------------------------
import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    """One head of causal self-attention.

    Self-attention lets every token look at every OTHER token (and itself)
    in the context to decide what information to pull in when building its
    own representation. Concretely, each token emits three vectors:
      - Query (Q): "what am I looking for?"
      - Key   (K): "what do I contain?"
      - Value (V): "what do I offer if someone attends to me?"
    A token's new representation is a weighted sum of all Values, where the
    weights come from how well its Query matches every token's Key.
    """

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        # Linear layers that project the shared embedding into Q, K, V.
        # bias=False mirrors the original GPT-2 implementation.
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # CAUSAL MASK: a lower-triangular matrix of 1s. Position i is only
        # allowed to attend to positions <= i ("no peeking into the future").
        # This is what makes the model autoregressive / usable for
        # left-to-right text generation. register_buffer -> not a learnable
        # parameter, but moves with the model (e.g. .to(device)).
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_attention=False):
        B, T, C = x.shape  # batch, time (sequence length), channels (n_embd)

        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        # Attention scores: how much does each query match each key?
        # Scaled by 1/sqrt(head_size) to keep the softmax well-behaved
        # (prevents extremely peaked/unstable gradients for large head_size).
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)

        # Apply the causal mask: set future positions to -inf so softmax
        # turns them into 0 probability (masked_fill on the sliced tril,
        # since T can be < block_size, e.g. during early generation steps).
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)  # (B, T, T) rows sum to 1 -> attention weights
        wei = self.dropout(wei)

        out = wei @ v  # weighted sum of Values -> (B, T, head_size)

        if return_attention:
            return out, wei
        return out, None


class MultiHeadAttention(nn.Module):
    """Runs several Heads in parallel and concatenates their outputs.

    Why multiple heads instead of one big head? Each head can specialise in
    a different kind of relationship (e.g. one head might learn "look at the
    previous word", another "look at the matching opening bracket"). This is
    the same idea used in real GPT models.
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)  # mixes information across heads
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, return_attention=False):
        outs, attns = [], []
        for h in self.heads:
            out, attn = h(x, return_attention=return_attention)
            outs.append(out)
            if return_attention:
                attns.append(attn)  # each (B, T, T)

        out = torch.cat(outs, dim=-1)   # (B, T, n_embd)
        out = self.dropout(self.proj(out))

        attn_weights = torch.stack(attns, dim=1) if return_attention else None  # (B, n_head, T, T)
        return out, attn_weights


class FeedForward(nn.Module):
    """Per-token MLP applied after attention.

    Attention mixes information BETWEEN tokens; the feedforward network then
    processes EACH token's representation independently, giving the model
    extra capacity to transform what attention gathered. The 4x expansion
    factor (n_embd -> 4*n_embd -> n_embd) matches the original GPT design.
    """

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One Transformer block = communication (attention) + computation (MLP).

    Uses the "pre-norm + residual" pattern (same as GPT-2): LayerNorm is
    applied BEFORE each sub-layer, and the sub-layer's output is ADDED back
    to its input (residual/skip connection). Residual connections are what
    make it possible to stack many layers without gradients vanishing.
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x, return_attention=False):
        attn_out, attn_weights = self.sa(self.ln1(x), return_attention=return_attention)
        x = x + attn_out          # residual connection #1 (around attention)
        x = x + self.ffwd(self.ln2(x))  # residual connection #2 (around feedforward)
        return x, attn_weights


class GPTLanguageModel(nn.Module):
    """Full model: embeddings -> N stacked Blocks -> final LayerNorm -> head."""

    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size

        # TOKEN EMBEDDING: learned lookup table, one vector per vocabulary
        # character. Turns a character id into a dense vector the network
        # can do math with.
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # POSITIONAL EMBEDDING: attention has no built-in notion of order
        # (it treats the sequence as a set), so we add a learned vector for
        # each position 0..block_size-1 to tell the model WHERE a token sits
        # in the sequence.
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)          # final normalization
        self.lm_head = nn.Linear(n_embd, vocab_size)  # projects back to vocab-sized logits

        self.apply(self._init_weights)

    def _init_weights(self, module):
        # Small, standard GPT-2-style weight initialisation.
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_attention=False):
        """
        idx     : (B, T) tensor of input token ids
        targets : (B, T) tensor of "next char" ids, or None at inference time
        returns : logits (B, T, vocab_size), loss (scalar or None),
                  attn_weights (list of (B, n_head, T, T), one per layer, or None)
        """
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)  # (B, T, n_embd)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )  # (T, n_embd), broadcasts over the batch
        x = tok_emb + pos_emb  # combine "what the token is" + "where it is"

        all_attn = [] if return_attention else None
        for block in self.blocks:
            x, attn = block(x, return_attention=return_attention)
            if return_attention:
                all_attn.append(attn)

        x = self.ln_f(x)              # (B, T, n_embd)
        logits = self.lm_head(x)      # (B, T, vocab_size) -- raw scores per character

        loss = None
        if targets is not None:
            # Cross-entropy compares predicted distribution vs the true
            # next character at every position simultaneously. Reshape so
            # every (batch, time) position is treated as one training example.
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

        return logits, loss, all_attn
