# model/tokenizer.py
# -----------------------------------------------------------------------------
# CHARACTER-LEVEL TOKENIZER
#
# A "tokenizer" turns raw text into integers a neural network can consume,
# and turns integers back into text. Real GPTs (GPT-2/3/4) use sub-word
# tokenizers (Byte-Pair Encoding) with ~50k+ vocab entries. Here we use the
# simplest possible tokenizer: every UNIQUE CHARACTER in the training text
# is one token. This keeps the vocabulary tiny (~60-100 tokens) and makes
# the encode/decode step trivial to explain in a viva.
# -----------------------------------------------------------------------------
import json
import torch


class CharTokenizer:
    """Maps characters <-> integer ids using the character set of a corpus."""

    def __init__(self, text: str):
        # sorted() gives a deterministic ordering so the same text always
        # produces the same vocabulary (important for reproducibility).
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)

        # stoi = "string to integer", itos = "integer to string"
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text: str):
        """text -> list[int]"""
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        """list[int] -> text"""
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self):
        """Serialize vocab so it can be saved inside a model checkpoint.
        This guarantees generation later uses the EXACT SAME char<->id
        mapping that the model was trained with."""
        return {"stoi": self.stoi, "itos": {str(k): v for k, v in self.itos.items()}}

    @classmethod
    def from_dict(cls, d):
        """Rebuild a tokenizer from a saved checkpoint dict (no need to
        re-read the original training text)."""
        tok = cls.__new__(cls)
        tok.stoi = d["stoi"]
        tok.itos = {int(k): v for k, v in d["itos"].items()}
        tok.vocab_size = len(tok.stoi)
        return tok


def load_and_split(text: str, tokenizer: CharTokenizer, val_fraction: float = 0.1):
    """Encode the full corpus once, then split it 90/10 into train/val.

    We split a SINGLE long sequence of ids (not shuffled sentences) because
    a language model must learn to predict the next character given a
    contiguous chunk of real context -- shuffling would destroy that.
    """
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int((1 - val_fraction) * len(data))
    train_data = data[:n]
    val_data = data[n:]
    return train_data, val_data


def demo_print(text: str, tokenizer: CharTokenizer, sample_len: int = 40):
    """Prints a short before/after demonstration of tokenization, useful to
    show in a viva: raw text -> list of ids -> decoded text (round trip)."""
    sample = text[:sample_len]
    ids = tokenizer.encode(sample)
    decoded = tokenizer.decode(ids)
    print("=" * 60)
    print("TOKENIZER DEMO")
    print("=" * 60)
    print(f"Vocabulary size (unique characters): {tokenizer.vocab_size}")
    print(f"Vocabulary: {''.join(tokenizer.itos[i] for i in range(tokenizer.vocab_size))!r}")
    print(f"\nOriginal text sample : {sample!r}")
    print(f"Encoded (char -> id) : {ids}")
    print(f"Decoded (id -> char) : {decoded!r}")
    print(f"Round-trip match     : {decoded == sample}")
    print("=" * 60)


if __name__ == "__main__":
    # Quick manual test: `python -m model.tokenizer` from the project root.
    from . import config

    text = config.DATA_PATH.read_text(encoding="utf-8")
    tok = CharTokenizer(text)
    demo_print(text, tok)

    train_data, val_data = load_and_split(text, tok)
    print(f"Train tokens: {len(train_data)} | Val tokens: {len(val_data)}")
