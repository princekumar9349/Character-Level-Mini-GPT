# model/train.py
# -----------------------------------------------------------------------------
# TRAINING SCRIPT
#
# Run from the project root with:   python -m model.train
# Optional flags:                    python -m model.train --max_iters 5000
#
# What this script does, in order:
#   1. Load data/input.txt, build the char tokenizer, split 90/10 train/val.
#   2. Build the GPT model (fresh/random weights).
#   3. Generate an UNTRAINED sample (gibberish) -> saved to logs/samples.json.
#   4. Train with AdamW, printing train/val loss every --eval_interval steps.
#   5. Generate a TRAINED sample -> saved to logs/samples.json.
#   6. Save model weights + vocab to checkpoints/model.pt.
#   7. Save the loss curve to logs/loss_history.json (used by the web demo).
# -----------------------------------------------------------------------------
import argparse
import json
import time

import torch

from . import config
from .gpt import GPTLanguageModel
from .tokenizer import CharTokenizer, load_and_split, demo_print
from .generate import generate


def get_batch(data, block_size, batch_size, device):
    """Randomly sample `batch_size` chunks of length `block_size` from `data`.

    target = input shifted by one character to the right, because at every
    position in the chunk the model's job is to predict the VERY NEXT
    character. e.g. if input is "hell", target is "ello" (each position i
    in target is the true next-character for position i in input).
    """
    max_start = len(data) - block_size - 1
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, device, eval_iters=50):
    """Average the loss over several random batches for a more stable
    (less noisy) train/val loss reading than a single batch would give."""
    out = {}
    model.eval()
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss, _ = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def sample_text(model, tokenizer, block_size, device, max_new_tokens=300):
    """Generate starting from a single newline character, decode, return str."""
    start_ids = torch.zeros((1, 1), dtype=torch.long, device=device)  # id 0 as a neutral seed
    out_ids = generate(model, start_ids, max_new_tokens, block_size, temperature=0.9, top_k=20)
    return tokenizer.decode(out_ids[0].tolist())


def main():
    parser = argparse.ArgumentParser(description="Train the character-level mini-GPT.")
    parser.add_argument("--max_iters", type=int, default=3000, help="number of training steps")
    parser.add_argument("--eval_interval", type=int, default=250, help="print train/val loss every N steps")
    parser.add_argument("--eval_iters", type=int, default=50, help="batches averaged per loss estimate")
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    device = config.DEVICE

    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1. Data + tokenizer -------------------------------------------------
    text = config.DATA_PATH.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    demo_print(text, tokenizer)  # prints the tokenization demo requested for the viva

    train_data, val_data = load_and_split(text, tokenizer, val_fraction=0.1)
    print(f"Train chars: {len(train_data)} | Val chars: {len(val_data)} | Vocab size: {tokenizer.vocab_size}")

    # ---- 2. Model -------------------------------------------------------------
    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        n_embd=config.N_EMBD,
        n_head=config.N_HEAD,
        n_layer=config.N_LAYER,
        block_size=config.BLOCK_SIZE,
        dropout=config.DROPOUT,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameter count: {n_params:,}")

    # ---- 3. Untrained (gibberish) sample --------------------------------------
    print("\nGenerating UNTRAINED sample (should look like random noise)...")
    before_sample = sample_text(model, tokenizer, config.BLOCK_SIZE, device)
    print(before_sample)

    # ---- 4. Train ---------------------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    loss_history = []  # list of {"iter", "train_loss", "val_loss"} for the web demo's loss chart

    print(f"\nTraining for {args.max_iters} iterations on device={device} ...")
    start_time = time.time()
    for it in range(args.max_iters + 1):
        if it % args.eval_interval == 0 or it == args.max_iters:
            losses = estimate_loss(
                model, train_data, val_data, config.BLOCK_SIZE, config.BATCH_SIZE, device, args.eval_iters
            )
            elapsed = time.time() - start_time
            print(f"step {it:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | {elapsed:.1f}s")
            loss_history.append({"iter": it, "train_loss": losses["train"], "val_loss": losses["val"]})

        xb, yb = get_batch(train_data, config.BLOCK_SIZE, config.BATCH_SIZE, device)
        _, loss, _ = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    total_time = time.time() - start_time
    print(f"\nTraining finished in {total_time:.1f}s")

    # ---- 5. Trained sample ------------------------------------------------
    print("\nGenerating TRAINED sample...")
    after_sample = sample_text(model, tokenizer, config.BLOCK_SIZE, device)
    print(after_sample)

    # ---- 6. Save checkpoint (weights + vocab + config) ------------------------
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab": tokenizer.to_dict(),
        "config": {
            "n_embd": config.N_EMBD,
            "n_head": config.N_HEAD,
            "n_layer": config.N_LAYER,
            "block_size": config.BLOCK_SIZE,
            "dropout": config.DROPOUT,
        },
    }, config.CHECKPOINT_PATH)
    print(f"\nCheckpoint saved to {config.CHECKPOINT_PATH}")

    # ---- 7. Save logs for the web demo -------------------------------------
    config.LOSS_HISTORY_PATH.write_text(json.dumps(loss_history, indent=2), encoding="utf-8")
    config.SAMPLES_PATH.write_text(json.dumps({
        "before_training": before_sample,
        "after_training": after_sample,
        "max_iters": args.max_iters,
        "final_train_loss": loss_history[-1]["train_loss"],
        "final_val_loss": loss_history[-1]["val_loss"],
    }, indent=2), encoding="utf-8")
    print(f"Loss history saved to {config.LOSS_HISTORY_PATH}")
    print(f"Before/after samples saved to {config.SAMPLES_PATH}")


if __name__ == "__main__":
    main()
