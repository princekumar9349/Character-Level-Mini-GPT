# model/config.py
# -----------------------------------------------------------------------------
# Single source of truth for hyperparameters and paths.
# Every other file (tokenizer, gpt, train, generate, Django loader) imports
# from here so the model architecture used at inference time always matches
# what it was trained with.
# -----------------------------------------------------------------------------
from pathlib import Path

# ROOT = the project root folder (one level above model/), so every path
# below works no matter which directory the script is *run* from.
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "input.txt"

CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "model.pt"

LOGS_DIR = ROOT / "logs"
LOSS_HISTORY_PATH = LOGS_DIR / "loss_history.json"
SAMPLES_PATH = LOGS_DIR / "samples.json"

# -----------------------------------------------------------------------------
# Model / training hyperparameters (as specified for this project).
# Kept deliberately small so training stays feasible on an 8GB RAM, CPU-only
# laptop -- the point of this project is to SHOW the mechanism, not to win
# a benchmark.
# -----------------------------------------------------------------------------
BLOCK_SIZE = 64      # context length: how many previous chars the model can "see"
N_EMBD = 128         # size of each token's embedding vector
N_HEAD = 4           # number of attention heads per transformer block
N_LAYER = 4          # number of stacked transformer blocks
DROPOUT = 0.1        # dropout probability (regularization, prevents overfitting)
BATCH_SIZE = 32      # number of sequences processed in parallel per training step
LEARNING_RATE = 3e-4 # step size for the AdamW optimizer

DEVICE = "cpu"       # this project is designed to run without a GPU

SEED = 1337           # fixed seed -> reproducible demo runs
