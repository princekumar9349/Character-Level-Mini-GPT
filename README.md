# Character-Level Mini-GPT (from scratch) + Django Demo

**[Try the live demo on Hugging Face Spaces](https://huggingface.co/spaces/prince7624/mini-gpt)**

A personal project that builds a small GPT-style language model **from
scratch in PyTorch** (no `transformers` library, no pretrained weights) and
exposes it through a **Django** web page so every mechanism -- tokenization,
embeddings, causal self-attention, autoregressive generation -- can be shown
live, not just described.

The goal of this project is explicitly **not** state-of-the-art text quality.
The model is tiny on purpose so it trains on a plain CPU laptop with 8GB RAM
in well under half an hour. The point is to make every internal step visible
and easy to explain.

## Results

| | |
|---|---|
| Parameters | 816,705 |
| Training | 5,000 AdamW steps on CPU, Tiny Shakespeare (1.1M characters) |
| Validation loss | 4.20 before training, 1.65 after |
| Memory for inference | 226 MB with PyTorch, 39 MB with NumPy |

The live demo does not use PyTorch. `model/numpy_gpt.py` reimplements the
forward pass in pure NumPy, and `tests/test_numpy_parity.py` checks its output
against the PyTorch model (largest logit difference measured: 7.3e-6).

Memory is the resident size of a process that loads the model and runs one
forward pass, measured on a Windows laptop. The web server is not included.

## Folder structure

```
.
├── data/
│   └── input.txt            # training corpus (plain text, replace freely)
├── app.py                     # Gradio app that runs on Hugging Face Spaces
├── model/                    # the "core" of the project
│   ├── config.py             # single source of truth for hyperparameters/paths
│   ├── tokenizer.py           # char-level tokenizer (encode/decode, 90/10 split)
│   ├── gpt.py                 # the GPT model itself (attention, blocks, etc.)
│   ├── train.py                # training loop (AdamW, loss logging, checkpoint)
│   ├── generate.py             # autoregressive generation + attention capture
│   ├── export_weights.py       # converts model.pt to NumPy weights
│   └── numpy_gpt.py            # the same forward pass in pure NumPy (used by the demos)
├── checkpoints/
│   ├── model.pt                # saved weights + vocab (created by train.py)
│   ├── model_weights.npz       # NumPy weights (created by export_weights.py)
│   └── model_meta.json         # vocab + architecture for the NumPy weights
├── logs/
│   ├── loss_history.json        # train/val loss per eval step (created by train.py)
│   └── samples.json              # before/after-training text samples
├── demo/                      # Django app: the interactive web demo
│   ├── apps.py                  # loads the model ONCE at server startup
│   ├── model_loader.py           # the singleton itself
│   ├── models.py                  # GenerationLog -- every generation saved to SQLite
│   ├── views.py                    # index page + /generate/ AJAX endpoint
│   ├── templates/demo/index.html    # the single demo page
│   └── static/demo/                  # style.css + script.js (Chart.js via CDN)
├── webdemo/                    # Django project settings (urls.py, settings.py)
├── tests/
│   └── test_numpy_parity.py     # checks NumPy output against PyTorch
├── scripts/
│   └── deploy-hf.ps1             # uploads the Gradio app to Hugging Face
├── Dockerfile
├── manage.py
├── requirements.txt            # to run the web demo (no PyTorch)
├── requirements-train.txt      # to train the model (adds PyTorch)
└── db.sqlite3                  # created by `manage.py migrate`
```

## 1. Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

That is all the web demo needs: trained weights are included, so you can skip
to step 3. PyTorch is only needed for training and for the parity test:

```bash
pip install -r requirements-train.txt --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

This installs the CPU build. There is no CUDA/GPU code path anywhere in
`model/`.

## 2. Train the model

```bash
python -m model.train                     # default: 3000 iterations
python -m model.train --max_iters 5000    # what the included weights used
python -m model.export_weights            # then update the weights the demo uses
```

Do not skip the export step. The web demo loads `model_weights.npz` when it
exists, so without it you would still see the previous model.

What training prints/produces:
- A **tokenizer demo** (vocab, one encode/decode round trip).
- An **untrained sample** (pure gibberish -- random weights).
- **Train/val loss** every 250 steps (`--eval_interval` to change).
- A **trained sample**.
- `checkpoints/model.pt` -- weights + the exact vocab used (needed so the
  web demo decodes with the same char<->id mapping training used).
- `logs/loss_history.json` and `logs/samples.json` -- both feed panels in
  the web demo directly, so re-run training whenever you want fresh data
  before a demo (it takes roughly 15-25 minutes for 3000 iterations on a
  typical laptop CPU with the default model size).

Swap in a bigger/different `data/input.txt` any time -- just retrain
and export afterwards so the vocab matches the new file.

To check that the NumPy version still matches PyTorch:

```bash
python -m tests.test_numpy_parity
```

## 3. Run the web demo

```bash
python manage.py migrate       # creates db.sqlite3 (auth tables + GenerationLog)
python manage.py runserver
```

Open `http://127.0.0.1:8000/`.

**Single-worker note:** the model is loaded once into memory inside
`DemoConfig.ready()` (`demo/apps.py`), not per-request. This works cleanly
with Django's default dev server (`runserver`), which is single-process.
If you ever deploy this behind a multi-worker WSGI server (e.g. `gunicorn -w
4`), each worker process would load its own copy of the model into memory --
fine for a small checkpoint like this one (about 3MB), but something that
would need to change at production scale.

If port 8000 is already busy on your machine, run on another port:
`python manage.py runserver 8001`.

### Demo page panels
1. **Prompt + temperature + top-k + Generate** -- calls `/generate/`, runs
   the model's autoregressive loop live.
2. **Tokenization** -- shows the char->id mapping for a fixed demo string and
   for whatever you last generated with.
3. **Training loss curve** -- Chart.js line chart from `logs/loss_history.json`.
4. **Before vs. after training** -- the two samples saved by `train.py`,
   side by side. This is the single clearest piece of evidence of learning.
5. **Next-character probability bar chart** -- top-10 softmax probabilities
   for the character right after your prompt.
6. **Attention heatmap** -- the last transformer block's causal self-attention
   (averaged over heads) for that same step, drawn as a colored grid (no
   charting library has a built-in heatmap type, so this is plain CSS/JS).

Every "Generate" click is also logged to SQLite (`demo.GenerationLog`) --
visible at `/admin/` after creating a superuser with
`python manage.py createsuperuser`.

## Deploy (Hugging Face Spaces, free)

`app.py` is a Gradio version of the demo page (generate, next-character
probabilities, attention heatmap, tokenization, training curve) that uses the
same NumPy inference code, so the Space needs only Gradio and NumPy. To
publish it:

1. Create a Space at https://huggingface.co/new-space: SDK **Gradio**,
   template **Blank**, the free hardware option.
2. Create an access token with **write** permission at
   https://huggingface.co/settings/tokens.
3. Commit your changes, then run
   `.\scripts\deploy-hf.ps1 -Space <hf-username>/<space-name>`.
   When git asks for credentials, the username is your HF username and the
   password is the token.

The app is then live at `https://huggingface.co/spaces/<hf-username>/<space-name>`.
To try it locally first: `pip install gradio numpy` then `python app.py`.

The `Dockerfile` is still there for Docker hosts (Render, or a paid Docker Space).

## 4. Key concepts (mapped to files)

| Concept | Where |
|---|---|
| Char-level tokenizer, vocab, encode/decode | `model/tokenizer.py` |
| Token + positional embeddings | `model/gpt.py` -> `GPTLanguageModel.__init__` |
| Q/K/V projections, causal mask, softmax attention | `model/gpt.py` -> `Head` |
| Multiple heads run in parallel | `model/gpt.py` -> `MultiHeadAttention` |
| Per-token MLP | `model/gpt.py` -> `FeedForward` |
| Residual connections + LayerNorm (pre-norm) | `model/gpt.py` -> `Block` |
| Cross-entropy next-char loss | `model/gpt.py` -> `GPTLanguageModel.forward` |
| input/target = shifted-by-one batches | `model/train.py` -> `get_batch` |
| AdamW training loop, loss logging | `model/train.py` -> `main` |
| Temperature + top-k sampling | `model/generate.py` -> `_filter_top_k`, `generate` |
| Returning attention weights for visualization | `model/gpt.py` (`return_attention=True`) and `model/generate.py` -> `generate_with_details` |
| Same forward pass without PyTorch | `model/numpy_gpt.py`, checked by `tests/test_numpy_parity.py` |
| Loading the model once, not per-request | `demo/apps.py`, `demo/model_loader.py` |

## Model configuration

| Hyperparameter | Value |
|---|---|
| `block_size` (context length) | 64 |
| `n_embd` (embedding size) | 128 |
| `n_head` | 4 |
| `n_layer` | 4 |
| `dropout` | 0.1 |
| `batch_size` | 32 |
| `learning_rate` | 3e-4 (AdamW) |

All defined once in `model/config.py`.
