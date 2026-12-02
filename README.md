# my_llm

A hands-on project for learning how Large Language Models (LLMs) work, by building a GPT-style model from scratch and then pretraining it on English Wikipedia.

The project has two parts:

1. **[notebooks/](notebooks/)**: step-by-step learning notebooks. They start with a tokenizer and end with a working GPT model, trained on the short story *The Verdict* by Edith Wharton ([data/the-verdict.txt](data/the-verdict.txt)).
2. **[wiki_notebooks/](wiki_notebooks/)**: everything from part 1 in one reusable library, used to pretrain a **76.8M-parameter GPT model on Wikipedia** on a Kaggle GPU.

## Result: a GPT model pretrained on Wikipedia

The final model, `models/wiki_best.pth`, writes fluent text that reads like a Wikipedia article. It was trained from random weights on Wikipedia text only.

### Model

| Setting | Value |
| --- | --- |
| Architecture | GPT-2 style decoder (pre-LayerNorm, GELU feed-forward, causal multi-head attention) |
| Parameters | 76,802,048 (fp32, ~309 MB) |
| Layers / heads / embedding size | 8 / 8 / 512 |
| Context length | 256 tokens |
| Tokenizer | GPT-2 BPE (`tiktoken`), vocabulary of 50,257 |
| Training data | `wikimedia/wikipedia` (`20231101.en`), streamed, with a budget of up to 600M tokens |
| Hardware | Kaggle GPU (T4), with mixed precision |
| Training steps | 73,000 (1,000 warmup, then cosine decay from 6e-4 to 6e-5) |
| Loss | 10.99 → **3.787** validation loss (best at step 72,500), 3.63 train |
| Validation perplexity | ~44 (it started at ~59,000, about the same as random guessing over 50,257 tokens) |

### Training curve

![Training and validation loss, with the learning-rate schedule](wiki_notebooks/loss_curve.png)

Validation loss kept going down until the last step, and it stayed close to training loss (a gap of about 0.16), so the model didn't overfit. It was still improving when training ended, which means more steps would likely help. To redraw the chart from [data/wiki_model_log.json](data/wiki_model_log.json), run `uv run python wiki_notebooks/plot_training_log.py`.

### Sample outputs

These come from [02_wiki_full_model.ipynb](wiki_notebooks/02_wiki_full_model.ipynb), using temperature 0.7–0.8 and top-k 40.

**Prompt: "The history of"**

> The history of the town has been described as a "nearly all-time-old town", with the town's name being a reference to an ancient Roman settlement in Roman times, [...]
>
> Municipal council
> The municipal council was made up of 21 representatives elected in 1805, 1818, 1819, 1820, 1820 and 1820. [...]

**Prompt: "Albert Einstein was"**

> Albert Einstein was born in Lüneburg, Germany. [...]
>
> Career
> Born in Lüneburg, Berlin, he began his career as a teacher at a middle school in Lüneburg. [...] At the age of 17, he became interested in mathematics. In his youth, he learned mathematics from his father.

### What the model learned, and what it didn't

**It learned:**

- Grammatical English with correct punctuation, quotes, dates, and percentages.
- How a Wikipedia article is laid out: a lead sentence, then section headings like *Career*, *Administration*, and *Municipal council*, matched to the topic. A person gets a *Career* section, and a place gets *Administration*.
- Topic associations. Einstein leads to Germany, Berlin, and mathematics.
- Where an article ends. It stops at `<|endoftext|>`.

**It didn't learn facts.** Most of the details are made up (Einstein was born in Ulm, not Lüneburg). It also repeats itself ("His father was Jewish. His father was Jewish.") and contradicts its own numbers ("56%, higher than [...] 59.5%"). This is normal for a model of this size and training budget. It has learned how Wikipedia *sounds*, but it can't store and recall Wikipedia's facts yet.

### Before and after

The first Wikipedia attempt ([notebooks/10_training_wiki_data.ipynb](notebooks/10_training_wiki_data.ipynb)) trained a 124M model for 50 steps on the small `wiki_mini` dataset (8.6M tokens) on a laptop. Its output:

> The history of the United. He was an American and the United of the first in the United.

The final model, with a better data pipeline, a training loop that can run for hours, and a GPU, writes the multi-paragraph articles shown above.

## How we got there

### Part 1: building the pieces ([notebooks/](notebooks/))

| Notebook | What we learned |
| --- | --- |
| [01_sample_encoding.ipynb](notebooks/01_sample_encoding.ipynb) | Splitting text into tokens with regex, building a vocabulary, and simple tokenizers with the `<\|endoftext\|>` and `<\|unk\|>` special tokens |
| [02_byte_pair_encoding.ipynb](notebooks/02_byte_pair_encoding.ipynb) | The GPT-2 BPE tokenizer from `tiktoken`, input/target pairs from a sliding window, and a PyTorch `Dataset`/`DataLoader` |
| [03_token_embeddings.ipynb](notebooks/03_token_embeddings.ipynb) | Token embeddings, plus positional embeddings to encode word order |
| [04_self_attention.ipynb](notebooks/04_self_attention.ipynb) | Self-attention from scratch: queries, keys, values, and the causal mask |
| [05_multi_head_attention.ipynb](notebooks/05_multi_head_attention.ipynb) | Splitting attention into several heads that run in parallel |
| [06_layer_normalization.ipynb](notebooks/06_layer_normalization.ipynb) | Layer normalization, GELU, the feed-forward block, and shortcut connections |
| [07_coding_gpt_model.ipynb](notebooks/07_coding_gpt_model.ipynb) | Putting it all together as a transformer block and a full `GPTModel` |
| [08_training_llm.ipynb](notebooks/08_training_llm.ipynb) | Cross-entropy loss, the training loop, and train/validation loss on *The Verdict* |
| [09_loading_model.ipynb](notebooks/09_loading_model.ipynb) | Temperature and top-k sampling, saving and loading models, and loading OpenAI's GPT-2 weights |
| [10_training_wiki_data.ipynb](notebooks/10_training_wiki_data.ipynb) | First Wikipedia experiment: `wiki_mini`, a cosine learning-rate schedule, and a `DataLoader` that slices windows on demand |

### Part 2: scaling up to Wikipedia ([wiki_notebooks/](wiki_notebooks/))

Training on a short story and training on Wikipedia need different engineering. These are the changes that made the second possible.

**1. Stream the data and store it as tokens on disk**
([01_wiki_model_training.ipynb](wiki_notebooks/01_wiki_model_training.ipynb), cell 1)

- Full English Wikipedia is too big to download and hold in memory, so we stream it with `load_dataset(..., streaming=True)` and stop after a fixed token budget.
- We tokenize articles in batches with `encode_ordinary_batch`, add `<|endoftext|>` after each article, and write the IDs straight to `train.bin` and `val.bin`.
- The IDs are stored as `uint16`, which takes 2 bytes per token instead of 8 for `int64`. This works because GPT-2's vocabulary (50,257) fits in 16 bits.
- The train/validation split is **deterministic**: an article goes to validation when `crc32(first 200 chars) % 100 == 0` (about 1%). It doesn't depend on a random seed or on the order of the stream, so the split is the same on every run.

**2. Memory-map the tokens instead of loading them**
([llm_lib.py](wiki_notebooks/llm_lib.py), `TokenWindowDataset`)

- The first dataset class (`GPTDatasetV1`) built every training window in advance and kept them in a list. That doesn't scale past a few million tokens.
- `TokenWindowDataset` opens the `.bin` file with `np.memmap` and cuts each `(input, target)` window only when it's requested. Memory use stays flat whatever the dataset size.
- We added asserts to check that the targets are the inputs shifted by one, that windows start at the right offsets, and that the last window is full length. An off-by-one bug here makes the model fail silently.

**3. A training loop that can run for hours**
([llm_lib.py](wiki_notebooks/llm_lib.py), `train_model`)

- **Learning-rate warmup + cosine decay** (`get_lr`): ramp up over the first steps, then decay smoothly from `max_lr` to `min_lr`. Training starts stable and ends with small, careful updates.
- **AdamW with weight decay 0.1** and **gradient clipping at 1.0**, to prevent loss spikes.
- **Mixed precision (fp16 autocast + `GradScaler`)** on CUDA, which roughly doubles throughput on a T4. On a Mac it turns itself off.
- **Checkpoint and resume**: model, optimizer, scaler, step, and best validation loss are saved every `ckpt_freq` steps. Kaggle sessions have time limits, so `time_limit_hours` stops training cleanly before the limit, and `resume_path` continues on the next session. We tested resuming locally (`run(100)`, then `run(150, resume=...)`) before trusting it on Kaggle.
- **Keep the best model, not the last one**: `best.pth` is overwritten only when validation loss improves.
- **Log to `log.json`** so loss curves survive a session restart.

**4. Pick a model size that fits the budget**

- A 124M GPT-2 config (768 dim, 12 layers) was slow to train on the hardware we had. We used **512 dim, 8 layers, 8 heads**. At 76.8M parameters it trains faster per token, which gives better results within a fixed compute budget.
- **Dropout is 0.0**. With a large dataset that is seen roughly once, overfitting isn't the problem, and dropout only slows learning.

**5. Test on a laptop, train on a GPU**

- The same notebook runs in two modes. Locally, a 600K-token budget and a tiny 4-layer model (`TINY`) check the whole pipeline in minutes. On Kaggle, the commented-out settings switch to `/kaggle/working` and a 600M-token budget.
- `choose_device()` picks CUDA, Apple MPS (PyTorch 2.9+ only), or CPU, so the code runs unchanged in both places.

**6. Better text generation**
([llm_lib.py](wiki_notebooks/llm_lib.py), `generate`)

- Temperature + top-k sampling (`temperature=0.7–0.8`, `top_k=40`) gives varied but coherent text. Greedy decoding gets stuck in loops.
- `eos_id` stops generation at `<|endoftext|>`, so output ends when the "article" ends.
- We subtract each row's max logit before the softmax, which gives consistent results on Apple MPS.

### Ideas for next steps

- Train for more tokens, or use a bigger model, to reduce made-up facts.
- Add a repetition penalty to generation.
- Use a longer context (512 or 1024) for longer, more coherent articles.
- Plot `log.json` to compare runs.
- Fine-tune the model for a task, such as classification or following instructions.

## Prerequisites

- [uv](https://docs.astral.sh/uv/), the Python package and project manager
- Python 3.12 (uv can install it for you)
- For full training: a CUDA GPU, such as a free Kaggle T4

Install uv if you don't have it:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Setup

### 1. Get the project

```bash
git clone <repo-url> my_llm
cd my_llm
```

### 2. Create a virtual environment and install dependencies

```bash
uv venv
source .venv/bin/activate
uv sync
```

`uv sync` installs the dependencies from [pyproject.toml](pyproject.toml), including `datasets`, which the Wikipedia notebooks need. On Windows, activate the environment with `.venv\Scripts\activate`.

### 3. Register the Jupyter kernel

```bash
uv run python -m ipykernel install --user --name=my-llm-kernel --display-name "Python (my llm)"
```

### 4. Start Jupyter

```bash
uv run jupyter notebook
```

Open a notebook and select the **Python (my llm)** kernel (Kernel → Change Kernel).

## Training the Wikipedia model yourself

1. **Test locally.** Run [01_wiki_model_training.ipynb](wiki_notebooks/01_wiki_model_training.ipynb) as it is. It streams about 1.3M tokens into `data/train.bin` and `data/val.bin`, checks the dataset, and trains the tiny model for a few steps, including a resume from a checkpoint.
2. **Train on Kaggle.** Upload `llm_lib.py` and the notebook to a Kaggle notebook with a GPU turned on. Use the commented-out Kaggle settings (`data_location = "/kaggle/working"`, `TOKEN_BUDGET = 600_000_000`, `BATCH_ARTICLES = 1000`), use the 512/8/8 config, and pass `time_limit_hours` to `train_model`. When a session ends, start a new one with `resume_path` pointing at the last `ckpt.pth`.
3. **Use the model.** Download `best.pth`, save it as `models/wiki_best.pth`, and run [02_wiki_full_model.ipynb](wiki_notebooks/02_wiki_full_model.ipynb). Use `ask("your prompt", temperature=0.7)` to generate text.

The `models/` folder is git-ignored, so trained weights aren't in the repository.

## Project structure

```
my_llm/
├── data/
│   ├── the-verdict.txt                 # Training text for notebooks/
│   ├── train.bin, val.bin              # Tokenized Wikipedia (uint16), created by wiki notebook 01
│   └── wiki_model_log.json             # Loss and learning rate from the Kaggle run
├── notebooks/                          # Part 1: learning step by step
│   ├── 01_sample_encoding.ipynb … 10_training_wiki_data.ipynb
│   ├── previous_chapters.py            # Code collected from earlier notebooks
│   └── helper_functions.py
├── wiki_notebooks/                     # Part 2: pretraining on Wikipedia
│   ├── llm_lib.py                      # GPT model, dataset, LR schedule, training loop, generation
│   ├── 01_wiki_model_training.ipynb    # Data pipeline, tests, training (local or Kaggle)
│   ├── 02_wiki_full_model.ipynb        # Load the trained model and generate text
│   ├── plot_training_log.py            # Draws loss_curve.png from data/wiki_model_log.json
│   └── loss_curve.png
├── models/                             # Saved weights (git-ignored)
├── pyproject.toml / uv.lock            # Dependencies
└── requirements.txt
```

## Notes

- Notebooks use paths relative to their own folder, such as `../data/` and `../models/`.
- To check that a notebook is using the right environment, run `!which python` in a cell. The path should point into `.venv/`.
- On a Mac, MPS is used only with PyTorch 2.9 or newer. Older versions fall back to the CPU.

## References

- Sebastian Raschka, *Build a Large Language Model (From Scratch)*, and the companion repo [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)
- [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) on Hugging Face
- Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT), which uses a similar `.bin` memmap data format and warmup + cosine schedule
