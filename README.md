# LLM From Scratch

A from-scratch implementation of a GPT-style decoder-only transformer in
PyTorch — tokenizer, dataset windowing, causal self-attention, transformer
blocks, training loop, and text generation, all written without relying on
`transformers` or other high-level LLM libraries.

Built as a learning project after working through Sebastian Raschka's
[*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch)
and his companion [YouTube playlist](https://www.youtube.com/@SebastianRaschka) —
this is my own independent implementation of the same core ideas, not a copy
of his code. His official reference implementation is open-sourced at
[rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch), worth
checking out alongside this repo.

## What's inside

| Component | File | What it does |
|---|---|---|
| Tokenizer | `src/tokenizer.py` | Wraps GPT-2's BPE tokenizer (via `tiktoken`) |
| Dataset | `src/dataset.py` | Slides a fixed-size window over text to build (input, target) pairs |
| Attention | `src/attention.py` | Causal multi-head self-attention |
| Model | `src/model.py` | LayerNorm, GELU, FeedForward, TransformerBlock, full `GPTModel` |
| Training | `src/train.py` | Training loop with loss tracking, checkpointing, sample generation |
| Generation | `src/generate.py` | Greedy / temperature / top-k sampling for inference |
| Config | `config/config.py` | Model size presets (`tiny`, `124M`) |

## Project structure

```
llm-from-scratch/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── config/
│   └── config.py          # model size presets
├── src/
│   ├── tokenizer.py
│   ├── dataset.py
│   ├── attention.py
│   ├── model.py
│   ├── train.py
│   ├── generate.py
│   └── utils.py
├── scripts/
│   └── download_data.py   # fetches a small public-domain text to train on
├── data/
│   └── README.md          # training text goes here (gitignored)
├── checkpoints/            # saved model weights (gitignored)
└── tests/
    └── test_model.py       # shape/sanity checks
```

## Setup

```bash
git clone https://github.com/<your-username>/llm-from-scratch.git
cd llm-from-scratch
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

**1. Get some training text** (or drop your own `.txt` file into `data/`):

```bash
python3 scripts/download_data.py
```

**2. Run the sanity tests** (checks shapes, no training needed):

```bash
python3 -m pytest tests/
```

**3. Train:**

```bash
python3 -m src.train --data data/sample.txt --config tiny --epochs 10
```

Checkpoints save to `checkpoints/epoch_N.pt` after every epoch, and a sample
generation prints at the end of each epoch so you can watch the model learn.

**4. Generate text from a trained checkpoint:**

```python
import torch
from config.config import get_config
from src.model import GPTModel
from src.tokenizer import Tokenizer
from src.generate import generate_text

cfg = get_config("tiny")
model = GPTModel(cfg)
checkpoint = torch.load("checkpoints/epoch_10.pt", map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])

tokenizer = Tokenizer()
print(generate_text(model, tokenizer, prompt="Once upon a time",
                     max_new_tokens=50, context_size=cfg["context_length"],
                     temperature=0.8, top_k=40))
```

## Notes

- The `tiny` config (~22M params) trains on CPU in a reasonable time and is
  meant for understanding the pipeline, not for producing fluent text —
  you'd need a much larger corpus and the `124M` config (or bigger) plus a
  real GPU for that.
- `tiktoken` downloads GPT-2's vocab files on first use; make sure you have
  normal internet access the first time you run it.

## Credits

Architecture based on the GPT-2 paper (Radford et al.) and the standard
decoder-only transformer design popularized by Vaswani et al.'s "Attention
Is All You Need." Educational structure inspired by Sebastian Raschka's book
and playlist; code written independently.
