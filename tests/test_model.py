"""
Lightweight sanity checks — not a full test suite, just enough to catch
shape mismatches or import errors before you spend time training.

Run with: python -m pytest tests/
"""

import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import get_config
from src.dataset import TextDataset
from src.model import GPTModel
from src.tokenizer import Tokenizer


def test_tokenizer_roundtrip():
    tok = Tokenizer()
    text = "Hello, world!"
    assert tok.decode(tok.encode(text)) == text


def test_model_forward_shape():
    cfg = get_config("tiny")
    cfg = {**cfg, "context_length": 16}
    model = GPTModel(cfg)
    batch = torch.randint(0, cfg["vocab_size"], (2, 16))
    logits = model(batch)
    assert logits.shape == (2, 16, cfg["vocab_size"])


def test_dataset_windowing():
    tok = Tokenizer()
    text = "word " * 500
    ds = TextDataset(text, tok, max_length=32, stride=16)
    x, y = ds[0]
    assert x.shape == (32,)
    assert y.shape == (32,)
    # target is input shifted by one token
    assert torch.equal(x[1:], y[:-1])


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_model_forward_shape()
    test_dataset_windowing()
    print("All sanity checks passed.")
