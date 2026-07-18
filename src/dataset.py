"""
Turns raw text into (input, target) chunks for next-token prediction.

We slide a fixed-size window over the tokenized text. Each sample's
target is the same window shifted one token to the right, so the model
learns to predict token[i+1] given tokens[0..i].
"""

import torch
from torch.utils.data import Dataset, DataLoader

from src.tokenizer import Tokenizer


class TextDataset(Dataset):
    def __init__(self, text: str, tokenizer: Tokenizer, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(text)

        if len(token_ids) <= max_length:
            raise ValueError(
                "Training text is shorter than one context window "
                f"({len(token_ids)} tokens vs max_length={max_length}). "
                "Use a longer text or a smaller max_length."
            )

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(
    text: str,
    tokenizer: Tokenizer,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    dataset = TextDataset(text, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
