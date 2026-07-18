"""
End-to-end training loop for the GPT model.

Usage:
    python -m src.train --data data/sample.txt --config tiny --epochs 10
"""

import argparse
import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import get_config
from src.dataset import create_dataloader
from src.generate import generate_text
from src.model import GPTModel
from src.tokenizer import Tokenizer
from src.utils import calc_loss_batch, calc_loss_loader, save_checkpoint


def train_model(model, train_loader, val_loader, optimizer, device,
                 num_epochs, eval_freq, eval_iter, tokenizer,
                 start_context, checkpoint_dir):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(
                    f"Epoch {epoch+1} (step {global_step:06d}): "
                    f"train loss {train_loss:.3f}, val loss {val_loss:.3f}"
                )

        print_sample(model, tokenizer, device, start_context)
        os.makedirs(checkpoint_dir, exist_ok=True)
        save_checkpoint(
            model, optimizer, epoch, os.path.join(checkpoint_dir, f"epoch_{epoch+1}.pt")
        )

    return train_losses, val_losses, track_tokens_seen


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss


def print_sample(model, tokenizer, device, start_context):
    context_size = model.pos_emb.weight.shape[0]
    text = generate_text(
        model, tokenizer, start_context,
        max_new_tokens=50, context_size=context_size, device=device,
    )
    print(f"  sample -> {text.replace(chr(10), ' ')}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/sample.txt")
    parser.add_argument("--config", type=str, default="tiny")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--start_context", type=str, default="Once upon a time")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.manual_seed(123)
    cfg = get_config(args.config)
    tokenizer = Tokenizer()

    with open(args.data, "r", encoding="utf-8") as f:
        text_data = f.read()

    split_idx = int(0.9 * len(text_data))
    train_loader = create_dataloader(
        text_data[:split_idx], tokenizer,
        batch_size=args.batch_size, max_length=cfg["context_length"],
        stride=cfg["context_length"], shuffle=True, drop_last=True,
    )
    val_loader = create_dataloader(
        text_data[split_idx:], tokenizer,
        batch_size=args.batch_size, max_length=cfg["context_length"],
        stride=cfg["context_length"], shuffle=False, drop_last=False,
    )

    model = GPTModel(cfg).to(device)
    print(f"Model has {model.num_params():,} parameters")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    train_model(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=args.epochs, eval_freq=5, eval_iter=5,
        tokenizer=tokenizer, start_context=args.start_context,
        checkpoint_dir=args.checkpoint_dir,
    )


if __name__ == "__main__":
    main()
