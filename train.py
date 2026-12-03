"""Train Cloud from locally provided JSONL conversation pairs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from cloud_ai import BOS_ID, EOS_ID, CloudConfig, CloudModel, encode, save_checkpoint


def load_examples(path: Path) -> list[dict[str, str]]:
    examples = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
            if not isinstance(item, dict) or not isinstance(item.get("user"), str) or not isinstance(item.get("assistant"), str):
                raise ValueError(f"Line {line_number} must contain string 'user' and 'assistant' fields")
            examples.append(item)
    if not examples:
        raise ValueError(f"No conversation examples found in {path}")
    return examples


def make_training_data(examples: list[dict[str, str]]) -> torch.Tensor:
    tokens: list[int] = []
    for item in examples:
        text = f"User: {item['user'].strip()}\nCloud: {item['assistant'].strip()}\n"
        tokens.extend([BOS_ID, *encode(text), EOS_ID])
    return torch.tensor(tokens, dtype=torch.long)


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: torch.device):
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[start : start + block_size] for start in starts])
    y = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Cloud byte-level language model from scratch.")
    parser.add_argument("--data", type=Path, default=Path("data/conversations.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/cloud.pt"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--embedding", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    if args.steps < 1 or args.block_size < 1 or args.batch_size < 1:
        parser.error("steps, block-size, and batch-size must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    examples = load_examples(args.data)
    data = make_training_data(examples)
    if len(data) <= args.block_size + 1:
        parser.error(f"training data has {len(data)} tokens; need more than block-size + 1 ({args.block_size + 1})")

    config = CloudConfig(
        block_size=args.block_size,
        n_layer=args.layers,
        n_head=args.heads,
        n_embd=args.embedding,
    )
    model = CloudModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()
    print(f"Training from random weights on {len(examples)} examples ({len(data)} bytes/tokens) using {device}.")
    for step in range(1, args.steps + 1):
        x, y = get_batch(data, config.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"step {step:>6}/{args.steps} | loss {loss.item():.4f}")

    save_checkpoint(model, args.out)
    print(f"Saved local Cloud model to {args.out}")


if __name__ == "__main__":
    main()
