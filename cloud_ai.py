"""A tiny byte-level causal Transformer for the Cloud conversational AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

BYTE_VOCAB_SIZE = 258
BOS_ID = 256
EOS_ID = 257


def encode(text: str) -> list[int]:
    """Encode UTF-8 bytes; the two IDs above are reserved for boundaries."""
    return list(text.encode("utf-8"))


def decode(token_ids: list[int] | torch.Tensor) -> str:
    """Decode byte IDs, ignoring the reserved boundary tokens."""
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.tolist()
    raw = bytes(token_id for token_id in token_ids if 0 <= token_id < 256)
    return raw.decode("utf-8", errors="replace")


@dataclass
class CloudConfig:
    vocab_size: int = BYTE_VOCAB_SIZE
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CloudModel(nn.Module):
    """Small GPT-like decoder. All learned behavior is in this model's weights."""

    def __init__(self, config: CloudConfig):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("embedding size must be divisible by the number of heads")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        layer = nn.TransformerEncoderLayer(
            d_model=config.n_embd,
            nhead=config.n_head,
            dim_feedforward=4 * config.n_embd,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=config.n_layer)
        self.final_norm = nn.LayerNorm(config.n_embd)
        self.output = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor, targets: torch.Tensor | None = None):
        batch, length = token_ids.shape
        if length > self.config.block_size:
            raise ValueError("input sequence is longer than the configured block size")
        positions = torch.arange(length, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        # True entries are masked, so each byte can only attend to earlier bytes.
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=token_ids.device),
            diagonal=1,
        )
        hidden = self.layers(hidden, mask=causal_mask)
        logits = self.output(self.final_norm(hidden))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.reshape(batch * length, -1), targets.reshape(batch * length)
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int = 400,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        self.eval()
        for _ in range(max_new_tokens):
            context = token_ids[:, -self.config.block_size :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature
            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                cutoff = torch.topk(next_logits, k).values[:, -1, None]
                next_logits = next_logits.masked_fill(next_logits < cutoff, float("-inf"))
            next_id = torch.multinomial(torch.softmax(next_logits, dim=-1), num_samples=1)
            token_ids = torch.cat((token_ids, next_id), dim=1)
            if next_id.item() == EOS_ID:
                break
        return token_ids


def save_checkpoint(model: CloudModel, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "model_state": model.state_dict()}, destination)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> CloudModel:
    # Checkpoints are local files created by train.py; weights_only avoids unpickling arbitrary objects.
    checkpoint: dict[str, Any] = torch.load(path, map_location=device, weights_only=True)
    config = CloudConfig(**checkpoint["config"])
    model = CloudModel(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model
