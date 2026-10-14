"""A small GPT-style language model written as a dmodel block list.

Blocks: 0 = embedding, 1..n_layers = transformer blocks, n_layers+1 = output head.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DEFAULTS = {"n_layers": 4, "d_model": 32, "n_heads": 4, "vocab": 64, "seq_len": 16, "dropout": 0.0, "tie_embeddings": False}


class Embedding(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab"], cfg["d_model"])
        self.pos_emb = nn.Embedding(cfg["seq_len"], cfg["d_model"])
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(idx.shape[1], device=idx.device)
        return self.drop(self.tok_emb(idx) + self.pos_emb(pos))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = cfg["d_model"]
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg["n_heads"], dropout=cfg["dropout"], batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(cfg["dropout"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class LMHead(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.ln_f = nn.LayerNorm(cfg["d_model"])
        self.head = nn.Linear(cfg["d_model"], cfg["vocab"], bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.ln_f(x))


class TinyGPTSpec:
    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = {**DEFAULTS, **(cfg or {})}

    def num_blocks(self) -> int:
        return self.cfg["n_layers"] + 2

    def build_block(self, index: int) -> nn.Module:
        if index == 0:
            return Embedding(self.cfg)
        if index == self.num_blocks() - 1:
            return LMHead(self.cfg)
        if 0 < index < self.num_blocks() - 1:
            return TransformerBlock(self.cfg)
        raise IndexError(f"block {index} out of range")

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten())

    def tied_parameters(self) -> list[list[tuple[int, str]]]:
        if not self.cfg["tie_embeddings"]:
            return []
        return [[(0, "tok_emb.weight"), (self.num_blocks() - 1, "head.weight")]]


def spec(cfg: dict | None = None) -> TinyGPTSpec:
    return TinyGPTSpec(cfg)
