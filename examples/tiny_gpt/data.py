"""Synthetic, learnable token data for tiny_gpt: each next token is (3 * token + 1) mod vocab."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from .model import DEFAULTS


def batches(cfg: dict | None, seed: int, global_batch: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Endless stream of (inputs, labels), both int64 of shape (global_batch, seq_len)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    vocab, seq_len = cfg["vocab"], cfg["seq_len"]
    gen = torch.Generator().manual_seed(seed)
    while True:
        seq = torch.empty(global_batch, seq_len + 1, dtype=torch.int64)
        seq[:, 0] = torch.randint(0, vocab, (global_batch,), generator=gen)
        for t in range(seq_len):
            seq[:, t + 1] = (3 * seq[:, t] + 1) % vocab
        yield seq[:, :-1].clone(), seq[:, 1:].clone()
