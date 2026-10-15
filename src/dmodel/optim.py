"""Optimizer construction shared by pipeline stages and the single-process reference."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch


def build_optimizer(
    name: str, params: Iterable[torch.nn.Parameter], lr: float, weight_decay: float = 0.0
) -> torch.optim.Optimizer:
    # foreach=False: the per-parameter update must not depend on how parameters are grouped
    # into stages, otherwise pipeline and reference runs could differ in the last bits.
    params = list(params)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay, foreach=False)
    raise ValueError(f"unknown optimizer {name!r}; choose 'adamw' or 'sgd'")


def build_scheduler(
    optimizer: torch.optim.Optimizer, name: str, *, total_steps: int, warmup_steps: int = 0
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """'constant': no scheduler. 'cosine': linear warm-up over warmup_steps, then cosine decay
    of the learning rate to 0 at total_steps. Stepped once per optimizer step."""
    if name == "constant":
        return None
    if name == "cosine":

        def factor(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    raise ValueError(f"unknown lr_schedule {name!r}; choose 'constant' or 'cosine'")
