"""Optimizer construction shared by pipeline stages and the single-process reference."""

from __future__ import annotations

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
