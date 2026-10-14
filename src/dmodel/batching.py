"""Splitting a global batch into micro-batches (shared by pipeline stages and the reference)."""

from __future__ import annotations

from typing import Any

import torch


def split_microbatches(inputs: Any, labels: torch.Tensor, num_microbatches: int) -> list[tuple[Any, torch.Tensor]]:
    """Split a global batch along dim 0 into equal micro-batches. ``inputs`` is a tensor or a
    tuple of tensors; returns [(inputs_mb, labels_mb), ...]."""
    size = labels.shape[0]
    if num_microbatches < 1 or size % num_microbatches:
        raise ValueError(f"batch size {size} is not divisible by {num_microbatches} micro-batches")
    label_parts = labels.chunk(num_microbatches)
    if isinstance(inputs, tuple):
        columns = [t.chunk(num_microbatches) for t in inputs]
        input_parts = [tuple(col[i] for col in columns) for i in range(num_microbatches)]
    else:
        input_parts = list(inputs.chunk(num_microbatches))
    return list(zip(input_parts, label_parts))


def to_device(x: Any, device: torch.device | str) -> Any:
    """Move a tensor or a tuple of tensors to ``device``."""
    if isinstance(x, tuple):
        return tuple(t.to(device) for t in x)
    return x.to(device)
