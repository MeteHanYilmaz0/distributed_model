"""The model contract: a model is an ordered list of blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn


@runtime_checkable
class ModelSpec(Protocol):
    """A model as an ordered chain of blocks; block i's output is block i+1's input.

    Optional extra method: ``tied_parameters() -> list[list[tuple[int, str]]]``.
    """

    def num_blocks(self) -> int: ...

    def build_block(self, index: int) -> nn.Module: ...

    def loss(self, output: Any, labels: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class BlockInfo:
    index: int
    param_count: int
    param_bytes: int
    param_names: tuple[str, ...]


def block_infos(spec: ModelSpec) -> list[BlockInfo]:
    """Build every block on the meta device (no memory) and describe its parameters."""
    infos = []
    for i in range(spec.num_blocks()):
        with torch.device("meta"):
            block = spec.build_block(i)
        params = list(block.named_parameters())
        infos.append(
            BlockInfo(
                index=i,
                param_count=sum(p.numel() for _, p in params),
                param_bytes=sum(p.numel() * p.element_size() for _, p in params),
                param_names=tuple(name for name, _ in params),
            )
        )
    return infos


def build_blocks(
    spec: ModelSpec, start: int, end: int, *, seed: int, device: torch.device | str = "cpu"
) -> list[nn.Module]:
    """Build blocks [start, end) for real. Block i is initialised under seed ``seed + i`` on CPU,
    so its weights do not depend on how the model is partitioned.

    Uses the global RNG: call from one thread at a time.
    """
    if not 0 <= start < end <= spec.num_blocks():
        raise ValueError(f"invalid block range [{start}, {end}) for {spec.num_blocks()} blocks")
    blocks = []
    for i in range(start, end):
        torch.manual_seed(seed + i)
        blocks.append(spec.build_block(i).to(device))
    return blocks


def forward_chain(blocks: list[nn.Module], x: Any) -> Any:
    """Run blocks in order. A tuple output is unpacked as positional arguments of the next block."""
    for block in blocks:
        x = block(*x) if isinstance(x, tuple) else block(x)
    return x


def get_tied_parameters(spec: ModelSpec) -> list[list[tuple[int, str]]]:
    fn = getattr(spec, "tied_parameters", None)
    if fn is None:
        return []
    return [[(int(b), str(n)) for b, n in group] for group in fn()]


def validate_tied_parameters(groups: list[list[tuple[int, str]]], infos: list[BlockInfo]) -> None:
    seen: set[tuple[int, str]] = set()
    for group in groups:
        if len(group) < 2:
            raise ValueError(f"tied group {group} needs at least two members")
        for block_index, name in group:
            if not 0 <= block_index < len(infos):
                raise ValueError(f"tied parameter refers to missing block {block_index}")
            if name not in infos[block_index].param_names:
                raise ValueError(f"block {block_index} has no parameter {name!r}")
            if (block_index, name) in seen:
                raise ValueError(f"parameter {(block_index, name)} appears in more than one tied group")
            seen.add((block_index, name))
