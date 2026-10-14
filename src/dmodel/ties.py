"""Tied parameters (e.g. input embedding == output head) that may live on different stages."""

from __future__ import annotations

from torch import nn


def set_parameter(module: nn.Module, name: str, param: nn.Parameter) -> None:
    parent_name, _, attr = name.rpartition(".")
    parent = module.get_submodule(parent_name) if parent_name else module
    setattr(parent, attr, param)


def tie_local_members(
    groups: list[list[tuple[int, str]]], blocks_by_index: dict[int, nn.Module]
) -> dict[int, nn.Parameter]:
    """For every group with members among these blocks, make those members one Parameter object
    (the one of the lowest block index). Returns group index -> shared parameter."""
    shared_by_group = {}
    for gi, group in enumerate(groups):
        local = sorted((b, n) for b, n in group if b in blocks_by_index)
        if not local:
            continue
        shared = blocks_by_index[local[0][0]].get_parameter(local[0][1])
        for b, n in local[1:]:
            set_parameter(blocks_by_index[b], n, shared)
        shared_by_group[gi] = shared
    return shared_by_group
