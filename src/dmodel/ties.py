"""Tied parameters (e.g. input embedding == output head) that may live on different stages."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .partition import PartitionPlan
from .transport import Message, Transport


@dataclass
class TieLink:
    """This stage's copy of a tied parameter that also lives on other stages."""

    group: int
    param: nn.Parameter
    stages: tuple[int, ...]  # every stage holding a member, ascending
    owner_stage: int  # stage holding the member with the lowest block index
    peers: dict[int, str]  # other stage id -> peer id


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


def resolve_ties(
    groups: list[list[tuple[int, str]]],
    plan: PartitionPlan,
    stage_id: int,
    blocks_by_index: dict[int, nn.Module],
    peer_of_stage: dict[int, str],
) -> list[TieLink]:
    """Tie members that are local to this stage into one Parameter object, and return links
    for groups that span several stages. Call before building the optimizer."""
    shared_by_group = tie_local_members(groups, blocks_by_index)
    links = []
    for gi, shared in shared_by_group.items():
        members = sorted(groups[gi])
        stages = tuple(sorted({plan.stage_of_block(b) for b, _ in members}))
        if len(stages) > 1:
            links.append(
                TieLink(
                    group=gi,
                    param=shared,
                    stages=stages,
                    owner_stage=plan.stage_of_block(members[0][0]),
                    peers={s: peer_of_stage[s] for s in stages if s != stage_id},
                )
            )
    return links


def init_tied_values(links: list[TieLink], transport: Transport, stage_id: int, timeout: float) -> None:
    """Copy the owner's initial value to every other copy, so all copies start equal."""
    for link in links:
        if stage_id == link.owner_stage:
            for _, peer in sorted(link.peers.items()):
                transport.send(peer, Message({"key": ["tie_init", link.group]}, tensors=[link.param.detach()]))
    for link in links:
        if stage_id != link.owner_stage:
            msg = transport.mailbox.get(("tie_init", link.group), timeout)
            with torch.no_grad():
                link.param.copy_(msg.tensors[0].to(link.param.device))


def sync_tied_grads(links: list[TieLink], transport: Transport, stage_id: int, step: int, timeout: float) -> None:
    """Replace each copy's gradient by the sum over all copies, added in stage order, so every
    copy receives the identical gradient and stays identical after the optimizer step.

    A copy without a gradient sends an empty message and adds nothing; if no copy has one, the
    gradient stays None, as it would for the single shared parameter in one process."""
    local: dict[int, torch.Tensor | None] = {}
    for link in links:
        grad = link.param.grad.detach() if link.param.grad is not None else None
        local[link.group] = grad
        for _, peer in sorted(link.peers.items()):
            tensors = [grad] if grad is not None else []
            transport.send(peer, Message({"key": ["tie_grad", step, link.group, stage_id]}, tensors=tensors))
    for link in links:
        parts = {stage_id: local[link.group]}
        for s in link.peers:
            msg = transport.mailbox.get(("tie_grad", step, link.group, s), timeout)
            parts[s] = msg.tensors[0].to(link.param.device) if msg.tensors else None
        total = None
        for s in sorted(parts):
            if parts[s] is not None:
                total = parts[s].clone() if total is None else total + parts[s]
        link.param.grad = total
