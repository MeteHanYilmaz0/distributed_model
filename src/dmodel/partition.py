"""Partition plans: which contiguous block range each stage (and worker) owns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .spec import BlockInfo


@dataclass(frozen=True)
class WorkerInfo:
    worker_id: str


@dataclass(frozen=True)
class StageAssignment:
    stage_id: int
    worker_id: str
    block_start: int  # inclusive
    block_end: int  # exclusive


@dataclass(frozen=True)
class PartitionPlan:
    stages: tuple[StageAssignment, ...]

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    def stage_of_block(self, block_index: int) -> int:
        for a in self.stages:
            if a.block_start <= block_index < a.block_end:
                return a.stage_id
        raise ValueError(f"block {block_index} is not in the plan")


class Partitioner(Protocol):
    def plan(self, blocks: list[BlockInfo], workers: list[WorkerInfo]) -> PartitionPlan: ...


def validate_plan(plan: PartitionPlan, num_blocks: int) -> None:
    if not plan.stages:
        raise ValueError("plan has no stages")
    expected_start = 0
    worker_ids = set()
    for i, a in enumerate(plan.stages):
        if a.stage_id != i:
            raise ValueError(f"stage ids must be 0..{len(plan.stages) - 1} in order")
        if a.block_start != expected_start:
            raise ValueError(f"stage {i} starts at block {a.block_start}, expected {expected_start}")
        if a.block_end <= a.block_start:
            raise ValueError(f"stage {i} is empty")
        if a.worker_id in worker_ids:
            raise ValueError(f"worker {a.worker_id!r} is assigned twice")
        worker_ids.add(a.worker_id)
        expected_start = a.block_end
    if expected_start != num_blocks:
        raise ValueError(f"plan covers {expected_start} blocks, model has {num_blocks}")


def plan_from_boundaries(boundaries: list[int], workers: list[WorkerInfo]) -> PartitionPlan:
    """boundaries = [0, b1, ..., num_blocks]; stage i owns [boundaries[i], boundaries[i+1])."""
    if len(boundaries) - 1 != len(workers):
        raise ValueError(f"{len(boundaries) - 1} stages but {len(workers)} workers")
    return PartitionPlan(
        tuple(
            StageAssignment(i, w.worker_id, boundaries[i], boundaries[i + 1])
            for i, w in enumerate(workers)
        )
    )


def min_max_boundaries(costs: list[int], num_stages: int) -> list[int]:
    """Split costs into num_stages contiguous non-empty parts minimising the largest part sum.

    Exact dynamic programme (linear partition problem), O(num_stages * n^2).
    """
    n = len(costs)
    if not 1 <= num_stages <= n:
        raise ValueError(f"cannot split {n} blocks into {num_stages} non-empty stages")
    prefix = [0]
    for c in costs:
        prefix.append(prefix[-1] + c)
    inf = float("inf")
    # best[k][i]: minimal max-part-sum splitting costs[:i] into k parts; cut[k][i]: start of last part
    best = [[inf] * (n + 1) for _ in range(num_stages + 1)]
    cut = [[0] * (n + 1) for _ in range(num_stages + 1)]
    best[0][0] = 0
    for k in range(1, num_stages + 1):
        for i in range(k, n + 1):
            for p in range(k - 1, i):
                value = max(best[k - 1][p], prefix[i] - prefix[p])
                if value < best[k][i]:
                    best[k][i] = value
                    cut[k][i] = p
    boundaries = [n]
    i = n
    for k in range(num_stages, 0, -1):
        i = cut[k][i]
        boundaries.append(i)
    return boundaries[::-1]


class EqualParamsPartitioner:
    """Balance parameter counts: minimise the parameter count of the largest stage."""

    def plan(self, blocks: list[BlockInfo], workers: list[WorkerInfo]) -> PartitionPlan:
        boundaries = min_max_boundaries([b.param_count for b in blocks], len(workers))
        plan = plan_from_boundaries(boundaries, workers)
        validate_plan(plan, len(blocks))
        return plan


class ManualPartitioner:
    def __init__(self, boundaries: list[int]):
        self.boundaries = list(boundaries)

    def plan(self, blocks: list[BlockInfo], workers: list[WorkerInfo]) -> PartitionPlan:
        plan = plan_from_boundaries(self.boundaries, workers)
        validate_plan(plan, len(blocks))
        return plan
