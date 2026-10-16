"""Run a whole pipeline inside one process: one thread per stage, MemoryTransport between them.

Used by the equivalence tests and for debugging without sockets.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterable
from typing import Any

import torch

from .optim import build_optimizer, build_scheduler
from .partition import PartitionPlan, validate_plan
from .spec import ModelSpec, block_infos, build_blocks, get_tied_parameters, validate_tied_parameters
from .stage import StageConfig, StageRuntime
from .ties import resolve_ties
from .transport import MemoryHub
from .verify import TrainResult, named_block_params, snapshot_grads, snapshot_values


class SumReducer:
    """Thread barrier that returns the exact (fsum) total of the values each stage contributes."""

    def __init__(self, parties: int, timeout: float) -> None:
        self._barrier = threading.Barrier(parties)
        self._lock = threading.Lock()
        self._values: dict[int, list[float]] = {}
        self._timeout = timeout

    def __call__(self, step: int, value: float) -> float:
        with self._lock:
            self._values.setdefault(step, []).append(value)
        self._barrier.wait(self._timeout)
        with self._lock:
            total = math.fsum(self._values[step])
        self._barrier.wait(self._timeout)
        with self._lock:
            self._values.pop(step, None)
        return total

    def abort(self) -> None:
        self._barrier.abort()


def train_pipeline_inprocess(
    spec: ModelSpec,
    batches: Iterable[tuple[Any, torch.Tensor]],
    plan: PartitionPlan,
    *,
    seed: int,
    optimizer: str,
    lr: float,
    schedule: str,
    num_microbatches: int,
    max_grad_norm: float | None = None,
    weight_decay: float = 0.0,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
    device: torch.device | str = "cpu",
    recv_timeout: float = 30.0,
    dry_run: bool = False,
) -> TrainResult:
    batches = list(batches)
    infos = block_infos(spec)
    validate_plan(plan, len(infos))
    groups = get_tied_parameters(spec)
    validate_tied_parameters(groups, infos)
    hub = MemoryHub()
    num_stages = plan.num_stages
    peer_of_stage = {a.stage_id: a.worker_id for a in plan.stages}
    reducer = SumReducer(num_stages, recv_timeout) if max_grad_norm is not None else None

    runtimes: list[StageRuntime] = []
    param_maps = []
    grads: dict[str, torch.Tensor | None] = {}
    grads_lock = threading.Lock()
    for a in plan.stages:  # build in this thread: block construction uses the global RNG
        blocks = build_blocks(spec, a.block_start, a.block_end, seed=seed, device=device)
        by_index = {a.block_start + i: b for i, b in enumerate(blocks)}
        links = resolve_ties(groups, plan, a.stage_id, by_index, peer_of_stage)
        params = named_block_params(blocks, a.block_start)
        param_maps.append(params)
        unique = list({id(p): p for p in params.values()}.values())

        def capture(step: int, params=params) -> None:
            if step == 0:
                snap = snapshot_grads(params)
                with grads_lock:
                    grads.update(snap)

        cfg = StageConfig(
            stage_id=a.stage_id,
            num_stages=num_stages,
            num_microbatches=num_microbatches,
            schedule=schedule,
            prev_peer=peer_of_stage.get(a.stage_id - 1),
            next_peer=peer_of_stage.get(a.stage_id + 1),
            recv_timeout=recv_timeout,
        )
        opt = build_optimizer(optimizer, unique, lr, weight_decay)
        runtimes.append(
            StageRuntime(
                cfg,
                blocks,
                spec,
                hub.transport(a.worker_id),
                opt,
                device,
                tie_links=links,
                max_grad_norm=max_grad_norm,
                grad_norm_reducer=reducer,
                scheduler=build_scheduler(opt, lr_schedule, total_steps=len(batches), warmup_steps=warmup_steps),
                on_grads_ready=capture,
            )
        )

    losses: list[float] = []
    errors: list[BaseException] = []

    def run(rt: StageRuntime) -> None:
        try:
            rt.setup()
            if dry_run and batches:
                rt.dry_run(batches[0] if rt.cfg.is_first else None)
            for step, batch in enumerate(batches):
                loss = rt.run_step(step, batch if rt.cfg.is_first else None)
                if loss is not None:
                    losses.append(loss)
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller thread
            errors.append(e)  # record before closing, so the root cause is errors[0]
            hub.close_all(f"stage {rt.cfg.stage_id} failed: {e!r}")
            if reducer is not None:
                reducer.abort()

    threads = [threading.Thread(target=run, args=(rt,), name=f"stage-{rt.cfg.stage_id}") for rt in runtimes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    final: dict[str, torch.Tensor] = {}
    for params in param_maps:
        final.update(snapshot_values(params))
    return TrainResult(losses, grads, final)
