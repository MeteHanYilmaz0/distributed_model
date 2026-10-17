"""A worker process: registers with the coordinator, builds its stage, and trains it."""

from __future__ import annotations

import traceback
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .checkpoint import load_stage, save_stage
from .config import RunConfig
from .control import ControlClient
from .loading import load_object, runtime_versions, source_hash
from .optim import build_optimizer, build_scheduler
from .partition import PartitionPlan, StageAssignment
from .spec import build_blocks, get_tied_parameters
from .stage import DRY_RUN_STEP, StageConfig, StageRuntime
from .ties import resolve_ties
from .transport import IOThread, MailboxClosed, TcpTransport


class WorkerError(RuntimeError):
    """This worker cannot take part in the run (rejected, mismatched code, setup failure)."""


class WorkerAborted(RuntimeError):
    """The run was stopped by the coordinator, usually because another worker failed."""


@dataclass(frozen=True)
class WorkerOptions:
    coordinator: tuple[str, int]
    token: bytes
    name: str
    listen: tuple[str, int] = ("0.0.0.0", 0)
    advertise: str | None = None  # address peers use to reach us; default: our side of the coordinator link
    device: str = "cpu"
    threads: int | None = None
    connect_timeout: float = 30.0


def run_worker(opts: WorkerOptions, log: Callable[[str], None] = print) -> None:
    """Take part in one run until the coordinator says shutdown. Raises WorkerError,
    WorkerAborted, or the exception that broke the stage (after reporting it)."""
    if opts.threads:
        torch.set_num_threads(opts.threads)
    if torch.device(opts.device).type == "cuda":
        # Autograd runs CUDA backward ops on a thread of its own. When the first op there is a
        # cuBLAS call (a stage whose backward starts at a Linear layer), PyTorch warns that the
        # thread has no current CUDA context and then sets the primary context itself. Harmless.
        warnings.filterwarnings("ignore", message="Attempting to run cuBLAS, but there was no current CUDA context")
    # The first CUDA query initialises the driver while holding the GIL (about 1 s on a machine with
    # an NVIDIA driver), which would starve the heartbeat thread. PyTorch's optimizer step makes
    # that query even on CPU, so pay for it here, before the coordinator starts listening for
    # heartbeats; a CUDA worker also creates its context now.
    if torch.cuda.is_available() and torch.device(opts.device).type == "cuda":
        torch.zeros((), device=opts.device)
    io = IOThread()
    transport = TcpTransport(io, opts.token)
    control = ControlClient(io, opts.token)
    control.on_abort(transport.mailbox.close)  # wakes a stage waiting for data
    try:
        port = transport.listen(*opts.listen)
        control.connect(*opts.coordinator, timeout=opts.connect_timeout)
        control.send(
            {
                "type": "register",
                "name": opts.name,
                "data_addr": [opts.advertise or control.local_host, port],
                "device": opts.device,
                "versions": runtime_versions(),
            }
        )
        reply = control.recv(timeout=opts.connect_timeout)
        _raise_if_stopped(reply.header)
        control.start_heartbeat(float(reply.header["heartbeat_interval"]))
        log(f"[{opts.name}] registered, waiting for the other workers")
        assign = control.recv()
        _raise_if_stopped(assign.header)
        try:
            job = _setup(assign.header, transport, control, opts)
            control.send({"type": "ready"})
            log(f"[{opts.name}] stage {job.stage.cfg.stage_id} ready")
            _train(job, control)
        except (WorkerAborted, WorkerError) as e:
            if isinstance(e, WorkerError):
                _report(control, e)
            raise
        except Exception as e:
            if control.abort_reason is not None:
                raise WorkerAborted(control.abort_reason) from e
            _report(control, e)
            raise
    finally:
        transport.close()
        control.close()
        io.stop()


def _raise_if_stopped(header: dict[str, Any]) -> None:
    kind = header.get("type")
    if kind == "reject":
        raise WorkerError(f"the coordinator rejected this worker: {header.get('reason')}")
    if kind == "abort":
        raise WorkerAborted(str(header.get("reason")))


def _report(control: ControlClient, exc: BaseException) -> None:
    try:
        control.send({"type": "error", "message": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
    except Exception:  # noqa: BLE001 - the coordinator may already be gone
        pass


def _check_hash(key: str, path: str, expected: str) -> None:
    if source_hash(path) != expected:
        raise WorkerError(
            f"{key} {path!r} differs from the coordinator's copy (source hash mismatch); "
            "every machine needs the same version of the code"
        )


@dataclass
class _Job:
    stage: StageRuntime
    block_start: int
    total_steps: int
    make_batches: Callable[[], Iterator] | None  # stage 0 only; a fresh iterator from the first batch


def _setup(header: dict[str, Any], transport: TcpTransport, control: ControlClient, opts: WorkerOptions) -> _Job:
    cfg = RunConfig.from_dict(header["config"])
    t = cfg.training
    stage_id = header["stage"]["id"]
    num_stages = header["stage"]["num_stages"]
    start, end = header["stage"]["start"], header["stage"]["end"]
    plan = PartitionPlan(tuple(StageAssignment(*row) for row in header["plan"]))
    peers = {int(s): (name, host, port) for s, (name, host, port) in header["peers"].items()}
    peer_of_stage = {s: name for s, (name, _, _) in peers.items()}

    _check_hash("model.spec", cfg.model.spec, header["hashes"]["model"])
    spec = load_object(cfg.model.spec)(cfg.model.config)
    make_batches = None
    if stage_id == 0:
        _check_hash("data.fn", cfg.data.fn, header["hashes"]["data"])
        data_fn = load_object(cfg.data.fn)

        def make_batches() -> Iterator:
            return iter(data_fn(cfg.model.config, cfg.run.seed, t.global_batch))

    blocks = build_blocks(spec, start, end, seed=cfg.run.seed, device=opts.device)
    by_index = {start + i: b for i, b in enumerate(blocks)}
    links = resolve_ties(get_tied_parameters(spec), plan, stage_id, by_index, peer_of_stage)
    needed = {s for s in (stage_id - 1, stage_id + 1) if 0 <= s < num_stages}
    needed |= {s for link in links for s in link.peers}
    for s in sorted(needed):
        name, host, port = peers[s]
        transport.connect(name, host, port, timeout=opts.connect_timeout)

    params = list({id(p): p for b in blocks for p in b.parameters()}.values())
    optimizer = build_optimizer(t.optimizer, params, t.lr, t.weight_decay)
    reducer = None
    if t.max_grad_norm is not None:

        def reducer(step: int, value: float) -> float:
            return control.reduce_norm(step, value, timeout=t.recv_timeout)

    stage = StageRuntime(
        StageConfig(
            stage_id=stage_id,
            num_stages=num_stages,
            num_microbatches=t.micro_batches,
            schedule=t.schedule,
            prev_peer=peer_of_stage.get(stage_id - 1),
            next_peer=peer_of_stage.get(stage_id + 1),
            recv_timeout=t.recv_timeout,
        ),
        blocks,
        spec,
        transport,
        optimizer,
        opts.device,
        tie_links=links,
        max_grad_norm=t.max_grad_norm,
        grad_norm_reducer=reducer,
        scheduler=build_scheduler(optimizer, t.lr_schedule, total_steps=cfg.run.steps, warmup_steps=t.warmup_steps),
    )
    stage.setup()
    return _Job(stage, start, cfg.run.steps, make_batches)


def _train(job: _Job, control: ControlClient) -> None:
    stage = job.stage
    batches = job.make_batches() if job.make_batches is not None else None
    while True:
        msg = control.recv()
        kind = msg.header.get("type")
        try:
            if kind == "dry_run":
                _dry_run(stage, job.make_batches, control)
            elif kind == "load":
                _load(job, msg.header, batches, control)
            elif kind == "step":
                step = msg.header["step"]
                batch = None
                if batches is not None:
                    batch = next(batches, None)
                    if batch is None:
                        raise WorkerError(f"data.fn produced only {step} batches but run.steps = {job.total_steps}")
                loss = stage.run_step(step, batch)
                control.send({"type": "step_done", "step": step, "loss": loss})
            elif kind == "save":
                files = save_stage(Path(msg.header["dir"]), stage, job.block_start)
                scheduler = stage.scheduler.state_dict() if stage.scheduler is not None and stage.cfg.is_first else None
                control.send({"type": "saved", "step": msg.header["step"], "files": files, "scheduler": scheduler})
            elif kind == "shutdown":
                return
            elif kind == "abort":
                raise WorkerAborted(str(msg.header.get("reason")))
            else:
                raise WorkerError(f"unexpected message {kind!r} from the coordinator")
        except MailboxClosed:
            if control.abort_reason is not None:
                raise WorkerAborted(control.abort_reason) from None
            raise


def _load(job: _Job, header: dict[str, Any], batches: Iterator | None, control: ControlClient) -> None:
    """Continue from a checkpoint: weights, optimizer, LR schedule, data position, and the RNG
    when this stage owns the same blocks as when it was saved."""
    stage = job.stage
    done = header["completed_steps"]
    old = {row[0]: row for row in header["plan"]}
    end = job.block_start + len(stage.blocks)
    same_blocks = len(old) == stage.cfg.num_stages and old.get(stage.cfg.stage_id, [None] * 4)[2:4] == [
        job.block_start,
        end,
    ]
    load_stage(Path(header["dir"]), stage, job.block_start, restore_rng=same_blocks)
    if stage.scheduler is not None and header.get("scheduler") is not None:
        stage.scheduler.load_state_dict(header["scheduler"])
        for group, lr in zip(stage.optimizer.param_groups, stage.scheduler.get_last_lr()):
            group["lr"] = lr
    if batches is not None:
        for consumed in range(done):  # the data stream continues where the checkpoint left it
            if next(batches, None) is None:
                raise WorkerError(f"data.fn produced only {consumed} batches but the checkpoint used {done}")
    control.send({"type": "loaded", "step": header["step"]})


def _dry_run(stage: StageRuntime, make_batches: Callable[[], Iterator] | None, control: ControlClient) -> None:
    batch = None
    if make_batches is not None:
        batch = next(make_batches(), None)  # a fresh iterator: training still starts with the first batch
        if batch is None:
            raise WorkerError("data.fn produced no batches")
    try:
        peak = stage.dry_run(batch)
    except torch.cuda.OutOfMemoryError as e:  # torch.OutOfMemoryError only exists from torch 2.4
        raise WorkerError(
            f"stage {stage.cfg.stage_id} ran out of memory during the dry run ({e}); try fewer micro-batches, "
            "a smaller global batch, or moving blocks to workers with more memory"
        ) from e
    control.send({"type": "dry_run_done", "step": DRY_RUN_STEP, "peak_memory_bytes": peak})
