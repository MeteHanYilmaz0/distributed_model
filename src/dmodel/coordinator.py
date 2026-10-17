"""The coordinator: registers workers, plans the partition, deploys stages and drives every step.

Tensors never pass through the coordinator; it only exchanges small control messages.
"""

from __future__ import annotations

import asyncio
import dataclasses
import ipaddress
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from .checkpoint import read_manifest, write_manifest
from .config import RunConfig
from .loading import load_object, runtime_versions, source_hash, version_mismatch
from .partition import EqualParamsPartitioner, ManualPartitioner, PartitionPlan, WorkerInfo
from .spec import block_infos, get_tied_parameters, validate_tied_parameters
from .stage import DRY_RUN_STEP
from .transport import AuthError, FramingError, Message
from .transport.auth import MAX_PENDING_HANDSHAKES, server_handshake
from .transport.stream import read_message, write_message


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False  # a host name other than localhost: assume it resolves on the LAN


def make_run_dir(output_dir: str | Path, name: str) -> Path:
    """Create a fresh results directory "<name>-<YYYYmmdd-HHMMSS>[-N]" that no other run uses."""
    base = Path(output_dir) / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    path, n = base, 1
    while True:
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            n += 1
            path = base.with_name(f"{base.name}-{n}")


class CoordinatorError(RuntimeError):
    """The run was aborted; the message names the worker and the cause."""


@dataclass
class RunResult:
    losses: list[float]  # one per step run here, starting at first_step
    plan: PartitionPlan
    run_dir: Path
    first_step: int = 0  # > 0 when resumed from a checkpoint
    checkpoints: list[Path] = dataclasses.field(default_factory=list)


@dataclass
class _Worker:
    name: str
    writer: asyncio.StreamWriter
    data_addr: tuple[str, int]
    device: str


class Coordinator:
    def __init__(
        self,
        cfg: RunConfig,
        token: bytes,
        *,
        host: str,
        port: int,
        log: Callable[[str], None] = print,
        handshake_timeout: float = 10.0,
        max_pending_handshakes: int = MAX_PENDING_HANDSHAKES,
        resume: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        self._resume = Path(resume) if resume is not None else None
        self._manifest: dict[str, Any] | None = None
        self._token = token
        self._host = host
        self._port = port
        self._log = log
        self._handshake_timeout = handshake_timeout
        self._max_pending = max_pending_handshakes
        self._pending = 0
        self._workers: dict[str, _Worker] = {}
        self._events: asyncio.Queue[tuple[str, Message | None]] = asyncio.Queue()
        self._all_registered = asyncio.Event()
        self._server: asyncio.base_events.Server | None = None
        self._last_seen: dict[str, float] = {}
        self._silent: set[str] = set()
        self._watchdog: asyncio.Task | None = None

    @property
    def expected(self) -> int:
        return self.cfg.cluster.expected_workers

    async def start(self) -> int:
        """Check that the run can be planned, then start accepting workers; returns the bound port.
        A broken configuration raises CoordinatorError here, before any worker joins."""
        self._prepare()
        self._server = await asyncio.start_server(self._on_connect, self._host, self._port)
        port = self._server.sockets[0].getsockname()[1]
        self._watchdog = asyncio.get_running_loop().create_task(self._watch_heartbeats())
        self._log(f"coordinator listening on {self._host}:{port}, waiting for {self.expected} workers")
        return port

    async def _watch_heartbeats(self) -> None:
        """A machine that loses power or network sends no TCP FIN; missing messages reveal it."""
        timeout = self.cfg.cluster.heartbeat_timeout
        loop = asyncio.get_running_loop()
        while True:
            await asyncio.sleep(timeout / 4)
            now = loop.time()
            for name, worker in list(self._workers.items()):
                if name not in self._silent and now - self._last_seen.get(name, now) > timeout:
                    self._silent.add(name)
                    worker.writer.close()  # its reader loop ends and reports the loss

    def _prepare(self) -> None:
        cfg = self.cfg
        try:
            spec = load_object(cfg.model.spec)(cfg.model.config)
            self._infos = block_infos(spec)
            validate_tied_parameters(get_tied_parameters(spec), self._infos)
            load_object(cfg.data.fn)
            names = cfg.partition.worker_order or [f"worker-{i}" for i in range(self.expected)]
            self._partitioner().plan(self._infos, [WorkerInfo(n) for n in names])  # validates the split
            self._hashes = {"model": source_hash(cfg.model.spec), "data": source_hash(cfg.data.fn)}
            if self._resume is not None:
                self._manifest = self._check_resume(read_manifest(self._resume))
        except Exception as e:
            raise CoordinatorError(f"the run cannot start: {type(e).__name__}: {e}") from e

    def _check_resume(self, manifest: dict[str, Any]) -> dict[str, Any]:
        cfg = self.cfg
        if manifest.get("model") != {"spec": cfg.model.spec, "config": cfg.model.config}:
            raise ValueError(f"{self._resume} was saved for a different model (model.spec / model.config)")
        if manifest.get("num_blocks") != len(self._infos):
            raise ValueError(f"{self._resume} has {manifest.get('num_blocks')} blocks, the model has {len(self._infos)}")
        done = manifest["completed_steps"]
        if done >= cfg.run.steps:
            raise ValueError(f"{self._resume} already completed {done} steps; raise run.steps to train further")
        return manifest

    def _resume_order(self, names: list[str]) -> list[str]:
        """Resuming on the same machines: give every worker the stage it had when the checkpoint
        was saved, whatever order they joined in, since each one saved its blocks on its own disk."""
        saved = [row[1] for row in sorted(self._manifest["plan"])]
        return saved if sorted(saved) == sorted(names) else names

    def _partitioner(self) -> EqualParamsPartitioner | ManualPartitioner:
        p = self.cfg.partition
        return ManualPartitioner(p.boundaries) if p.strategy == "manual" else EqualParamsPartitioner()

    async def close(self) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
        if self._server is not None:
            self._server.close()
        for w in self._workers.values():
            w.writer.close()

    # --- registration -----------------------------------------------------------------------

    async def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._pending >= self._max_pending:  # too many strangers at once: refuse, keep serving workers
            writer.close()
            return
        name = None
        try:
            self._pending += 1
            try:
                await server_handshake(reader, writer, self._token, self._handshake_timeout)
                msg = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), self._handshake_timeout)
            finally:
                self._pending -= 1
            problem = self._registration_problem(msg.header)
            if problem is not None:
                self._log(f"rejected a worker: {problem}")
                await write_message(writer, Message({"type": "reject", "reason": problem}))
                return
            name = msg.header["name"]
            host, port = msg.header["data_addr"]
            device = str(msg.header.get("device", "?"))
            self._workers[name] = _Worker(name, writer, (host, port), device)
            self._last_seen[name] = asyncio.get_running_loop().time()
            interval = self.cfg.cluster.heartbeat_timeout / 4
            await write_message(writer, Message({"type": "welcome", "heartbeat_interval": interval}))
            self._log(f"worker {name} registered ({len(self._workers)}/{self.expected}), data {host}:{port}, {device}")
            if len(self._workers) == self.expected:
                self._all_registered.set()
            while True:
                msg = await read_message(reader, max_payload_bytes=0)
                self._last_seen[name] = asyncio.get_running_loop().time()
                if msg.header.get("type") != "heartbeat":
                    await self._events.put((name, msg))
        except AuthError:
            self._log("rejected a connection with a wrong token")
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError, FramingError):
            pass
        finally:
            if name is not None:
                if self._all_registered.is_set():
                    await self._events.put((name, None))  # None = disconnected
                else:
                    # Gone while we were still waiting for the others: free its name and its slot.
                    del self._workers[name]
                    self._last_seen.pop(name, None)
                    why = "stopped responding" if name in self._silent else "left"
                    self._silent.discard(name)
                    self._log(f"worker {name} {why} before the run started")
            writer.close()

    def _registration_problem(self, h: dict[str, Any]) -> str | None:
        if h.get("type") != "register":
            return "expected a register message"
        name = h.get("name")
        if not isinstance(name, str) or not name:
            return "the worker name must be a non-empty string"
        if name in self._workers:
            return f"a worker named {name!r} is already registered; give every worker a unique --name"
        if len(self._workers) >= self.expected:
            return f"the run already has its {self.expected} workers"
        order = self.cfg.partition.worker_order
        if order is not None and name not in order:
            return f"worker {name!r} is not listed in partition.worker_order"
        addr = h.get("data_addr")
        if not (isinstance(addr, list) and len(addr) == 2 and isinstance(addr[0], str) and type(addr[1]) is int):
            return "data_addr must be [host, port]"
        mismatch = version_mismatch(runtime_versions(), h.get("versions"))
        if mismatch is not None:
            return f"incompatible versions ({mismatch})"
        return None

    # --- the run ----------------------------------------------------------------------------

    async def run(self) -> RunResult:
        try:
            return await self._run()
        except CoordinatorError:
            raise
        except Exception as e:
            await self.abort(f"coordinator failed: {type(e).__name__}: {e}")

    async def abort(self, reason: str) -> NoReturn:
        """Tell every worker to stop, then raise CoordinatorError(reason)."""
        self._log(f"aborting: {reason}")
        await self._broadcast({"type": "abort", "reason": reason})
        raise CoordinatorError(reason)

    async def _run(self) -> RunResult:
        cfg = self.cfg
        await self._all_registered.wait()
        local = sorted(n for n, w in self._workers.items() if _is_loopback(w.data_addr[0]))
        if local and len(local) < len(self._workers):
            await self.abort(
                f"workers {', '.join(local)} advertise a loopback address that the other machines cannot reach; "
                "start them with --advertise <their LAN address> or connect them to the coordinator's LAN address"
            )
        names = list(cfg.partition.worker_order or self._workers)
        if cfg.partition.worker_order is None and self._manifest is not None:
            names = self._resume_order(names)
        plan = self._partitioner().plan(self._infos, [WorkerInfo(n) for n in names])
        run_dir = make_run_dir(cfg.run.output_dir, cfg.run.name)
        (run_dir / "plan.json").write_text(json.dumps([dataclasses.asdict(a) for a in plan.stages], indent=2))

        peers = {str(a.stage_id): [a.worker_id, *self._workers[a.worker_id].data_addr] for a in plan.stages}
        rows = [[a.stage_id, a.worker_id, a.block_start, a.block_end] for a in plan.stages]
        for a in plan.stages:
            self._log(f"stage {a.stage_id}: blocks [{a.block_start}, {a.block_end}) -> worker {a.worker_id}")
            await self._send(
                a.worker_id,
                {
                    "type": "assign",
                    "config": cfg.to_dict(),
                    "stage": {"id": a.stage_id, "num_stages": plan.num_stages, "start": a.block_start, "end": a.block_end},
                    "plan": rows,
                    "peers": peers,
                    "hashes": self._hashes,
                },
            )
        await self._wait_all("ready", "setting up")
        await self._broadcast({"type": "dry_run"})
        replies = await self._collect(DRY_RUN_STEP, "dry_run_done", "running the dry run", plan.num_stages)
        for name in names:
            peak = replies[name].get("peak_memory_bytes")
            if peak is not None:
                self._log(f"dry run: worker {name} peaked at {peak / 2**20:.0f} MiB of CUDA memory")
        self._log("dry run passed")
        first_step = 0
        if self._manifest is not None:
            first_step = await self._load_checkpoint(plan.num_stages)

        losses: list[float] = []
        checkpoints: list[Path] = []
        every = cfg.checkpoint.every_steps
        with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as metrics:
            for step in range(first_step, cfg.run.steps):
                start = time.monotonic()
                await self._broadcast({"type": "step", "step": step})
                replies = await self._collect(step, "step_done", f"running step {step}", plan.num_stages)
                loss = next((float(h["loss"]) for h in replies.values() if h.get("loss") is not None), None)
                if loss is None:
                    await self.abort(f"no loss reported for step {step}")
                elapsed = time.monotonic() - start
                losses.append(loss)
                metrics.write(json.dumps({"step": step, "loss": loss, "step_time_s": round(elapsed, 6)}) + "\n")
                metrics.flush()
                self._log(f"step {step + 1}/{cfg.run.steps}  loss {loss:.4f}  ({elapsed:.2f} s)")
                if every and ((step + 1) % every == 0 or step + 1 == cfg.run.steps):
                    checkpoints.append(await self._save_checkpoint(step + 1, run_dir, rows, plan.num_stages))
        await self._broadcast({"type": "shutdown"})
        self._log(f"done, results in {run_dir}")
        return RunResult(losses, plan, run_dir, first_step, checkpoints)

    async def _save_checkpoint(self, completed: int, run_dir: Path, rows: list[list[Any]], num_stages: int) -> Path:
        directory = Path(self.cfg.checkpoint.dir) / run_dir.name / f"step_{completed:06d}"
        step = completed - 1
        # Forward slashes: a Linux worker would read a Windows path as a single folder name.
        await self._broadcast({"type": "save", "step": step, "dir": directory.as_posix()})
        replies = await self._collect(step, "saved", f"saving the checkpoint after step {step}", num_stages)
        scheduler = next((h["scheduler"] for h in replies.values() if h.get("scheduler") is not None), None)
        write_manifest(  # last: only now is the directory a complete checkpoint
            directory,
            {
                "completed_steps": completed,
                "num_blocks": len(self._infos),
                "plan": rows,
                "model": {"spec": self.cfg.model.spec, "config": self.cfg.model.config},
                "scheduler": scheduler,
                "files": {name: h["files"] for name, h in replies.items()},
            },
        )
        self._log(f"checkpoint saved: {directory}")
        return directory

    async def _load_checkpoint(self, num_stages: int) -> int:
        manifest = self._manifest
        done = manifest["completed_steps"]
        await self._broadcast(
            {
                "type": "load",
                "step": done - 1,
                "dir": self._resume.as_posix(),
                "completed_steps": done,
                "plan": manifest["plan"],
                "scheduler": manifest["scheduler"],
            }
        )
        await self._collect(done - 1, "loaded", f"loading {self._resume}", num_stages)
        self._log(f"resumed from {self._resume} after {done} completed steps")
        return done

    async def _next_event(self, phase: str) -> tuple[str, Message]:
        name, msg = await self._events.get()
        if msg is None:
            if name in self._silent:
                timeout = self.cfg.cluster.heartbeat_timeout
                await self.abort(f"worker {name} stopped responding (nothing heard for {timeout:.0f} s) while {phase}")
            await self.abort(f"worker {name} disconnected while {phase}")
        if msg.header.get("type") == "error":
            self._log(f"worker {name} traceback:\n{msg.header.get('traceback', '')}")
            await self.abort(f"worker {name} failed while {phase}: {msg.header.get('message')}")
        return name, msg

    async def _wait_all(self, kind: str, phase: str) -> None:
        pending = set(self._workers)
        while pending:
            name, msg = await self._next_event(phase)
            if msg.header.get("type") != kind:
                await self.abort(f"unexpected {msg.header.get('type')!r} from worker {name} while {phase}")
            pending.discard(name)

    async def _collect(self, step: int, done: str, phase: str, num_stages: int) -> dict[str, dict[str, Any]]:
        """Wait until every worker reports `done` for this step, serving gradient-norm sums meanwhile.
        Returns each worker's report."""
        pending = set(self._workers)
        replies: dict[str, dict[str, Any]] = {}
        norms: dict[str, float] = {}
        while pending:
            name, msg = await self._next_event(phase)
            kind = msg.header.get("type")
            if kind == done and msg.header.get("step") == step:
                pending.discard(name)
                replies[name] = msg.header
            elif kind == "norm" and msg.header.get("step") == step:
                norms[name] = float(msg.header["value"])
                if len(norms) == num_stages:
                    total = math.fsum(norms.values())  # exact, so independent of arrival order
                    await self._broadcast({"type": "norm_total", "step": step, "total": total})
                    norms = {}
            else:
                await self.abort(f"unexpected {kind!r} from worker {name} while {phase}")
        return replies

    async def _send(self, name: str, header: dict[str, Any]) -> None:
        await write_message(self._workers[name].writer, Message(header))

    async def _broadcast(self, header: dict[str, Any]) -> None:
        for name in list(self._workers):
            try:
                await self._send(name, header)
            except (ConnectionError, RuntimeError):
                pass  # its disconnect event reports the failure
