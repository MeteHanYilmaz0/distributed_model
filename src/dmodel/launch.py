"""Run a whole training job on one computer: the coordinator in this process, each worker in its
own subprocess, talking over 127.0.0.1 with exactly the code path used on a real LAN."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import os
import secrets
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .config import ConfigError, RunConfig
from .coordinator import Coordinator, RunResult


def launch_local(
    cfg: RunConfig,
    *,
    workers: int | None = None,
    device: str = "cpu",
    threads: int | None = None,
    log: Callable[[str], None] = print,
    on_workers_started: Callable[[list[subprocess.Popen]], None] | None = None,
    resume: str | Path | None = None,
) -> RunResult:
    if cfg.partition.worker_order is not None:
        raise ConfigError("partition.worker_order cannot be used with launch-local (worker names are generated)")
    n = cfg.cluster.expected_workers if workers is None else workers
    if n < 1:
        raise ConfigError(f"the number of workers must be >= 1, got {n}")
    cfg = dataclasses.replace(cfg, cluster=dataclasses.replace(cfg.cluster, expected_workers=n))
    return asyncio.run(_launch(cfg, n, device, threads, log, on_workers_started, resume))


async def _launch(
    cfg: RunConfig,
    n: int,
    device: str,
    threads: int | None,
    log: Callable[[str], None],
    on_workers_started: Callable[[list[subprocess.Popen]], None] | None,
    resume: str | Path | None,
) -> RunResult:
    token = secrets.token_hex(16)
    coordinator = Coordinator(cfg, token.encode(), host="127.0.0.1", port=0, log=log, resume=resume)
    port = await coordinator.start()
    env = {**os.environ, cfg.cluster.token_env: token}
    command = [
        sys.executable, "-m", "dmodel", "worker",
        "--coordinator", f"127.0.0.1:{port}",
        "--listen", "127.0.0.1:0",
        "--device", device,
        "--token-env", cfg.cluster.token_env,
    ]
    if threads:
        command += ["--threads", str(threads)]
    procs: list[subprocess.Popen] = []
    try:
        for i in range(n):
            procs.append(subprocess.Popen([*command, "--name", f"local-{i}"], env=env))
        if on_workers_started is not None:
            on_workers_started(procs)
        run = asyncio.create_task(coordinator.run())
        while True:
            done, _ = await asyncio.wait({run}, timeout=0.5)
            if done:
                return run.result()
            # A worker that dies before registering would otherwise leave the coordinator waiting.
            for i, p in enumerate(procs):
                code = p.poll()
                if code is not None and code != 0:
                    run.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await run
                    await coordinator.abort(f"worker local-{i} exited with code {code}")
    finally:
        await coordinator.close()
        await asyncio.to_thread(_reap, procs, 20.0, log)


def _reap(procs: list[subprocess.Popen], timeout: float, log: Callable[[str], None]) -> None:
    deadline = time.monotonic() + timeout
    for i, p in enumerate(procs):
        try:
            p.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            log(f"worker local-{i} did not exit within {timeout:.0f} s; killed it")
