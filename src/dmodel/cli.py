"""The dmodel command line: coordinator, worker and launch-local."""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import sys

from .config import ConfigError, RunConfig, load_config, parse_host_port
from .coordinator import Coordinator, CoordinatorError, RunResult
from .launch import launch_local
from .worker import WorkerAborted, WorkerError, WorkerOptions, run_worker


def _make_working_directory_importable() -> None:
    # `python -m dmodel` puts the working directory on sys.path, the installed `dmodel` command
    # does not; user code such as "mymodel:spec" must import the same way in both.
    cwd = os.getcwd()
    if not any(os.path.abspath(p or ".") == cwd for p in sys.path):
        sys.path.insert(0, cwd)


def _token(env_name: str) -> bytes:
    value = os.environ.get(env_name, "")
    if not value:
        raise ConfigError(
            f"environment variable {env_name} is not set; every machine of a run must set it to the same secret"
        )
    return value.encode()


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dmodel", description="Pipeline-parallel training on a few machines.")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("coordinator", help="run the coordinator of a training run")
    c.add_argument("--config", required=True, help="run configuration (TOML)")
    c.add_argument("--bind", help="host:port to listen on (default: cluster.coordinator)")
    c.add_argument("--resume", help="continue from this checkpoint directory (one containing manifest.json)")

    w = sub.add_parser("worker", help="run a worker that joins a coordinator")
    w.add_argument("--coordinator", required=True, help="coordinator host:port")
    w.add_argument("--name", default=socket.gethostname(), help="unique worker name (default: host name)")
    w.add_argument("--listen", default="0.0.0.0:0", help="host:port for incoming tensors (default: any free port)")
    w.add_argument("--advertise", help="address other workers use to reach this one")
    w.add_argument("--device", default="cpu", help="cpu or cuda:N")
    w.add_argument("--threads", type=int, help="PyTorch CPU threads")
    w.add_argument("--token-env", default="DMODEL_TOKEN", help="environment variable holding the shared token")
    w.add_argument("--connect-timeout", type=float, default=30.0, help="seconds to keep retrying the coordinator")

    l = sub.add_parser("launch-local", help="coordinator + N worker processes on this computer")
    l.add_argument("--config", required=True, help="run configuration (TOML)")
    l.add_argument("--workers", type=int, help="number of workers (default: cluster.expected_workers)")
    l.add_argument("--device", default="cpu", help="device for every worker")
    l.add_argument("--threads", type=int, help="PyTorch CPU threads per worker")
    l.add_argument("--resume", help="continue from this checkpoint directory (one containing manifest.json)")
    return p


def _summary(result: RunResult) -> None:
    steps = result.first_step + len(result.losses)
    print(f"final loss {result.losses[-1]:.4f} after {steps} steps; results in {result.run_dir}")


def _run_coordinator(cfg: RunConfig, bind: str | None, resume: str | None) -> RunResult:
    host, port = parse_host_port(bind or cfg.cluster.coordinator)
    token = _token(cfg.cluster.token_env)

    async def main() -> RunResult:
        coordinator = Coordinator(cfg, token, host=host, port=port, resume=resume)
        await coordinator.start()
        try:
            return await coordinator.run()
        finally:
            await coordinator.close()

    return asyncio.run(main())


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    _make_working_directory_importable()
    try:
        if args.command == "coordinator":
            _summary(_run_coordinator(load_config(args.config), args.bind, args.resume))
        elif args.command == "launch-local":
            cfg = load_config(args.config)
            _summary(
                launch_local(cfg, workers=args.workers, device=args.device, threads=args.threads, resume=args.resume)
            )
        else:
            run_worker(
                WorkerOptions(
                    coordinator=parse_host_port(args.coordinator),
                    token=_token(args.token_env),
                    name=args.name,
                    listen=parse_host_port(args.listen),
                    advertise=args.advertise,
                    device=args.device,
                    threads=args.threads,
                    connect_timeout=args.connect_timeout,
                )
            )
        return 0
    except (ConfigError, CoordinatorError, WorkerError, WorkerAborted, OSError) as e:  # OSError: port in use, bad host
        print(f"dmodel: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("dmodel: interrupted", file=sys.stderr)
        return 130
