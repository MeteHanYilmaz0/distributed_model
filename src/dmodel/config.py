"""Run configuration: a TOML file read by the coordinator and sent to every worker."""

from __future__ import annotations

import dataclasses
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .schedule import SCHEDULES


class ConfigError(ValueError):
    """The run configuration is invalid; the message says which key and why."""


@dataclass(frozen=True)
class RunSection:
    name: str
    steps: int
    seed: int = 0
    output_dir: str = "runs"


@dataclass(frozen=True)
class ModelSection:
    spec: str
    config: dict = field(default_factory=dict)


@dataclass(frozen=True)
class DataSection:
    fn: str


@dataclass(frozen=True)
class TrainingSection:
    global_batch: int
    micro_batches: int
    lr: float
    schedule: str = "1f1b"
    optimizer: str = "adamw"
    weight_decay: float = 0.0
    max_grad_norm: float | None = None
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    recv_timeout: float = 60.0


@dataclass(frozen=True)
class PartitionSection:
    strategy: str = "equal_params"
    boundaries: list | None = None
    worker_order: list | None = None


@dataclass(frozen=True)
class ClusterSection:
    expected_workers: int
    coordinator: str = "127.0.0.1:29500"
    token_env: str = "DMODEL_TOKEN"
    heartbeat_timeout: float = 10.0  # seconds without any message before a worker counts as lost


@dataclass(frozen=True)
class CheckpointSection:
    every_steps: int = 0  # 0 = never; otherwise every N steps and after the last step
    dir: str = "checkpoints"


@dataclass(frozen=True)
class RunConfig:
    run: RunSection
    model: ModelSection
    data: DataSection
    training: TrainingSection
    cluster: ClusterSection
    partition: PartitionSection = field(default_factory=PartitionSection)
    checkpoint: CheckpointSection = field(default_factory=CheckpointSection)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> RunConfig:
        return parse_config(data)


_SECTIONS = {
    "run": RunSection,
    "model": ModelSection,
    "data": DataSection,
    "training": TrainingSection,
    "cluster": ClusterSection,
    "partition": PartitionSection,
    "checkpoint": CheckpointSection,
}
_OPTIONAL_SECTIONS = {"partition", "checkpoint"}


def _check_type(where: str, value: Any, annotation: str) -> Any:
    optional = annotation.endswith("| None")
    base = annotation.removesuffix("| None").strip()
    if value is None and optional:
        return None
    ok = {
        "str": isinstance(value, str),
        "int": type(value) is int,
        "float": type(value) in (int, float),
        "dict": isinstance(value, dict),
        "list": isinstance(value, list),
    }[base]
    if not ok:
        raise ConfigError(f"{where} must be {base}, got {type(value).__name__} {value!r}")
    if base == "float":
        if not math.isfinite(value):
            raise ConfigError(f"{where} must be a finite number, got {value!r}")
        return float(value)
    return value


def _build_section(name: str, cls: type, table: Any) -> Any:
    if not isinstance(table, dict):
        raise ConfigError(f"[{name}] must be a table")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(table) - set(fields))
    if unknown:
        raise ConfigError(f"[{name}] has unknown keys {unknown}; allowed: {sorted(fields)}")
    values = {}
    for key, f in fields.items():
        if key in table:
            values[key] = _check_type(f"{name}.{key}", table[key], str(f.type))
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{name}.{key} is required")
    return cls(**values)


def parse_host_port(text: str) -> tuple[str, int]:
    host, sep, port = text.rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 <= int(port) <= 65535:
        raise ConfigError(f"expected host:port, got {text!r}")
    return host, int(port)


def _validate(cfg: RunConfig) -> None:
    t = cfg.training
    if cfg.run.steps < 1:
        raise ConfigError("run.steps must be >= 1")
    if t.global_batch < 1 or t.micro_batches < 1:
        raise ConfigError("training.global_batch and training.micro_batches must be >= 1")
    if t.global_batch % t.micro_batches:
        raise ConfigError(
            f"training.global_batch ({t.global_batch}) must be divisible by training.micro_batches ({t.micro_batches})"
        )
    if t.schedule not in SCHEDULES:
        raise ConfigError(f"training.schedule must be one of {sorted(SCHEDULES)}, got {t.schedule!r}")
    if t.optimizer not in ("adamw", "sgd"):
        raise ConfigError(f"training.optimizer must be 'adamw' or 'sgd', got {t.optimizer!r}")
    if t.lr_schedule not in ("constant", "cosine"):
        raise ConfigError(f"training.lr_schedule must be 'constant' or 'cosine', got {t.lr_schedule!r}")
    if t.lr <= 0 or t.recv_timeout <= 0 or t.warmup_steps < 0 or t.weight_decay < 0:
        raise ConfigError("training.lr and training.recv_timeout must be > 0; warmup_steps and weight_decay >= 0")
    if t.max_grad_norm is not None and t.max_grad_norm <= 0:
        raise ConfigError("training.max_grad_norm must be > 0")
    p = cfg.partition
    if p.strategy not in ("equal_params", "manual"):
        raise ConfigError(f"partition.strategy must be 'equal_params' or 'manual', got {p.strategy!r}")
    if p.strategy == "manual" and p.boundaries is None:
        raise ConfigError("partition.strategy = 'manual' needs partition.boundaries")
    if p.strategy != "manual" and p.boundaries is not None:
        raise ConfigError("partition.boundaries only apply to partition.strategy = 'manual'")
    if p.boundaries is not None and not all(type(b) is int for b in p.boundaries):
        raise ConfigError("partition.boundaries must be a list of integers")
    if p.worker_order is not None and not all(isinstance(w, str) for w in p.worker_order):
        raise ConfigError("partition.worker_order must be a list of worker names")
    if cfg.cluster.expected_workers < 1:
        raise ConfigError("cluster.expected_workers must be >= 1")
    if p.worker_order is not None and len(p.worker_order) != cfg.cluster.expected_workers:
        raise ConfigError("partition.worker_order must name exactly cluster.expected_workers workers")
    if p.worker_order is not None and len(set(p.worker_order)) != len(p.worker_order):
        raise ConfigError("partition.worker_order names a worker more than once")
    if cfg.cluster.heartbeat_timeout <= 0:
        raise ConfigError("cluster.heartbeat_timeout must be > 0")
    if cfg.checkpoint.every_steps < 0:
        raise ConfigError("checkpoint.every_steps must be >= 0 (0 disables checkpoints)")
    parse_host_port(cfg.cluster.coordinator)
    for path_key, value in (("model.spec", cfg.model.spec), ("data.fn", cfg.data.fn)):
        if value.count(":") != 1:
            raise ConfigError(f"{path_key} must look like 'package.module:attribute', got {value!r}")


def parse_config(data: dict[str, Any]) -> RunConfig:
    unknown = sorted(set(data) - set(_SECTIONS))
    if unknown:
        raise ConfigError(f"unknown sections {unknown}; allowed: {sorted(_SECTIONS)}")
    sections = {}
    for name, cls in _SECTIONS.items():
        if name in data:
            sections[name] = _build_section(name, cls, data[name])
        elif name not in _OPTIONAL_SECTIONS:
            raise ConfigError(f"section [{name}] is required")
    cfg = RunConfig(**sections)
    _validate(cfg)
    return cfg


def load_config(path: str | Path) -> RunConfig:
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"config file {str(path)!r} not found") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    return parse_config(data)
