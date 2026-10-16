# Pipeline Motoru — Aşama C1 (Sağlamlık: Checkpoint, Deneme Adımı, Kalp Atışı) Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Dağıtık eğitimi uzun işler için güvenilir kılmak: checkpoint alıp kaldığı yerden (gerekirse farklı sayıda worker'la) devam etmek, eğitim öncesi deneme adımıyla bellek yetersizliğini erkenden yakalamak, kalp atışıyla kaybolan makineyi fark etmek, ve Aşama B gözden geçirmesinden ertelenen küçük sorunları kapatmak.

**Architecture:** Checkpoint'ler blok bazlıdır (`checkpoint.py`, safetensors + JSON, pickle yok): her worker kendi bloklarını, optimizer durumunu (parametre adına göre) ve RNG'sini yazar; koordinatör `manifest.json`'u en son ve atomik yazar. Devam ederken her worker sahip olduğu blokları, hangi plan kaydetmiş olursa olsun yükler. Deneme adımı (`StageRuntime.dry_run`) öğrenme oranı 0 ile tam bir adım atar ve bütün yan etkileri geri alır. Kalp atışlarını worker'ın IO thread'i gönderir; koordinatördeki bekçi görevi sessiz kalan worker'ı yakalar.

**Tech Stack:** Python ≥ 3.11, PyTorch, safetensors, asyncio, pytest, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-10-13-pipeline-engine-design.md` (§4.7 DRY_RUN, §4.9 Checkpoint, §6 Hata durumları, §12)

**Kapsam notu:** Spec'in Aşama C'si ikiye bölündü. **C1 (bu plan):** checkpoint/devam, deneme adımı, kalp atışı, Aşama B'den ertelenen küçük bulgular. **C2 (sonraki plan):** ayrıntılı olay kaydı, makineler arası saat hizalama, Chrome Trace/Perfetto çıktısı, Docker'da `tc netem` ile ağ koşulu taklidi (§4.10, §8 katman 5).

## Global Constraints

- Python `>=3.11`; çalışma bağımlılıkları `torch>=2.3`, `numpy>=1.26`, `safetensors>=0.4` (Task 7'de eklenir).
- Dosyalarda ve ağda **pickle yok**: checkpoint'ler safetensors + JSON, mesajlar `framing.py` biçimi.
- Kimlik doğrulamadan önceki mesajlar yüksüzdür ve başlıkları en fazla 4096 bayttır; aynı anda en fazla 32 doğrulanmamış bağlantı beklenir.
- Deneme adımı ve devam etme, sonucu değiştirmemelidir: CPU fp32'de aynı platform ve thread sayısıyla kesintisiz eğitime **bit bit** eşit.
- Komutlar Windows'ta Git Bash için yazıldı (`.venv/Scripts/python`); testler depo kökünden çalıştırılır.
- Kod, yorumlar ve commit mesajları İngilizce; her commit mesajı şu satırla biter: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Commit'ler testin çıkış koduna bağlıdır: bir test kırmızıyken commit atılmaz (Aşama B'de bir kez oldu).

## Review Focus

1. **Eğitim ortasında ölen worker'dan sonra devam:** Son *tam* checkpoint'ten devam edilmeli; sonuç kesintisiz eğitimle bit bit aynı olmalı (spec §1 başarı kriteri 3). → Task 8, `test_a_run_killed_mid_training_resumes_from_its_last_checkpoint`
2. **Farklı sayıda worker'la devam** (bir makine eksik): Bloklar yeni plana göre yüklenmeli, sonuç yine aynı olmalı. → Task 8, `test_resuming_continues_bit_for_bit_even_with_fewer_workers`
3. **Uzun süren adımlar ölü worker sanılmamalı:** Hesaplama kalp atışı zaman aşımından uzun sürse de worker canlı sayılmalı. → Task 6, `test_long_steps_do_not_look_like_a_dead_worker`
4. **Deneme adımı iz bırakmamalı:** Optimizer/zamanlayıcı durumu, tamponlar (BatchNorm gibi), RNG ve gradyanlar eski haline dönmeli. → Task 4, `test_a_dry_run_leaves_no_trace_in_the_training`, `test_dry_run_undoes_every_side_effect`
5. **Eksik veya bitmiş checkpoint'ten devam istenmesi:** Hiçbir worker başlamadan açık bir hatayla reddedilmeli. → Task 8, `test_resume_refuses_incomplete_or_finished_checkpoints`

---

## Görevler ve Dosyalar

| Task | Konu | Değişen kaynak dosyalar |
|---|---|---|
| 1 | Yapılandırma: `[checkpoint]`, kalp atışı süresi, sonlu sayılar, tekrarlı adlar | `config.py` |
| 2 | Kimlik doğrulama öncesi sınırlar | `transport/{framing,stream,auth,tcp}.py`, `coordinator.py` |
| 3 | Küçük düzeltmeler (klasör çakışması, veri bitişi, `--workers`, port hatası) | `coordinator.py`, `worker.py`, `launch.py`, `cli.py` |
| 4 | `StageRuntime.dry_run` | `stage.py`, `inprocess.py` |
| 5 | Deneme adımı dağıtık akışta + bellek yetersizliği mesajı | `coordinator.py`, `worker.py` |
| 6 | Kalp atışı | `coordinator.py`, `control.py`, `worker.py` |
| 7 | Checkpoint modülü | `checkpoint.py`, `pyproject.toml` |
| 8 | Checkpoint alma ve `--resume` | `coordinator.py`, `worker.py`, `launch.py`, `cli.py` |
| 9 | GPU worker'larında CUDA bağlamı uyarısı | `worker.py` |
| 10 | Docker, pytest ayarı, README, spec | `docker/docker-compose.yml`, `pyproject.toml`, `README.md`, spec |

Birden fazla görevin değiştirdiği kaynak dosyalar (`coordinator.py`, `worker.py`, …) her görevde **dosyanın tam içeriğiyle** verilir; görev sırası korunursa her adım tutarlıdır.

---

### Task 1: Yapılandırma eklemeleri

**Files:**
- Modify: `src/dmodel/config.py` (tam içerik aşağıda)
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Produces: `CheckpointSection(every_steps: int = 0, dir: str = "checkpoints")`, `RunConfig.checkpoint`, `ClusterSection.heartbeat_timeout: float = 10.0`. Sonlu olmayan float (`nan`, `inf`), `worker_order`'da tekrarlı ad, `equal_params` ile `boundaries`, `heartbeat_timeout <= 0`, `every_steps < 0` → `ConfigError`.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/unit/test_config.py`'de `test_invalid_configs_are_rejected_with_a_clear_message`'in parametre listesinin sonuna (`(with_("model.spec", "examples.tiny_gpt.model.spec"), "package.module:attribute"),` satırının altına) ekleyin:
```python
        (with_("training.lr", float("nan")), "finite"),
        (with_("training.recv_timeout", float("inf")), "finite"),
        (with_("partition.worker_order", ["a", "a"]), "more than once"),
        (with_("partition.boundaries", [0, 2, 6]), "only apply to"),
        (with_("cluster.heartbeat_timeout", 0.0), "heartbeat_timeout"),
        (with_("checkpoint.every_steps", -1), "every_steps"),
```
`test_example_config_loads_with_defaults_filled_in`'in son satırını şu iki satırla değiştirin:
```python
    assert cfg.cluster.token_env == "DMODEL_TOKEN" and cfg.cluster.heartbeat_timeout == 10.0
    assert cfg.checkpoint.every_steps == 0 and cfg.checkpoint.dir == "checkpoints"
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_config.py -v`
Expected: FAIL — yeni 6 parametre ve varsayılanlar testi (`AttributeError: 'ClusterSection' object has no attribute 'heartbeat_timeout'`, `unknown sections ['checkpoint']`, `DID NOT RAISE`).

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/config.py` (tam içerik):
```python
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
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_config.py -v`
Expected: PASS (27 test)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/config.py tests/unit/test_config.py
git commit -m "feat: add checkpoint and heartbeat settings; reject non-finite numbers and duplicate worker names" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Kimlik doğrulama öncesi sınırlar

**Files:**
- Modify: `src/dmodel/transport/framing.py`, `src/dmodel/transport/stream.py`, `src/dmodel/transport/auth.py`, `src/dmodel/transport/tcp.py`, `src/dmodel/coordinator.py` (tam içerikler aşağıda)
- Test: `tests/integration/test_tcp.py`, `tests/integration/test_coordinator.py`

**Interfaces:**
- Produces: `decode_prefix(..., max_header_bytes=MAX_HEADER_BYTES)`, `read_message(..., max_header_bytes=MAX_HEADER_BYTES)`; `auth.PRE_AUTH_MAX_HEADER_BYTES = 4096`, `auth.MAX_PENDING_HANDSHAKES = 32`; `TcpTransport(..., max_pending_handshakes=32)` ve `Coordinator(..., max_pending_handshakes=32)`: sınır doluysa yeni bağlantı hemen kapatılır.

Not (karar): Aşama B gözden geçirmesindeki "başarısız el sıkışmada soket kapanmıyor" bulgusu prototipte yeniden üretilemedi (asyncio el sıkışma coroutine'i çözülürken soketi kapatıyor; yazılan test düzeltmesiz geçti). TDD gereği değişiklik yapılmadı.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/test_tcp.py`'de import satırlarını şöyle değiştirin:
```python
from dmodel.transport import IOThread, MailboxClosed, Message, MsgType, TcpTransport
from dmodel.transport.auth import client_handshake
from dmodel.transport.framing import PREFIX
```
Dosyanın sonuna ekleyin:
```python
def test_an_oversized_pre_auth_header_is_dropped_without_waiting_for_it(io):
    # Before authentication a stranger may not make us wait for (or allocate) a large header.
    a, b, port = _pair(io)
    reader, writer = _raw_connect(io, port)

    async def oversized():
        await read_message(reader, max_payload_bytes=0)
        writer.write(PREFIX.pack(b"DMDL", 1, int(MsgType.CONTROL), 100_000, 0))
        await writer.drain()
        return await asyncio.wait_for(reader.read(), 3)  # b"" once the server hangs up

    assert io.run(oversized(), timeout=10) == b""
    a.connect("b", "127.0.0.1", port)
    a.send("b", Message({"key": ["k"]}))
    assert b.mailbox.get(("k",), timeout=5).header == {"key": ["k"]}


def test_too_many_pending_handshakes_are_refused(io):
    b = TcpTransport(io, b"secret", max_pending_handshakes=2)
    port = b.listen("127.0.0.1", 0)
    silent = [_raw_connect(io, port) for _ in range(2)]  # hold both slots without answering

    async def third():
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        data = await asyncio.wait_for(reader.read(), 3)
        writer.close()
        return data

    assert io.run(third(), timeout=10) == b""
    for _, w in silent:
        w.close()
```

`tests/integration/test_coordinator.py`'nin sonuna ekleyin:
```python
def test_too_many_pending_connections_to_the_coordinator_are_refused():
    async def scenario():
        coordinator = Coordinator(
            _cfg(expected=1), b"tok", host="127.0.0.1", port=0, log=lambda _: None, max_pending_handshakes=1
        )
        port = await coordinator.start()
        r1, w1 = await asyncio.open_connection("127.0.0.1", port)  # holds the only slot, never answers
        await read_message(r1, max_payload_bytes=0)
        r2, w2 = await asyncio.open_connection("127.0.0.1", port)
        assert await asyncio.wait_for(r2.read(), 3) == b""
        w1.close()
        w2.close()
        await coordinator.close()

    asyncio.run(scenario())
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_tcp.py tests/integration/test_coordinator.py -k "oversized or pending" -v`
Expected: FAIL — `oversized`: `TimeoutError` (sunucu 100 KB'lık başlığı bekliyor); diğer ikisi: `TypeError: … unexpected keyword argument 'max_pending_handshakes'`.

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/transport/framing.py`:
```python
"""Wire format shared by the control and data planes. Never uses pickle.

    prefix:  magic "DMDL" | version u8 | type u8 | header_len u32 LE | payload_len u64 LE
    header:  UTF-8 JSON object
    payload: raw bytes of the message tensors (then aux tensors), back to back
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import torch

MAGIC = b"DMDL"
VERSION = 1
PREFIX = struct.Struct("<4sBBIQ")
MAX_HEADER_BYTES = 1024 * 1024
DEFAULT_MAX_PAYLOAD_BYTES = 2 * 1024**3
MAX_RANK = 64
MAX_SHAPE_SPAN = 2**62  # product of max(dim, 1): keeps torch's size and stride arithmetic in int64

ALLOWED_DTYPES: dict[str, torch.dtype] = {
    "float64": torch.float64,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
_DTYPE_NAMES = {v: k for k, v in ALLOWED_DTYPES.items()}
_RESERVED_KEYS = ("tensors", "aux")


class MsgType(IntEnum):
    CONTROL = 1
    TENSOR = 2


class FramingError(ValueError):
    """The bytes are not a valid message."""


@dataclass
class Message:
    header: dict[str, Any]
    tensors: list[torch.Tensor] = field(default_factory=list)
    aux: list[torch.Tensor] = field(default_factory=list)

    @property
    def msg_type(self) -> MsgType:
        return MsgType.TENSOR if (self.tensors or self.aux) else MsgType.CONTROL


def _tensor_meta_and_bytes(t: torch.Tensor) -> tuple[dict[str, Any], memoryview]:
    if t.dtype not in _DTYPE_NAMES:
        raise FramingError(f"dtype {t.dtype} cannot be sent")
    cpu = t.detach().to("cpu").contiguous()
    raw = memoryview(cpu.reshape(-1).view(torch.uint8).numpy())
    meta = {"dtype": _DTYPE_NAMES[cpu.dtype], "shape": list(cpu.shape), "nbytes": raw.nbytes}
    return meta, raw


def encode(msg: Message, *, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> list[bytes | memoryview]:
    """Return the message as a list of buffers, ready for ``writer.writelines``."""
    for key in _RESERVED_KEYS:
        if key in msg.header:
            raise FramingError(f"header key {key!r} is reserved")
    header = dict(msg.header)
    chunks: list[memoryview] = []
    if msg.msg_type is MsgType.TENSOR:
        for key, group in (("tensors", msg.tensors), ("aux", msg.aux)):
            metas = []
            for t in group:
                meta, raw = _tensor_meta_and_bytes(t)
                metas.append(meta)
                chunks.append(raw)
            header[key] = metas
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise FramingError("header too large")
    payload_len = sum(c.nbytes for c in chunks)
    if payload_len > max_payload_bytes:
        raise FramingError(f"payload of {payload_len} bytes exceeds limit {max_payload_bytes}")
    prefix = PREFIX.pack(MAGIC, VERSION, int(msg.msg_type), len(header_bytes), payload_len)
    return [prefix, header_bytes, *chunks]


def decode_prefix(
    data: bytes, *, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES, max_header_bytes: int = MAX_HEADER_BYTES
) -> tuple[MsgType, int, int]:
    """Validate the fixed-size prefix; return (type, header_len, payload_len)."""
    if len(data) != PREFIX.size:
        raise FramingError(f"prefix must be {PREFIX.size} bytes")
    magic, version, type_code, header_len, payload_len = PREFIX.unpack(data)
    if magic != MAGIC:
        raise FramingError("bad magic")
    if version != VERSION:
        raise FramingError(f"unsupported version {version}")
    try:
        msg_type = MsgType(type_code)
    except ValueError:
        raise FramingError(f"unknown message type {type_code}") from None
    if header_len > max_header_bytes:
        raise FramingError("header too large")
    if payload_len > max_payload_bytes:
        raise FramingError(f"payload of {payload_len} bytes exceeds limit {max_payload_bytes}")
    if msg_type is MsgType.CONTROL and payload_len:
        raise FramingError("control messages carry no payload")
    return msg_type, header_len, payload_len


def _parse_meta(meta: Any) -> tuple[torch.dtype, list[int], int]:
    if not isinstance(meta, dict):
        raise FramingError("tensor metadata must be an object")
    dtype = ALLOWED_DTYPES.get(meta.get("dtype"))
    if dtype is None:
        raise FramingError(f"dtype {meta.get('dtype')!r} is not allowed")
    shape = meta.get("shape")
    # type(d) is int: JSON true/false would pass isinstance(d, int) as a bool.
    if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
        raise FramingError("shape must be a list of non-negative integers")
    if len(shape) > MAX_RANK:
        raise FramingError(f"tensor rank {len(shape)} exceeds {MAX_RANK}")
    numel = 1
    span = 1
    for d in shape:
        numel *= d
        span *= max(d, 1)
        if span > MAX_SHAPE_SPAN:
            raise FramingError("shape too large")
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    if type(meta.get("nbytes")) is not int or meta["nbytes"] != nbytes:
        raise FramingError("nbytes does not match dtype and shape")
    return dtype, shape, nbytes


def decode_body(msg_type: MsgType, header_bytes: bytes, payload: bytes | bytearray | memoryview) -> Message:
    try:
        header = json.loads(bytes(header_bytes).decode("utf-8"))
    # ValueError covers JSONDecodeError and over-long integers; RecursionError covers deep nesting.
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise FramingError(f"header is not valid JSON: {e}") from None
    if not isinstance(header, dict):
        raise FramingError("header must be a JSON object")
    groups: dict[str, list[torch.Tensor]] = {"tensors": [], "aux": []}
    if msg_type is MsgType.TENSOR:
        buffer = bytearray(payload)  # writable copy owned by the decoded tensors
        offset = 0
        for key in _RESERVED_KEYS:
            metas = header.pop(key, [])
            if not isinstance(metas, list):
                raise FramingError(f"{key!r} must be a list")
            for meta in metas:
                dtype, shape, nbytes = _parse_meta(meta)
                if offset + nbytes > len(buffer):
                    raise FramingError("payload shorter than declared tensors")
                if nbytes == 0:  # torch.frombuffer rejects empty buffers
                    t = torch.empty(shape, dtype=dtype)
                else:
                    count = nbytes // torch.empty((), dtype=dtype).element_size()
                    t = torch.frombuffer(buffer, dtype=dtype, count=count, offset=offset).reshape(shape)
                groups[key].append(t)
                offset += nbytes
        if offset != len(buffer):
            raise FramingError("payload longer than declared tensors")
    elif len(payload):
        raise FramingError("control messages carry no payload")
    return Message(header=header, tensors=groups["tensors"], aux=groups["aux"])


def decode(data: bytes | bytearray | memoryview, *, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> Message:
    """Decode one complete message held in a single buffer."""
    view = memoryview(data)
    if len(view) < PREFIX.size:
        raise FramingError("message shorter than prefix")
    msg_type, header_len, payload_len = decode_prefix(bytes(view[: PREFIX.size]), max_payload_bytes=max_payload_bytes)
    body = view[PREFIX.size :]
    if len(body) != header_len + payload_len:
        raise FramingError("message length does not match prefix")
    return decode_body(msg_type, body[:header_len], body[header_len:])
```

`src/dmodel/transport/stream.py`:
```python
"""Reading and writing framed messages on asyncio streams."""

from __future__ import annotations

import asyncio

from .framing import DEFAULT_MAX_PAYLOAD_BYTES, MAX_HEADER_BYTES, PREFIX, Message, decode_body, decode_prefix, encode


async def read_message(
    reader: asyncio.StreamReader,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    max_header_bytes: int = MAX_HEADER_BYTES,
) -> Message:
    """Read one message. Raises asyncio.IncompleteReadError at end of stream and FramingError
    on malformed bytes; the size limits are checked before the header and payload are read."""
    prefix = await reader.readexactly(PREFIX.size)
    msg_type, header_len, payload_len = decode_prefix(
        prefix, max_payload_bytes=max_payload_bytes, max_header_bytes=max_header_bytes
    )
    header = await reader.readexactly(header_len)
    payload = await reader.readexactly(payload_len) if payload_len else b""
    return decode_body(msg_type, header, payload)


async def write_message(writer: asyncio.StreamWriter, msg: Message) -> None:
    writer.writelines(encode(msg))
    await writer.drain()
```

`src/dmodel/transport/auth.py`:
```python
"""Shared-token mutual challenge/response run at the start of every connection.

Both sides send a random nonce and each proves it knows the token with an HMAC over the other
side's nonce. The two directions use different labels, so one side's answer cannot be reflected
back as the other's. The token itself never crosses the network. This authenticates, it does not
encrypt (use a VPN for that). Messages before authentication carry no payload and at most
PRE_AUTH_MAX_HEADER_BYTES of header, so a stranger can make us neither wait for nor allocate much.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import secrets

from .framing import Message
from .stream import read_message, write_message

PRE_AUTH_MAX_HEADER_BYTES = 4096
MAX_PENDING_HANDSHAKES = 32


class AuthError(ConnectionError):
    """The other side does not know the shared token."""


def compute_mac(token: bytes, role: str, nonce: str) -> str:
    """HMAC-SHA256 proving knowledge of token; role is "client" or "server"."""
    return hmac.new(token, f"dmodel-{role}:{nonce}".encode("utf-8"), hashlib.sha256).hexdigest()


def _matches(mac: object, token: bytes, role: str, nonce: str) -> bool:
    # Compare bytes: compare_digest raises TypeError for non-ASCII str, which a stranger controls.
    return isinstance(mac, str) and hmac.compare_digest(
        mac.encode("utf-8"), compute_mac(token, role, nonce).encode("ascii")
    )


async def _read_pre_auth(reader: asyncio.StreamReader) -> Message:
    return await read_message(reader, max_payload_bytes=0, max_header_bytes=PRE_AUTH_MAX_HEADER_BYTES)


async def server_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: bytes, timeout: float
) -> None:
    nonce = secrets.token_hex(16)
    await write_message(writer, Message({"type": "challenge", "nonce": nonce}))
    reply = await asyncio.wait_for(_read_pre_auth(reader), timeout)
    client_nonce = reply.header.get("nonce")
    if (
        reply.header.get("type") != "auth"
        or not isinstance(client_nonce, str)
        or not _matches(reply.header.get("mac"), token, "client", nonce)
    ):
        await write_message(writer, Message({"type": "auth_failed"}))
        raise AuthError("peer sent a wrong token")
    await write_message(writer, Message({"type": "auth_ok", "mac": compute_mac(token, "server", client_nonce)}))


async def client_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: bytes, timeout: float
) -> None:
    challenge = await asyncio.wait_for(_read_pre_auth(reader), timeout)
    nonce = challenge.header.get("nonce")
    if challenge.header.get("type") != "challenge" or not isinstance(nonce, str):
        raise AuthError("server did not send a challenge")
    client_nonce = secrets.token_hex(16)
    await write_message(
        writer, Message({"type": "auth", "mac": compute_mac(token, "client", nonce), "nonce": client_nonce})
    )
    reply = await asyncio.wait_for(_read_pre_auth(reader), timeout)
    if reply.header.get("type") != "auth_ok":
        raise AuthError("the other side rejected our token; all machines must use the same DMODEL_TOKEN")
    if not _matches(reply.header.get("mac"), token, "server", client_nonce):
        raise AuthError("the other side could not prove it knows the token; is this the right address?")
```

`src/dmodel/transport/tcp.py`:
```python
"""Data-plane transport over TCP: authenticated connections between workers.

Each transport listens for incoming connections (messages flowing *to* it) and opens one
outgoing connection per peer it sends to. Incoming messages go to the mailbox under their key.
"""

from __future__ import annotations

import asyncio

from .auth import MAX_PENDING_HANDSHAKES, AuthError, client_handshake, server_handshake
from .base import message_key
from .framing import DEFAULT_MAX_PAYLOAD_BYTES, FramingError, Message, encode
from .iothread import IOThread
from .mailbox import Mailbox
from .stream import read_message


class TcpTransport:
    def __init__(
        self,
        io: IOThread,
        token: bytes,
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        handshake_timeout: float = 10.0,
        max_pending_handshakes: int = MAX_PENDING_HANDSHAKES,
    ) -> None:
        self._io = io
        self._token = token
        self._max_payload = max_payload_bytes
        self._handshake_timeout = handshake_timeout
        self._mailbox = Mailbox()
        self._writers: dict[str, asyncio.StreamWriter] = {}
        self._server: asyncio.base_events.Server | None = None
        self._closed = False
        self._max_pending = max_pending_handshakes
        self._pending = 0

    @property
    def mailbox(self) -> Mailbox:
        return self._mailbox

    def listen(self, host: str, port: int) -> int:
        """Start accepting peers; returns the bound port (useful with port 0)."""
        return self._io.run(self._listen(host, port))

    async def _listen(self, host: str, port: int) -> int:
        self._server = await asyncio.start_server(self._handle_incoming, host, port)
        return self._server.sockets[0].getsockname()[1]

    async def _handle_incoming(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._pending >= self._max_pending:  # too many strangers at once: refuse, keep serving peers
            writer.close()
            return
        try:
            self._pending += 1
            try:
                await server_handshake(reader, writer, self._token, self._handshake_timeout)
            except Exception:  # noqa: BLE001 - before authentication anyone is a stranger: just drop them
                return
            finally:
                self._pending -= 1
            while True:
                msg = await read_message(reader, max_payload_bytes=self._max_payload)
                self._mailbox.put(message_key(msg), msg)
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError, AuthError):
            pass  # peer closed, never authenticated, or went away: nothing to deliver
        except (FramingError, ValueError) as e:
            # An authenticated peer sent something we cannot route: fail loudly, not by timeout.
            self._mailbox.close(f"bad message from a peer: {e}")
        finally:
            writer.close()

    def connect(self, peer_id: str, host: str, port: int, timeout: float = 10.0) -> None:
        """Open and authenticate the connection used to send to peer_id."""
        self._io.run(self._connect(peer_id, host, port, timeout))

    async def _connect(self, peer_id: str, host: str, port: int, timeout: float) -> None:
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
        except (OSError, asyncio.TimeoutError) as e:
            raise ConnectionError(
                f"cannot reach peer {peer_id!r} at {host}:{port} ({e}); check the address and the firewall"
            ) from None
        await client_handshake(reader, writer, self._token, timeout)
        self._writers[peer_id] = writer

    def send(self, peer: str, msg: Message) -> None:
        """Serialise now (the caller may modify its tensors afterwards) and queue the bytes."""
        data = b"".join(encode(msg, max_payload_bytes=self._max_payload))
        writer = self._writers.get(peer)
        if writer is None:
            raise ValueError(f"not connected to peer {peer!r}")
        self._io.call_soon(self._write, peer, writer, data)

    def _write(self, peer: str, writer: asyncio.StreamWriter, data: bytes) -> None:
        if writer.is_closing():
            self._mailbox.close(f"connection to peer {peer!r} is closed")
            return
        writer.write(data)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._mailbox.close("transport closed")
        try:
            self._io.run(self._close(), timeout=5)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass

    async def _close(self) -> None:
        for writer in self._writers.values():
            writer.close()
        if self._server is not None:
            self._server.close()
```

`src/dmodel/coordinator.py`:
```python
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

from .config import RunConfig
from .loading import load_object, runtime_versions, source_hash, version_mismatch
from .partition import EqualParamsPartitioner, ManualPartitioner, PartitionPlan, WorkerInfo
from .spec import block_infos, get_tied_parameters, validate_tied_parameters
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


class CoordinatorError(RuntimeError):
    """The run was aborted; the message names the worker and the cause."""


@dataclass
class RunResult:
    losses: list[float]
    plan: PartitionPlan
    run_dir: Path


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
    ) -> None:
        self.cfg = cfg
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

    @property
    def expected(self) -> int:
        return self.cfg.cluster.expected_workers

    async def start(self) -> int:
        """Check that the run can be planned, then start accepting workers; returns the bound port.
        A broken configuration raises CoordinatorError here, before any worker joins."""
        self._prepare()
        self._server = await asyncio.start_server(self._on_connect, self._host, self._port)
        port = self._server.sockets[0].getsockname()[1]
        self._log(f"coordinator listening on {self._host}:{port}, waiting for {self.expected} workers")
        return port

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
        except Exception as e:
            raise CoordinatorError(f"the run cannot start: {type(e).__name__}: {e}") from e

    def _partitioner(self) -> EqualParamsPartitioner | ManualPartitioner:
        p = self.cfg.partition
        return ManualPartitioner(p.boundaries) if p.strategy == "manual" else EqualParamsPartitioner()

    async def close(self) -> None:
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
            await write_message(writer, Message({"type": "welcome"}))
            self._log(f"worker {name} registered ({len(self._workers)}/{self.expected}), data {host}:{port}, {device}")
            if len(self._workers) == self.expected:
                self._all_registered.set()
            while True:
                await self._events.put((name, await read_message(reader, max_payload_bytes=0)))
        except AuthError:
            self._log("rejected a connection with a wrong token")
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError, FramingError):
            pass
        finally:
            if name is not None:
                if self._all_registered.is_set():
                    await self._events.put((name, None))  # None = disconnected
                else:
                    # Left while we were still waiting for the others: free its name and its slot.
                    del self._workers[name]
                    self._log(f"worker {name} left before the run started")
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
        plan = self._partitioner().plan(self._infos, [WorkerInfo(n) for n in names])
        run_dir = Path(cfg.run.output_dir) / f"{cfg.run.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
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

        losses: list[float] = []
        with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as metrics:
            for step in range(cfg.run.steps):
                start = time.monotonic()
                await self._broadcast({"type": "step", "step": step})
                loss = await self._collect_step(step, plan.num_stages)
                elapsed = time.monotonic() - start
                losses.append(loss)
                metrics.write(json.dumps({"step": step, "loss": loss, "step_time_s": round(elapsed, 6)}) + "\n")
                metrics.flush()
                self._log(f"step {step + 1}/{cfg.run.steps}  loss {loss:.4f}  ({elapsed:.2f} s)")
        await self._broadcast({"type": "shutdown"})
        self._log(f"done, results in {run_dir}")
        return RunResult(losses, plan, run_dir)

    async def _next_event(self, phase: str) -> tuple[str, Message]:
        name, msg = await self._events.get()
        if msg is None:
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

    async def _collect_step(self, step: int, num_stages: int) -> float:
        phase = f"running step {step}"
        pending = set(self._workers)
        loss: float | None = None
        norms: dict[str, float] = {}
        while pending:
            name, msg = await self._next_event(phase)
            kind = msg.header.get("type")
            if kind == "step_done" and msg.header.get("step") == step:
                pending.discard(name)
                if msg.header.get("loss") is not None:
                    loss = float(msg.header["loss"])
            elif kind == "norm" and msg.header.get("step") == step:
                norms[name] = float(msg.header["value"])
                if len(norms) == num_stages:
                    total = math.fsum(norms.values())  # exact, so independent of arrival order
                    await self._broadcast({"type": "norm_total", "step": step, "total": total})
                    norms = {}
            else:
                await self.abort(f"unexpected {kind!r} from worker {name} while {phase}")
        if loss is None:
            await self.abort(f"no loss reported for step {step}")
        return loss

    async def _send(self, name: str, header: dict[str, Any]) -> None:
        await write_message(self._workers[name].writer, Message(header))

    async def _broadcast(self, header: dict[str, Any]) -> None:
        for name in list(self._workers):
            try:
                await self._send(name, header)
            except (ConnectionError, RuntimeError):
                pass  # its disconnect event reports the failure
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_tcp.py tests/integration/test_coordinator.py tests/unit -v -W error::pytest.PytestUnhandledThreadExceptionWarning`
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/transport/ src/dmodel/coordinator.py tests/integration/test_tcp.py tests/integration/test_coordinator.py
git commit -m "fix: cap pre-auth header size and pending unauthenticated connections" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Küçük düzeltmeler

**Files:**
- Modify: `src/dmodel/coordinator.py`, `src/dmodel/worker.py`, `src/dmodel/launch.py`, `src/dmodel/cli.py` (tam içerikler aşağıda)
- Test: `tests/integration/test_coordinator.py`, `tests/integration/specs.py`, `tests/integration/test_launch_local.py`, `tests/integration/test_cli.py`

**Interfaces:**
- Produces: `coordinator.make_run_dir(output_dir, name) -> Path` (çakışmada `-2`, `-3`… eki); veri bitince `WorkerError("data.fn produced only N batches but run.steps = M")`; `launch_local(workers=0|-1)` → `ConfigError(">= 1")`; `launch-local` öldürmek zorunda kaldığı worker'ı `log`'a yazar (`did not exit … killed it`); CLI `OSError`'ı (dolu port, yanlış host) `dmodel: error:` ile bildirir.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/test_coordinator.py`: `from dmodel.coordinator import Coordinator, CoordinatorError` satırını `from dmodel.coordinator import Coordinator, CoordinatorError, make_run_dir` yapın ve sonuna ekleyin:
```python
def test_run_directories_never_collide(tmp_path):
    first = make_run_dir(tmp_path, "run")
    second = make_run_dir(tmp_path, "run")  # same name, same second
    assert first != second and first.is_dir() and second.is_dir()
```

`tests/integration/specs.py`: `import time` satırını `import itertools` + `import time` yapın; `from examples.tiny_gpt.model import TinyGPTSpec` satırının üstüne `from examples.tiny_gpt.data import batches` ekleyin; sonuna ekleyin:
```python
def two_batches(cfg, seed, global_batch):
    """A finite data function: only two global batches."""
    return list(itertools.islice(batches(cfg, seed, global_batch), 2))
```

`tests/integration/test_launch_local.py`: en üste `import dataclasses` ekleyin; `from dmodel.config import parse_config` satırını `from dmodel.config import ConfigError, parse_config` yapın.
`test_an_error_in_a_worker_stops_the_run_with_that_error`'ın gövdesini şununla değiştirin:
```python
    cfg = _cfg(tmp_path, spec="tests.integration.specs:exploding_spec")
    logs = []
    with pytest.raises(CoordinatorError, match="boom in loss"):
        launch_local(cfg, threads=1, log=logs.append)
    assert not any("did not exit" in line for line in logs)  # every worker stopped by itself
```
`test_a_killed_worker_stops_the_run_promptly`'de `def log(line):` satırının üstüne `logs = []`, altına `logs.append(line)` ekleyin; son satırdaki `assert all(p.returncode is not None for p in procs)`'u şununla değiştirin:
```python
    assert not any("did not exit" in line for line in logs)  # the survivors stopped by themselves
```
Dosyanın sonuna ekleyin:
```python
def test_data_running_out_is_reported_plainly(tmp_path):
    cfg = _cfg(tmp_path)
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, fn="tests.integration.specs:two_batches"))
    with pytest.raises(CoordinatorError, match="data.fn produced only 2 batches but run.steps = 4"):
        launch_local(cfg, threads=1, log=_quiet)


@pytest.mark.parametrize("workers", [0, -1])
def test_launch_local_needs_at_least_one_worker(tmp_path, workers):
    with pytest.raises(ConfigError, match=">= 1"):
        launch_local(_cfg(tmp_path), workers=workers, log=_quiet)
```

`tests/integration/test_cli.py`: `import socket` ekleyin ve sonuna ekleyin:
```python
def test_a_port_in_use_is_reported_without_a_traceback():
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        env = {**os.environ, "DMODEL_TOKEN": "t"}
        result = _dmodel("worker", "--coordinator", "127.0.0.1:1", "--listen", f"127.0.0.1:{port}", env=env)
    assert result.returncode == 1
    assert "dmodel: error:" in result.stderr and "Traceback" not in result.stderr
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_coordinator.py` → FAIL: `ImportError: cannot import name 'make_run_dir'`.
Run: `.venv/Scripts/python -m pytest tests/integration/test_launch_local.py tests/integration/test_cli.py -k "running_out or at_least_one or port_in_use" -v`
Expected: FAIL — `StopIteration: ` mesajı, `DID NOT RAISE ConfigError` (iki kez), stderr'de `Traceback`.

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/coordinator.py`:
```python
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

from .config import RunConfig
from .loading import load_object, runtime_versions, source_hash, version_mismatch
from .partition import EqualParamsPartitioner, ManualPartitioner, PartitionPlan, WorkerInfo
from .spec import block_infos, get_tied_parameters, validate_tied_parameters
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
    losses: list[float]
    plan: PartitionPlan
    run_dir: Path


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
    ) -> None:
        self.cfg = cfg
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

    @property
    def expected(self) -> int:
        return self.cfg.cluster.expected_workers

    async def start(self) -> int:
        """Check that the run can be planned, then start accepting workers; returns the bound port.
        A broken configuration raises CoordinatorError here, before any worker joins."""
        self._prepare()
        self._server = await asyncio.start_server(self._on_connect, self._host, self._port)
        port = self._server.sockets[0].getsockname()[1]
        self._log(f"coordinator listening on {self._host}:{port}, waiting for {self.expected} workers")
        return port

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
        except Exception as e:
            raise CoordinatorError(f"the run cannot start: {type(e).__name__}: {e}") from e

    def _partitioner(self) -> EqualParamsPartitioner | ManualPartitioner:
        p = self.cfg.partition
        return ManualPartitioner(p.boundaries) if p.strategy == "manual" else EqualParamsPartitioner()

    async def close(self) -> None:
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
            await write_message(writer, Message({"type": "welcome"}))
            self._log(f"worker {name} registered ({len(self._workers)}/{self.expected}), data {host}:{port}, {device}")
            if len(self._workers) == self.expected:
                self._all_registered.set()
            while True:
                await self._events.put((name, await read_message(reader, max_payload_bytes=0)))
        except AuthError:
            self._log("rejected a connection with a wrong token")
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError, FramingError):
            pass
        finally:
            if name is not None:
                if self._all_registered.is_set():
                    await self._events.put((name, None))  # None = disconnected
                else:
                    # Left while we were still waiting for the others: free its name and its slot.
                    del self._workers[name]
                    self._log(f"worker {name} left before the run started")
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

        losses: list[float] = []
        with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as metrics:
            for step in range(cfg.run.steps):
                start = time.monotonic()
                await self._broadcast({"type": "step", "step": step})
                loss = await self._collect_step(step, plan.num_stages)
                elapsed = time.monotonic() - start
                losses.append(loss)
                metrics.write(json.dumps({"step": step, "loss": loss, "step_time_s": round(elapsed, 6)}) + "\n")
                metrics.flush()
                self._log(f"step {step + 1}/{cfg.run.steps}  loss {loss:.4f}  ({elapsed:.2f} s)")
        await self._broadcast({"type": "shutdown"})
        self._log(f"done, results in {run_dir}")
        return RunResult(losses, plan, run_dir)

    async def _next_event(self, phase: str) -> tuple[str, Message]:
        name, msg = await self._events.get()
        if msg is None:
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

    async def _collect_step(self, step: int, num_stages: int) -> float:
        phase = f"running step {step}"
        pending = set(self._workers)
        loss: float | None = None
        norms: dict[str, float] = {}
        while pending:
            name, msg = await self._next_event(phase)
            kind = msg.header.get("type")
            if kind == "step_done" and msg.header.get("step") == step:
                pending.discard(name)
                if msg.header.get("loss") is not None:
                    loss = float(msg.header["loss"])
            elif kind == "norm" and msg.header.get("step") == step:
                norms[name] = float(msg.header["value"])
                if len(norms) == num_stages:
                    total = math.fsum(norms.values())  # exact, so independent of arrival order
                    await self._broadcast({"type": "norm_total", "step": step, "total": total})
                    norms = {}
            else:
                await self.abort(f"unexpected {kind!r} from worker {name} while {phase}")
        if loss is None:
            await self.abort(f"no loss reported for step {step}")
        return loss

    async def _send(self, name: str, header: dict[str, Any]) -> None:
        await write_message(self._workers[name].writer, Message(header))

    async def _broadcast(self, header: dict[str, Any]) -> None:
        for name in list(self._workers):
            try:
                await self._send(name, header)
            except (ConnectionError, RuntimeError):
                pass  # its disconnect event reports the failure
```

`src/dmodel/worker.py`:
```python
"""A worker process: registers with the coordinator, builds its stage, and trains it."""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch

from .config import RunConfig
from .control import ControlClient
from .loading import load_object, runtime_versions, source_hash
from .optim import build_optimizer, build_scheduler
from .partition import PartitionPlan, StageAssignment
from .spec import build_blocks, get_tied_parameters
from .stage import StageConfig, StageRuntime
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
        log(f"[{opts.name}] registered, waiting for the other workers")
        assign = control.recv()
        _raise_if_stopped(assign.header)
        try:
            stage, batches = _setup(assign.header, transport, control, opts)
            total_steps = RunConfig.from_dict(assign.header["config"]).run.steps
            control.send({"type": "ready"})
            log(f"[{opts.name}] stage {stage.cfg.stage_id} ready")
            _train(stage, batches, control, total_steps)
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


def _setup(
    header: dict[str, Any], transport: TcpTransport, control: ControlClient, opts: WorkerOptions
) -> tuple[StageRuntime, Iterator | None]:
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
    batches = None
    if stage_id == 0:
        _check_hash("data.fn", cfg.data.fn, header["hashes"]["data"])
        batches = iter(load_object(cfg.data.fn)(cfg.model.config, cfg.run.seed, t.global_batch))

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
    return stage, batches


def _train(stage: StageRuntime, batches: Iterator | None, control: ControlClient, total_steps: int) -> None:
    while True:
        msg = control.recv()
        kind = msg.header.get("type")
        if kind == "step":
            step = msg.header["step"]
            batch = None
            if batches is not None:
                batch = next(batches, None)
                if batch is None:
                    raise WorkerError(f"data.fn produced only {step} batches but run.steps = {total_steps}")
            try:
                loss = stage.run_step(step, batch)
            except MailboxClosed:
                if control.abort_reason is not None:
                    raise WorkerAborted(control.abort_reason) from None
                raise
            control.send({"type": "step_done", "step": step, "loss": loss})
        elif kind == "shutdown":
            return
        elif kind == "abort":
            raise WorkerAborted(str(msg.header.get("reason")))
        else:
            raise WorkerError(f"unexpected message {kind!r} from the coordinator")
```

`src/dmodel/launch.py`:
```python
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
) -> RunResult:
    if cfg.partition.worker_order is not None:
        raise ConfigError("partition.worker_order cannot be used with launch-local (worker names are generated)")
    n = cfg.cluster.expected_workers if workers is None else workers
    if n < 1:
        raise ConfigError(f"the number of workers must be >= 1, got {n}")
    cfg = dataclasses.replace(cfg, cluster=dataclasses.replace(cfg.cluster, expected_workers=n))
    return asyncio.run(_launch(cfg, n, device, threads, log, on_workers_started))


async def _launch(
    cfg: RunConfig,
    n: int,
    device: str,
    threads: int | None,
    log: Callable[[str], None],
    on_workers_started: Callable[[list[subprocess.Popen]], None] | None,
) -> RunResult:
    token = secrets.token_hex(16)
    coordinator = Coordinator(cfg, token.encode(), host="127.0.0.1", port=0, log=log)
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
```

`src/dmodel/cli.py`:
```python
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
    return p


def _summary(result: RunResult) -> None:
    print(f"final loss {result.losses[-1]:.4f} after {len(result.losses)} steps; results in {result.run_dir}")


def _run_coordinator(cfg: RunConfig, bind: str | None) -> RunResult:
    host, port = parse_host_port(bind or cfg.cluster.coordinator)
    token = _token(cfg.cluster.token_env)

    async def main() -> RunResult:
        coordinator = Coordinator(cfg, token, host=host, port=port)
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
            _summary(_run_coordinator(load_config(args.config), args.bind))
        elif args.command == "launch-local":
            cfg = load_config(args.config)
            _summary(launch_local(cfg, workers=args.workers, device=args.device, threads=args.threads))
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
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration -v -W error::pytest.PytestUnhandledThreadExceptionWarning`
Expected: PASS (37 test, ~2 dk)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/coordinator.py src/dmodel/worker.py src/dmodel/launch.py src/dmodel/cli.py tests/integration/
git commit -m "fix: unique run directories, plain data-exhaustion and port errors, validated worker count" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: `StageRuntime.dry_run`

**Files:**
- Modify: `src/dmodel/stage.py`, `src/dmodel/inprocess.py` (tam içerikler aşağıda), `tests/helpers.py`
- Test: `tests/equivalence/test_dry_run.py` (yeni), `tests/unit/test_stage.py`

**Interfaces:**
- Produces: `stage.DRY_RUN_STEP = -1`; `StageRuntime.dry_run(batch=None) -> int | None` (öğrenme oranı 0 ile tam adım; optimizer/zamanlayıcı durumu, tamponlar, RNG ve gradyanlar geri yüklenir; CUDA'da tepe bellek baytı, CPU'da `None`); `train_pipeline_inprocess(..., dry_run=False)`; `tests.helpers.CountingSpec(dropout=0.0)`, `tests.helpers.regression_batches(steps, seed=0)`.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/helpers.py`'nin sonuna ekleyin:
```python
class _Counting(nn.Module):
    """Scales its output by a buffer that changes on every forward call, like BatchNorm statistics."""

    def __init__(self, d, dropout):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.register_buffer("calls", torch.zeros(()))

    def forward(self, x):
        self.calls += 1
        return self.drop(self.lin(x)) * (1.0 + 0.01 * self.calls)


class CountingSpec:
    """4 blocks whose result depends on how many forward passes ran before (and on the RNG when
    dropout > 0): any side effect a dry run leaves behind changes the training."""

    def __init__(self, dropout=0.0):
        self.dropout = dropout

    def num_blocks(self):
        return 4

    def build_block(self, i):
        if i == 0:
            return nn.Linear(4, 8)
        if i == 3:
            return nn.Linear(8, 4)
        return _Counting(8, self.dropout)

    def loss(self, out, labels):
        return ((out - labels) ** 2).mean()


def regression_batches(steps, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(8, 4, generator=g), torch.randn(8, 4, generator=g)) for _ in range(steps)]
```

`tests/equivalence/test_dry_run.py`:
```python
import pytest

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.partition import ManualPartitioner, WorkerInfo
from dmodel.spec import block_infos
from dmodel.verify import compare_training, train_reference
from tests.helpers import CountingSpec, regression_batches


@pytest.mark.parametrize("boundaries", [[0, 1, 4], [0, 2, 3, 4]])
@pytest.mark.parametrize("optimizer", ["adamw", "sgd"])
def test_a_dry_run_leaves_no_trace_in_the_training(boundaries, optimizer):
    spec = CountingSpec()
    workers = [WorkerInfo(f"w{i}") for i in range(len(boundaries) - 1)]
    plan = ManualPartitioner(boundaries).plan(block_infos(spec), workers)
    common = dict(
        seed=4, optimizer=optimizer, lr=1e-2, weight_decay=0.1, lr_schedule="cosine", warmup_steps=1,
        num_microbatches=2,
    )
    ref = train_reference(spec, regression_batches(3), **common)
    pipe = train_pipeline_inprocess(spec, regression_batches(3), plan, schedule="1f1b", dry_run=True, **common)
    report = compare_training(ref, pipe, rtol=0.0, atol=0.0)
    assert report.passed, str(report)
```

`tests/unit/test_stage.py`: `from dmodel.optim import build_optimizer` → `from dmodel.optim import build_optimizer, build_scheduler`; `from tests.helpers import TupleSpec` → `from tests.helpers import CountingSpec, TupleSpec, regression_batches`; sonuna ekleyin:
```python
def test_dry_run_undoes_every_side_effect():
    spec = CountingSpec(dropout=0.5)  # dropout makes the dry run consume random numbers
    blocks = build_blocks(spec, 0, 4, seed=0)
    params = [p for b in blocks for p in b.parameters()]
    opt = build_optimizer("adamw", params, 0.1, weight_decay=0.1)
    sched = build_scheduler(opt, "cosine", total_steps=10, warmup_steps=2)
    hub = MemoryHub()
    cfg = StageConfig(0, 1, 2, "gpipe", None, None)
    rt = StageRuntime(cfg, blocks, spec, hub.transport("a"), opt, scheduler=sched)
    before_params = [p.detach().clone() for p in params]
    before_buffers = [b.detach().clone() for blk in blocks for b in blk.buffers()]
    before_rng = torch.get_rng_state()
    before_lr = opt.param_groups[0]["lr"]

    peak = rt.dry_run(regression_batches(1)[0])

    assert peak is None  # CPU: no CUDA memory statistics
    assert all(torch.equal(a, p) for a, p in zip(before_params, params))
    assert all(torch.equal(a, b) for a, b in zip(before_buffers, [b for blk in blocks for b in blk.buffers()]))
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert opt.state_dict()["state"] == {} and opt.param_groups[0]["lr"] == before_lr
    assert sched.last_epoch == 0
    assert all(p.grad is None for p in params)
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/equivalence/test_dry_run.py tests/unit/test_stage.py -k "dry_run or trace" -v`
Expected: FAIL — `TypeError: train_pipeline_inprocess() got an unexpected keyword argument 'dry_run'` (4 kez) ve `AttributeError: 'StageRuntime' object has no attribute 'dry_run'`.

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/stage.py`:
```python
"""One pipeline stage: runs its blocks' forward/backward for every micro-batch, then steps."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .batching import split_microbatches, to_device
from .schedule import get_schedule
from .spec import ModelSpec, forward_chain
from .ties import TieLink, init_tied_values, sync_tied_grads
from .transport import Message, Transport

GradNormReducer = Callable[[int, float], float]  # (step, local sum of squares) -> global sum
DRY_RUN_STEP = -1  # step number of the dry run, so its messages never collide with real steps


@dataclass(frozen=True)
class StageConfig:
    stage_id: int
    num_stages: int
    num_microbatches: int
    schedule: str
    prev_peer: str | None
    next_peer: str | None
    recv_timeout: float = 60.0

    @property
    def is_first(self) -> bool:
        return self.stage_id == 0

    @property
    def is_last(self) -> bool:
        return self.stage_id == self.num_stages - 1


def _as_list(x: Any) -> list[torch.Tensor]:
    items = list(x) if isinstance(x, tuple) else [x]
    for t in items:
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"blocks must exchange tensors or tuples of tensors, got {type(t).__name__}")
    return items


class StageRuntime:
    def __init__(
        self,
        cfg: StageConfig,
        blocks: list[nn.Module],
        spec: ModelSpec,
        transport: Transport,
        optimizer: torch.optim.Optimizer,
        device: torch.device | str = "cpu",
        *,
        tie_links: list[TieLink] | None = None,
        max_grad_norm: float | None = None,
        grad_norm_reducer: GradNormReducer | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        on_grads_ready: Callable[[int], None] | None = None,
    ) -> None:
        if not cfg.is_first and cfg.prev_peer is None:
            raise ValueError("a non-first stage needs prev_peer")
        if not cfg.is_last and cfg.next_peer is None:
            raise ValueError("a non-last stage needs next_peer")
        if max_grad_norm is not None and grad_norm_reducer is None:
            raise ValueError("max_grad_norm needs a grad_norm_reducer")
        self.cfg = cfg
        self.blocks = blocks
        self.spec = spec
        self.transport = transport
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.on_grads_ready = on_grads_ready
        self.tie_links = tie_links or []
        self.max_grad_norm = max_grad_norm
        self.grad_norm_reducer = grad_norm_reducer
        self.scheduler = scheduler
        self.actions = get_schedule(cfg.schedule)(cfg.num_stages, cfg.stage_id, cfg.num_microbatches)
        self._params = list({id(p): p for b in blocks for p in b.parameters()}.values())
        # Tied copies on non-owner stages are left out of the norm so each tied parameter counts once.
        not_owned = {id(link.param) for link in self.tie_links if link.owner_stage != cfg.stage_id}
        self._norm_params = [p for p in self._params if id(p) not in not_owned]

    def setup(self) -> None:
        """One-time synchronisation before the first step: tied copies take the owner's value.
        Every stage of the pipeline must call it."""
        init_tied_values(self.tie_links, self.transport, self.cfg.stage_id, self.cfg.recv_timeout)

    def dry_run(self, batch: tuple[Any, torch.Tensor] | None = None) -> int | None:
        """One full step with learning rate 0, so out-of-memory errors show up before training
        instead of hours into it. Every side effect is undone afterwards: optimizer and scheduler
        state, gradients, buffers (e.g. BatchNorm statistics) and the RNG. Every stage must take
        part. Returns the peak CUDA memory in bytes on a CUDA device, else None."""
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        buffers = [(b, b.detach().clone()) for block in self.blocks for b in block.buffers()]
        optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        scheduler_state = copy.deepcopy(self.scheduler.state_dict()) if self.scheduler is not None else None
        for group in self.optimizer.param_groups:
            group["lr"] = 0.0  # SGD and AdamW leave the weights exactly unchanged at lr 0
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.run_step(DRY_RUN_STEP, batch)
        peak = torch.cuda.max_memory_allocated(self.device) if cuda else None
        self.optimizer.load_state_dict(optimizer_state)
        if self.scheduler is not None:
            self.scheduler.load_state_dict(scheduler_state)
        with torch.no_grad():
            for buffer, saved in buffers:
                buffer.copy_(saved)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        return peak

    def run_step(self, step: int, batch: tuple[Any, torch.Tensor] | None = None) -> float | None:
        """Run one synchronous training step. Stage 0 must receive the global batch.
        Returns the step loss on the last stage, None elsewhere."""
        cfg = self.cfg
        micro = None
        if cfg.is_first:
            if batch is None:
                raise ValueError("stage 0 needs the batch")
            micro = split_microbatches(batch[0], batch[1], cfg.num_microbatches)
        saved: dict[int, tuple[list[torch.Tensor], Any]] = {}
        loss_sum = 0.0
        for action in self.actions:
            if action.kind == "F":
                loss = self._forward(step, action.mb, micro[action.mb] if micro else None, saved)
                if loss is not None:
                    loss_sum += loss
            else:
                self._backward(step, action.mb, saved)
        self._finish_step(step)
        return loss_sum if cfg.is_last else None

    def _forward(self, step: int, mb: int, micro: tuple[Any, torch.Tensor] | None, saved: dict) -> float | None:
        cfg = self.cfg
        if cfg.is_first:
            x = to_device(micro[0], self.device)
            labels = micro[1]
            grad_inputs: list[torch.Tensor] = []
        else:
            msg = self.transport.mailbox.get(("act", step, mb), cfg.recv_timeout)
            grad_inputs = []
            feed = []
            for t, needs_grad in zip(msg.tensors, msg.header["requires_grad"]):
                t = t.to(self.device)
                if needs_grad:
                    grad_inputs.append(t.requires_grad_())
                    # Blocks get a copy: an in-place op (e.g. ReLU(inplace=True)) on a leaf that
                    # requires grad is an error, but works on the received activation in the reference.
                    t = t.clone()
                feed.append(t)
            x = tuple(feed) if msg.header["is_tuple"] else feed[0]
            labels = msg.aux[0]
        out = forward_chain(self.blocks, x)
        if cfg.is_last:
            loss = self.spec.loss(out, labels.to(self.device)) / cfg.num_microbatches
            saved[mb] = (grad_inputs, loss)
            return loss.item()
        outs = _as_list(out)
        self.transport.send(
            cfg.next_peer,
            Message(
                {
                    "key": ["act", step, mb],
                    "is_tuple": isinstance(out, tuple),
                    # Only outputs that carry autograd history need a gradient back; constants
                    # (e.g. a float attention mask) must not cost backward compute or traffic.
                    "requires_grad": [o.requires_grad for o in outs],
                },
                tensors=[o.detach() for o in outs],
                aux=[labels],
            ),
        )
        saved[mb] = (grad_inputs, [o for o in outs if o.requires_grad])
        return None

    def _backward(self, step: int, mb: int, saved: dict) -> None:
        cfg = self.cfg
        grad_inputs, payload = saved.pop(mb)
        if cfg.is_last:
            payload.backward()
        else:
            msg = self.transport.mailbox.get(("grad", step, mb), cfg.recv_timeout)
            pairs = [(payload[i], g.to(self.device)) for i, g in zip(msg.header["indices"], msg.tensors)]
            if pairs:
                torch.autograd.backward([o for o, _ in pairs], [g for _, g in pairs])
        if not cfg.is_first:
            # Only inputs that actually received a gradient are sent back, so a parameter that
            # does not influence the loss keeps grad=None exactly as in single-process training.
            indices = [i for i, t in enumerate(grad_inputs) if t.grad is not None]
            self.transport.send(
                cfg.prev_peer,
                Message({"key": ["grad", step, mb], "indices": indices}, tensors=[grad_inputs[i].grad for i in indices]),
            )

    def _finish_step(self, step: int) -> None:
        if self.tie_links:
            sync_tied_grads(self.tie_links, self.transport, self.cfg.stage_id, step, self.cfg.recv_timeout)
        if self.on_grads_ready is not None:
            self.on_grads_ready(step)
        if self.max_grad_norm is not None:
            self._clip_grads(step)
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _clip_grads(self, step: int) -> None:
        local = math.fsum(float(p.grad.detach().double().pow(2).sum()) for p in self._norm_params if p.grad is not None)
        total_norm = math.sqrt(self.grad_norm_reducer(step, local))
        coef = min(1.0, self.max_grad_norm / (total_norm + 1e-6))  # same formula as clip_grad_norm_
        if coef < 1.0:
            for p in self._params:
                if p.grad is not None:
                    p.grad.mul_(coef)
```

`src/dmodel/inprocess.py`:
```python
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
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/equivalence tests/unit -v`
Expected: PASS (tümü; CUDA yoksa 3 test SKIPPED)

- [ ] **Step 5: Testlerin gerçekten yakaladığını doğrula (mutasyon)**

`stage.py`'de sırayla şu satırlardan birini geçici olarak `pass` yapıp `tests/equivalence/test_dry_run.py tests/unit/test_stage.py -k "dry_run or trace"`'ı çalıştırın, sonra geri alın:
- `buffer.copy_(saved)` → Expected: 5 FAIL
- `self.optimizer.load_state_dict(optimizer_state)` → Expected: 3 FAIL (SGD'nin durumu olmadığından onun 2 testi geçer)
- `torch.set_rng_state(cpu_rng)` → Expected: 1 FAIL
Sonra: `git diff --stat src/dmodel/stage.py` yalnızca bu görevin değişikliğini göstermeli; testler yeniden PASS.

- [ ] **Step 6: Commit**

```bash
git add src/dmodel/stage.py src/dmodel/inprocess.py tests/helpers.py tests/equivalence/test_dry_run.py tests/unit/test_stage.py
git commit -m "feat: add a side-effect-free dry run step to the stage runtime" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Deneme adımı dağıtık akışta

**Files:**
- Modify: `src/dmodel/coordinator.py`, `src/dmodel/worker.py` (tam içerikler aşağıda)
- Test: `tests/integration/specs.py`, `tests/integration/test_launch_local.py`

**Interfaces:**
- Produces: kontrol mesajları `dry_run` (koordinatör → worker) ve `dry_run_done{step: -1, peak_memory_bytes}`; koordinatör `READY`'den sonra deneme adımını yaptırır, CUDA tepe belleğini ve `dry run passed`'i log'a yazar; `Coordinator._collect(step, done, phase, num_stages) -> dict[name, header]`; bellek yetersizliğinde `WorkerError("stage S ran out of memory during the dry run (…); try fewer micro-batches, a smaller global batch, or moving blocks to workers with more memory")`.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/specs.py`: `import time` satırının altına boş satır + `import torch` ekleyin; sonuna ekleyin:
```python
class _OutOfMemory(TinyGPTSpec):
    def loss(self, logits, labels):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")


def oom_spec(cfg):
    return _OutOfMemory(cfg)
```

`tests/integration/test_launch_local.py`'de `test_three_worker_processes_match_the_reference_bit_for_bit`'in ilk üç satırını şununla değiştirin:
```python
    cfg = _cfg(tmp_path, schedule="1f1b")
    logs = []
    result = launch_local(cfg, threads=1, log=logs.append)
    assert any("dry run passed" in line for line in logs)  # and it left no trace: equal losses below
    assert result.losses == _reference(cfg).losses
```
Dosyanın sonuna ekleyin:
```python
def test_running_out_of_memory_is_reported_by_the_dry_run(tmp_path):
    cfg = _cfg(tmp_path, spec="tests.integration.specs:oom_spec")
    with pytest.raises(CoordinatorError, match="ran out of memory during the dry run.*fewer micro-batches"):
        launch_local(cfg, threads=1, log=_quiet)
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_launch_local.py -k "bit_for_bit or out_of_memory" -v`
Expected: FAIL — `dry run passed` yok; bellek hatası `failed while running step 0: OutOfMemoryError` olarak görünüyor.

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/coordinator.py`:
```python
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
    losses: list[float]
    plan: PartitionPlan
    run_dir: Path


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
    ) -> None:
        self.cfg = cfg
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

    @property
    def expected(self) -> int:
        return self.cfg.cluster.expected_workers

    async def start(self) -> int:
        """Check that the run can be planned, then start accepting workers; returns the bound port.
        A broken configuration raises CoordinatorError here, before any worker joins."""
        self._prepare()
        self._server = await asyncio.start_server(self._on_connect, self._host, self._port)
        port = self._server.sockets[0].getsockname()[1]
        self._log(f"coordinator listening on {self._host}:{port}, waiting for {self.expected} workers")
        return port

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
        except Exception as e:
            raise CoordinatorError(f"the run cannot start: {type(e).__name__}: {e}") from e

    def _partitioner(self) -> EqualParamsPartitioner | ManualPartitioner:
        p = self.cfg.partition
        return ManualPartitioner(p.boundaries) if p.strategy == "manual" else EqualParamsPartitioner()

    async def close(self) -> None:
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
            await write_message(writer, Message({"type": "welcome"}))
            self._log(f"worker {name} registered ({len(self._workers)}/{self.expected}), data {host}:{port}, {device}")
            if len(self._workers) == self.expected:
                self._all_registered.set()
            while True:
                await self._events.put((name, await read_message(reader, max_payload_bytes=0)))
        except AuthError:
            self._log("rejected a connection with a wrong token")
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError, FramingError):
            pass
        finally:
            if name is not None:
                if self._all_registered.is_set():
                    await self._events.put((name, None))  # None = disconnected
                else:
                    # Left while we were still waiting for the others: free its name and its slot.
                    del self._workers[name]
                    self._log(f"worker {name} left before the run started")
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

        losses: list[float] = []
        with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as metrics:
            for step in range(cfg.run.steps):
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
        await self._broadcast({"type": "shutdown"})
        self._log(f"done, results in {run_dir}")
        return RunResult(losses, plan, run_dir)

    async def _next_event(self, phase: str) -> tuple[str, Message]:
        name, msg = await self._events.get()
        if msg is None:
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
```

`src/dmodel/worker.py`:
```python
"""A worker process: registers with the coordinator, builds its stage, and trains it."""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch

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
        log(f"[{opts.name}] registered, waiting for the other workers")
        assign = control.recv()
        _raise_if_stopped(assign.header)
        try:
            stage, make_batches = _setup(assign.header, transport, control, opts)
            total_steps = RunConfig.from_dict(assign.header["config"]).run.steps
            control.send({"type": "ready"})
            log(f"[{opts.name}] stage {stage.cfg.stage_id} ready")
            _train(stage, make_batches, control, total_steps)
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


def _setup(
    header: dict[str, Any], transport: TcpTransport, control: ControlClient, opts: WorkerOptions
) -> tuple[StageRuntime, Callable[[], Iterator] | None]:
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
    return stage, make_batches


def _train(
    stage: StageRuntime, make_batches: Callable[[], Iterator] | None, control: ControlClient, total_steps: int
) -> None:
    batches = make_batches() if make_batches is not None else None
    while True:
        msg = control.recv()
        kind = msg.header.get("type")
        try:
            if kind == "dry_run":
                _dry_run(stage, make_batches, control)
            elif kind == "step":
                step = msg.header["step"]
                batch = None
                if batches is not None:
                    batch = next(batches, None)
                    if batch is None:
                        raise WorkerError(f"data.fn produced only {step} batches but run.steps = {total_steps}")
                loss = stage.run_step(step, batch)
                control.send({"type": "step_done", "step": step, "loss": loss})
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


def _dry_run(stage: StageRuntime, make_batches: Callable[[], Iterator] | None, control: ControlClient) -> None:
    batch = None
    if make_batches is not None:
        batch = next(make_batches(), None)  # a fresh iterator: training still starts with the first batch
        if batch is None:
            raise WorkerError("data.fn produced no batches")
    try:
        peak = stage.dry_run(batch)
    except torch.OutOfMemoryError as e:
        raise WorkerError(
            f"stage {stage.cfg.stage_id} ran out of memory during the dry run ({e}); try fewer micro-batches, "
            "a smaller global batch, or moving blocks to workers with more memory"
        ) from e
    control.send({"type": "dry_run_done", "step": DRY_RUN_STEP, "peak_memory_bytes": peak})
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration -v -W error::pytest.PytestUnhandledThreadExceptionWarning`
Expected: PASS (38 test). Bit bit eşitlik testi deneme adımının süreçler arasında da iz bırakmadığını gösterir.

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/coordinator.py src/dmodel/worker.py tests/integration/specs.py tests/integration/test_launch_local.py
git commit -m "feat: run a dry step before training and report out-of-memory clearly" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Kalp atışı

**Files:**
- Modify: `src/dmodel/coordinator.py`, `src/dmodel/control.py`, `src/dmodel/worker.py` (tam içerikler aşağıda)
- Test: `tests/integration/test_coordinator.py`, `tests/integration/specs.py`, `tests/integration/test_launch_local.py`

**Interfaces:**
- Produces: `welcome{heartbeat_interval = cluster.heartbeat_timeout / 4}`; worker → koordinatör `heartbeat` (IO thread'den); `ControlClient.start_heartbeat(interval)`; koordinatörün bekçi görevi `heartbeat_timeout` boyunca hiçbir şey duyulmayan worker'ın bağlantısını kapatır: çalıştırma sırasında `abort("worker X stopped responding (nothing heard for N s) while …")`, eğitim başlamadan önce ise ad ve yer boşaltılır (`X stopped responding before the run started`).

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/test_coordinator.py`'de `_cfg`'nin imzasını `def _cfg(expected=2, heartbeat_timeout=10.0, **partition):`, içindeki cluster satırını `"cluster": {"expected_workers": expected, "heartbeat_timeout": heartbeat_timeout},` yapın; sonuna ekleyin:
```python
def test_a_worker_that_falls_silent_during_the_run_stops_it():
    # A machine that loses power sends no TCP FIN; only the missing heartbeats reveal it.
    async def scenario():
        coordinator = Coordinator(_cfg(expected=1, heartbeat_timeout=1.0), b"tok", host="127.0.0.1", port=0,
                                  log=lambda _: None)
        port = await coordinator.start()
        reply, writer = await _register(port, b"tok", "mute")  # registers, then never speaks again
        assert reply["type"] == "welcome" and reply["heartbeat_interval"] == 0.25
        with pytest.raises(CoordinatorError, match="mute stopped responding"):
            await asyncio.wait_for(coordinator.run(), 10)
        writer.close()
        await coordinator.close()

    asyncio.run(scenario())


def test_a_worker_that_falls_silent_before_the_run_frees_its_slot():
    async def scenario():
        logs = []
        coordinator = Coordinator(_cfg(expected=2, heartbeat_timeout=0.5), b"tok", host="127.0.0.1", port=0,
                                  log=logs.append)
        port = await coordinator.start()
        _, writer = await _register(port, b"tok", "pc-1")
        await asyncio.sleep(1.5)
        again, writer2 = await _register(port, b"tok", "pc-1")
        assert again["type"] == "welcome", again
        assert any("pc-1 stopped responding before the run started" in line for line in logs)
        writer.close()
        writer2.close()
        await coordinator.close()

    asyncio.run(scenario())
```

`tests/integration/specs.py`'nin sonuna ekleyin:
```python
class _VerySlow(TinyGPTSpec):
    def loss(self, logits, labels):
        time.sleep(1.5)  # longer than the heartbeat timeout used by the test
        return super().loss(logits, labels)


def very_slow_spec(cfg):
    return _VerySlow(cfg)
```

`tests/integration/test_launch_local.py`'nin sonuna ekleyin:
```python
def test_long_steps_do_not_look_like_a_dead_worker(tmp_path):
    # Heartbeats come from the IO thread, so a stage busy computing for longer than the
    # heartbeat timeout still counts as alive.
    cfg = _cfg(tmp_path, steps=2, spec="tests.integration.specs:very_slow_spec")
    cfg = dataclasses.replace(cfg, cluster=dataclasses.replace(cfg.cluster, heartbeat_timeout=1.0))
    assert len(launch_local(cfg, threads=1, log=_quiet).losses) == 2
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_coordinator.py -k silent -v`
Expected: FAIL — `KeyError: 'heartbeat_interval'` ve yeniden kayıt `reject`. (`test_long_steps_do_not_look_like_a_dead_worker` bu noktada geçer: kalp atışı olmadığı için yanlış alarm da yok. Bekçi eklendikten sonra yanlış alarm vermediğini koruyan bir güvence testidir.)

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/coordinator.py`:
```python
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
    losses: list[float]
    plan: PartitionPlan
    run_dir: Path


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
    ) -> None:
        self.cfg = cfg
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
        except Exception as e:
            raise CoordinatorError(f"the run cannot start: {type(e).__name__}: {e}") from e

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

        losses: list[float] = []
        with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as metrics:
            for step in range(cfg.run.steps):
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
        await self._broadcast({"type": "shutdown"})
        self._log(f"done, results in {run_dir}")
        return RunResult(losses, plan, run_dir)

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
```

`src/dmodel/control.py`:
```python
"""Worker side of the control plane: one authenticated connection to the coordinator.

Control messages are small JSON headers with a "type":
  worker -> coordinator: register, ready, step_done, norm, error, heartbeat
  coordinator -> worker: welcome, reject, assign, step, norm_total, shutdown, abort
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
from collections.abc import Callable
from typing import Any

from .transport import IOThread, MailboxClosed, Message
from .transport.auth import client_handshake
from .transport.stream import read_message, write_message


class ControlClient:
    def __init__(self, io: IOThread, token: bytes, *, timeout: float = 10.0) -> None:
        self._io = io
        self._token = token
        self._timeout = timeout
        self._inbox: queue.Queue[Message] = queue.Queue()
        self._norms: queue.Queue[Message] = queue.Queue()
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task | None = None
        self._heartbeat: concurrent.futures.Future | None = None
        self._abort_callbacks: list[Callable[[str], None]] = []
        self.local_host: str | None = None
        self.abort_reason: str | None = None

    def on_abort(self, fn: Callable[[str], None]) -> None:
        """fn(reason) runs on the IO thread when the run is aborted or the coordinator is lost."""
        self._abort_callbacks.append(fn)

    def connect(self, host: str, port: int, timeout: float) -> None:
        """Connect, retrying until timeout so workers may start before the coordinator."""
        self._io.run(self._connect(host, port, timeout))

    async def _connect(self, host: str, port: int, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            try:
                remaining = max(0.1, deadline - loop.time())
                reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), remaining)
                break
            except (OSError, asyncio.TimeoutError) as e:
                if loop.time() >= deadline:
                    raise ConnectionError(
                        f"cannot reach the coordinator at {host}:{port} within {timeout:.0f} s ({e})"
                    ) from None
                await asyncio.sleep(0.5)
        await client_handshake(reader, writer, self._token, self._timeout)
        self._writer = writer
        self.local_host = writer.get_extra_info("sockname")[0]
        self._reader_task = loop.create_task(self._read_loop(reader))

    async def _read_loop(self, reader: asyncio.StreamReader) -> None:
        try:
            while True:
                msg = await read_message(reader, max_payload_bytes=0)
                kind = msg.header.get("type")
                if kind == "abort":
                    self._abort(str(msg.header.get("reason", "aborted by the coordinator")))
                elif kind == "norm_total":
                    self._norms.put(msg)
                else:
                    self._inbox.put(msg)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - end of stream, reset or garbage all mean the same here
            self._abort("lost the connection to the coordinator")

    def _abort(self, reason: str) -> None:
        if self.abort_reason is None:
            self.abort_reason = reason
            for fn in self._abort_callbacks:
                fn(reason)
        msg = Message({"type": "abort", "reason": self.abort_reason})
        self._inbox.put(msg)
        self._norms.put(msg)

    def send(self, header: dict[str, Any]) -> None:
        """Send one control message and wait until it is handed to the socket."""
        if self._writer is None:
            raise ConnectionError("not connected to the coordinator")
        self._io.run(write_message(self._writer, Message(header)), timeout=self._timeout)

    def start_heartbeat(self, interval: float) -> None:
        """Send a heartbeat every `interval` seconds from the IO thread, so a stage busy computing
        still counts as alive while a vanished machine is noticed by the coordinator."""

        async def beat() -> None:
            try:
                while True:
                    await asyncio.sleep(interval)
                    await write_message(self._writer, Message({"type": "heartbeat"}))
            except (ConnectionError, RuntimeError):
                pass  # the coordinator is gone; the reader loop reports it

        self._heartbeat = self._io.submit(beat())

    def recv(self, timeout: float | None = None) -> Message:
        try:
            return self._inbox.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no message from the coordinator within {timeout} s") from None

    def reduce_norm(self, step: int, value: float, timeout: float) -> float:
        """Contribute this stage's squared gradient norm; returns the sum over all stages."""
        self.send({"type": "norm", "step": step, "value": value})
        try:
            msg = self._norms.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no gradient-norm total for step {step} within {timeout} s") from None
        if msg.header.get("type") == "abort":
            raise MailboxClosed(str(msg.header.get("reason")))
        if msg.header.get("step") != step:
            raise RuntimeError(f"gradient-norm total for step {msg.header.get('step')}, expected {step}")
        return float(msg.header["total"])

    def close(self) -> None:
        if self._heartbeat is not None:
            self._heartbeat.cancel()

        async def _close() -> None:
            if self._reader_task is not None:
                self._reader_task.cancel()
            if self._writer is not None:
                self._writer.close()

        try:
            self._io.run(_close(), timeout=5)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass
```

`src/dmodel/worker.py`:
```python
"""A worker process: registers with the coordinator, builds its stage, and trains it."""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import torch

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
            stage, make_batches = _setup(assign.header, transport, control, opts)
            total_steps = RunConfig.from_dict(assign.header["config"]).run.steps
            control.send({"type": "ready"})
            log(f"[{opts.name}] stage {stage.cfg.stage_id} ready")
            _train(stage, make_batches, control, total_steps)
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


def _setup(
    header: dict[str, Any], transport: TcpTransport, control: ControlClient, opts: WorkerOptions
) -> tuple[StageRuntime, Callable[[], Iterator] | None]:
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
    return stage, make_batches


def _train(
    stage: StageRuntime, make_batches: Callable[[], Iterator] | None, control: ControlClient, total_steps: int
) -> None:
    batches = make_batches() if make_batches is not None else None
    while True:
        msg = control.recv()
        kind = msg.header.get("type")
        try:
            if kind == "dry_run":
                _dry_run(stage, make_batches, control)
            elif kind == "step":
                step = msg.header["step"]
                batch = None
                if batches is not None:
                    batch = next(batches, None)
                    if batch is None:
                        raise WorkerError(f"data.fn produced only {step} batches but run.steps = {total_steps}")
                loss = stage.run_step(step, batch)
                control.send({"type": "step_done", "step": step, "loss": loss})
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


def _dry_run(stage: StageRuntime, make_batches: Callable[[], Iterator] | None, control: ControlClient) -> None:
    batch = None
    if make_batches is not None:
        batch = next(make_batches(), None)  # a fresh iterator: training still starts with the first batch
        if batch is None:
            raise WorkerError("data.fn produced no batches")
    try:
        peak = stage.dry_run(batch)
    except torch.OutOfMemoryError as e:
        raise WorkerError(
            f"stage {stage.cfg.stage_id} ran out of memory during the dry run ({e}); try fewer micro-batches, "
            "a smaller global batch, or moving blocks to workers with more memory"
        ) from e
    control.send({"type": "dry_run_done", "step": DRY_RUN_STEP, "peak_memory_bytes": peak})
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration -v -W error::pytest.PytestUnhandledThreadExceptionWarning`
Expected: PASS (41 test, ~2.5 dk)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/coordinator.py src/dmodel/control.py src/dmodel/worker.py tests/integration/
git commit -m "feat: detect vanished workers with heartbeats from the IO thread" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Checkpoint modülü

**Files:**
- Create: `src/dmodel/checkpoint.py`
- Modify: `pyproject.toml` (bağımlılık)
- Test: `tests/unit/test_checkpoint.py` (yeni)

**Interfaces:**
- Produces: `CheckpointError(ValueError)`; `block_file(i)`, `optim_file(i)`, `rng_file(stage_id)`; `save_stage(directory, stage, block_start) -> list[str]`; `load_stage(directory, stage, block_start, *, restore_rng: bool)` (yanlış modelde `CheckpointError("block i does not match the checkpoint …")`); `write_manifest(directory, dict)` (atomik, `format: 1` ekler); `read_manifest(directory) -> dict` (manifest yoksa `CheckpointError("… is not a complete checkpoint …")`).

- [ ] **Step 1: Bağımlılığı ekle**

`pyproject.toml`'da `dependencies = ["torch>=2.3", "numpy>=1.26"]` → `dependencies = ["torch>=2.3", "numpy>=1.26", "safetensors>=0.4"]`; sonra `.venv/Scripts/python -m pip install -e ".[dev]"`.

- [ ] **Step 2: Başarısız testleri yaz**

`tests/unit/test_checkpoint.py`:
```python
import json

import pytest
import torch

from dmodel.checkpoint import (
    CheckpointError,
    block_file,
    load_stage,
    optim_file,
    read_manifest,
    rng_file,
    save_stage,
    write_manifest,
)
from dmodel.optim import build_optimizer
from dmodel.spec import build_blocks
from dmodel.stage import StageConfig, StageRuntime
from dmodel.transport import MemoryHub
from dmodel.verify import named_block_params
from tests.helpers import CountingSpec, TupleSpec, regression_batches


def _stage(spec, start, end, *, seed=0, optimizer="adamw"):
    """A stand-alone stage owning blocks [start, end); only the first one is ever run."""
    blocks = build_blocks(spec, start, end, seed=seed)
    params = list({id(p): p for b in blocks for p in b.parameters()}.values())
    opt = build_optimizer(optimizer, params, 0.05, weight_decay=0.1)
    return StageRuntime(StageConfig(0, 1, 2, "gpipe", None, None), blocks, spec, MemoryHub().transport("x"), opt)


def _trained(spec, steps=3):
    stage = _stage(spec, 0, spec.num_blocks())
    for step, batch in enumerate(regression_batches(steps)):
        stage.run_step(step, batch)
    return stage


def test_save_writes_weights_and_optimizer_state_per_block(tmp_path):
    spec = CountingSpec()
    files = save_stage(tmp_path, _trained(spec), block_start=0)
    expected = [block_file(i) for i in range(4)] + [optim_file(i) for i in range(4)] + [rng_file(0)]
    assert sorted(files) == sorted(expected)
    assert all((tmp_path / f).is_file() for f in files)


def test_a_checkpoint_loads_into_a_different_partition(tmp_path):
    spec = CountingSpec()
    trained = _trained(spec)
    save_stage(tmp_path, trained, block_start=0)
    first, second = _stage(spec, 0, 2, seed=99), _stage(spec, 2, 4, seed=99)  # other weights
    load_stage(tmp_path, first, block_start=0, restore_rng=False)
    load_stage(tmp_path, second, block_start=2, restore_rng=False)

    want = named_block_params(trained.blocks, 0)
    got = {**named_block_params(first.blocks, 0), **named_block_params(second.blocks, 2)}
    assert want.keys() == got.keys()
    for key in want:
        assert torch.equal(got[key], want[key]), key
        for name, value in trained.optimizer.state[want[key]].items():
            loaded = (first if int(key.split(".")[0]) < 2 else second).optimizer.state[got[key]][name]
            assert torch.equal(loaded, value), (key, name)
    want_buffers = [b for blk in trained.blocks for b in blk.buffers()]
    got_buffers = [b for blk in first.blocks + second.blocks for b in blk.buffers()]
    assert all(torch.equal(a, b) for a, b in zip(want_buffers, got_buffers))  # e.g. BatchNorm statistics


def test_rng_state_is_restored_only_when_asked(tmp_path):
    spec = CountingSpec()
    stage = _trained(spec, steps=1)
    torch.manual_seed(123)
    saved = torch.get_rng_state()
    save_stage(tmp_path, stage, block_start=0)
    torch.manual_seed(456)
    load_stage(tmp_path, stage, block_start=0, restore_rng=False)
    assert not torch.equal(torch.get_rng_state(), saved)
    load_stage(tmp_path, stage, block_start=0, restore_rng=True)
    assert torch.equal(torch.get_rng_state(), saved)


def test_a_checkpoint_of_another_model_is_refused(tmp_path):
    save_stage(tmp_path, _trained(CountingSpec(), steps=1), block_start=0)
    other = _stage(TupleSpec(), 0, 4)
    with pytest.raises(CheckpointError, match="block 0 does not match"):
        load_stage(tmp_path, other, block_start=0, restore_rng=False)


def test_manifest_round_trip_and_incomplete_checkpoints(tmp_path):
    write_manifest(tmp_path, {"completed_steps": 3, "plan": [[0, "a", 0, 4]]})
    manifest = read_manifest(tmp_path)
    assert manifest["completed_steps"] == 3 and manifest["format"] == 1
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(CheckpointError, match="not a complete checkpoint"):
        read_manifest(tmp_path / "missing")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": 99}))
    with pytest.raises(CheckpointError, match="format"):
        read_manifest(tmp_path)
```

- [ ] **Step 3: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_checkpoint.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.checkpoint'`

- [ ] **Step 4: Uygulamayı yaz**

`src/dmodel/checkpoint.py`:
```python
"""Block-wise checkpoints: a run saved with one partition plan can resume with another.

Per block i: block_<i>.safetensors (weights and buffers, by name) and block_<i>.optim.safetensors
(optimizer state, by parameter name). Per stage: stage_<s>.rng.safetensors. The coordinator
writes manifest.json last; a directory without it is an incomplete checkpoint.
No pickle anywhere: safetensors files and JSON only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .stage import StageRuntime

CHECKPOINT_FORMAT = 1
MANIFEST = "manifest.json"


class CheckpointError(ValueError):
    """The checkpoint is incomplete, of another format, or does not fit the model."""


def block_file(index: int) -> str:
    return f"block_{index:04d}.safetensors"


def optim_file(index: int) -> str:
    return f"block_{index:04d}.optim.safetensors"


def rng_file(stage_id: int) -> str:
    return f"stage_{stage_id}.rng.safetensors"


def _cpu(t: torch.Tensor) -> torch.Tensor:
    # Clones also split tied tensors, which safetensors refuses to store as shared memory.
    return t.detach().to("cpu").clone().contiguous()


def save_stage(directory: str | Path, stage: StageRuntime, block_start: int) -> list[str]:
    """Write this stage's blocks, their optimizer state and the stage's RNG state.
    Returns the names of the files written."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for offset, block in enumerate(stage.blocks):
        index = block_start + offset
        save_file({k: _cpu(v) for k, v in block.state_dict().items()}, directory / block_file(index))
        optimizer_state = {}
        for name, param in block.named_parameters(remove_duplicate=False):
            for key, value in stage.optimizer.state.get(param, {}).items():
                optimizer_state[f"{name}::{key}"] = _cpu(value if torch.is_tensor(value) else torch.tensor(value))
        save_file(optimizer_state, directory / optim_file(index))
        files += [block_file(index), optim_file(index)]
    rng = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng.update({f"cuda{i}": s for i, s in enumerate(torch.cuda.get_rng_state_all())})
    save_file(rng, directory / rng_file(stage.cfg.stage_id))
    files.append(rng_file(stage.cfg.stage_id))
    return files


def load_stage(directory: str | Path, stage: StageRuntime, block_start: int, *, restore_rng: bool) -> None:
    """Load weights, buffers and optimizer state for this stage's blocks, whatever plan saved
    them. restore_rng: also restore the RNG (only meaningful when the plan is unchanged)."""
    directory = Path(directory)
    for offset, block in enumerate(stage.blocks):
        index = block_start + offset
        try:
            block.load_state_dict(load_file(directory / block_file(index), device=str(stage.device)))
        except (RuntimeError, FileNotFoundError) as e:
            raise CheckpointError(f"block {index} does not match the checkpoint in {directory}: {e}") from None
        saved = load_file(directory / optim_file(index))
        for name, param in block.named_parameters(remove_duplicate=False):
            entries = {
                key.split("::", 1)[1]: value if key.endswith("::step") else value.to(param.device)
                for key, value in saved.items()
                if key.split("::", 1)[0] == name
            }
            if entries:
                stage.optimizer.state[param] = entries
    if restore_rng:
        rng = load_file(directory / rng_file(stage.cfg.stage_id))
        torch.set_rng_state(rng["cpu"])
        cuda = [rng[k] for k in sorted(rng) if k.startswith("cuda")]
        if cuda and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda)


def write_manifest(directory: str | Path, manifest: dict[str, Any]) -> None:
    """Write manifest.json atomically; only then does the directory count as a checkpoint."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps({"format": CHECKPOINT_FORMAT, **manifest}, indent=2), encoding="utf-8")
    os.replace(tmp, directory / MANIFEST)


def read_manifest(directory: str | Path) -> dict[str, Any]:
    path = Path(directory) / MANIFEST
    if not path.is_file():
        raise CheckpointError(f"{directory} is not a complete checkpoint (no {MANIFEST})")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path} has checkpoint format {manifest.get('format')!r}, expected {CHECKPOINT_FORMAT}")
    return manifest
```

- [ ] **Step 5: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_checkpoint.py -v -W error`
Expected: PASS (5 test, uyarısız)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/dmodel/checkpoint.py tests/unit/test_checkpoint.py
git commit -m "feat: add block-wise safetensors checkpoints that any partition can load" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Checkpoint alma ve `--resume`

**Files:**
- Modify: `src/dmodel/coordinator.py`, `src/dmodel/worker.py`, `src/dmodel/launch.py`, `src/dmodel/cli.py` (tam içerikler aşağıda)
- Test: `tests/integration/test_launch_local.py`, `tests/integration/test_cli.py`

**Interfaces:**
- Produces:
  - Kontrol mesajları: `save{step, dir}` → `saved{step, files, scheduler}` (zamanlayıcı durumu stage 0'dan); `load{step, dir, completed_steps, plan, scheduler}` → `loaded{step}`
  - `checkpoint.every_steps > 0` ise her N adımda ve son adımdan sonra `<checkpoint.dir>/<run_dir adı>/step_<NNNNNN>/`; manifest: `completed_steps, num_blocks, plan, model {spec, config}, scheduler, files`
  - `Coordinator(..., resume=None)`: `start()` içinde manifesti doğrular (aynı model, aynı blok sayısı, `completed_steps < run.steps`); deneme adımından sonra `load` yaptırır; eğitim `completed_steps`'ten sürer. RNG yalnızca stage aynı blokları tutuyorsa geri yüklenir. Stage 0 veri akışında `completed_steps` batch atlar.
  - `RunResult.first_step: int = 0`, `RunResult.checkpoints: list[Path]`; `launch_local(..., resume=None)`; CLI `--resume DIR` (`coordinator` ve `launch-local`); özet satırı toplam adımı yazar.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/test_launch_local.py`'nin sonuna ekleyin:
```python
def _with_checkpoints(cfg, tmp_path, every):
    return dataclasses.replace(
        cfg, checkpoint=dataclasses.replace(cfg.checkpoint, every_steps=every, dir=str(tmp_path / "ckpt"))
    )


def test_resuming_continues_bit_for_bit_even_with_fewer_workers(tmp_path):
    cfg = _with_checkpoints(_cfg(tmp_path, steps=6), tmp_path, every=3)
    full = launch_local(cfg, threads=1, log=_quiet)
    assert [p.name for p in full.checkpoints] == ["step_000003", "step_000006"]
    same = launch_local(cfg, threads=1, log=_quiet, resume=full.checkpoints[0])
    assert same.first_step == 3 and same.losses == full.losses[3:]
    fewer = launch_local(cfg, workers=2, threads=1, log=_quiet, resume=full.checkpoints[0])  # new partition
    assert fewer.losses == full.losses[3:]


def test_a_run_killed_mid_training_resumes_from_its_last_checkpoint(tmp_path):
    cfg = _with_checkpoints(_cfg(tmp_path, steps=8, spec="tests.integration.specs:slow_spec"), tmp_path, every=2)
    procs, killed = [], []

    def log(line):
        if line.startswith("step 5/") and not killed:
            procs[1].kill()
            killed.append(True)

    with pytest.raises(CoordinatorError, match="local-1"):
        launch_local(cfg, threads=1, log=log, on_workers_started=procs.extend)
    latest = max(p.parent for p in (tmp_path / "ckpt").glob("*/step_*/manifest.json"))
    assert latest.name == "step_000004"
    resumed = launch_local(cfg, threads=1, log=_quiet, resume=latest)
    assert resumed.losses == _reference(cfg).losses[4:]


def test_resume_refuses_incomplete_or_finished_checkpoints(tmp_path):
    cfg = _with_checkpoints(_cfg(tmp_path, steps=2), tmp_path, every=2)
    started = []
    with pytest.raises(CoordinatorError, match="not a complete checkpoint"):
        launch_local(cfg, log=_quiet, resume=tmp_path / "nothing", on_workers_started=started.append)
    done = launch_local(cfg, threads=1, log=_quiet)
    with pytest.raises(CoordinatorError, match="already completed 2 steps"):
        launch_local(cfg, log=_quiet, resume=done.checkpoints[-1], on_workers_started=started.append)
    assert started == []  # both refused before any worker started
```

`tests/integration/test_cli.py`'nin sonuna ekleyin:
```python
def test_launch_local_resumes_from_a_checkpoint(tmp_path):
    base = Path("examples/tiny_gpt/run.toml").read_text().replace('output_dir = "runs"', f'output_dir = "{tmp_path.as_posix()}"')
    checkpoints = f'\n[checkpoint]\nevery_steps = 2\ndir = "{(tmp_path / "ckpt").as_posix()}"\n'
    first, longer = tmp_path / "first.toml", tmp_path / "longer.toml"
    first.write_text(base.replace("steps = 30", "steps = 2") + checkpoints)
    longer.write_text(base.replace("steps = 30", "steps = 4") + checkpoints)
    assert _dmodel("launch-local", "--config", str(first), "--workers", "2", "--threads", "1").returncode == 0
    (saved,) = (tmp_path / "ckpt").glob("*/step_000002")
    result = _dmodel("launch-local", "--config", str(longer), "--workers", "2", "--threads", "1", "--resume", str(saved))
    assert result.returncode == 0, result.stderr
    assert "resumed from" in result.stdout and "step 4/4" in result.stdout and "step 1/4" not in result.stdout
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_launch_local.py tests/integration/test_cli.py -k "resum" -v`
Expected: FAIL — `AttributeError: 'RunResult' object has no attribute 'checkpoints'`, `TypeError: launch_local() got an unexpected keyword argument 'resume'`, CLI'da `unrecognized arguments: --resume`.

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/coordinator.py`:
```python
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
        await self._broadcast({"type": "save", "step": step, "dir": str(directory)})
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
                "dir": str(self._resume),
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
```

`src/dmodel/worker.py`:
```python
"""A worker process: registers with the coordinator, builds its stage, and trains it."""

from __future__ import annotations

import traceback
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
    except torch.OutOfMemoryError as e:
        raise WorkerError(
            f"stage {stage.cfg.stage_id} ran out of memory during the dry run ({e}); try fewer micro-batches, "
            "a smaller global batch, or moving blocks to workers with more memory"
        ) from e
    control.send({"type": "dry_run_done", "step": DRY_RUN_STEP, "peak_memory_bytes": peak})
```

`src/dmodel/launch.py`:
```python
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
```

`src/dmodel/cli.py`:
```python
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
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration -v -W error::pytest.PytestUnhandledThreadExceptionWarning`
Expected: PASS (45 test, ~4 dk). Devam testleri bit bit eşitliği doğrular: aynı ve daha az worker'la devam, ve ortada öldürülen çalıştırmanın son tam checkpoint'ten (4. adım) devamı.

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/coordinator.py src/dmodel/worker.py src/dmodel/launch.py src/dmodel/cli.py tests/integration/
git commit -m "feat: save checkpoints during training and resume from them, even with another partition" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: GPU worker'larında CUDA bağlamı uyarısı

**Files:**
- Modify: `src/dmodel/worker.py` (tam içerik aşağıda)
- Test: `tests/integration/test_cli.py`

**Interfaces:**
- Produces: GPU'lu worker'lar PyTorch'un zararsız "Attempting to run cuBLAS, but there was no current CUDA context" uyarısını basmaz.

Kök neden (prototipte bulundu): Autograd, CUDA geri geçiş işlemlerini kendi thread'inde çalıştırır. O thread'deki ilk işlem bir cuBLAS çağrısıysa (geri geçişi bir `Linear` ile başlayan ilk stage), PyTorch bu uyarıyı verip birincil bağlamı kendisi kurar. Son stage'in geri geçişi softmax çekirdeğiyle başladığı için uyarı vermez; tek worker'da ve tek süreçte de görülmez. `torch.cuda.set_device` uyarıyı gidermedi; hesaplamayı etkilemediği için worker'da yalnızca bu mesaj susturulur.

Bu görevin testi CUDA olmayan makinede SKIPPED olur; RED/GREEN yalnızca GPU'lu makinede gözlenir.

- [ ] **Step 1: Başarısız testi yaz**

`tests/integration/test_cli.py`'de `from pathlib import Path` satırının altına boş satır + `import pytest` + `import torch` ekleyin; sonuna ekleyin:
```python
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_workers_train_without_cuda_context_warnings(tmp_path):
    config = tmp_path / "run.toml"
    text = Path("examples/tiny_gpt/run.toml").read_text()
    config.write_text(text.replace("steps = 30", "steps = 2").replace('output_dir = "runs"', f'output_dir = "{tmp_path.as_posix()}"'))
    result = _dmodel("launch-local", "--config", str(config), "--workers", "2", "--threads", "1", "--device", "cuda:0")
    assert result.returncode == 0, result.stderr
    assert "peaked at" in result.stdout  # the dry run measured CUDA memory
    assert "no current CUDA context" not in result.stderr
```

- [ ] **Step 2: Testin başarısız olduğunu gör (GPU'lu makinede)**

Run: `.venv/Scripts/python -m pytest tests/integration/test_cli.py -k cuda_context -v`
Expected: FAIL — `'no current CUDA context' is contained here` (CUDA yoksa SKIPPED).

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/worker.py`:
```python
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
    except torch.OutOfMemoryError as e:
        raise WorkerError(
            f"stage {stage.cfg.stage_id} ran out of memory during the dry run ({e}); try fewer micro-batches, "
            "a smaller global batch, or moving blocks to workers with more memory"
        ) from e
    control.send({"type": "dry_run_done", "step": DRY_RUN_STEP, "peak_memory_bytes": peak})
```

- [ ] **Step 4: Testin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_cli.py -v`
Expected: PASS (GPU'lu makinede 8 test; CUDA yoksa 7 PASS + 1 SKIPPED)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/worker.py tests/integration/test_cli.py
git commit -m "fix: silence PyTorch's harmless CUDA-context warning in GPU workers" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Docker, pytest ayarı, README ve spec

**Files:**
- Modify: `docker/docker-compose.yml`, `pyproject.toml`, `README.md`, `docs/superpowers/specs/2026-10-13-pipeline-engine-design.md`

**Interfaces:**
- Produces: Compose'ta `init: true` (durdurma anında) ve `../checkpoints` bağlaması; pytest'te thread istisnaları her yerde (CI dahil) test hatası; README'de checkpoint/devam kullanımı ve bit bit eşitliğin koşulu; spec'te §4.1/§4.7/§6/§12 düzeltmeleri ve yeni §13.

- [ ] **Step 1: Compose ve pytest ayarı**

`docker/docker-compose.yml` (tam içerik):
```yaml
# A coordinator and 3 workers, each in its own Linux container on one Docker network.
#
#   export DMODEL_TOKEN=<any shared secret>
#   docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit --exit-code-from coordinator
#
# Metrics land in ./runs and checkpoints (if [checkpoint] every_steps > 0) in ./checkpoints on the host.

x-worker: &worker
  image: dmodel:dev
  init: true  # a tiny init as PID 1 forwards SIGTERM, so `docker compose stop` is immediate
  depends_on: [coordinator]
  volumes:
    - ../checkpoints:/app/checkpoints  # workers write their blocks of a checkpoint here
  environment:
    DMODEL_TOKEN: ${DMODEL_TOKEN:?set DMODEL_TOKEN to a shared secret}

services:
  coordinator:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    image: dmodel:dev
    init: true
    command: ["dmodel", "coordinator", "--config", "examples/tiny_gpt/run.toml", "--bind", "0.0.0.0:29500"]
    environment:
      DMODEL_TOKEN: ${DMODEL_TOKEN:?set DMODEL_TOKEN to a shared secret}
    volumes:
      - ../runs:/app/runs
      - ../checkpoints:/app/checkpoints

  worker-1:
    <<: *worker
    command: ["dmodel", "worker", "--coordinator", "coordinator:29500", "--name", "worker-1", "--threads", "2"]

  worker-2:
    <<: *worker
    command: ["dmodel", "worker", "--coordinator", "coordinator:29500", "--name", "worker-2", "--threads", "2"]

  worker-3:
    <<: *worker
    command: ["dmodel", "worker", "--coordinator", "coordinator:29500", "--name", "worker-3", "--threads", "2"]
```

`pyproject.toml`'da `addopts = "-ra"` satırının altına ekleyin:
```toml
# An exception in a background thread (e.g. the IO loop) must fail the test, locally and in CI.
filterwarnings = ["error::pytest.PytestUnhandledThreadExceptionWarning"]
```

- [ ] **Step 2: README**

`README.md`'de şu iki satırı:
```markdown
over authenticated TCP. Results are bit-for-bit identical to single-process training with the same
micro-batches (CPU, fp32).
```
şununla değiştirin:
```markdown
over authenticated TCP. On the same platform and thread count, results are bit-for-bit identical to
single-process training with the same micro-batches (CPU, fp32).
```
`Status:` satırını şununla değiştirin:
```markdown
Status: core engine, networking, orchestration, checkpoints and failure detection work; detailed
metrics/trace are next. Design: `docs/superpowers/specs/`.
```
`## Several computers on a LAN` bölümünün sonuna (worker komutunun altına) ekleyin:
```markdown
The token lets the coordinator tell workers which code to import: treat it like a password.
Before training, a dry run with learning rate 0 surfaces out-of-memory errors; workers send
heartbeats, so a machine that vanishes stops the run within `cluster.heartbeat_timeout` seconds.
```
`## Your own model` başlığının üstüne ekleyin:
```markdown
## Checkpoints and resuming

Add to the run configuration:

    [checkpoint]
    every_steps = 50        # and after the last step
    dir = "checkpoints"

Each worker writes its own blocks to `<dir>/<run>/step_<N>/` on its own disk; the coordinator
writes `manifest.json` last. To resume on other machines, gather the folders into one place
first. A run can continue with a different number of workers:

    dmodel launch-local --config run.toml --resume checkpoints/<run>/step_000050
    dmodel coordinator --config run.toml --resume checkpoints/<run>/step_000050

```

- [ ] **Step 3: Spec**

`docs/superpowers/specs/2026-10-13-pipeline-engine-design.md`'de:

§4.1'deki **Kod dağıtımı** paragrafının son cümlesini:
```markdown
Kayıt sırasında modül dosyasının SHA-256 özeti, `dmodel`, `torch` ve Python (major.minor) sürümleri karşılaştırılır; uyuşmazlık kaydı reddeder.
```
şununla değiştirin:
```markdown
Kayıt sırasında sürümler (Python major.minor, torch, dmodel + kaynak parmak izi, bayt sırası) karşılaştırılır; uyuşmazlık kaydı reddeder. Kod özeti (§12) `assign` ile gönderilir; worker kendi kopyasıyla karşılaştırır ve fark varsa eğitim başlamadan çalıştırma durur.
```

§4.7'deki `**(Aşama C'ye ertelendi; Aşama B'de koordinatör READY'den sonra doğrudan TRAINING'e geçer.)**` ifadesini şununla değiştirin: `**(Aşama C1'de uygulandı; ayrıntı §13.)**`

§6 tablosundaki `| Sürüm / kod uyuşmazlığı | Kayıt sırasında özet ve sürüm kontrolü | Kayıt reddedilir; farkın ne olduğu söylenir |` satırını şununla değiştirin:
```markdown
| Sürüm / kod uyuşmazlığı | Sürüm: kayıtta; kod özeti: worker `assign`'da | Sürümde kayıt reddedilir; kodda eğitim başlamadan durulur; farkın ne olduğu söylenir |
```

§12'deki **IO modeli** maddesinin ilk cümlesini:
```markdown
- **IO modeli:** Her süreçte bir `IOThread` asyncio döngüsü çalıştırır.
```
şununla değiştirin:
```markdown
- **IO modeli:** Worker'larda bir `IOThread` asyncio döngüsü çalıştırır; koordinatör asyncio'yu ana thread'inde çalıştırır (aşağıdaki proactor yarışı koordinatörde yakalanmaz; yeniden üretilemedi).
```

Dosyanın sonuna ekleyin:
```markdown

---

## 13. Aşama C1 ile netleşen ayrıntılar (2026-10-16)

- **Deneme adımı (§4.7):** `READY`'den sonra koordinatör `dry_run` gönderir; her stage adım numarası `-1` ile, öğrenme oranı 0 iken tam bir adım atar, ardından optimizer ve zamanlayıcı durumunu, tamponları (ör. BatchNorm istatistikleri), RNG'yi ve gradyanları geri yükler; `dry_run_done{peak_memory_bytes}` ile CUDA tepe belleğini bildirir. Bellek yetersizliği "stage S ran out of memory during the dry run …" ve öneriyle bildirilir. Stage 0 deneme için ayrı bir veri yineleyicisi kullanır; eğitim yine ilk batch'ten başlar.
- **Kalp atışı (§6):** `cluster.heartbeat_timeout` (varsayılan 10 sn); worker'ın IO thread'i `timeout/4` aralıkla `heartbeat` gönderir (hesaplama sürerken de). Koordinatör bu süre boyunca hiçbir şey duymadığı worker'ı kayıp sayar: eğitim sırasında çalıştırma durur, eğitimden önce ad ve yer boşaltılır.
- **Checkpoint (§4.9):** Kontrol mesajları `save`/`saved`, `load`/`loaded`. Blok başına `block_<i>.safetensors` (ağırlık + tampon) ve `block_<i>.optim.safetensors` (optimizer durumu, `"<param>::<anahtar>"`); stage başına `stage_<s>.rng.safetensors` (pickle yerine safetensors). Zamanlayıcı durumu (JSON) manifestte. Manifest en son ve atomik (`.tmp` + `os.replace`) yazılır. Devam: aynı model ve blok sayısı, `completed_steps < run.steps` şartı; farklı planla da yüklenir; RNG yalnızca stage aynı blokları tutuyorsa geri yüklenir; stage 0 veri akışında tamamlanan adım kadar batch atlar. Ölçüm: Linux konteynerlerinde kaydedilen checkpoint Windows'ta `launch-local` ile sürdürüldü.
- **Kimlik doğrulama öncesi sınırlar:** Başlık en fazla 4096 bayt; aynı anda en fazla 32 doğrulanmamış bağlantı.
- **GPU:** GPU'lu worker'larda PyTorch'un "no current CUDA context" uyarısı susturulur (autograd'ın CUDA thread'indeki ilk işlem cuBLAS olduğunda çıkan zararsız uyarı). Ölçüm: 3 worker aynı GPU'yu paylaşarak eğitildi; GPU'da kaydedilen checkpoint GPU'da bit bit aynı, CPU'da ≤1.2e-7 farkla sürdürüldü; CPU checkpoint'i GPU'da ≤2.4e-7 farkla sürdürüldü.
- **Küçük düzeltmeler:** Sonuç klasörü adları çakışmaz (`-2`, `-3` eki); veri bitince açık mesaj; `launch-local --workers` en az 1; dolu port/yanlış host traceback'siz bildirilir; Docker'da `init: true` (durdurma ~1.7 sn) ve `checkpoints/` bağlaması; thread istisnaları pytest'te (CI dahil) hata.
```

- [ ] **Step 4: Tüm testleri çalıştır**

Run: `.venv/Scripts/python -m pytest`
Expected: PASS (tümü; Windows'ta ~4–5 dk; CUDA yoksa 3 test SKIPPED). `filterwarnings` artık her çalıştırmada etkin.

- [ ] **Step 5: Docker'da doğrula**

Run: `DMODEL_TOKEN=local-secret docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit --exit-code-from coordinator`
Expected: `dry run passed`, 30 adım, `final loss …`, çıkış kodu 0.
Run: `DMODEL_TOKEN=local-secret docker compose -f docker/docker-compose.yml up -d` ardından `docker compose -f docker/docker-compose.yml stop` süresini ölçün → Expected: birkaç saniye (öncesinde konteyner başına ~11 sn). Sonra `DMODEL_TOKEN=x docker compose -f docker/docker-compose.yml down`.

- [ ] **Step 6: Commit**

```bash
git add docker/docker-compose.yml pyproject.toml README.md docs/superpowers/specs/2026-10-13-pipeline-engine-design.md
git commit -m "docs: checkpoint usage, Docker init and checkpoint volume, phase C1 spec notes" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
