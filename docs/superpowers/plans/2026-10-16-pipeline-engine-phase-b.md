# Pipeline Motoru — Aşama B (Ağ, Koordinatör, Worker, Docker) Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Aşama A'nın tek süreçli çekirdeğini gerçek bir dağıtık sisteme çevirmek: TCP taşıyıcı, koordinatör, worker, `dmodel` komut satırı, tek bilgisayarda `launch-local`, Docker Compose ile 3 Linux konteyneri.

**Architecture:** Her süreçte bir arka plan thread'i asyncio döngüsü çalıştırır (`IOThread`); hesaplama ana thread'de düz PyTorch'tur. Worker'lar tensörleri birbirine doğrudan, kimliği doğrulanmış TCP bağlantılarıyla (`TcpTransport`) gönderir. Koordinatör yalnızca küçük JSON kontrol mesajları alıp verir: kayıt, bölme planı, `assign`, her adım için `step`, gradyan normu toplamı, `shutdown`/`abort`. `launch-local` koordinatörü kendi sürecinde, worker'ları ayrı alt süreçlerde başlatır; LAN'daki kod yolunun aynısıdır.

**Tech Stack:** Python ≥ 3.11 (asyncio, tomllib, hmac — yeni çalışma bağımlılığı yok), PyTorch, pytest, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-10-13-pipeline-engine-design.md`

**Kapsam notu:** Aşama A planı Aşama B için "TCP, kimlik doğrulama, TOML, koordinatör, worker, CLI, `launch-local`, LR scheduler, localhost entegrasyon testleri" demişti. Bu planda iki değişiklik var (Task 10'da spec'e işlenir):
- **Docker Compose'un temel hali (koordinatör + 3 worker konteyneri) B'ye alındı.** Ağ koşulu taklidi (`tc netem`) C'de kalır.
- **Spec §4.7'deki deneme adımı (DRY_RUN) C'ye taşındı.** Bellek yetersizliği tespiti hata yönetimiyle birlikte daha doğal duruyor. Kalp atışı ile asılı worker tespiti de C'de; B'de bağlantı kopması ve worker hatası anında yakalanır.

## Global Constraints

- Python `>=3.11`; yeni çalışma bağımlılığı eklenmez (ağ: `asyncio`, yapılandırma: `tomllib`, kimlik doğrulama: `hmac`/`secrets`).
- Ağdan **asla pickle** ile veri alınmaz; her mesaj `transport/framing.py` biçimindedir. Kimlik doğrulamadan önceki mesajlar ve tüm kontrol mesajları yüksüzdür (`max_payload_bytes=0`).
- Token yapılandırma dosyasına yazılmaz; ortam değişkeninden okunur (varsayılan `DMODEL_TOKEN`). Token ağdan geçmez: `HMAC-SHA256(token, nonce)`.
- Model kodu ağdan gönderilmez; her makine kendi kopyasını içe aktarır. Koordinatör kaynak dosya özetini (satır sonları normalize edilmiş SHA-256) karşılaştırır.
- Worker adları bir çalıştırmada benzersizdir.
- `Transport.send`, mesajı dönmeden önce serileştirir; çağıran tensörlerini sonra değiştirebilir.
- Komutlar Windows'ta Git Bash için yazıldı (yorumlayıcı `.venv/Scripts/python`); testler depo kökünden çalıştırılır (entegrasyon testleri `python -m dmodel` alt süreçleri başlatır).
- Kod, yorumlar ve commit mesajları İngilizce; her commit mesajı şu satırla biter: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

Spec'in ima ettiği, kullanıcıyı en çok vurabilecek beş durum (her biri ilgili görevde bir testle sabitlendi):

1. **Kurulu `dmodel` komutu kullanıcının kodunu bulamaz:** `python -m dmodel` çalışma klasörünü `sys.path`'e ekler, kurulu komut eklemez. Kullanıcı kendi proje klasöründe `dmodel coordinator` çalıştırınca `mymodel:spec` içe aktarılabilmeli. (Prototipte Docker'da gerçekten yaşandı.) → Task 8, `test_installed_command_imports_user_code_from_the_working_directory`
2. **Worker koordinatörden önce başlar** (Docker Compose sırası, elle başlatma): hemen çökmemeli, `--connect-timeout` boyunca yeniden denemeli. → Task 6, `test_worker_may_start_before_the_coordinator`
3. **Eğitim ortasında bir worker süreci ölür:** Koordinatör ve öteki worker'lar asılı kalmamalı; birkaç saniye içinde, ölen worker'ın adını veren bir hatayla durmalı ve bütün süreçler kapanmalı. → Task 7, `test_a_killed_worker_stops_the_run_promptly`
4. **Makineler arasında farklı model kodu:** Eğitim başlamadan "kod farklı" diye açık bir hata vermeli, sessizce farklı model eğitmemeli. → Task 7, `test_mismatched_model_code_is_reported_before_training`
5. **Aynı ada sahip iki worker** (ör. iki makinenin host adı aynı): İkincisi açık bir mesajla reddedilmeli, ilkinin yerini almamalı. → Task 6, `test_registration_rules`

---

## Dosya Yapısı (bu aşamada eklenen / değişen)

```
distributed_model/
├── .dockerignore                         # Task 9
├── .github/workflows/ci.yml              # Task 10 (değişir)
├── README.md                             # Task 10 (değişir)
├── pyproject.toml                        # Task 7 (dmodel komutu)
├── docker/{Dockerfile, docker-compose.yml}            # Task 9
├── examples/tiny_gpt/run.toml            # Task 4
├── src/dmodel/
│   ├── optim.py                          # Task 1 (build_scheduler)
│   ├── stage.py, verify.py, inprocess.py # Task 1 (scheduler, weight_decay, StageRuntime.setup)
│   ├── transport/iothread.py             # Task 2
│   ├── transport/{stream.py, auth.py, tcp.py}         # Task 3
│   ├── config.py                         # Task 4
│   ├── loading.py                        # Task 5
│   ├── control.py, coordinator.py        # Task 6
│   ├── worker.py, launch.py, cli.py, __main__.py      # Task 7 (cli.py: Task 8'de bir ekleme)
└── tests/
    ├── unit/{test_optim.py, test_config.py, test_loading.py}
    ├── equivalence/test_pipeline.py      # Task 1 (bir test eklenir)
    └── integration/{__init__.py, test_iothread.py, test_tcp.py, test_coordinator.py,
                     specs.py, test_launch_local.py, test_cli.py}
```

---

### Task 1: Öğrenme oranı zamanlayıcısı, weight decay ve `StageRuntime.setup`

**Files:**
- Modify: `src/dmodel/optim.py`, `src/dmodel/stage.py`, `src/dmodel/verify.py`, `src/dmodel/inprocess.py`
- Test: `tests/unit/test_optim.py` (yeni), `tests/equivalence/test_pipeline.py` (bir test eklenir)

**Interfaces:**
- Consumes: Aşama A'daki `build_optimizer`, `StageRuntime`, `train_reference`, `train_pipeline_inprocess`, `init_tied_values`
- Produces:
  - `dmodel.optim.build_scheduler(optimizer, name: "constant"|"cosine", *, total_steps: int, warmup_steps: int = 0) -> LRScheduler | None` (`"constant"` → `None`; bilinmeyen ad → `ValueError("unknown lr_schedule …")`)
  - `StageRuntime(..., scheduler: LRScheduler | None = None, ...)`: optimizer adımından hemen sonra `scheduler.step()`
  - `StageRuntime.setup() -> None`: bağlı ağırlıkların başlangıç eşitlemesi (önceden `inprocess.py` içindeydi; worker da bunu çağırır)
  - `train_reference(..., weight_decay=0.0, lr_schedule="constant", warmup_steps=0, ...)` ve `train_pipeline_inprocess(...)` aynı üç argümanla; zamanlayıcının `total_steps`'i batch sayısıdır

- [ ] **Step 1: Başarısız testleri yaz**

`tests/unit/test_optim.py`:
```python
import math

import pytest
import torch
from torch import nn

from dmodel.optim import build_optimizer, build_scheduler


def _lrs(name, total, warmup):
    opt = build_optimizer("sgd", [nn.Parameter(torch.zeros(1))], 1.0)
    sched = build_scheduler(opt, name, total_steps=total, warmup_steps=warmup)
    out = []
    for _ in range(total):
        out.append(opt.param_groups[0]["lr"])
        opt.step()
        if sched is not None:
            sched.step()
    return out


def test_constant_schedule_needs_no_scheduler():
    opt = build_optimizer("sgd", [nn.Parameter(torch.zeros(1))], 0.1)
    assert build_scheduler(opt, "constant", total_steps=10) is None
    assert _lrs("constant", 3, 0) == [1.0, 1.0, 1.0]


def test_cosine_warms_up_linearly_then_decays_towards_zero():
    lrs = _lrs("cosine", 10, 2)
    assert lrs[:3] == [0.5, 1.0, 1.0]
    assert all(a > b for a, b in zip(lrs[2:], lrs[3:]))
    assert lrs[9] == pytest.approx(0.5 * (1 + math.cos(math.pi * 7 / 8)))


def test_cosine_without_warmup_starts_at_full_rate():
    assert _lrs("cosine", 4, 0)[0] == 1.0


def test_unknown_schedule_is_rejected():
    opt = build_optimizer("sgd", [nn.Parameter(torch.zeros(1))], 0.1)
    with pytest.raises(ValueError, match="unknown lr_schedule"):
        build_scheduler(opt, "step", total_steps=10)
```

`tests/equivalence/test_pipeline.py` dosyasının sonuna ekleyin:
```python
def test_lr_schedule_and_weight_decay_match_reference():
    spec = tiny_spec(CFG)
    common = dict(
        seed=12, optimizer="adamw", lr=3e-3, weight_decay=0.1, lr_schedule="cosine", warmup_steps=2,
        num_microbatches=2,
    )
    ref = train_reference(spec, tiny_data(6), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(6), plan_for(spec, 3), schedule="1f1b", **common)
    report = compare_training(ref, pipe, rtol=0.0, atol=0.0)
    assert report.passed, str(report)
    constant = train_reference(spec, tiny_data(6), **{**common, "lr_schedule": "constant"})
    assert not compare_training(constant, pipe).passed  # the schedule really changed the run
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_optim.py tests/equivalence/test_pipeline.py -k "schedule or cosine or constant" -v`
Expected: FAIL — `ImportError: cannot import name 'build_scheduler' from 'dmodel.optim'` (test_optim) ve `TypeError: train_reference() got an unexpected keyword argument 'weight_decay'`

- [ ] **Step 3: `src/dmodel/optim.py`'ye zamanlayıcıyı ekle**

`from collections.abc import Iterable` satırının üstüne `import math` ekleyin. Dosyanın sonuna ekleyin:
```python
def build_scheduler(
    optimizer: torch.optim.Optimizer, name: str, *, total_steps: int, warmup_steps: int = 0
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """'constant': no scheduler. 'cosine': linear warm-up over warmup_steps, then cosine decay
    of the learning rate to 0 at total_steps. Stepped once per optimizer step."""
    if name == "constant":
        return None
    if name == "cosine":

        def factor(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    raise ValueError(f"unknown lr_schedule {name!r}; choose 'constant' or 'cosine'")
```

- [ ] **Step 4: `src/dmodel/stage.py`'yi güncelle**

`from .ties import TieLink, sync_tied_grads` satırını şununla değiştirin:
```python
from .ties import TieLink, init_tied_values, sync_tied_grads
```

`__init__` imzasında `grad_norm_reducer: GradNormReducer | None = None,` satırının altına ekleyin:
```python
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
```

`self.grad_norm_reducer = grad_norm_reducer` satırının altına ekleyin:
```python
        self.scheduler = scheduler
```

`def run_step(` satırının hemen üstüne ekleyin:
```python
    def setup(self) -> None:
        """One-time synchronisation before the first step: tied copies take the owner's value.
        Every stage of the pipeline must call it."""
        init_tied_values(self.tie_links, self.transport, self.cfg.stage_id, self.cfg.recv_timeout)

```

`_finish_step` içindeki `self.optimizer.step()` satırının altına ekleyin:
```python
        if self.scheduler is not None:
            self.scheduler.step()
```

- [ ] **Step 5: `src/dmodel/verify.py`'yi güncelle**

`from .optim import build_optimizer` → `from .optim import build_optimizer, build_scheduler`.

`train_reference` imzasında `max_grad_norm: float | None = None,` satırının altına ekleyin:
```python
    weight_decay: float = 0.0,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
```

Docstring'in hemen altına (ilk satır olarak) ekleyin:
```python
    batches = list(batches)
```

`opt = build_optimizer(optimizer, unique, lr)` satırını şununla değiştirin:
```python
    opt = build_optimizer(optimizer, unique, lr, weight_decay)
    scheduler = build_scheduler(opt, lr_schedule, total_steps=len(batches), warmup_steps=warmup_steps)
```

Döngüdeki `opt.step()` satırının altına ekleyin:
```python
        if scheduler is not None:
            scheduler.step()
```

- [ ] **Step 6: `src/dmodel/inprocess.py`'yi güncelle**

`from .optim import build_optimizer` → `from .optim import build_optimizer, build_scheduler`; `from .ties import init_tied_values, resolve_ties` → `from .ties import resolve_ties`.

İmzada `max_grad_norm: float | None = None,` satırının altına ekleyin:
```python
    weight_decay: float = 0.0,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
```

`runtimes.append(` satırının hemen üstüne ekleyin:
```python
        opt = build_optimizer(optimizer, unique, lr, weight_decay)
```
`StageRuntime(...)` çağrısındaki `build_optimizer(optimizer, unique, lr),` satırını `opt,` yapın ve `grad_norm_reducer=reducer,` satırının altına ekleyin:
```python
                scheduler=build_scheduler(opt, lr_schedule, total_steps=len(batches), warmup_steps=warmup_steps),
```

`run` içindeki `init_tied_values(rt.tie_links, rt.transport, rt.cfg.stage_id, recv_timeout)` satırını şununla değiştirin:
```python
            rt.setup()
```

- [ ] **Step 7: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest -v`
Expected: PASS (tümü; yeni testler dahil)

- [ ] **Step 8: Commit**

```bash
git add src/dmodel/optim.py src/dmodel/stage.py src/dmodel/verify.py src/dmodel/inprocess.py tests/unit/test_optim.py tests/equivalence/test_pipeline.py
git commit -m "feat: add cosine LR schedule, weight decay and StageRuntime.setup" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Ağ için arka plan IO thread'i

**Files:**
- Create: `src/dmodel/transport/iothread.py`, `tests/integration/__init__.py` (boş)
- Modify: `src/dmodel/transport/__init__.py`
- Test: `tests/integration/test_iothread.py`

**Interfaces:**
- Consumes: —
- Produces: `dmodel.transport.IOThread(name="dmodel-io")`: `.loop`, `.submit(coro) -> concurrent.futures.Future`, `.run(coro, timeout=None)` (çağıran thread'den bekler), `.call_soon(fn, *args)`, `.stop()` (iki kez çağrılabilir). Windows proactor'ın `InvalidStateError` yarışında döngü ölmez.

- [ ] **Step 1: Başarısız testi yaz**

`tests/integration/__init__.py`: boş dosya.

`tests/integration/test_iothread.py`:
```python
import asyncio
import threading
import time

from dmodel.transport import IOThread


def test_run_returns_results_and_stop_is_idempotent():
    io = IOThread()
    assert io.run(asyncio.sleep(0, result=7), timeout=5) == 7
    io.stop()
    io.stop()


def test_io_thread_survives_the_windows_proactor_invalid_state_race():
    # On Windows, CPython's proactor can complete an IO operation whose future was just cancelled
    # and raise InvalidStateError out of run_forever. The loop must keep serving afterwards.
    io = IOThread()
    original = io.loop._run_once
    raised = threading.Event()

    def flaky_run_once():
        if not raised.is_set():
            raised.set()
            raise asyncio.InvalidStateError("invalid state")
        original()

    io.call_soon(setattr, io.loop, "_run_once", flaky_run_once)
    assert raised.wait(5)
    time.sleep(0.1)
    assert io.run(asyncio.sleep(0, result=42), timeout=5) == 42
    io.stop()
```

- [ ] **Step 2: Testin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_iothread.py -v`
Expected: FAIL — `ImportError: cannot import name 'IOThread' from 'dmodel.transport'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/transport/iothread.py`:
```python
"""A background thread running an asyncio event loop for all network IO of a process.

Compute stays in the calling thread as plain synchronous PyTorch; network traffic proceeds in
parallel because heavy PyTorch ops release the GIL.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


class IOThread:
    def __init__(self, name: str = "dmodel-io") -> None:
        self.loop = asyncio.new_event_loop()
        self._stop_requested = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        while True:
            try:
                self.loop.run_forever()
                return
            except asyncio.InvalidStateError:
                # CPython's Windows proactor can complete an IO operation whose future was just
                # cancelled and then fail inside the loop. The loop itself is intact: keep serving.
                if self._stop_requested:
                    return

    def submit(self, coro: Coroutine[Any, Any, T]) -> concurrent.futures.Future[T]:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def run(self, coro: Coroutine[Any, Any, T], timeout: float | None = None) -> T:
        """Run coro on the IO loop and wait for its result from the calling thread."""
        return self.submit(coro).result(timeout)

    def call_soon(self, fn: Callable[..., Any], *args: Any) -> None:
        self.loop.call_soon_threadsafe(fn, *args)

    def stop(self) -> None:
        """Cancel every pending task, stop the loop and join the thread. Safe to call twice."""
        if self.loop.is_closed():
            return

        async def cancel_all() -> None:
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        try:
            self.run(cancel_all(), timeout=5)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass
        self._stop_requested = True
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(5)
        if not self._thread.is_alive():
            self.loop.close()
```

`src/dmodel/transport/__init__.py`'de `from .framing import …` satırının altına `from .iothread import IOThread` ekleyin ve `__all__` listesine `"IOThread",` ekleyin.

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_iothread.py -v -W error::pytest.PytestUnhandledThreadExceptionWarning`
Expected: PASS (2 test, uyarısız)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/transport/iothread.py src/dmodel/transport/__init__.py tests/integration/
git commit -m "feat: add a background asyncio IO thread resilient to the Windows proactor race" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Akış üzerinde mesajlar, token doğrulaması ve `TcpTransport`

**Files:**
- Create: `src/dmodel/transport/stream.py`, `src/dmodel/transport/auth.py`, `src/dmodel/transport/tcp.py`
- Modify: `src/dmodel/transport/__init__.py`, `src/dmodel/transport/base.py`
- Test: `tests/integration/test_tcp.py`

**Interfaces:**
- Consumes: `framing.{encode, decode_prefix, decode_body, PREFIX, FramingError, DEFAULT_MAX_PAYLOAD_BYTES}`, `Mailbox`, `message_key`, `IOThread`
- Produces:
  - `dmodel.transport.stream.read_message(reader, *, max_payload_bytes=…) -> Message` (dosya sonunda `asyncio.IncompleteReadError`), `write_message(writer, msg)` (async)
  - `dmodel.transport.auth.AuthError(ConnectionError)`, `compute_mac(token, nonce) -> str`, `server_handshake(reader, writer, token, timeout)`, `client_handshake(reader, writer, token, timeout)` (async). Mesaj tipleri: `challenge{nonce}` → `auth{mac}` → `auth_ok` / `auth_failed`
  - `dmodel.transport.TcpTransport(io, token, *, max_payload_bytes=…, handshake_timeout=10.0)`: `.mailbox`, `.listen(host, port) -> int`, `.connect(peer_id, host, port, timeout=10.0)` (ulaşılamazsa `ConnectionError("cannot reach peer … check the address and the firewall")`, yanlış tokenda `AuthError`), `.send(peer, msg)` (bağlı değilse `ValueError("not connected …")`), `.close()`. Kimliği doğrulanmış bir eşten bozuk bayt gelirse posta kutusu `"bad message from a peer: …"` ile kapanır.
  - `dmodel.transport` paketinden ayrıca `AuthError`, `TcpTransport`

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/test_tcp.py`:
```python
import asyncio
import socket

import pytest
import torch

from dmodel.transport import IOThread, MailboxClosed, Message, TcpTransport
from dmodel.transport.auth import client_handshake


@pytest.fixture
def io():
    thread = IOThread()
    yield thread
    thread.stop()


def _pair(io, token_a=b"secret", token_b=b"secret"):
    a, b = TcpTransport(io, token_a), TcpTransport(io, token_b)
    port = b.listen("127.0.0.1", 0)
    return a, b, port


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_tensors_travel_between_two_transports(io):
    a, b, port = _pair(io)
    a.connect("b", "127.0.0.1", port)
    x = torch.randn(3, 4)
    a.send("b", Message({"key": ["act", 0, 0], "is_tuple": False}, tensors=[x], aux=[torch.arange(4)]))
    got = b.mailbox.get(("act", 0, 0), timeout=5)
    assert torch.equal(got.tensors[0], x) and torch.equal(got.aux[0], torch.arange(4))
    a.close()
    b.close()


def test_send_snapshots_tensors_so_the_caller_may_modify_them(io):
    a, b, port = _pair(io)
    a.connect("b", "127.0.0.1", port)
    x = torch.zeros(1000)
    a.send("b", Message({"key": ["k"]}, tensors=[x]))
    x.add_(1)
    assert torch.equal(b.mailbox.get(("k",), timeout=5).tensors[0], torch.zeros(1000))


def test_large_tensor_crosses_intact(io):
    a, b, port = _pair(io)
    a.connect("b", "127.0.0.1", port)
    x = torch.randn(8 * 1024 * 1024)  # 32 MiB
    a.send("b", Message({"key": ["big"]}, tensors=[x]))
    assert torch.equal(b.mailbox.get(("big",), timeout=30).tensors[0], x)


def test_wrong_token_is_rejected(io):
    a, b, port = _pair(io, token_a=b"wrong", token_b=b"right")
    with pytest.raises(ConnectionError, match="token"):
        a.connect("b", "127.0.0.1", port)


def test_unreachable_peer_error_names_the_address(io):
    a = TcpTransport(io, b"t")
    port = _free_port()
    with pytest.raises(ConnectionError, match=f"127.0.0.1:{port}.*firewall"):
        a.connect("b", "127.0.0.1", port, timeout=2)


def test_send_to_unknown_peer_is_an_error(io):
    a = TcpTransport(io, b"t")
    with pytest.raises(ValueError, match="not connected"):
        a.send("nobody", Message({"key": ["k"]}))


def test_corrupt_bytes_from_an_authenticated_peer_close_the_mailbox(io):
    b = TcpTransport(io, b"secret")
    port = b.listen("127.0.0.1", 0)

    async def send_garbage():
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await client_handshake(reader, writer, b"secret", 5)
        writer.write(b"XXXX" + b"\0" * 14)
        await writer.drain()
        writer.close()

    io.run(send_garbage(), timeout=10)
    with pytest.raises(MailboxClosed, match="bad message"):
        b.mailbox.get(("k",), timeout=5)
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_tcp.py -v`
Expected: FAIL — `ImportError: cannot import name 'TcpTransport' from 'dmodel.transport'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/transport/stream.py`:
```python
"""Reading and writing framed messages on asyncio streams."""

from __future__ import annotations

import asyncio

from .framing import DEFAULT_MAX_PAYLOAD_BYTES, PREFIX, Message, decode_body, decode_prefix, encode


async def read_message(
    reader: asyncio.StreamReader, *, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES
) -> Message:
    """Read one message. Raises asyncio.IncompleteReadError at end of stream and FramingError
    on malformed bytes; the size limits are checked before the header and payload are read."""
    prefix = await reader.readexactly(PREFIX.size)
    msg_type, header_len, payload_len = decode_prefix(prefix, max_payload_bytes=max_payload_bytes)
    header = await reader.readexactly(header_len)
    payload = await reader.readexactly(payload_len) if payload_len else b""
    return decode_body(msg_type, header, payload)


async def write_message(writer: asyncio.StreamWriter, msg: Message) -> None:
    writer.writelines(encode(msg))
    await writer.drain()
```

`src/dmodel/transport/auth.py`:
```python
"""Shared-token challenge/response run at the start of every connection.

The server sends a random nonce; the client answers HMAC-SHA256(token, nonce). The token itself
never crosses the network. This authenticates, it does not encrypt (use a VPN for that).
Messages before authentication may carry no payload, so a stranger cannot make us allocate.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import secrets

from .framing import Message
from .stream import read_message, write_message


class AuthError(ConnectionError):
    """The other side does not know the shared token."""


def compute_mac(token: bytes, nonce: str) -> str:
    return hmac.new(token, nonce.encode("ascii"), hashlib.sha256).hexdigest()


async def server_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: bytes, timeout: float
) -> None:
    nonce = secrets.token_hex(16)
    await write_message(writer, Message({"type": "challenge", "nonce": nonce}))
    reply = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    mac = reply.header.get("mac")
    if reply.header.get("type") != "auth" or not isinstance(mac, str) or not hmac.compare_digest(
        mac, compute_mac(token, nonce)
    ):
        await write_message(writer, Message({"type": "auth_failed"}))
        raise AuthError("peer sent a wrong token")
    await write_message(writer, Message({"type": "auth_ok"}))


async def client_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: bytes, timeout: float
) -> None:
    challenge = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    nonce = challenge.header.get("nonce")
    if challenge.header.get("type") != "challenge" or not isinstance(nonce, str):
        raise AuthError("server did not send a challenge")
    await write_message(writer, Message({"type": "auth", "mac": compute_mac(token, nonce)}))
    reply = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    if reply.header.get("type") != "auth_ok":
        raise AuthError("the other side rejected our token; all machines must use the same DMODEL_TOKEN")
```

`src/dmodel/transport/tcp.py`:
```python
"""Data-plane transport over TCP: authenticated connections between workers.

Each transport listens for incoming connections (messages flowing *to* it) and opens one
outgoing connection per peer it sends to. Incoming messages go to the mailbox under their key.
"""

from __future__ import annotations

import asyncio

from .auth import AuthError, client_handshake, server_handshake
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
    ) -> None:
        self._io = io
        self._token = token
        self._max_payload = max_payload_bytes
        self._handshake_timeout = handshake_timeout
        self._mailbox = Mailbox()
        self._writers: dict[str, asyncio.StreamWriter] = {}
        self._server: asyncio.base_events.Server | None = None
        self._closed = False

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
        try:
            await server_handshake(reader, writer, self._token, self._handshake_timeout)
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

`src/dmodel/transport/__init__.py` dosyasının içeriğini şununla değiştirin:
```python
from .auth import AuthError
from .base import Transport, message_key
from .framing import FramingError, Message, MsgType, decode, encode
from .iothread import IOThread
from .mailbox import Mailbox, MailboxClosed, MailboxTimeout
from .memory import MemoryHub, MemoryTransport
from .tcp import TcpTransport

__all__ = [
    "AuthError",
    "IOThread",
    "TcpTransport",
    "FramingError",
    "Mailbox",
    "MailboxClosed",
    "MailboxTimeout",
    "MemoryHub",
    "MemoryTransport",
    "Message",
    "MsgType",
    "Transport",
    "decode",
    "encode",
    "message_key",
]
```

`src/dmodel/transport/base.py`'de `Transport.send`'in docstring'ini şununla değiştirin:
```python
        """Queue msg for delivery to peer's mailbox. Must not block on the receiver.

        The message is serialised before send returns, so the caller may modify or reuse its
        tensors afterwards."""
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_tcp.py tests/unit -v`
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/transport/ tests/integration/test_tcp.py
git commit -m "feat: add authenticated TCP transport for tensors between workers" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Çalıştırma yapılandırması (TOML)

**Files:**
- Create: `src/dmodel/config.py`, `examples/tiny_gpt/run.toml`
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Consumes: `dmodel.schedule.SCHEDULES`
- Produces:
  - `ConfigError(ValueError)`; `RunConfig(run, model, data, training, cluster, partition)`, `.to_dict()`, `RunConfig.from_dict(d)`
  - Bölümler: `RunSection(name, steps, seed=0, output_dir="runs")`, `ModelSection(spec, config={})`, `DataSection(fn)`, `TrainingSection(global_batch, micro_batches, lr, schedule="1f1b", optimizer="adamw", weight_decay=0.0, max_grad_norm=None, lr_schedule="constant", warmup_steps=0, recv_timeout=60.0)`, `PartitionSection(strategy="equal_params", boundaries=None, worker_order=None)`, `ClusterSection(expected_workers, coordinator="127.0.0.1:29500", token_env="DMODEL_TOKEN")`
  - `parse_config(dict) -> RunConfig`, `load_config(path) -> RunConfig`, `parse_host_port("host:port") -> (str, int)`
  - Bilinmeyen bölüm/anahtar, eksik zorunlu alan, yanlış tip (bool tamsayı sayılmaz) ve anlamsız değerler `ConfigError` ile, anahtar adı verilerek reddedilir.

- [ ] **Step 1: Başarısız testleri ve örnek yapılandırmayı yaz**

`examples/tiny_gpt/run.toml`:
```toml
# Train the tiny example model on 3 workers.
#   on one computer:  dmodel launch-local --config examples/tiny_gpt/run.toml
#   on a LAN:         dmodel coordinator --config examples/tiny_gpt/run.toml --bind 0.0.0.0:29500
#                     dmodel worker --coordinator <coordinator-ip>:29500     (on each machine)

[run]
name = "tiny-gpt"
seed = 0
steps = 30
output_dir = "runs"

[model]
spec = "examples.tiny_gpt.model:spec"
config = { n_layers = 4, d_model = 64, n_heads = 4, vocab = 64, seq_len = 32 }

[data]
fn = "examples.tiny_gpt.data:batches"

[training]
global_batch = 16
micro_batches = 4
schedule = "1f1b"
optimizer = "adamw"
lr = 3e-3
lr_schedule = "cosine"
warmup_steps = 3

[cluster]
expected_workers = 3
coordinator = "127.0.0.1:29500"
```

`tests/unit/test_config.py`:
```python
import copy

import pytest

from dmodel.config import ConfigError, RunConfig, load_config, parse_config, parse_host_port

EXAMPLE = "examples/tiny_gpt/run.toml"


def base():
    return {
        "run": {"name": "t", "steps": 3},
        "model": {"spec": "examples.tiny_gpt.model:spec"},
        "data": {"fn": "examples.tiny_gpt.data:batches"},
        "training": {"global_batch": 8, "micro_batches": 2, "lr": 0.01},
        "cluster": {"expected_workers": 2},
    }


def with_(path, value):
    data = copy.deepcopy(base())
    section, key = path.split(".")
    data.setdefault(section, {})[key] = value
    return data


def test_example_config_loads_with_defaults_filled_in():
    cfg = load_config(EXAMPLE)
    assert cfg.run.name == "tiny-gpt" and cfg.cluster.expected_workers == 3
    assert cfg.training.schedule == "1f1b" and cfg.partition.strategy == "equal_params"
    assert cfg.cluster.token_env == "DMODEL_TOKEN"


def test_to_dict_from_dict_round_trip():
    cfg = load_config(EXAMPLE)
    assert RunConfig.from_dict(cfg.to_dict()) == cfg


def test_integer_learning_rate_is_accepted_as_float():
    assert parse_config(with_("training.lr", 1)).training.lr == 1.0


@pytest.mark.parametrize(
    "data, message",
    [
        ({**base(), "extra": {}}, "unknown sections"),
        (with_("training.lr_rate", 0.1), "unknown keys"),
        ({k: v for k, v in base().items() if k != "data"}, r"\[data\] is required"),
        (with_("run.steps", "10"), "run.steps must be int"),
        (with_("run.steps", True), "run.steps must be int"),
        (with_("run.steps", 0), "run.steps must be >= 1"),
        (with_("training.micro_batches", 3), "divisible"),
        (with_("training.schedule", "zero-bubble"), "training.schedule"),
        (with_("training.optimizer", "lion"), "training.optimizer"),
        (with_("training.lr_schedule", "step"), "training.lr_schedule"),
        (with_("training.max_grad_norm", -1.0), "max_grad_norm"),
        (with_("partition.strategy", "manual"), "needs partition.boundaries"),
        (with_("partition.worker_order", ["a"]), "exactly cluster.expected_workers"),
        (with_("cluster.coordinator", "localhost"), "host:port"),
        (with_("model.spec", "examples.tiny_gpt.model.spec"), "package.module:attribute"),
    ],
)
def test_invalid_configs_are_rejected_with_a_clear_message(data, message):
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_missing_required_key_is_named():
    data = base()
    del data["training"]["lr"]
    with pytest.raises(ConfigError, match="training.lr is required"):
        parse_config(data)


def test_missing_file_and_bad_toml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("[run\nname = 1\n")
    with pytest.raises(ConfigError, match="bad.toml"):
        load_config(bad)


def test_parse_host_port():
    assert parse_host_port("10.0.0.5:29500") == ("10.0.0.5", 29500)
    for bad in ("10.0.0.5", ":1", "h:x", "h:70000"):
        with pytest.raises(ConfigError):
            parse_host_port(bad)
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.config'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/config.py`:
```python
"""Run configuration: a TOML file read by the coordinator and sent to every worker."""

from __future__ import annotations

import dataclasses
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


@dataclass(frozen=True)
class RunConfig:
    run: RunSection
    model: ModelSection
    data: DataSection
    training: TrainingSection
    cluster: ClusterSection
    partition: PartitionSection = field(default_factory=PartitionSection)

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
}
_OPTIONAL_SECTIONS = {"partition"}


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
    return float(value) if base == "float" else value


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
    if p.boundaries is not None and not all(type(b) is int for b in p.boundaries):
        raise ConfigError("partition.boundaries must be a list of integers")
    if p.worker_order is not None and not all(isinstance(w, str) for w in p.worker_order):
        raise ConfigError("partition.worker_order must be a list of worker names")
    if cfg.cluster.expected_workers < 1:
        raise ConfigError("cluster.expected_workers must be >= 1")
    if p.worker_order is not None and len(p.worker_order) != cfg.cluster.expected_workers:
        raise ConfigError("partition.worker_order must name exactly cluster.expected_workers workers")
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
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/config.py examples/tiny_gpt/run.toml tests/unit/test_config.py
git commit -m "feat: add validated TOML run configuration and the tiny_gpt example run" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Kullanıcı kodunu yükleme, kod özeti ve sürümler

**Files:**
- Create: `src/dmodel/loading.py`
- Test: `tests/unit/test_loading.py`

**Interfaces:**
- Consumes: `dmodel.__version__`
- Produces:
  - `load_object("package.module:attr") -> Any` (attr noktalı olabilir; hatalarda `ValueError`)
  - `source_hash(path) -> str`: modül kaynak dosyasının, `\r\n` → `\n` normalize edilmiş SHA-256'sı
  - `runtime_versions() -> {"python": "3.13", "torch": "2.14.1", "dmodel": "0.1.0", "byteorder": "little"}` (torch'un `+cu126`/`+cpu` eki atılır)
  - `version_mismatch(expected, actual) -> str | None`

- [ ] **Step 1: Başarısız testleri yaz**

`tests/unit/test_loading.py`:
```python
import pytest
import torch

from dmodel.loading import load_object, runtime_versions, source_hash, version_mismatch


def test_load_object_resolves_module_and_attribute():
    from examples.tiny_gpt.model import TinyGPTSpec

    assert load_object("examples.tiny_gpt.model:TinyGPTSpec") is TinyGPTSpec
    assert load_object("examples.tiny_gpt.model:TinyGPTSpec.num_blocks") is TinyGPTSpec.num_blocks


@pytest.mark.parametrize(
    "path, message",
    [
        ("examples.tiny_gpt.model", "expected"),
        ("examples.nope:spec", "cannot import"),
        ("examples.tiny_gpt.model:nope", "no attribute"),
    ],
)
def test_load_object_errors(path, message):
    with pytest.raises(ValueError, match=message):
        load_object(path)


def test_source_hash_ignores_line_endings(tmp_path, monkeypatch):
    (tmp_path / "lf_mod.py").write_bytes(b"x = 1\ny = 2\n")
    (tmp_path / "crlf_mod.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (tmp_path / "other_mod.py").write_bytes(b"x = 1\ny = 3\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert source_hash("lf_mod:x") == source_hash("crlf_mod:x")
    assert source_hash("lf_mod:x") != source_hash("other_mod:x")


def test_runtime_versions_strip_build_suffix():
    v = runtime_versions()
    assert set(v) == {"python", "torch", "dmodel", "byteorder"}
    assert "+" not in v["torch"] and torch.__version__.startswith(v["torch"])


def test_version_mismatch_describes_differences():
    mine = runtime_versions()
    assert version_mismatch(mine, dict(mine)) is None
    assert "torch: coordinator" in version_mismatch(mine, {**mine, "torch": "0.1"})
    assert version_mismatch(mine, None) == "worker sent no version information"
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_loading.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.loading'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/loading.py`:
```python
"""Loading user code by "module:attribute" path, fingerprinting it, and runtime versions.

Model code is never sent over the network: every machine imports it from its own copy, and
the coordinator compares source hashes so mismatched copies are caught before training.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import sys
from pathlib import Path
from typing import Any

import torch

from . import __version__


def load_object(path: str) -> Any:
    """Import "package.module:attr" (attr may be dotted) and return the attribute."""
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"expected 'package.module:attribute', got {path!r}")
    try:
        obj = importlib.import_module(module_name)
    except ImportError as e:
        raise ValueError(f"cannot import {module_name!r} for {path!r}: {e}") from None
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise ValueError(f"{module_name!r} has no attribute {attr!r}") from None
    return obj


def source_hash(path: str) -> str:
    """SHA-256 of the source file of the module named in "package.module:attr", with line
    endings normalised so Windows and Linux checkouts of the same file agree."""
    module = importlib.import_module(path.partition(":")[0])
    source = inspect.getsourcefile(module)
    if source is None:
        raise ValueError(f"cannot find the source file of {module.__name__!r}")
    data = Path(source).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def runtime_versions() -> dict[str, str]:
    """What must agree between machines for bitwise-compatible training and wire format."""
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__.split("+")[0],  # 2.14.1+cu126 and 2.14.1+cpu are compatible
        "dmodel": __version__,
        "byteorder": sys.byteorder,
    }


def version_mismatch(expected: dict[str, str], actual: Any) -> str | None:
    """None if compatible, otherwise a human-readable description of the difference."""
    if not isinstance(actual, dict):
        return "worker sent no version information"
    diffs = [f"{k}: coordinator {expected[k]} vs worker {actual.get(k)}" for k in expected if actual.get(k) != expected[k]]
    return "; ".join(diffs) or None
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_loading.py -v`
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/loading.py tests/unit/test_loading.py
git commit -m "feat: load user code by path, fingerprint it and report runtime versions" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Kontrol kanalı ve koordinatör

**Files:**
- Create: `src/dmodel/control.py`, `src/dmodel/coordinator.py`
- Test: `tests/integration/test_coordinator.py`

**Interfaces:**
- Consumes: `RunConfig`, `load_object`, `source_hash`, `runtime_versions`, `version_mismatch`, partitioner'lar, `block_infos`, `get_tied_parameters`, `validate_tied_parameters`, `IOThread`, `server_handshake`/`client_handshake`, `read_message`/`write_message`
- Produces:
  - **Kontrol mesajları** (yüksüz JSON, `"type"` alanı): worker → koordinatör `register{name, data_addr: [host, port], device, versions}`, `ready`, `step_done{step, loss}`, `norm{step, value}`, `error{message, traceback}`; koordinatör → worker `welcome`, `reject{reason}`, `assign{config, stage: {id, num_stages, start, end}, plan: [[stage_id, worker, start, end], …], peers: {"<stage_id>": [name, host, port]}, hashes: {model, data}}`, `step{step}`, `norm_total{step, total}`, `shutdown`, `abort{reason}`
  - `ControlClient(io, token, *, timeout=10.0)`: `.connect(host, port, timeout)` (süre dolana kadar yeniden dener; olmazsa `ConnectionError("cannot reach the coordinator …")`), `.local_host`, `.send(header)`, `.recv(timeout=None) -> Message`, `.reduce_norm(step, value, timeout) -> float`, `.on_abort(fn)`, `.abort_reason`, `.close()`
  - `Coordinator(cfg, token, *, host, port, log=print, handshake_timeout=10.0)`: `await .start() -> port`, `await .run() -> RunResult`, `await .abort(reason)` (her zaman `CoordinatorError` fırlatır), `await .close()`
  - `RunResult(losses: list[float], plan: PartitionPlan, run_dir: Path)`; `run_dir` içinde `plan.json` ve `metrics.jsonl` (satır başına `{step, loss, step_time_s}`)
  - `CoordinatorError(RuntimeError)`

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/test_coordinator.py`:
```python
import asyncio
import socket

import pytest

from dmodel.config import parse_config
from dmodel.control import ControlClient
from dmodel.coordinator import Coordinator
from dmodel.loading import runtime_versions
from dmodel.transport import AuthError, IOThread, Message
from dmodel.transport.auth import client_handshake, server_handshake
from dmodel.transport.stream import read_message, write_message


def _cfg(expected=2, **partition):
    data = {
        "run": {"name": "t", "steps": 1},
        "model": {"spec": "examples.tiny_gpt.model:spec"},
        "data": {"fn": "examples.tiny_gpt.data:batches"},
        "training": {"global_batch": 4, "micro_batches": 2, "lr": 0.01},
        "cluster": {"expected_workers": expected},
    }
    if partition:
        data["partition"] = partition
    return parse_config(data)


async def _register(port, token, name, versions=None):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    await client_handshake(reader, writer, token, 5)
    header = {
        "type": "register",
        "name": name,
        "data_addr": ["127.0.0.1", 1],
        "device": "cpu",
        "versions": versions or runtime_versions(),
    }
    await write_message(writer, Message(header))
    reply = await read_message(reader, max_payload_bytes=0)
    return reply.header, writer


def test_registration_rules():
    async def scenario():
        logs = []
        coordinator = Coordinator(_cfg(expected=2), b"tok", host="127.0.0.1", port=0, log=logs.append)
        port = await coordinator.start()
        with pytest.raises(AuthError):
            await _register(port, b"wrong", "x")
        ok, _ = await _register(port, b"tok", "a")
        assert ok["type"] == "welcome"
        dup, _ = await _register(port, b"tok", "a")
        assert dup["type"] == "reject" and "already registered" in dup["reason"]
        old, _ = await _register(port, b"tok", "b", versions={**runtime_versions(), "torch": "0.0.1"})
        assert old["type"] == "reject" and "incompatible versions" in old["reason"]
        ok2, _ = await _register(port, b"tok", "b")
        assert ok2["type"] == "welcome"
        full, _ = await _register(port, b"tok", "c")
        assert full["type"] == "reject" and "already has its 2 workers" in full["reason"]
        assert any("wrong token" in line for line in logs)
        await coordinator.close()

    asyncio.run(scenario())


def test_worker_order_rejects_unknown_names():
    async def scenario():
        coordinator = Coordinator(
            _cfg(expected=2, worker_order=["a", "b"]), b"tok", host="127.0.0.1", port=0, log=lambda _: None
        )
        port = await coordinator.start()
        reply, _ = await _register(port, b"tok", "z")
        assert reply["type"] == "reject" and "worker_order" in reply["reason"]
        await coordinator.close()

    asyncio.run(scenario())


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_worker_may_start_before_the_coordinator():
    io = IOThread()
    port = _free_port()

    async def late_server():
        await asyncio.sleep(1.0)

        async def handle(reader, writer):
            await server_handshake(reader, writer, b"tok", 5)
            await asyncio.sleep(5)

        return await asyncio.start_server(handle, "127.0.0.1", port)

    server_future = io.submit(late_server())
    client = ControlClient(io, b"tok")
    client.connect("127.0.0.1", port, timeout=10)
    assert client.local_host == "127.0.0.1"
    client.close()
    server_future.result(5).close()
    io.stop()


def test_unreachable_coordinator_gives_up_with_a_clear_error():
    io = IOThread()
    client = ControlClient(io, b"tok")
    with pytest.raises(ConnectionError, match="cannot reach the coordinator"):
        client.connect("127.0.0.1", _free_port(), timeout=1.5)
    io.stop()
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_coordinator.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.control'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/control.py`:
```python
"""Worker side of the control plane: one authenticated connection to the coordinator.

Control messages are small JSON headers with a "type":
  worker -> coordinator: register, ready, step_done, norm, error
  coordinator -> worker: welcome, reject, assign, step, norm_total, shutdown, abort
"""

from __future__ import annotations

import asyncio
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

`src/dmodel/coordinator.py`:
```python
"""The coordinator: registers workers, plans the partition, deploys stages and drives every step.

Tensors never pass through the coordinator; it only exchanges small control messages.
"""

from __future__ import annotations

import asyncio
import dataclasses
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
from .transport.auth import server_handshake
from .transport.stream import read_message, write_message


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
    ) -> None:
        self.cfg = cfg
        self._token = token
        self._host = host
        self._port = port
        self._log = log
        self._handshake_timeout = handshake_timeout
        self._workers: dict[str, _Worker] = {}
        self._events: asyncio.Queue[tuple[str, Message | None]] = asyncio.Queue()
        self._all_registered = asyncio.Event()
        self._server: asyncio.base_events.Server | None = None

    @property
    def expected(self) -> int:
        return self.cfg.cluster.expected_workers

    async def start(self) -> int:
        """Start accepting workers; returns the bound port."""
        self._server = await asyncio.start_server(self._on_connect, self._host, self._port)
        port = self._server.sockets[0].getsockname()[1]
        self._log(f"coordinator listening on {self._host}:{port}, waiting for {self.expected} workers")
        return port

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
        for w in self._workers.values():
            w.writer.close()

    # --- registration -----------------------------------------------------------------------

    async def _on_connect(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        name = None
        try:
            await server_handshake(reader, writer, self._token, self._handshake_timeout)
            msg = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), self._handshake_timeout)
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
                await self._events.put((name, None))  # None = disconnected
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
        spec = load_object(cfg.model.spec)(cfg.model.config)
        infos = block_infos(spec)
        validate_tied_parameters(get_tied_parameters(spec), infos)
        names = list(cfg.partition.worker_order or self._workers)
        partitioner = (
            ManualPartitioner(cfg.partition.boundaries) if cfg.partition.strategy == "manual" else EqualParamsPartitioner()
        )
        plan = partitioner.plan(infos, [WorkerInfo(n) for n in names])
        run_dir = Path(cfg.run.output_dir) / f"{cfg.run.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "plan.json").write_text(json.dumps([dataclasses.asdict(a) for a in plan.stages], indent=2))

        hashes = {"model": source_hash(cfg.model.spec), "data": source_hash(cfg.data.fn)}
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
                    "hashes": hashes,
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

Run: `.venv/Scripts/python -m pytest tests/integration/test_coordinator.py -v -W error::pytest.PytestUnhandledThreadExceptionWarning`
Expected: PASS (4 test)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/control.py src/dmodel/coordinator.py tests/integration/test_coordinator.py
git commit -m "feat: add the coordinator and the worker-side control client" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Worker, `launch-local` ve `dmodel` komutu

**Files:**
- Create: `src/dmodel/worker.py`, `src/dmodel/launch.py`, `src/dmodel/cli.py`, `src/dmodel/__main__.py`, `tests/integration/specs.py`
- Modify: `pyproject.toml` (`[project.scripts]`)
- Test: `tests/integration/test_launch_local.py`

**Interfaces:**
- Consumes: Task 1–6'nın tamamı
- Produces:
  - `WorkerOptions(coordinator: (host, port), token: bytes, name: str, listen=("0.0.0.0", 0), advertise=None, device="cpu", threads=None, connect_timeout=30.0)`; `run_worker(opts, log=print) -> None`; `WorkerError`, `WorkerAborted`
  - Worker'ın veri adresi varsayılan olarak koordinatöre bağlandığı yerel adrestir (`ControlClient.local_host`); `--advertise` ile değiştirilir.
  - `launch_local(cfg, *, workers=None, device="cpu", threads=None, log=print, on_workers_started=None) -> RunResult`: koordinatör bu süreçte `127.0.0.1:0`'da; worker'lar `python -m dmodel worker --name local-<i>` alt süreçleri; rastgele token. Kayıt olmadan ölen worker'ı da fark eder.
  - `dmodel` komutu (`python -m dmodel` ile aynı): `coordinator --config F [--bind H:P]`, `worker --coordinator H:P [--name] [--listen] [--advertise] [--device] [--threads] [--token-env] [--connect-timeout]`, `launch-local --config F [--workers N] [--device] [--threads]`. Bilinen hatalarda iz (traceback) yerine `dmodel: error: …` yazıp 1 ile çıkar.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/specs.py`:
```python
"""Model specs used by integration tests; worker subprocesses import them by path."""

import time

from examples.tiny_gpt.model import TinyGPTSpec


class _Exploding(TinyGPTSpec):
    def loss(self, logits, labels):
        raise RuntimeError("boom in loss")


class _Slow(TinyGPTSpec):
    def loss(self, logits, labels):
        time.sleep(0.2)
        return super().loss(logits, labels)


def exploding_spec(cfg):
    return _Exploding(cfg)


def slow_spec(cfg):
    return _Slow(cfg)
```

`tests/integration/test_launch_local.py`:
```python
import itertools
import time

import pytest

import dmodel.coordinator
from dmodel.config import parse_config
from dmodel.coordinator import CoordinatorError
from dmodel.launch import launch_local
from dmodel.verify import TrainResult, compare_training, train_reference
from examples.tiny_gpt.data import batches
from examples.tiny_gpt.model import spec as tiny_spec

MODEL = {"n_layers": 4, "d_model": 32, "n_heads": 4, "vocab": 64, "seq_len": 16}


def _cfg(tmp_path, steps=4, spec="examples.tiny_gpt.model:spec", model=MODEL, **training):
    return parse_config(
        {
            "run": {"name": "it", "steps": steps, "seed": 3, "output_dir": str(tmp_path)},
            "model": {"spec": spec, "config": model},
            "data": {"fn": "examples.tiny_gpt.data:batches"},
            "training": {"global_batch": 8, "micro_batches": 2, "lr": 0.003, "recv_timeout": 30, **training},
            "cluster": {"expected_workers": 3},
        }
    )


def _reference(cfg):
    t = cfg.training
    data = list(itertools.islice(batches(cfg.model.config, cfg.run.seed, t.global_batch), cfg.run.steps))
    return train_reference(
        tiny_spec(cfg.model.config),
        data,
        seed=cfg.run.seed,
        optimizer=t.optimizer,
        lr=t.lr,
        num_microbatches=t.micro_batches,
        max_grad_norm=t.max_grad_norm,
        weight_decay=t.weight_decay,
        lr_schedule=t.lr_schedule,
        warmup_steps=t.warmup_steps,
    )


def _quiet(_):
    pass


def test_three_worker_processes_match_the_reference_bit_for_bit(tmp_path):
    cfg = _cfg(tmp_path, schedule="1f1b")
    result = launch_local(cfg, threads=1, log=_quiet)
    assert result.losses == _reference(cfg).losses
    assert (result.run_dir / "metrics.jsonl").read_text().count("\n") == cfg.run.steps
    assert (result.run_dir / "plan.json").exists()


def test_ties_clipping_and_lr_schedule_across_processes(tmp_path):
    cfg = _cfg(
        tmp_path,
        model={**MODEL, "tie_embeddings": True},
        schedule="gpipe",
        optimizer="sgd",
        lr=0.5,
        max_grad_norm=0.05,
        lr_schedule="cosine",
        warmup_steps=1,
    )
    result = launch_local(cfg, threads=1, log=_quiet)
    ref = _reference(cfg)
    report = compare_training(TrainResult(ref.losses, {}, {}), TrainResult(result.losses, {}, {}), rtol=1e-5, atol=1e-6)
    assert report.passed, str(report)


def test_an_error_in_a_worker_stops_the_run_with_that_error(tmp_path):
    cfg = _cfg(tmp_path, spec="tests.integration.specs:exploding_spec")
    procs = []
    with pytest.raises(CoordinatorError, match="boom in loss"):
        launch_local(cfg, threads=1, log=_quiet, on_workers_started=procs.extend)
    assert all(p.returncode is not None for p in procs)


def test_a_killed_worker_stops_the_run_promptly(tmp_path):
    cfg = _cfg(tmp_path, steps=200, spec="tests.integration.specs:slow_spec")
    procs = []
    killed_at = []

    def log(line):
        if line.startswith("step 2/") and not killed_at:
            procs[1].kill()
            killed_at.append(time.monotonic())

    with pytest.raises(CoordinatorError, match="local-1"):
        launch_local(cfg, threads=1, log=log, on_workers_started=procs.extend)
    assert time.monotonic() - killed_at[0] < 15
    assert all(p.returncode is not None for p in procs)


def test_mismatched_model_code_is_reported_before_training(tmp_path, monkeypatch):
    real = dmodel.coordinator.source_hash
    monkeypatch.setattr(dmodel.coordinator, "source_hash", lambda path: "0" * 64 if "model" in path else real(path))
    with pytest.raises(CoordinatorError, match="differs from the coordinator's copy"):
        launch_local(_cfg(tmp_path), threads=1, log=_quiet)
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_launch_local.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.launch'`

- [ ] **Step 3: Worker'ı yaz**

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
            control.send({"type": "ready"})
            log(f"[{opts.name}] stage {stage.cfg.stage_id} ready")
            _train(stage, batches, control)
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


def _train(stage: StageRuntime, batches: Iterator | None, control: ControlClient) -> None:
    while True:
        msg = control.recv()
        kind = msg.header.get("type")
        if kind == "step":
            step = msg.header["step"]
            batch = next(batches) if batches is not None else None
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

- [ ] **Step 4: `launch-local`'ı yaz**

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
    n = workers or cfg.cluster.expected_workers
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
    procs = [subprocess.Popen([*command, "--name", f"local-{i}"], env=env) for i in range(n)]
    if on_workers_started is not None:
        on_workers_started(procs)
    run = asyncio.create_task(coordinator.run())
    try:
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
        await asyncio.to_thread(_reap, procs, 20.0)


def _reap(procs: list[subprocess.Popen], timeout: float) -> None:
    deadline = time.monotonic() + timeout
    for p in procs:
        try:
            p.wait(max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
```

- [ ] **Step 5: Komut satırını yaz**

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
    except (ConfigError, CoordinatorError, WorkerError, WorkerAborted, ConnectionError, TimeoutError) as e:
        print(f"dmodel: error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("dmodel: interrupted", file=sys.stderr)
        return 130
```

`src/dmodel/__main__.py`:
```python
from .cli import main

raise SystemExit(main())
```

`pyproject.toml`'da `[tool.setuptools.packages.find]` satırının üstüne ekleyin:
```toml
[project.scripts]
dmodel = "dmodel.cli:main"

```
Komutun oluşması için paketi yeniden kurun: `.venv/Scripts/python -m pip install -e ".[dev]"`

- [ ] **Step 6: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_launch_local.py -v`
Expected: PASS (5 test). Her test worker süreçleri başlattığı için toplam ~1.5–2 dk sürer; sürenin çoğu süreç başına PyTorch açılışı.

- [ ] **Step 7: Elle bir deneme yap**

Run: `.venv/Scripts/python -m dmodel launch-local --config examples/tiny_gpt/run.toml --threads 1`
(Kurulu `dmodel` komutu kullanıcı kodunu ancak Task 8'den sonra bulur.)
Expected: 3 worker kaydolur, `stage 0..2` atamaları yazılır, `step 1/30 … step 30/30` satırlarında kayıp düşer, son satır `final loss … results in runs/tiny-gpt-…`. Çıkış kodu 0.

- [ ] **Step 8: Commit**

```bash
git add src/dmodel/worker.py src/dmodel/launch.py src/dmodel/cli.py src/dmodel/__main__.py pyproject.toml tests/integration/specs.py tests/integration/test_launch_local.py
git commit -m "feat: add workers, launch-local and the dmodel command" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Komut satırı davranışı ve kullanıcı kodunun bulunması

**Files:**
- Modify: `src/dmodel/cli.py`
- Test: `tests/integration/test_cli.py`

**Interfaces:**
- Consumes: Task 7'deki `dmodel.cli.main`
- Produces: `main()` başında çalışma klasörünü `sys.path`'e ekler (`python -m dmodel` ile aynı davranış), böylece kurulu `dmodel` komutu `mymodel:spec` gibi kullanıcı kodunu bulur.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/integration/test_cli.py`:
```python
import os
import subprocess
import sys
from pathlib import Path


def _dmodel(*args, env=None, timeout=180):
    return subprocess.run(
        [sys.executable, "-m", "dmodel", *args], capture_output=True, text=True, env=env, timeout=timeout
    )


def test_help_lists_the_three_commands():
    result = _dmodel("--help")
    assert result.returncode == 0
    for command in ("coordinator", "worker", "launch-local"):
        assert command in result.stdout


def test_launch_local_trains_and_reports_the_final_loss(tmp_path):
    config = tmp_path / "run.toml"
    text = Path("examples/tiny_gpt/run.toml").read_text()
    text = text.replace("steps = 30", "steps = 3").replace('output_dir = "runs"', f'output_dir = "{tmp_path.as_posix()}"')
    config.write_text(text)
    result = _dmodel("launch-local", "--config", str(config), "--workers", "2", "--threads", "1")
    assert result.returncode == 0, result.stderr
    assert "step 3/3" in result.stdout and "final loss" in result.stdout


def test_worker_without_a_token_says_what_to_set():
    env = {k: v for k, v in os.environ.items() if k != "DMODEL_TOKEN"}
    result = _dmodel("worker", "--coordinator", "127.0.0.1:1", env=env)
    assert result.returncode == 1
    assert "DMODEL_TOKEN is not set" in result.stderr


def test_bad_config_is_reported_without_a_traceback(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text('[run]\nname = "x"\nsteps = 1\nbogus = 1\n')
    result = _dmodel("launch-local", "--config", str(bad))
    assert result.returncode == 1
    assert "unknown keys" in result.stderr and "Traceback" not in result.stderr


# The installed `dmodel` command, unlike `python -m dmodel`, does not put the working directory
# on sys.path. Simulate that and check that user modules ("examples...:spec") still import.
_AS_CONSOLE_SCRIPT = (
    "import os, sys; cwd = os.getcwd(); "
    "sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != cwd]; "
    "from dmodel.cli import main; raise SystemExit(main(sys.argv[1:]))"
)


def test_installed_command_imports_user_code_from_the_working_directory(tmp_path):
    config = tmp_path / "run.toml"
    text = Path("examples/tiny_gpt/run.toml").read_text()
    text = text.replace("steps = 30", "steps = 2").replace('output_dir = "runs"', f'output_dir = "{tmp_path.as_posix()}"')
    config.write_text(text)
    result = subprocess.run(
        [sys.executable, "-c", _AS_CONSOLE_SCRIPT, "launch-local", "--config", str(config), "--workers", "2", "--threads", "1"],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "final loss" in result.stdout
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_cli.py -v`
Expected: `test_installed_command_imports_user_code_from_the_working_directory` FAIL — stderr'de `No module named 'examples'`; diğer 4 test PASS (Task 7'nin davranışını sabitliyorlar).

- [ ] **Step 3: Düzeltmeyi yaz**

`src/dmodel/cli.py`'de `def _token(` satırının hemen üstüne ekleyin:
```python
def _make_working_directory_importable() -> None:
    # `python -m dmodel` puts the working directory on sys.path, the installed `dmodel` command
    # does not; user code such as "mymodel:spec" must import the same way in both.
    cwd = os.getcwd()
    if not any(os.path.abspath(p or ".") == cwd for p in sys.path):
        sys.path.insert(0, cwd)

```

`main` içinde `args = _parser().parse_args(argv)` satırının altına ekleyin:
```python
    _make_working_directory_importable()
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/integration/test_cli.py -v`
Expected: PASS (5 test)

- [ ] **Step 5: Kurulu komutla elle dene**

Run: `.venv/Scripts/dmodel launch-local --config examples/tiny_gpt/run.toml --threads 1`
Expected: Task 7'deki gibi 30 adım, `final loss …`, çıkış kodu 0.

- [ ] **Step 6: Commit**

```bash
git add src/dmodel/cli.py tests/integration/test_cli.py
git commit -m "fix: let the installed dmodel command import user code from the working directory" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Docker ile 3 Linux konteyneri

**Files:**
- Create: `docker/Dockerfile`, `docker/docker-compose.yml`, `.dockerignore`

**Interfaces:**
- Consumes: `dmodel` komutu, `examples/tiny_gpt/run.toml`
- Produces: `dmodel:dev` imajı (Python 3.13 + CPU PyTorch `2.14.1`), Compose ile `coordinator` + `worker-1..3` servisleri; metrikler ana makinede `./runs` altına yazılır.

Bu görevin otomatik testi yok: Docker CI'da çalıştırılmıyor. Doğrulama, aşağıdaki gerçek çalıştırmadır.

- [ ] **Step 1: Dosyaları yaz**

`docker/Dockerfile`:
```dockerfile
# Linux image for running dmodel workers and the coordinator in containers (CPU PyTorch).
FROM python:3.13-slim

ARG TORCH_VERSION=2.14.1
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .
COPY examples ./examples

ENV PYTHONUNBUFFERED=1
```

`docker/docker-compose.yml`:
```yaml
# A coordinator and 3 workers, each in its own Linux container on one Docker network.
#
#   export DMODEL_TOKEN=<any shared secret>
#   docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit --exit-code-from coordinator
#
# Metrics land in ./runs on the host.

x-worker: &worker
  image: dmodel:dev
  depends_on: [coordinator]
  environment:
    DMODEL_TOKEN: ${DMODEL_TOKEN:?set DMODEL_TOKEN to a shared secret}

services:
  coordinator:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    image: dmodel:dev
    command: ["dmodel", "coordinator", "--config", "examples/tiny_gpt/run.toml", "--bind", "0.0.0.0:29500"]
    environment:
      DMODEL_TOKEN: ${DMODEL_TOKEN:?set DMODEL_TOKEN to a shared secret}
    volumes:
      - ../runs:/app/runs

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

`.dockerignore`:
```gitignore
.venv/
.git/
.superpowers/
runs/
checkpoints/
**/__pycache__/
*.egg-info/
.pytest_cache/
```

- [ ] **Step 2: İmajı oluştur**

Run: `DMODEL_TOKEN=local-secret docker compose -f docker/docker-compose.yml build`
Expected: `Service coordinator  Built`. İlk seferde PyTorch indirildiği için ~1–3 dk; imaj ~1.5 GB.

- [ ] **Step 3: Çalıştır**

Run: `DMODEL_TOKEN=local-secret docker compose -f docker/docker-compose.yml up --abort-on-container-exit --exit-code-from coordinator`
Expected: 3 worker `172.x.x.x` adresleriyle kaydolur, `step 1/30` … `step 30/30` boyunca kayıp düşer (prototipte 4.32 → 0.57), `worker-* exited with code 0`, komutun çıkış kodu 0. `runs/tiny-gpt-…/metrics.jsonl` ana makinede oluşur.

- [ ] **Step 4: Temizle**

Run: `DMODEL_TOKEN=x docker compose -f docker/docker-compose.yml down`
Expected: konteynerler ve `docker_default` ağı silinir.

- [ ] **Step 5: Commit**

```bash
git add docker/Dockerfile docker/docker-compose.yml .dockerignore
git commit -m "feat: run a coordinator and three workers in Docker containers" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: CI, README ve spec güncellemesi

**Files:**
- Modify: `.github/workflows/ci.yml`, `README.md`, `docs/superpowers/specs/2026-10-13-pipeline-engine-design.md`

**Interfaces:**
- Consumes: tüm aşama
- Produces: Her push'ta (tüm dallar) ve PR'da çalışan, Node 24 tabanlı eklentilerle CI; kullanım anlatan README; Aşama B kararlarını kaydeden spec.

- [ ] **Step 1: CI'ı güncelle**

`.github/workflows/ci.yml`'de:
- `on:` bloğunu şununla değiştirin (spec §8: her commit'te çalışsın):
```yaml
on:
  push:
  pull_request:
```
- `actions/checkout@v4` → `actions/checkout@v7`, `actions/setup-python@v5` → `actions/setup-python@v7`.

- [ ] **Step 2: README'yi yaz**

`README.md` içeriğini şununla değiştirin:
````markdown
# dmodel

Pipeline-parallel training for a few ordinary computers on the same LAN: a model is split into
consecutive blocks, each machine trains its own blocks, and activations/gradients flow between them
over authenticated TCP. Results are bit-for-bit identical to single-process training with the same
micro-batches (CPU, fp32).

Status: core engine, networking and orchestration work; checkpoints and metrics/trace are next.
Design: `docs/superpowers/specs/`.

## Install

    python -m venv .venv
    .venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    .venv/Scripts/python -m pip install -e ".[dev]"

(On Linux use `.venv/bin/...`; pick the PyTorch index that matches your GPU, or `/whl/cpu`.)

## One computer

    .venv/Scripts/dmodel launch-local --config examples/tiny_gpt/run.toml

Starts the coordinator and 3 worker processes that talk over 127.0.0.1, exactly as on a LAN.

## Several computers on a LAN

Every machine needs the same code (e.g. the same git commit) and the same secret token:

    export DMODEL_TOKEN=<shared secret>

On the coordinator machine:

    dmodel coordinator --config examples/tiny_gpt/run.toml --bind 0.0.0.0:29500

On each worker machine (unique names; allow the ports through the firewall):

    dmodel worker --coordinator <coordinator-ip>:29500 --name pc-1 --listen 0.0.0.0:29501

## Docker: three Linux workers on one computer

    export DMODEL_TOKEN=<shared secret>
    docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit --exit-code-from coordinator

Metrics are written to `runs/<name>-<time>/metrics.jsonl`.

## Your own model

Write a `ModelSpec` (an ordered list of blocks, see `examples/tiny_gpt/model.py`) and a data
function `batches(model_cfg, seed, global_batch)`, then point `model.spec` and `data.fn` of a run
configuration at them (`"mypackage.mymodule:attribute"`).

## Tests

    .venv/Scripts/python -m pytest
````

- [ ] **Step 3: Spec'i güncelle**

`docs/superpowers/specs/2026-10-13-pipeline-engine-design.md`'de:

§4.6'daki `- Kullanıcı \`data.fn\` ile \`batches(cfg, seed) -> Iterator[tuple[inputs, labels]]\` sağlar; her eleman bir **global batch**tir.` satırını şununla değiştirin:
```markdown
- Kullanıcı `data.fn` ile `batches(model_cfg, seed, global_batch) -> Iterator[tuple[inputs, labels]]` sağlar; her eleman bir **global batch**tir (`model_cfg` = `[model].config`; global batch boyutu yapılandırmadan gelir).
```

§4.7'deki `- **DRY_RUN:** İlk batch ile tam bir deneme adımı …` maddesinin başına şu cümleyi ekleyin: `**(Aşama C'ye ertelendi; Aşama B'de koordinatör READY'den sonra doğrudan TRAINING'e geçer.)**`

Dosyanın sonuna ekleyin:
```markdown

---

## 12. Aşama B ile netleşen ayrıntılar (2026-10-16)

- **IO modeli:** Her süreçte bir `IOThread` asyncio döngüsü çalıştırır. Windows'ta CPython'un proactor döngüsü, iptal edilen bir IO işleminin aynı anda tamamlanmasında `InvalidStateError` ile döngüden çıkabilir; `IOThread` döngüyü yeniden başlatır.
- **Kimlik doğrulama:** Her bağlantı `challenge{nonce}` → `auth{HMAC-SHA256(token, nonce)}` → `auth_ok` ile açılır. Doğrulamadan önce ve kontrol kanalında yüklü (payload) mesaj kabul edilmez.
- **`Transport.send`** mesajı dönmeden önce serileştirir; çağıran tensörlerini sonra değiştirebilir.
- **Veri adresi:** Worker varsayılan olarak koordinatöre bağlandığı yerel adresi (`--advertise` ile değiştirilebilir) ve `--listen` portunu ilan eder.
- **Kontrol mesajları:** `register`, `welcome`/`reject`, `assign`, `ready`, `step`, `step_done`, `norm`/`norm_total`, `error`, `shutdown`, `abort` (ayrıntı: Aşama B planı, Task 6).
- **Sürüm uyumu:** Python major.minor, torch temel sürümü (`+cu126`/`+cpu` eki hariç), dmodel sürümü ve bayt sırası aynı olmalı. Kod özeti satır sonları normalize edilerek hesaplanır (Windows ve Linux kopyaları eşleşir).
- **Kurulu komut:** `dmodel` çalışma klasörünü `sys.path`'e ekler (`python -m dmodel` ile aynı).
- **Yapılandırma eklemeleri:** `training.weight_decay`, `training.lr_schedule` (`constant` | `cosine`), `training.warmup_steps`, `training.recv_timeout`. `[checkpoint]` ve `[metrics]` bölümleri Aşama C'de eklenecek.
- **Sonuç klasörü (B):** `plan.json` ve `metrics.jsonl` (`step`, `loss`, `step_time_s`). Kalan içerik (§4.10) Aşama C'de.
- **Hata tespiti (B):** Worker hatası (`error`) ve bağlantı kopması anında tüm çalıştırmayı durdurur. Asılı ama bağlı worker'ı yakalayan kalp atışı Aşama C'de.
- **Docker:** Temel Compose kurulumu (koordinatör + 3 worker) Aşama B'de. `tc netem` ile ağ koşulu taklidi Aşama C'de.
- **Gözlem:** Prototipte Windows'ta 3 süreçli `launch-local` ile Docker'daki 3 Linux konteynerinin ilk adımlarındaki kayıpları bit bit aynı çıktı.
```

- [ ] **Step 4: Tüm testleri çalıştır**

Run: `.venv/Scripts/python -m pytest -W error::pytest.PytestUnhandledThreadExceptionWarning`
Expected: PASS (tümü; Windows'ta ~3.5 dk)

- [ ] **Step 5: Commit**

```bash
git add .github/workflows/ci.yml README.md docs/superpowers/specs/2026-10-13-pipeline-engine-design.md
git commit -m "docs: usage guide, CI on every push with current actions, phase B spec notes" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
