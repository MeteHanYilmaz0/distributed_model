# Pipeline Motoru — Aşama A (Tek Süreçte Çekirdek) Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Alt proje 1'in çekirdeğini kurmak: zamanlama, model sözleşmesi, bölme, mesaj formatı, posta kutusu, stage çalıştırıcı, bağlı ağırlıklar ve gradyan kırpma. Bütün pipeline tek süreçte (stage başına bir thread) çalışacak ve tek süreçli eğitimle bit bit eşdeğer olduğu kanıtlanacak.

**Architecture:** Model sıralı bloklardan oluşur (`ModelSpec`). Bir `PartitionPlan` blokları stage'lere böler. Her stage bir `StageRuntime`'dır ve saf bir zamanlama fonksiyonunun (`gpipe` / `one_f_one_b`) ürettiği talimat listesini uygular. Stage'ler `Transport` arayüzü üzerinden konuşur. Bu aşamada arayüzün tek uygulaması bellek içi `MemoryTransport`; o da TCP'nin kullanacağı aynı ikili mesaj formatından geçer. `train_reference` modeli tek süreçte eğitir, `compare_training` iki sonucu karşılaştırır.

**Tech Stack:** Python ≥ 3.11 (geliştirme: 3.13), PyTorch, NumPy, pytest, pytest-timeout.

**Spec:** `docs/superpowers/specs/2026-10-13-pipeline-engine-design.md`

**Aşamalar:** Spec'teki Alt proje 1 üç plana bölündü. Her biri kendi başına çalışan ve test edilen bir yazılım bırakır:
- **A (bu plan):** Tek süreçte çekirdek. Spec §4.1–4.6, §4.11, §8 katman 1–3.
- **B (sonraki plan):** TCP taşıyıcı ve kimlik doğrulama, yapılandırma (TOML), koordinatör (kod özeti/sürüm kontrolü dahil), worker, CLI, `launch-local`, isteğe bağlı LR scheduler kancası, localhost entegrasyon testleri. Spec §4.1 (kod dağıtımı), §4.3 (TCP kısmı), §4.5 (scheduler), §4.7, §4.8, §4.12, §8 katman 4.
- **C (sonraki plan):** Checkpoint, hata tespiti/temiz durdurma, ölçüm ve trace, Docker. Spec §4.9, §4.10, §6, §8 katman 5.

## Global Constraints

- Python `>=3.11`; paket adı `dmodel`, kaynak `src/dmodel/` altında (src layout).
- Çalışma bağımlılıkları: `torch>=2.3`, `numpy>=1.26`. Geliştirme: `pytest>=8`, `pytest-timeout>=2.3`.
- Komutlar Windows'ta Git Bash için yazıldı: yorumlayıcı `.venv/Scripts/python`. Linux'ta `.venv/bin/python` kullanın.
- Ağdan **asla pickle** ile veri alınmaz; tensörler ham bayt + JSON başlıkla taşınır (spec §3).
- Mesaj öneki: `struct` biçimi `"<4sBBIQ"` (magic `b"DMDL"`, sürüm `1`, tip, başlık uzunluğu, yük uzunluğu = 18 bayt). Azami başlık 1 MiB, varsayılan azami yük 2 GiB.
- Her yönlendirilen mesaj posta kutusu anahtarını `header["key"]` olarak (JSON listesi) taşır.
- Blok `i`, `torch.manual_seed(seed + i)` altında CPU'da kurulur, sonra cihaza taşınır.
- Testler `torch.set_num_threads(1)` ile çalışır (`tests/conftest.py`); bit bit karşılaştırma buna dayanır.
- Kod, yorumlar ve commit mesajları İngilizce; her commit mesajı şu satırla biter: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

Spec'in ima ettiği ama ana eşdeğerlik testlerinin denemediği ve kullanıcıyı en çok vurabilecek beş durum. Her biri ilgili görevde bir testle sabitlendi:

1. **Bloklar arası tuple ve tamsayı yolcu tensör** (ör. attention maskesi int64): Sınırdan değişmeden geçmeli, gradyan almamalı, sonuç referansla bit bit eşit kalmalı. → Task 8, `test_tuple_outputs_passengers_and_unused_outputs_match_reference`
2. **Sonraki stage'in kullanmadığı bir kayan noktalı çıktı** ve gradyan gerektirmeyen sabit bir çıktı: Çökmemeli, ilgili parametrelerin gradyanı referanstaki gibi `None` kalmalı (AdamW'de sıfır gradyan ≠ gradyan yok). → Task 8, aynı test
3. **Girdisi hiç gelmeyen stage** (komşu çökmüş veya yanlış yapılandırılmış): Sonsuza kadar asılı kalmamalı, `recv_timeout` içinde `MailboxTimeout` vermeli. → Task 8, `test_stage_waiting_for_missing_input_times_out_instead_of_hanging`
4. **Bir stage'de istisna:** Bütün pipeline durmalı ve kullanıcı başka bir stage'in zaman aşımını değil, **o** stage'in hatasını görmeli. → Task 8, `test_failure_in_one_stage_stops_all_stages_with_its_error`
5. **Sıfır adımlık eğitim** (boş batch listesi): Asılı kalmadan başlangıç ağırlıklarını ve boş kayıp listesini döndürmeli. → Task 8, `test_zero_steps_returns_initial_weights_and_no_losses`

---

## Dosya Yapısı (bu aşamanın sonunda)

```
distributed_model/
├── .gitignore
├── README.md
├── pyproject.toml
├── .github/workflows/ci.yml                 # Task 12
├── src/dmodel/
│   ├── __init__.py                          # Task 1 — sürüm
│   ├── schedule.py                          # Task 2 — Action, gpipe, one_f_one_b, simulate
│   ├── spec.py                              # Task 3 — ModelSpec, BlockInfo, block_infos, build_blocks, forward_chain, bağlı parametre okuma
│   ├── partition.py                         # Task 4 — WorkerInfo, StageAssignment, PartitionPlan, bölücüler
│   ├── transport/
│   │   ├── __init__.py                      # Task 6 — dışa açılan isimler
│   │   ├── framing.py                       # Task 5 — Message, encode/decode
│   │   ├── mailbox.py                       # Task 6 — Mailbox
│   │   ├── base.py                          # Task 6 — Transport arayüzü, message_key
│   │   └── memory.py                        # Task 6 — MemoryHub, MemoryTransport
│   ├── batching.py                          # Task 7 — split_microbatches, to_device
│   ├── optim.py                             # Task 7 — build_optimizer
│   ├── ties.py                              # Task 7 (yerel bağlama) + Task 9 (stage'ler arası)
│   ├── verify.py                            # Task 7 — TrainResult, train_reference, compare_training
│   ├── stage.py                             # Task 8 (+ Task 9, 10) — StageConfig, StageRuntime
│   └── inprocess.py                         # Task 8 (+ Task 9, 10) — train_pipeline_inprocess
├── examples/
│   ├── __init__.py
│   └── tiny_gpt/{__init__.py, model.py, data.py}   # Task 3
└── tests/
    ├── __init__.py, conftest.py, helpers.py
    ├── test_package.py                      # Task 1
    ├── unit/{__init__.py, test_schedule.py, test_spec.py, test_partition.py,
    │         test_framing.py, test_mailbox_memory.py, test_verify.py, test_stage.py}
    └── equivalence/{__init__.py, test_pipeline.py, test_ties.py, test_clipping.py, test_cuda.py}
```

---

### Task 1: Proje iskeleti ve sanal ortam

**Files:**
- Create: `pyproject.toml`, `README.md`, `.gitignore`, `src/dmodel/__init__.py`
- Create: `tests/__init__.py`, `tests/conftest.py`, `tests/test_package.py`
- Create: `tests/unit/__init__.py`, `tests/equivalence/__init__.py`

**Interfaces:**
- Consumes: —
- Produces: `dmodel.__version__ == "0.1.0"`; `.venv` içinde kurulu, düzenlenebilir (`pip install -e`) paket; pytest yapılandırması (`pythonpath = ["."]` sayesinde `examples.*` ve `tests.helpers` içe aktarılabilir).

- [ ] **Step 1: Sanal ortamı kur ve CUDA'lı PyTorch'u yükle**

```bash
python -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Expected: `2.x.x+cu126 True`. İndirme ~2.5 GB. `False` çıkarsa devam edin; bu aşamadaki testler CPU'da çalışır, yalnız Task 11 atlanır.

- [ ] **Step 2: Proje dosyalarını yaz**

`pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "dmodel"
version = "0.1.0"
description = "Pipeline-parallel training across a few ordinary machines on a LAN"
readme = "README.md"
requires-python = ">=3.11"
dependencies = ["torch>=2.3", "numpy>=1.26"]

[project.optional-dependencies]
dev = ["pytest>=8", "pytest-timeout>=2.3"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
timeout = 120
addopts = "-ra"
```

`README.md`:
```markdown
# dmodel

Pipeline-parallel training for a few ordinary computers on the same LAN: a model is split into
consecutive blocks, each machine trains its own blocks, and activations/gradients flow between them.

Status: early development (in-process core engine). Design: `docs/superpowers/specs/`.

## Development

    python -m venv .venv
    .venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    .venv/Scripts/python -m pip install -e ".[dev]"
    .venv/Scripts/python -m pytest
```

`.gitignore`:
```gitignore
.venv/
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
build/
dist/
runs/
checkpoints/
```

`tests/conftest.py`:
```python
import pytest
import torch


@pytest.fixture(autouse=True, scope="session")
def _deterministic_torch():
    # One intra-op thread: CPU reductions then run in a fixed order, so pipeline and
    # reference runs can be compared bit for bit.
    torch.set_num_threads(1)
```

`tests/__init__.py`, `tests/unit/__init__.py`, `tests/equivalence/__init__.py`: boş dosyalar.

- [ ] **Step 3: Başarısız testi yaz**

`tests/test_package.py`:
```python
import dmodel


def test_package_has_version():
    assert dmodel.__version__ == "0.1.0"
```

- [ ] **Step 4: Testin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pip install pytest pytest-timeout && .venv/Scripts/python -m pytest tests/test_package.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel'`

- [ ] **Step 5: Paketi oluştur ve kur**

`src/dmodel/__init__.py`:
```python
"""dmodel: pipeline-parallel training across a few ordinary machines on a LAN."""

__version__ = "0.1.0"
```

Run: `.venv/Scripts/python -m pip install -e ".[dev]"`

- [ ] **Step 6: Testin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/test_package.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml README.md .gitignore src/dmodel/__init__.py tests/
git commit -m "build: scaffold dmodel package with pytest setup" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Zamanlamalar (GPipe, 1F1B) ve simülatör

**Files:**
- Create: `src/dmodel/schedule.py`
- Test: `tests/unit/test_schedule.py`

**Interfaces:**
- Consumes: —
- Produces:
  - `Action(kind: Literal["F","B"], mb: int)` (frozen dataclass, `mb` 0 tabanlı)
  - `gpipe(num_stages: int, stage_id: int, num_microbatches: int) -> list[Action]`
  - `one_f_one_b(num_stages: int, stage_id: int, num_microbatches: int) -> list[Action]`
  - `get_schedule(name: str) -> ScheduleFn` (`"gpipe"`, `"1f1b"`; bilinmeyen ad → `ValueError("unknown schedule …")`)
  - `validate_schedule(actions: list[Action], num_microbatches: int) -> None` (`ValueError`)
  - `SimResult(total_time: float, bubble_ratio: float, peak_in_flight: list[int], timeline: list[list[tuple[Action, float, float]]])`
  - `simulate(schedules: list[list[Action]], f_cost: list[float], b_cost: list[float]) -> SimResult` (kilitlenmede `ValueError("schedules deadlock")`)

- [ ] **Step 1: Başarısız testleri yaz**

`tests/unit/test_schedule.py`:
```python
import pytest

from dmodel.schedule import Action, get_schedule, gpipe, one_f_one_b, simulate, validate_schedule

F, B = "F", "B"


def kinds(actions):
    return [f"{a.kind}{a.mb}" for a in actions]


def test_gpipe_runs_all_forwards_then_all_backwards():
    assert kinds(gpipe(3, 1, 3)) == ["F0", "F1", "F2", "B0", "B1", "B2"]


@pytest.mark.parametrize(
    "stage, expected",
    [
        (0, ["F0", "F1", "F2", "B0", "F3", "B1", "B2", "B3"]),
        (1, ["F0", "F1", "B0", "F2", "B1", "F3", "B2", "B3"]),
        (2, ["F0", "B0", "F1", "B1", "F2", "B2", "F3", "B3"]),
    ],
)
def test_one_f_one_b_matches_hand_written_order(stage, expected):
    assert kinds(one_f_one_b(3, stage, 4)) == expected


def test_one_f_one_b_with_fewer_microbatches_than_stages():
    assert kinds(one_f_one_b(4, 0, 2)) == ["F0", "F1", "B0", "B1"]


@pytest.mark.parametrize("name", ["gpipe", "1f1b"])
@pytest.mark.parametrize("stages", [1, 2, 3, 4])
@pytest.mark.parametrize("micro", [1, 2, 3, 8])
def test_every_schedule_is_valid_and_deadlock_free(name, stages, micro):
    fn = get_schedule(name)
    schedules = [fn(stages, s, micro) for s in range(stages)]
    for actions in schedules:
        validate_schedule(actions, micro)
    simulate(schedules, [1.0] * stages, [1.0] * stages)


def test_bubble_ratio_matches_formula():
    s, m = 3, 4
    for fn in (gpipe, one_f_one_b):
        result = simulate([fn(s, i, m) for i in range(s)], [1.0] * s, [2.0] * s)
        assert result.total_time == pytest.approx((m + s - 1) * 3.0)
        assert result.bubble_ratio == pytest.approx((s - 1) / (m + s - 1))


def test_peak_in_flight_gpipe_is_m_and_1f1b_is_at_most_stage_count():
    s, m = 3, 8
    g = simulate([gpipe(s, i, m) for i in range(s)], [1.0] * s, [1.0] * s)
    o = simulate([one_f_one_b(s, i, m) for i in range(s)], [1.0] * s, [1.0] * s)
    assert g.peak_in_flight == [8, 8, 8]
    assert o.peak_in_flight == [3, 2, 1]


def test_simulate_detects_deadlock():
    # Stage 0 waits for B0 before sending F0 downstream: impossible.
    bad = [[Action(B, 0), Action(F, 0)], [Action(F, 0), Action(B, 0)]]
    with pytest.raises(ValueError, match="deadlock"):
        simulate(bad, [1.0, 1.0], [1.0, 1.0])


@pytest.mark.parametrize(
    "actions, message",
    [
        ([Action(B, 0), Action(F, 0)], "B before F"),
        ([Action(F, 0), Action(F, 0), Action(B, 0)], "duplicate F"),
        ([Action(F, 0)], "exactly once"),
        ([Action(F, 5), Action(B, 5)], "out of range"),
    ],
)
def test_validate_schedule_rejects_bad_lists(actions, message):
    with pytest.raises(ValueError, match=message):
        validate_schedule(actions, 1)


def test_bad_arguments_and_unknown_name():
    with pytest.raises(ValueError):
        gpipe(2, 2, 1)
    with pytest.raises(ValueError):
        one_f_one_b(2, 0, 0)
    with pytest.raises(ValueError, match="unknown schedule"):
        get_schedule("zero-bubble")
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_schedule.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.schedule'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/schedule.py`:
```python
"""Pipeline schedules as pure functions, plus a cost simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal


@dataclass(frozen=True)
class Action:
    kind: Literal["F", "B"]
    mb: int  # 0-based micro-batch index


ScheduleFn = Callable[[int, int, int], list[Action]]


def _check_args(num_stages: int, stage_id: int, num_microbatches: int) -> None:
    if num_stages < 1:
        raise ValueError(f"num_stages must be >= 1, got {num_stages}")
    if not 0 <= stage_id < num_stages:
        raise ValueError(f"stage_id must be in [0, {num_stages}), got {stage_id}")
    if num_microbatches < 1:
        raise ValueError(f"num_microbatches must be >= 1, got {num_microbatches}")


def gpipe(num_stages: int, stage_id: int, num_microbatches: int) -> list[Action]:
    """All forwards, then all backwards."""
    _check_args(num_stages, stage_id, num_microbatches)
    forwards = [Action("F", m) for m in range(num_microbatches)]
    backwards = [Action("B", m) for m in range(num_microbatches)]
    return forwards + backwards


def one_f_one_b(num_stages: int, stage_id: int, num_microbatches: int) -> list[Action]:
    """Warm-up forwards, then alternate one forward / one backward, then drain backwards."""
    _check_args(num_stages, stage_id, num_microbatches)
    warmup = min(num_stages - stage_id - 1, num_microbatches)
    actions = [Action("F", m) for m in range(warmup)]
    next_f, next_b = warmup, 0
    while next_f < num_microbatches:
        actions.append(Action("F", next_f))
        next_f += 1
        actions.append(Action("B", next_b))
        next_b += 1
    while next_b < num_microbatches:
        actions.append(Action("B", next_b))
        next_b += 1
    return actions


SCHEDULES: dict[str, ScheduleFn] = {"gpipe": gpipe, "1f1b": one_f_one_b}


def get_schedule(name: str) -> ScheduleFn:
    try:
        return SCHEDULES[name]
    except KeyError:
        raise ValueError(f"unknown schedule {name!r}; choose one of {sorted(SCHEDULES)}") from None


def validate_schedule(actions: list[Action], num_microbatches: int) -> None:
    """Each micro-batch has exactly one F and one B, and its F comes first."""
    seen_f: set[int] = set()
    seen_b: set[int] = set()
    for a in actions:
        if not 0 <= a.mb < num_microbatches:
            raise ValueError(f"micro-batch {a.mb} out of range")
        if a.kind == "F":
            if a.mb in seen_f:
                raise ValueError(f"duplicate F for micro-batch {a.mb}")
            seen_f.add(a.mb)
        else:
            if a.mb not in seen_f:
                raise ValueError(f"B before F for micro-batch {a.mb}")
            if a.mb in seen_b:
                raise ValueError(f"duplicate B for micro-batch {a.mb}")
            seen_b.add(a.mb)
    expected = set(range(num_microbatches))
    if seen_f != expected or seen_b != expected:
        raise ValueError("schedule does not cover every micro-batch exactly once")


@dataclass(frozen=True)
class SimResult:
    total_time: float
    bubble_ratio: float
    peak_in_flight: list[int]
    timeline: list[list[tuple[Action, float, float]]]


def simulate(schedules: list[list[Action]], f_cost: list[float], b_cost: list[float]) -> SimResult:
    """Replay per-stage action lists with per-stage costs and zero communication time.

    F(m) on stage s waits for F(m) on stage s-1; B(m) on stage s waits for B(m) on stage s+1.
    Raises ValueError if the schedules deadlock.
    """
    n = len(schedules)
    if len(f_cost) != n or len(b_cost) != n:
        raise ValueError("need one f_cost and one b_cost per stage")
    finish: dict[tuple[str, int, int], float] = {}
    free_at = [0.0] * n
    pos = [0] * n
    in_flight = [0] * n
    peak = [0] * n
    timeline: list[list[tuple[Action, float, float]]] = [[] for _ in range(n)]
    remaining = sum(len(s) for s in schedules)
    while remaining:
        progressed = False
        for s in range(n):
            if pos[s] == len(schedules[s]):
                continue
            a = schedules[s][pos[s]]
            if a.kind == "F":
                dep = ("F", s - 1, a.mb) if s > 0 else None
                cost = f_cost[s]
            else:
                dep = ("B", s + 1, a.mb) if s < n - 1 else None
                cost = b_cost[s]
            if dep is not None and dep not in finish:
                continue
            start = max(free_at[s], finish[dep] if dep is not None else 0.0)
            end = start + cost
            finish[(a.kind, s, a.mb)] = end
            free_at[s] = end
            timeline[s].append((a, start, end))
            in_flight[s] += 1 if a.kind == "F" else -1
            peak[s] = max(peak[s], in_flight[s])
            pos[s] += 1
            remaining -= 1
            progressed = True
        if not progressed:
            raise ValueError("schedules deadlock")
    total = max(free_at) if n else 0.0
    busy = sum(end - start for stage in timeline for _, start, end in stage)
    bubble = 1.0 - busy / (n * total) if total > 0 else 0.0
    return SimResult(total, bubble, peak, timeline)
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_schedule.py -v`
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/schedule.py tests/unit/test_schedule.py
git commit -m "feat: add GPipe and 1F1B schedules with a cost simulator" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Model sözleşmesi ve örnek model (tiny_gpt)

**Files:**
- Create: `src/dmodel/spec.py`
- Create: `examples/__init__.py`, `examples/tiny_gpt/__init__.py` (boş), `examples/tiny_gpt/model.py`, `examples/tiny_gpt/data.py`
- Test: `tests/unit/test_spec.py`

**Interfaces:**
- Consumes: —
- Produces:
  - `ModelSpec` protokolü: `num_blocks() -> int`, `build_block(index) -> nn.Module`, `loss(output, labels) -> Tensor`; isteğe bağlı `tied_parameters() -> list[list[tuple[int, str]]]`
  - `BlockInfo(index: int, param_count: int, param_bytes: int, param_names: tuple[str, ...])`
  - `block_infos(spec) -> list[BlockInfo]` (meta cihazda)
  - `build_blocks(spec, start, end, *, seed, device="cpu") -> list[nn.Module]`
  - `forward_chain(blocks, x)` (tuple çıktıyı sonraki bloğa konumsal argüman olarak açar)
  - `get_tied_parameters(spec) -> list[list[tuple[int, str]]]`, `validate_tied_parameters(groups, infos) -> None`
  - `examples.tiny_gpt.model.spec(cfg: dict | None) -> TinyGPTSpec` (bloklar: 0 = embedding, 1..n_layers = transformer, son = head; `cfg["tie_embeddings"]` ile `[(0,"tok_emb.weight"), (son,"head.weight")]`), `DEFAULTS`
  - `examples.tiny_gpt.data.batches(cfg, seed, global_batch) -> Iterator[tuple[Tensor, Tensor]]` (sonsuz; int64 `(global_batch, seq_len)`; sonraki token = `(3*t + 1) % vocab`)

- [ ] **Step 1: Başarısız testleri yaz**

`tests/unit/test_spec.py`:
```python
import itertools

import pytest
import torch
from torch import nn

from dmodel.spec import (
    block_infos,
    build_blocks,
    forward_chain,
    get_tied_parameters,
    validate_tied_parameters,
)
from examples.tiny_gpt.data import batches
from examples.tiny_gpt.model import spec as tiny_spec


class Linears:
    def __init__(self, n=3):
        self.n = n

    def num_blocks(self):
        return self.n

    def build_block(self, i):
        return nn.Linear(4, 4)

    def loss(self, out, labels):
        return ((out - labels) ** 2).mean()


def test_block_infos_use_no_real_memory_and_count_params():
    spec = tiny_spec({"n_layers": 2, "d_model": 8, "n_heads": 2, "vocab": 10, "seq_len": 4})
    infos = block_infos(spec)
    assert [i.index for i in infos] == [0, 1, 2, 3]
    assert infos[0].param_count == 10 * 8 + 4 * 8
    assert "tok_emb.weight" in infos[0].param_names
    assert infos[0].param_bytes == infos[0].param_count * 4


def test_build_blocks_is_independent_of_range():
    spec = tiny_spec({"n_layers": 3})
    whole = build_blocks(spec, 0, 5, seed=7)
    part = build_blocks(spec, 2, 4, seed=7)
    for a, b in zip(whole[2:4], part):
        for (na, pa), (nb, pb) in zip(a.named_parameters(), b.named_parameters()):
            assert na == nb
            assert torch.equal(pa, pb)


def test_build_blocks_rejects_bad_range():
    with pytest.raises(ValueError):
        build_blocks(Linears(3), 2, 2, seed=0)
    with pytest.raises(ValueError):
        build_blocks(Linears(3), 0, 4, seed=0)


def test_forward_chain_unpacks_tuples():
    class Pair(nn.Module):
        def forward(self, x):
            return x, x + 1

    class Add(nn.Module):
        def forward(self, a, b):
            return a + b

    out = forward_chain([Pair(), Add()], torch.ones(2))
    assert torch.equal(out, torch.full((2,), 3.0))


def test_tied_parameters_are_read_and_validated():
    spec = tiny_spec({"tie_embeddings": True, "n_layers": 2})
    groups = get_tied_parameters(spec)
    assert groups == [[(0, "tok_emb.weight"), (3, "head.weight")]]
    validate_tied_parameters(groups, block_infos(spec))
    assert get_tied_parameters(Linears()) == []
    with pytest.raises(ValueError, match="no parameter"):
        validate_tied_parameters([[(0, "nope"), (1, "weight")]], block_infos(Linears()))
    with pytest.raises(ValueError, match="at least two"):
        validate_tied_parameters([[(0, "weight")]], block_infos(Linears()))
    with pytest.raises(ValueError, match="missing block"):
        validate_tied_parameters([[(0, "weight"), (9, "weight")]], block_infos(Linears()))
    with pytest.raises(ValueError, match="more than one"):
        validate_tied_parameters([[(0, "weight"), (1, "weight")], [(0, "weight"), (2, "weight")]], block_infos(Linears()))


def test_tiny_gpt_forward_shapes():
    spec = tiny_spec()
    blocks = build_blocks(spec, 0, spec.num_blocks(), seed=0)
    inputs, labels = next(batches(None, seed=0, global_batch=2))
    logits = forward_chain(blocks, inputs)
    assert logits.shape == (2, 16, 64)
    assert spec.loss(logits, labels).ndim == 0


def test_tiny_gpt_data_follows_rule_and_is_deterministic():
    a = list(itertools.islice(batches({"vocab": 64, "seq_len": 8}, seed=3, global_batch=4), 2))
    b = list(itertools.islice(batches({"vocab": 64, "seq_len": 8}, seed=3, global_batch=4), 2))
    inputs, labels = a[0]
    assert inputs.shape == labels.shape == (4, 8) and inputs.dtype == torch.int64
    assert torch.equal(labels, (3 * inputs + 1) % 64)
    assert all(torch.equal(x[0], y[0]) for x, y in zip(a, b))
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_spec.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.spec'`

- [ ] **Step 3: `src/dmodel/spec.py`'yi yaz**

```python
"""The model contract: a model is an ordered list of blocks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn


@runtime_checkable
class ModelSpec(Protocol):
    """A model as an ordered chain of blocks; block i's output is block i+1's input.

    Optional extra method: ``tied_parameters() -> list[list[tuple[int, str]]]``.
    """

    def num_blocks(self) -> int: ...

    def build_block(self, index: int) -> nn.Module: ...

    def loss(self, output: Any, labels: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class BlockInfo:
    index: int
    param_count: int
    param_bytes: int
    param_names: tuple[str, ...]


def block_infos(spec: ModelSpec) -> list[BlockInfo]:
    """Build every block on the meta device (no memory) and describe its parameters."""
    infos = []
    for i in range(spec.num_blocks()):
        with torch.device("meta"):
            block = spec.build_block(i)
        params = list(block.named_parameters())
        infos.append(
            BlockInfo(
                index=i,
                param_count=sum(p.numel() for _, p in params),
                param_bytes=sum(p.numel() * p.element_size() for _, p in params),
                param_names=tuple(name for name, _ in params),
            )
        )
    return infos


def build_blocks(
    spec: ModelSpec, start: int, end: int, *, seed: int, device: torch.device | str = "cpu"
) -> list[nn.Module]:
    """Build blocks [start, end) for real. Block i is initialised under seed ``seed + i`` on CPU,
    so its weights do not depend on how the model is partitioned.

    Uses the global RNG: call from one thread at a time.
    """
    if not 0 <= start < end <= spec.num_blocks():
        raise ValueError(f"invalid block range [{start}, {end}) for {spec.num_blocks()} blocks")
    blocks = []
    for i in range(start, end):
        torch.manual_seed(seed + i)
        blocks.append(spec.build_block(i).to(device))
    return blocks


def forward_chain(blocks: list[nn.Module], x: Any) -> Any:
    """Run blocks in order. A tuple output is unpacked as positional arguments of the next block."""
    for block in blocks:
        x = block(*x) if isinstance(x, tuple) else block(x)
    return x


def get_tied_parameters(spec: ModelSpec) -> list[list[tuple[int, str]]]:
    fn = getattr(spec, "tied_parameters", None)
    if fn is None:
        return []
    return [[(int(b), str(n)) for b, n in group] for group in fn()]


def validate_tied_parameters(groups: list[list[tuple[int, str]]], infos: list[BlockInfo]) -> None:
    seen: set[tuple[int, str]] = set()
    for group in groups:
        if len(group) < 2:
            raise ValueError(f"tied group {group} needs at least two members")
        for block_index, name in group:
            if not 0 <= block_index < len(infos):
                raise ValueError(f"tied parameter refers to missing block {block_index}")
            if name not in infos[block_index].param_names:
                raise ValueError(f"block {block_index} has no parameter {name!r}")
            if (block_index, name) in seen:
                raise ValueError(f"parameter {(block_index, name)} appears in more than one tied group")
            seen.add((block_index, name))
```

- [ ] **Step 4: Örnek modeli yaz**

`examples/__init__.py` ve `examples/tiny_gpt/__init__.py`: boş dosyalar.

`examples/tiny_gpt/model.py`:
```python
"""A small GPT-style language model written as a dmodel block list.

Blocks: 0 = embedding, 1..n_layers = transformer blocks, n_layers+1 = output head.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DEFAULTS = {"n_layers": 4, "d_model": 32, "n_heads": 4, "vocab": 64, "seq_len": 16, "dropout": 0.0, "tie_embeddings": False}


class Embedding(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab"], cfg["d_model"])
        self.pos_emb = nn.Embedding(cfg["seq_len"], cfg["d_model"])
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(idx.shape[1], device=idx.device)
        return self.drop(self.tok_emb(idx) + self.pos_emb(pos))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = cfg["d_model"]
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg["n_heads"], dropout=cfg["dropout"], batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(cfg["dropout"]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class LMHead(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.ln_f = nn.LayerNorm(cfg["d_model"])
        self.head = nn.Linear(cfg["d_model"], cfg["vocab"], bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.ln_f(x))


class TinyGPTSpec:
    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = {**DEFAULTS, **(cfg or {})}

    def num_blocks(self) -> int:
        return self.cfg["n_layers"] + 2

    def build_block(self, index: int) -> nn.Module:
        if index == 0:
            return Embedding(self.cfg)
        if index == self.num_blocks() - 1:
            return LMHead(self.cfg)
        if 0 < index < self.num_blocks() - 1:
            return TransformerBlock(self.cfg)
        raise IndexError(f"block {index} out of range")

    def loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten())

    def tied_parameters(self) -> list[list[tuple[int, str]]]:
        if not self.cfg["tie_embeddings"]:
            return []
        return [[(0, "tok_emb.weight"), (self.num_blocks() - 1, "head.weight")]]


def spec(cfg: dict | None = None) -> TinyGPTSpec:
    return TinyGPTSpec(cfg)
```

`examples/tiny_gpt/data.py`:
```python
"""Synthetic, learnable token data for tiny_gpt: each next token is (3 * token + 1) mod vocab."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from .model import DEFAULTS


def batches(cfg: dict | None, seed: int, global_batch: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Endless stream of (inputs, labels), both int64 of shape (global_batch, seq_len)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    vocab, seq_len = cfg["vocab"], cfg["seq_len"]
    gen = torch.Generator().manual_seed(seed)
    while True:
        seq = torch.empty(global_batch, seq_len + 1, dtype=torch.int64)
        seq[:, 0] = torch.randint(0, vocab, (global_batch,), generator=gen)
        for t in range(seq_len):
            seq[:, t + 1] = (3 * seq[:, t] + 1) % vocab
        yield seq[:, :-1].clone(), seq[:, 1:].clone()
```

- [ ] **Step 5: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_spec.py -v`
Expected: PASS (tümü)

- [ ] **Step 6: Commit**

```bash
git add src/dmodel/spec.py examples/ tests/unit/test_spec.py
git commit -m "feat: add block-list model contract and tiny_gpt example" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Bölme planı ve bölücüler

**Files:**
- Create: `src/dmodel/partition.py`
- Test: `tests/unit/test_partition.py`

**Interfaces:**
- Consumes: `dmodel.spec.BlockInfo`, `dmodel.spec.block_infos`
- Produces:
  - `WorkerInfo(worker_id: str)`
  - `StageAssignment(stage_id: int, worker_id: str, block_start: int, block_end: int)` (`block_end` hariç)
  - `PartitionPlan(stages: tuple[StageAssignment, ...])`, `.num_stages`, `.stage_of_block(i) -> int`
  - `Partitioner` protokolü: `plan(blocks: list[BlockInfo], workers: list[WorkerInfo]) -> PartitionPlan`
  - `validate_plan(plan, num_blocks)`, `plan_from_boundaries(boundaries, workers)`, `min_max_boundaries(costs, num_stages) -> list[int]`
  - `EqualParamsPartitioner()`, `ManualPartitioner(boundaries)`

- [ ] **Step 1: Başarısız testleri yaz**

`tests/unit/test_partition.py`:
```python
import pytest
from torch import nn

from dmodel.partition import (
    EqualParamsPartitioner,
    ManualPartitioner,
    PartitionPlan,
    StageAssignment,
    WorkerInfo,
    min_max_boundaries,
    plan_from_boundaries,
    validate_plan,
)
from dmodel.spec import block_infos
from examples.tiny_gpt.model import spec as tiny_spec


class Linears:
    def __init__(self, n=3):
        self.n = n

    def num_blocks(self):
        return self.n

    def build_block(self, i):
        return nn.Linear(4, 4)

    def loss(self, out, labels):
        return ((out - labels) ** 2).mean()


def workers(n):
    return [WorkerInfo(f"w{i}") for i in range(n)]


def test_min_max_boundaries_is_optimal():
    assert min_max_boundaries([1, 1, 1, 1], 2) == [0, 2, 4]
    assert min_max_boundaries([10, 1, 1, 1, 1, 10], 3) == [0, 1, 5, 6]
    assert min_max_boundaries([5, 5, 5], 1) == [0, 3]
    assert min_max_boundaries([3, 3, 3], 3) == [0, 1, 2, 3]


def test_min_max_boundaries_rejects_impossible_split():
    with pytest.raises(ValueError):
        min_max_boundaries([1, 2], 3)
    with pytest.raises(ValueError):
        min_max_boundaries([1, 2], 0)


def test_equal_params_partitioner_builds_valid_plan():
    spec = tiny_spec({"n_layers": 4})
    plan = EqualParamsPartitioner().plan(block_infos(spec), workers(3))
    assert plan.num_stages == 3
    validate_plan(plan, 6)
    assert [a.worker_id for a in plan.stages] == ["w0", "w1", "w2"]


def test_manual_partitioner_and_stage_lookup():
    plan = ManualPartitioner([0, 1, 3]).plan(block_infos(Linears(3)), workers(2))
    assert plan.stages[1] == StageAssignment(1, "w1", 1, 3)
    assert plan.stage_of_block(0) == 0
    assert plan.stage_of_block(2) == 1
    with pytest.raises(ValueError):
        plan.stage_of_block(3)


def test_manual_partitioner_rejects_boundaries_that_do_not_cover_model():
    with pytest.raises(ValueError, match="covers 2 blocks"):
        ManualPartitioner([0, 1, 2]).plan(block_infos(Linears(3)), workers(2))


@pytest.mark.parametrize(
    "stages, message",
    [
        ((), "no stages"),
        ((StageAssignment(0, "a", 0, 1), StageAssignment(1, "b", 2, 3)), "starts at block 2"),
        ((StageAssignment(0, "a", 0, 0), StageAssignment(1, "b", 0, 3)), "empty"),
        ((StageAssignment(0, "a", 0, 1), StageAssignment(1, "a", 1, 3)), "assigned twice"),
        ((StageAssignment(0, "a", 0, 2),), "covers 2 blocks"),
        ((StageAssignment(1, "a", 0, 3),), "in order"),
    ],
)
def test_validate_plan_rejects_bad_plans(stages, message):
    with pytest.raises(ValueError, match=message):
        validate_plan(PartitionPlan(stages), 3)


def test_plan_from_boundaries_needs_one_worker_per_stage():
    with pytest.raises(ValueError, match="2 stages but 3 workers"):
        plan_from_boundaries([0, 1, 3], workers(3))
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_partition.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.partition'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/partition.py`:
```python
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
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_partition.py -v`
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/partition.py tests/unit/test_partition.py
git commit -m "feat: add partition plans with equal-params and manual partitioners" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Mesaj formatı (framing)

**Files:**
- Create: `src/dmodel/transport/__init__.py` (bu adımda boş; Task 6'da doldurulur), `src/dmodel/transport/framing.py`
- Test: `tests/unit/test_framing.py`

**Interfaces:**
- Consumes: —
- Produces (`dmodel.transport.framing`):
  - `Message(header: dict, tensors: list[Tensor] = [], aux: list[Tensor] = [])`, `.msg_type -> MsgType`
  - `MsgType.CONTROL = 1`, `MsgType.TENSOR = 2`; `FramingError(ValueError)`
  - `encode(msg, *, max_payload_bytes=DEFAULT_MAX_PAYLOAD_BYTES) -> list[bytes | memoryview]`
  - `decode_prefix(data: bytes, *, max_payload_bytes=…) -> tuple[MsgType, int, int]`
  - `decode_body(msg_type, header_bytes, payload) -> Message`
  - `decode(data, *, max_payload_bytes=…) -> Message`
  - Sabitler: `MAGIC`, `VERSION`, `PREFIX` (`struct.Struct("<4sBBIQ")`), `MAX_HEADER_BYTES`, `DEFAULT_MAX_PAYLOAD_BYTES`, `ALLOWED_DTYPES`
  - Çözülen tensörler bağımsız, yazılabilir CPU tensörleridir. Başlıktaki `"tensors"`/`"aux"` anahtarları ayrılmıştır.

- [ ] **Step 1: Başarısız testleri yaz**

`tests/unit/test_framing.py`:
```python
import gc

import pytest
import torch

from dmodel.transport.framing import (
    PREFIX,
    FramingError,
    Message,
    MsgType,
    decode,
    decode_prefix,
    encode,
)


def roundtrip(msg, **kw):
    return decode(b"".join(encode(msg, **kw)), **kw)


@pytest.mark.parametrize(
    "tensor",
    [
        torch.randn(3, 4),
        torch.randn(2, 3, dtype=torch.float64),
        torch.randn(5).to(torch.bfloat16),
        torch.randn(5).half(),
        torch.randint(0, 100, (4, 2)),
        torch.randint(0, 100, (3,), dtype=torch.int32),
        torch.tensor([True, False, True]),
        torch.tensor(2.5),
        torch.empty(0, 7),
        torch.randn(4, 6)[:, ::2],  # non-contiguous
    ],
)
def test_tensor_roundtrip_preserves_dtype_shape_and_values(tensor):
    out = roundtrip(Message({"key": ["act", 0, 0]}, tensors=[tensor], aux=[torch.arange(3)]))
    assert out.header == {"key": ["act", 0, 0]}
    assert out.tensors[0].dtype == tensor.dtype
    assert out.tensors[0].shape == tensor.shape
    assert torch.equal(out.tensors[0], tensor)
    assert torch.equal(out.aux[0], torch.arange(3))


def test_decoded_tensors_survive_after_buffer_is_dropped():
    data = b"".join(encode(Message({"key": ["k"]}, tensors=[torch.arange(1000.0)])))
    out = decode(data)
    del data
    gc.collect()
    assert torch.equal(out.tensors[0], torch.arange(1000.0))


def test_decoded_tensors_are_writable_and_independent():
    src = torch.zeros(3)
    out = roundtrip(Message({"key": ["k"]}, tensors=[src]))
    out.tensors[0].add_(1)
    assert torch.equal(src, torch.zeros(3))


def test_control_message_has_no_payload():
    parts = encode(Message({"type": "hello", "n": 1}))
    msg_type, header_len, payload_len = decode_prefix(bytes(parts[0]))
    assert msg_type is MsgType.CONTROL and payload_len == 0
    assert roundtrip(Message({"type": "hello", "n": 1})).header == {"type": "hello", "n": 1}


def _corrupt(data: bytes, **fields) -> bytes:
    magic, version, mtype, hlen, plen = PREFIX.unpack(data[: PREFIX.size])
    values = {"magic": magic, "version": version, "mtype": mtype, "hlen": hlen, "plen": plen, **fields}
    packed = PREFIX.pack(values["magic"], values["version"], values["mtype"], values["hlen"], values["plen"])
    return packed + data[PREFIX.size :]


def test_rejects_corrupt_prefixes():
    good = b"".join(encode(Message({"key": ["k"]}, tensors=[torch.ones(2)])))
    with pytest.raises(FramingError, match="magic"):
        decode(_corrupt(good, magic=b"XXXX"))
    with pytest.raises(FramingError, match="version"):
        decode(_corrupt(good, version=9))
    with pytest.raises(FramingError, match="message type"):
        decode(_corrupt(good, mtype=7))
    with pytest.raises(FramingError, match="length"):
        decode(good[:-1])
    with pytest.raises(FramingError, match="exceeds limit"):
        decode(good, max_payload_bytes=4)
    with pytest.raises(FramingError, match="header too large"):
        decode_prefix(PREFIX.pack(b"DMDL", 1, 1, 2 * 1024 * 1024, 0))


def _raw(header: bytes, payload: bytes = b"", mtype=MsgType.TENSOR) -> bytes:
    return PREFIX.pack(b"DMDL", 1, int(mtype), len(header), len(payload)) + header + payload


def test_rejects_bad_headers_and_metadata():
    with pytest.raises(FramingError, match="JSON"):
        decode(_raw(b"{not json", mtype=MsgType.CONTROL))
    with pytest.raises(FramingError, match="object"):
        decode(_raw(b"[1,2]", mtype=MsgType.CONTROL))
    with pytest.raises(FramingError, match="not allowed"):
        decode(_raw(b'{"tensors":[{"dtype":"complex64","shape":[1],"nbytes":8}]}', b"\x00" * 8))
    with pytest.raises(FramingError, match="nbytes"):
        decode(_raw(b'{"tensors":[{"dtype":"float32","shape":[2],"nbytes":4}]}', b"\x00" * 4))
    with pytest.raises(FramingError, match="non-negative"):
        decode(_raw(b'{"tensors":[{"dtype":"float32","shape":[-1],"nbytes":0}]}'))
    with pytest.raises(FramingError, match="shorter"):
        decode(_raw(b'{"tensors":[{"dtype":"float32","shape":[2],"nbytes":8}]}', b"\x00" * 4))
    with pytest.raises(FramingError, match="longer"):
        decode(_raw(b'{"tensors":[{"dtype":"float32","shape":[1],"nbytes":4}]}', b"\x00" * 8))
    with pytest.raises(FramingError, match="no payload"):
        decode(PREFIX.pack(b"DMDL", 1, int(MsgType.CONTROL), 2, 1) + b"{}" + b"\x00")


def test_encode_rejects_reserved_keys_and_unsupported_dtypes():
    with pytest.raises(FramingError, match="reserved"):
        encode(Message({"tensors": 1}))
    with pytest.raises(FramingError, match="cannot be sent"):
        encode(Message({"key": ["k"]}, tensors=[torch.zeros(2, dtype=torch.complex64)]))


def test_prefix_is_18_bytes():
    assert PREFIX.size == 18
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_framing.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.transport'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/transport/__init__.py`: boş dosya (Task 6'da doldurulacak).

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
    data: bytes, *, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES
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
    if header_len > MAX_HEADER_BYTES:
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
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise FramingError("shape must be a list of non-negative integers")
    numel = 1
    for d in shape:
        numel *= d
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    if meta.get("nbytes") != nbytes:
        raise FramingError("nbytes does not match dtype and shape")
    return dtype, shape, nbytes


def decode_body(msg_type: MsgType, header_bytes: bytes, payload: bytes | bytearray | memoryview) -> Message:
    try:
        header = json.loads(bytes(header_bytes).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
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

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_framing.py -v`
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/transport/ tests/unit/test_framing.py
git commit -m "feat: add pickle-free binary message framing for tensors" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Posta kutusu, Transport arayüzü ve bellek içi taşıyıcı

**Files:**
- Create: `src/dmodel/transport/mailbox.py`, `src/dmodel/transport/base.py`, `src/dmodel/transport/memory.py`
- Modify: `src/dmodel/transport/__init__.py` (boştu → dışa açılan isimler)
- Test: `tests/unit/test_mailbox_memory.py`

**Interfaces:**
- Consumes: `dmodel.transport.framing.{Message, encode, decode}`
- Produces (`dmodel.transport` paketinden):
  - `Mailbox()`: `.put(key: tuple, msg)` (aynı anahtar ikinci kez → `ValueError("duplicate …")`), `.get(key: tuple, timeout: float) -> Message`, `.close(reason: str)`
  - `MailboxTimeout(TimeoutError)`, `MailboxClosed(RuntimeError)`: kapatıldıktan sonra, teslim edilmiş mesajlar hâlâ alınabilir, yenileri için `MailboxClosed(reason)` fırlatılır
  - `message_key(msg) -> tuple` (`header["key"]` boş olmayan liste olmalı; yoksa `ValueError`)
  - `Transport` protokolü: `.mailbox`, `.send(peer: str, msg)` (bloklamaz), `.close()`
  - `MemoryHub()`: `.transport(peer_id) -> MemoryTransport` (aynı ad iki kez → `ValueError("… already exists")`), `.mailbox_of(peer_id)` (bilinmeyen → `ValueError("unknown peer …")`), `.close_all(reason)`
  - `MemoryTransport.send` mesajı `encode`/`decode` üzerinden geçirip alıcının posta kutusuna `message_key` ile koyar

- [ ] **Step 1: Başarısız testleri yaz**

`tests/unit/test_mailbox_memory.py`:
```python
import threading
import time

import pytest
import torch

from dmodel.transport import (
    Mailbox,
    MailboxClosed,
    MailboxTimeout,
    MemoryHub,
    Message,
    message_key,
)


def test_mailbox_get_waits_for_put_from_another_thread():
    box = Mailbox()
    msg = Message({"key": ["a"]})
    threading.Timer(0.05, box.put, args=(("a",), msg)).start()
    assert box.get(("a",), timeout=2) is msg


def test_mailbox_returns_messages_by_key_regardless_of_arrival_order():
    box = Mailbox()
    box.put(("act", 0, 1), Message({"n": 1}))
    box.put(("act", 0, 0), Message({"n": 0}))
    assert box.get(("act", 0, 0), timeout=1).header == {"n": 0}
    assert box.get(("act", 0, 1), timeout=1).header == {"n": 1}


def test_mailbox_timeout_close_and_duplicates():
    box = Mailbox()
    start = time.monotonic()
    with pytest.raises(MailboxTimeout):
        box.get(("x",), timeout=0.05)
    assert time.monotonic() - start < 1
    box.put(("y",), Message({}))
    with pytest.raises(ValueError, match="duplicate"):
        box.put(("y",), Message({}))
    box.close("bye")
    assert box.get(("y",), timeout=0.1) is not None  # already-delivered messages are still returned
    with pytest.raises(MailboxClosed, match="bye"):
        box.get(("z",), timeout=5)


def test_close_wakes_a_waiting_getter():
    box = Mailbox()
    threading.Timer(0.05, box.close, args=("stopped",)).start()
    start = time.monotonic()
    with pytest.raises(MailboxClosed, match="stopped"):
        box.get(("never",), timeout=10)
    assert time.monotonic() - start < 2


def test_message_key_requires_a_non_empty_list():
    assert message_key(Message({"key": ["grad", 3, 1]})) == ("grad", 3, 1)
    for header in ({}, {"key": []}, {"key": "act"}):
        with pytest.raises(ValueError, match="key"):
            message_key(Message(header))


def test_memory_transport_routes_by_key_through_the_wire_format():
    hub = MemoryHub()
    a, b = hub.transport("a"), hub.transport("b")
    sent = torch.ones(2)
    a.send("b", Message({"key": ["act", 1, 2], "is_tuple": False}, tensors=[sent]))
    got = b.mailbox.get(("act", 1, 2), timeout=1)
    assert torch.equal(got.tensors[0], sent)
    assert got.tensors[0].data_ptr() != sent.data_ptr()  # went through encode/decode, not shared
    with pytest.raises(ValueError, match="unknown peer"):
        a.send("c", Message({"key": ["x"]}))
    with pytest.raises(ValueError, match="key"):
        a.send("b", Message({"no": "key"}))
    with pytest.raises(ValueError, match="already exists"):
        hub.transport("a")


def test_hub_close_all_closes_every_mailbox():
    hub = MemoryHub()
    a, b = hub.transport("a"), hub.transport("b")
    hub.close_all("shutdown")
    for t in (a, b):
        with pytest.raises(MailboxClosed, match="shutdown"):
            t.mailbox.get(("k",), timeout=1)
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_mailbox_memory.py -v`
Expected: FAIL — `ImportError: cannot import name 'Mailbox' from 'dmodel.transport'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/transport/mailbox.py`:
```python
"""Thread-safe mailbox: received messages wait here under a key until someone asks for them."""

from __future__ import annotations

import threading

from .framing import Message


class MailboxTimeout(TimeoutError):
    pass


class MailboxClosed(RuntimeError):
    pass


class Mailbox:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._items: dict[tuple, Message] = {}
        self._closed_reason: str | None = None

    def put(self, key: tuple, msg: Message) -> None:
        with self._cond:
            if key in self._items:
                raise ValueError(f"duplicate message for key {key}")
            self._items[key] = msg
            self._cond.notify_all()

    def get(self, key: tuple, timeout: float) -> Message:
        with self._cond:
            self._cond.wait_for(lambda: key in self._items or self._closed_reason is not None, timeout=timeout)
            if key in self._items:
                return self._items.pop(key)
            if self._closed_reason is not None:
                raise MailboxClosed(self._closed_reason)
            raise MailboxTimeout(f"no message for {key} within {timeout} s")

    def close(self, reason: str) -> None:
        with self._cond:
            if self._closed_reason is None:
                self._closed_reason = reason
            self._cond.notify_all()
```

`src/dmodel/transport/base.py`:
```python
"""The narrow interface every transport implements."""

from __future__ import annotations

from typing import Protocol

from .framing import Message
from .mailbox import Mailbox


def message_key(msg: Message) -> tuple:
    """Every routed message carries its mailbox key as ``header["key"]`` (a JSON list)."""
    key = msg.header.get("key")
    if not isinstance(key, list) or not key:
        raise ValueError("message header needs a non-empty 'key' list")
    return tuple(key)


class Transport(Protocol):
    @property
    def mailbox(self) -> Mailbox: ...

    def send(self, peer: str, msg: Message) -> None:
        """Queue msg for delivery to peer's mailbox. Must not block on the receiver."""
        ...

    def close(self) -> None: ...
```

`src/dmodel/transport/memory.py`:
```python
"""In-process transport for tests: same interface and same wire format as TCP, no sockets."""

from __future__ import annotations

import threading

from .base import message_key
from .framing import Message, decode, encode
from .mailbox import Mailbox


class MemoryHub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mailboxes: dict[str, Mailbox] = {}

    def transport(self, peer_id: str) -> MemoryTransport:
        with self._lock:
            if peer_id in self._mailboxes:
                raise ValueError(f"peer {peer_id!r} already exists")
            self._mailboxes[peer_id] = Mailbox()
        return MemoryTransport(self, peer_id)

    def mailbox_of(self, peer_id: str) -> Mailbox:
        with self._lock:
            try:
                return self._mailboxes[peer_id]
            except KeyError:
                raise ValueError(f"unknown peer {peer_id!r}") from None

    def close_all(self, reason: str) -> None:
        with self._lock:
            boxes = list(self._mailboxes.values())
        for box in boxes:
            box.close(reason)


class MemoryTransport:
    def __init__(self, hub: MemoryHub, peer_id: str) -> None:
        self._hub = hub
        self.peer_id = peer_id

    @property
    def mailbox(self) -> Mailbox:
        return self._hub.mailbox_of(self.peer_id)

    def send(self, peer: str, msg: Message) -> None:
        # Round-trip through the wire format so tests exercise the same serialisation as TCP.
        decoded = decode(b"".join(encode(msg)))
        self._hub.mailbox_of(peer).put(message_key(decoded), decoded)

    def close(self) -> None:
        self.mailbox.close(f"transport {self.peer_id!r} closed")
```

`src/dmodel/transport/__init__.py` (içeriği değiştir):
```python
from .base import Transport, message_key
from .framing import FramingError, Message, MsgType, decode, encode
from .mailbox import Mailbox, MailboxClosed, MailboxTimeout
from .memory import MemoryHub, MemoryTransport

__all__ = [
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

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_mailbox_memory.py tests/unit/test_framing.py -v`
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/transport/ tests/unit/test_mailbox_memory.py
git commit -m "feat: add keyed mailbox, transport interface and in-memory transport" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Tek süreçli referans eğitim ve karşılaştırma

**Files:**
- Create: `src/dmodel/batching.py`, `src/dmodel/optim.py`, `src/dmodel/ties.py`, `src/dmodel/verify.py`
- Create: `tests/helpers.py`
- Test: `tests/unit/test_verify.py`

**Interfaces:**
- Consumes: `dmodel.spec.{ModelSpec, build_blocks, forward_chain, get_tied_parameters}`, `dmodel.partition.{EqualParamsPartitioner, WorkerInfo}`, `dmodel.spec.block_infos`
- Produces:
  - `dmodel.batching.split_microbatches(inputs, labels, num_microbatches) -> list[tuple[inputs_mb, labels_mb]]` (bölünemiyorsa `ValueError("… not divisible …")`), `to_device(x, device)`
  - `dmodel.optim.build_optimizer(name: "adamw"|"sgd", params, lr, weight_decay=0.0)` (`foreach=False`)
  - `dmodel.ties.set_parameter(module, name, param)`, `dmodel.ties.tie_local_members(groups, blocks_by_index: dict[int, nn.Module]) -> dict[int, nn.Parameter]`
  - `dmodel.verify.TrainResult(losses: list[float], first_step_grads: dict[str, Tensor | None], final_params: dict[str, Tensor])`; anahtar biçimi `"<blok>.<parametre adı>"`
  - `dmodel.verify.param_key(block_index, name) -> str`, `named_block_params(blocks, start) -> dict[str, nn.Parameter]`, `snapshot_grads(params)`, `snapshot_values(params)`
  - `dmodel.verify.train_reference(spec, batches, *, seed, optimizer, lr, num_microbatches=1, max_grad_norm=None, device="cpu") -> TrainResult`
  - `dmodel.verify.compare_training(reference, candidate, *, rtol=None, atol=None) -> Report`; `Report.passed: bool`, `str(report)`, `Report.mismatches: list[Mismatch(what, detail)]`
  - `tests.helpers`: `CFG`, `GLOBAL_BATCH`, `tiny_data(steps=3, seed=0, cfg=CFG)`, `plan_for(spec, num_stages)`

- [ ] **Step 1: Test yardımcılarını ve başarısız testleri yaz**

`tests/helpers.py`:
```python
"""Shared fixtures-as-functions for the test suite."""

import itertools

from dmodel.partition import EqualParamsPartitioner, WorkerInfo
from dmodel.spec import block_infos
from examples.tiny_gpt.data import batches

CFG = {"n_layers": 4, "d_model": 32, "n_heads": 4, "vocab": 64, "seq_len": 16}
GLOBAL_BATCH = 8


def tiny_data(steps=3, seed=0, cfg=CFG):
    return list(itertools.islice(batches(cfg, seed, GLOBAL_BATCH), steps))


def plan_for(spec, num_stages):
    workers = [WorkerInfo(f"w{i}") for i in range(num_stages)]
    return EqualParamsPartitioner().plan(block_infos(spec), workers)
```

`tests/unit/test_verify.py`:
```python
import pytest
import torch

from dmodel.batching import split_microbatches
from dmodel.optim import build_optimizer
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, tiny_data


def test_split_microbatches_splits_inputs_and_labels_evenly():
    inputs, labels = tiny_data(1)[0]
    parts = split_microbatches(inputs, labels, 4)
    assert len(parts) == 4
    assert torch.equal(parts[1][0], inputs[2:4]) and torch.equal(parts[1][1], labels[2:4])
    with pytest.raises(ValueError, match="not divisible"):
        split_microbatches(inputs, labels, 3)


def test_build_optimizer_knows_adamw_and_sgd():
    p = [torch.nn.Parameter(torch.zeros(2))]
    assert isinstance(build_optimizer("adamw", p, 1e-3), torch.optim.AdamW)
    assert isinstance(build_optimizer("sgd", p, 1e-3), torch.optim.SGD)
    with pytest.raises(ValueError, match="unknown optimizer"):
        build_optimizer("lion", p, 1e-3)


def test_reference_training_is_deterministic_and_learns():
    spec = tiny_spec(CFG)
    a = train_reference(spec, tiny_data(40), seed=0, optimizer="adamw", lr=3e-3)
    b = train_reference(spec, tiny_data(40), seed=0, optimizer="adamw", lr=3e-3)
    assert compare_training(a, b, rtol=0.0, atol=0.0).passed
    assert a.losses[-1] < 0.5 * a.losses[0]
    assert set(a.first_step_grads) == set(a.final_params)
    assert "0.tok_emb.weight" in a.final_params


def test_microbatch_accumulation_matches_full_batch_training():
    # Splitting a batch only reorders float sums. SGD keeps that error tiny; Adam would amplify
    # noise-level gradients (e.g. attention key bias, mathematically zero), so SGD is used here.
    spec = tiny_spec(CFG)
    common = dict(seed=3, optimizer="sgd", lr=0.1)
    full = train_reference(spec, tiny_data(), num_microbatches=1, **common)
    accumulated = train_reference(spec, tiny_data(), num_microbatches=4, **common)
    report = compare_training(full, accumulated)
    assert report.passed, str(report)


def test_reference_ties_embedding_and_head_into_one_parameter():
    spec = tiny_spec({**CFG, "tie_embeddings": True})
    result = train_reference(spec, tiny_data(), seed=1, optimizer="sgd", lr=0.1)
    assert torch.equal(result.final_params["0.tok_emb.weight"], result.final_params["5.head.weight"])
    assert torch.equal(result.first_step_grads["0.tok_emb.weight"], result.first_step_grads["5.head.weight"])


def test_compare_training_reports_differences():
    spec = tiny_spec(CFG)
    a = train_reference(spec, tiny_data(), seed=1, optimizer="sgd", lr=0.1)
    b = train_reference(spec, tiny_data(), seed=2, optimizer="sgd", lr=0.1)
    report = compare_training(a, b)
    assert not report.passed
    assert "param" in str(report)
    shorter = train_reference(spec, tiny_data(2), seed=1, optimizer="sgd", lr=0.1)
    assert "2 vs 3 steps" in str(compare_training(a, shorter)) or "3 vs 2 steps" in str(compare_training(a, shorter))
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_verify.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.batching'`

- [ ] **Step 3: Uygulamayı yaz**

`src/dmodel/batching.py`:
```python
"""Splitting a global batch into micro-batches (shared by pipeline stages and the reference)."""

from __future__ import annotations

from typing import Any

import torch


def split_microbatches(inputs: Any, labels: torch.Tensor, num_microbatches: int) -> list[tuple[Any, torch.Tensor]]:
    """Split a global batch along dim 0 into equal micro-batches. ``inputs`` is a tensor or a
    tuple of tensors; returns [(inputs_mb, labels_mb), ...]."""
    size = labels.shape[0]
    if num_microbatches < 1 or size % num_microbatches:
        raise ValueError(f"batch size {size} is not divisible by {num_microbatches} micro-batches")
    label_parts = labels.chunk(num_microbatches)
    if isinstance(inputs, tuple):
        columns = [t.chunk(num_microbatches) for t in inputs]
        input_parts = [tuple(col[i] for col in columns) for i in range(num_microbatches)]
    else:
        input_parts = list(inputs.chunk(num_microbatches))
    return list(zip(input_parts, label_parts))


def to_device(x: Any, device: torch.device | str) -> Any:
    """Move a tensor or a tuple of tensors to ``device``."""
    if isinstance(x, tuple):
        return tuple(t.to(device) for t in x)
    return x.to(device)
```

`src/dmodel/optim.py`:
```python
"""Optimizer construction shared by pipeline stages and the single-process reference."""

from __future__ import annotations

from collections.abc import Iterable

import torch


def build_optimizer(
    name: str, params: Iterable[torch.nn.Parameter], lr: float, weight_decay: float = 0.0
) -> torch.optim.Optimizer:
    # foreach=False: the per-parameter update must not depend on how parameters are grouped
    # into stages, otherwise pipeline and reference runs could differ in the last bits.
    params = list(params)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay, foreach=False)
    raise ValueError(f"unknown optimizer {name!r}; choose 'adamw' or 'sgd'")
```

`src/dmodel/ties.py` (ilk sürüm; stage'ler arası kısım Task 9'da eklenir):
```python
"""Tied parameters (e.g. input embedding == output head) that may live on different stages."""

from __future__ import annotations

from torch import nn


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
```

`src/dmodel/verify.py`:
```python
"""Single-process reference training and result comparison (the equivalence checker)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .batching import split_microbatches, to_device
from .optim import build_optimizer
from .spec import ModelSpec, build_blocks, forward_chain, get_tied_parameters
from .ties import tie_local_members


@dataclass
class TrainResult:
    losses: list[float]
    first_step_grads: dict[str, torch.Tensor | None]  # key "<block>.<param name>"
    final_params: dict[str, torch.Tensor]


def param_key(block_index: int, name: str) -> str:
    return f"{block_index}.{name}"


def named_block_params(blocks: list[nn.Module], start: int) -> dict[str, nn.Parameter]:
    """Every parameter of blocks [start, start+len) under its "<block>.<name>" key.
    Tied parameters appear under every name they have."""
    out = {}
    for offset, block in enumerate(blocks):
        for name, p in block.named_parameters(remove_duplicate=False):
            out[param_key(start + offset, name)] = p
    return out


def snapshot_grads(params: dict[str, nn.Parameter]) -> dict[str, torch.Tensor | None]:
    return {k: (p.grad.detach().cpu().clone() if p.grad is not None else None) for k, p in params.items()}


def snapshot_values(params: dict[str, nn.Parameter]) -> dict[str, torch.Tensor]:
    return {k: p.detach().cpu().clone() for k, p in params.items()}


def train_reference(
    spec: ModelSpec,
    batches: Iterable[tuple[Any, torch.Tensor]],
    *,
    seed: int,
    optimizer: str,
    lr: float,
    num_microbatches: int = 1,
    max_grad_norm: float | None = None,
    device: torch.device | str = "cpu",
) -> TrainResult:
    """Train the whole model in one process. With num_microbatches > 1 the batch is split exactly
    like the pipeline splits it and gradients are accumulated in micro-batch order."""
    blocks = build_blocks(spec, 0, spec.num_blocks(), seed=seed, device=device)
    tie_local_members(get_tied_parameters(spec), dict(enumerate(blocks)))
    params = named_block_params(blocks, 0)
    unique = list({id(p): p for p in params.values()}.values())
    opt = build_optimizer(optimizer, unique, lr)
    losses: list[float] = []
    grads: dict[str, torch.Tensor | None] = {}
    for step, (inputs, labels) in enumerate(batches):
        loss_sum = 0.0
        for mb_inputs, mb_labels in split_microbatches(inputs, labels, num_microbatches):
            out = forward_chain(blocks, to_device(mb_inputs, device))
            loss = spec.loss(out, mb_labels.to(device)) / num_microbatches
            loss.backward()
            loss_sum += loss.item()
        if step == 0:
            grads = snapshot_grads(params)
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(unique, max_grad_norm)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss_sum)
    return TrainResult(losses, grads, snapshot_values(params))


@dataclass
class Mismatch:
    what: str
    detail: str


@dataclass
class Report:
    mismatches: list[Mismatch] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.mismatches

    def __str__(self) -> str:
        if self.passed:
            return "equivalent"
        return "\n".join(f"{m.what}: {m.detail}" for m in self.mismatches)


def _compare_tensor(report: Report, what: str, a: torch.Tensor, b: torch.Tensor, rtol, atol) -> None:
    try:
        torch.testing.assert_close(b, a, rtol=rtol, atol=atol)
    except AssertionError as e:
        report.mismatches.append(Mismatch(what, str(e).splitlines()[0]))


def compare_training(
    reference: TrainResult, candidate: TrainResult, *, rtol: float | None = None, atol: float | None = None
) -> Report:
    """Compare losses, first-step gradients and final parameters. rtol/atol None means
    torch.testing.assert_close defaults for the dtype; pass both or neither."""
    report = Report()
    if len(reference.losses) != len(candidate.losses):
        report.mismatches.append(Mismatch("losses", f"{len(reference.losses)} vs {len(candidate.losses)} steps"))
    else:
        _compare_tensor(
            report,
            "losses",
            torch.tensor(reference.losses, dtype=torch.float32),
            torch.tensor(candidate.losses, dtype=torch.float32),
            rtol,
            atol,
        )
    for label, ref_map, cand_map in (
        ("grad", reference.first_step_grads, candidate.first_step_grads),
        ("param", reference.final_params, candidate.final_params),
    ):
        if ref_map.keys() != cand_map.keys():
            missing = sorted(ref_map.keys() ^ cand_map.keys())
            report.mismatches.append(Mismatch(f"{label} keys", f"differ: {missing[:5]}"))
            continue
        for key in sorted(ref_map):
            a, b = ref_map[key], cand_map[key]
            if a is None or b is None:
                if (a is None) != (b is None):
                    report.mismatches.append(Mismatch(f"{label} {key}", "None on one side only"))
                continue
            _compare_tensor(report, f"{label} {key}", a, b, rtol, atol)
    return report
```

- [ ] **Step 4: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/unit/test_verify.py -v`
Expected: PASS (tümü)

- [ ] **Step 5: Commit**

```bash
git add src/dmodel/batching.py src/dmodel/optim.py src/dmodel/ties.py src/dmodel/verify.py tests/helpers.py tests/unit/test_verify.py
git commit -m "feat: add single-process reference training and result comparison" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Stage çalıştırıcı ve tek süreçte pipeline

**Files:**
- Create: `src/dmodel/stage.py`, `src/dmodel/inprocess.py`
- Modify: `tests/helpers.py` (sonuna `TupleSpec` ve `tuple_batches` eklenir)
- Test: `tests/equivalence/test_pipeline.py`, `tests/unit/test_stage.py`

**Interfaces:**
- Consumes: `dmodel.schedule.get_schedule`, `dmodel.spec.{ModelSpec, forward_chain, build_blocks, block_infos}`, `dmodel.batching.{split_microbatches, to_device}`, `dmodel.transport.{Message, Transport, MemoryHub}`, `dmodel.optim.build_optimizer`, `dmodel.partition.{PartitionPlan, validate_plan}`, `dmodel.verify.{TrainResult, named_block_params, snapshot_grads, snapshot_values}`
- Produces:
  - `StageConfig(stage_id, num_stages, num_microbatches, schedule, prev_peer: str|None, next_peer: str|None, recv_timeout=60.0)`, `.is_first`, `.is_last`
  - `StageRuntime(cfg, blocks, spec, transport, optimizer, device="cpu", *, on_grads_ready: Callable[[int], None] | None = None)`; `.run_step(step, batch=None) -> float | None`; `.tie_links` özelliği Task 9'da eklenir
  - Mesaj anahtarları: ileri `["act", step, mb]` (başlıkta `is_tuple: bool`, `aux=[labels]`); geri `["grad", step, mb]` (başlıkta `indices: list[int]`)
  - `train_pipeline_inprocess(spec, batches, plan, *, seed, optimizer, lr, schedule, num_microbatches, device="cpu", recv_timeout=30.0) -> TrainResult`
  - `tests.helpers.TupleSpec`, `tests.helpers.tuple_batches(steps)`

- [ ] **Step 1: Test yardımcısını genişlet**

`tests/helpers.py` dosyasının en üstüne `import torch` ve `from torch import nn` ekleyin, dosyanın sonuna şunu ekleyin:
```python
class _First(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 8)
        self.side = nn.Linear(4, 8)  # its output is never used downstream

    def forward(self, x, mask):
        h = self.lin(x)
        constant = torch.ones_like(h)  # floating, but does not require grad
        return h, mask, constant, self.side(x)


class _Middle(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)

    def forward(self, h, mask, constant, side):
        return torch.tanh(self.lin(h)) * mask * constant, mask, constant, side


class _Last(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(8, 4)

    def forward(self, h, mask, constant, side):
        return self.out(h)


class TupleSpec:
    """Tuple inputs at stage 0, an int64 passenger, a constant float and an unused float output."""

    def num_blocks(self):
        return 4

    def build_block(self, i):
        return _First() if i == 0 else _Middle() if i < 3 else _Last()

    def loss(self, out, labels):
        return ((out - labels) ** 2).mean()


def tuple_batches(steps):
    g = torch.Generator().manual_seed(0)
    out = []
    for _ in range(steps):
        x = torch.randn(8, 4, generator=g)
        mask = torch.randint(0, 2, (8, 1), generator=g)
        out.append(((x, mask), torch.randn(8, 4, generator=g)))
    return out
```

- [ ] **Step 2: Başarısız testleri yaz**

`tests/equivalence/test_pipeline.py`:
```python
import pytest

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.partition import ManualPartitioner, WorkerInfo
from dmodel.spec import block_infos
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, TupleSpec, plan_for, tiny_data, tuple_batches


@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
@pytest.mark.parametrize("num_microbatches", [1, 2, 4, 8])
@pytest.mark.parametrize("num_stages", [2, 3, 4])
def test_pipeline_is_bitwise_equal_to_accumulating_reference(num_stages, num_microbatches, schedule):
    spec = tiny_spec(CFG)
    common = dict(seed=11, optimizer="adamw", lr=1e-3)
    ref = train_reference(spec, tiny_data(), num_microbatches=num_microbatches, **common)
    pipe = train_pipeline_inprocess(
        spec, tiny_data(), plan_for(spec, num_stages), schedule=schedule, num_microbatches=num_microbatches, **common
    )
    report = compare_training(ref, pipe, rtol=0.0, atol=0.0)
    assert report.passed, str(report)


def test_single_stage_pipeline_equals_reference():
    spec = tiny_spec(CFG)
    common = dict(seed=1, optimizer="adamw", lr=1e-3, num_microbatches=2)
    ref = train_reference(spec, tiny_data(), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(), plan_for(spec, 1), schedule="gpipe", **common)
    assert compare_training(ref, pipe, rtol=0.0, atol=0.0).passed


def test_loss_goes_down_on_learnable_data():
    spec = tiny_spec(CFG)
    result = train_pipeline_inprocess(
        spec, tiny_data(40), plan_for(spec, 3), seed=0, optimizer="adamw", lr=3e-3,
        schedule="1f1b", num_microbatches=4,
    )
    assert result.losses[-1] < 0.5 * result.losses[0]


@pytest.mark.parametrize("boundaries", [[0, 1, 4], [0, 1, 2, 4], [0, 2, 3, 4]])
@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
def test_tuple_outputs_passengers_and_unused_outputs_match_reference(boundaries, schedule):
    spec = TupleSpec()
    workers = [WorkerInfo(f"w{i}") for i in range(len(boundaries) - 1)]
    plan = ManualPartitioner(boundaries).plan(block_infos(spec), workers)
    common = dict(seed=4, optimizer="adamw", lr=1e-2, num_microbatches=4)
    ref = train_reference(spec, tuple_batches(3), **common)
    pipe = train_pipeline_inprocess(spec, tuple_batches(3), plan, schedule=schedule, **common)
    report = compare_training(ref, pipe, rtol=0.0, atol=0.0)
    assert report.passed, str(report)
    assert pipe.first_step_grads["0.side.weight"] is None  # unused output: no gradient, as in the reference


def test_failure_in_one_stage_stops_all_stages_with_its_error():
    class Exploding:
        def __init__(self):
            self.inner = tiny_spec(CFG)

        def num_blocks(self):
            return self.inner.num_blocks()

        def build_block(self, i):
            return self.inner.build_block(i)

        def loss(self, out, labels):
            raise RuntimeError("boom in loss")

    spec = Exploding()
    with pytest.raises(RuntimeError, match="boom in loss"):
        train_pipeline_inprocess(
            spec, tiny_data(), plan_for(spec, 3), seed=0, optimizer="sgd", lr=0.1,
            schedule="gpipe", num_microbatches=2, recv_timeout=10,
        )


def test_batch_not_divisible_by_microbatches_is_rejected():
    spec = tiny_spec(CFG)
    with pytest.raises(ValueError, match="not divisible"):
        train_pipeline_inprocess(
            spec, tiny_data(), plan_for(spec, 2), seed=0, optimizer="sgd", lr=0.1,
            schedule="gpipe", num_microbatches=3, recv_timeout=10,
        )


def test_zero_steps_returns_initial_weights_and_no_losses():
    spec = TupleSpec()
    plan = ManualPartitioner([0, 2, 4]).plan(block_infos(spec), [WorkerInfo("a"), WorkerInfo("b")])
    common = dict(seed=2, optimizer="sgd", lr=0.1)
    pipe = train_pipeline_inprocess(spec, [], plan, schedule="gpipe", num_microbatches=1, **common)
    ref = train_reference(spec, [], **common)
    assert pipe.losses == [] and pipe.first_step_grads == {}
    assert compare_training(ref, pipe, rtol=0.0, atol=0.0).passed
```

`tests/unit/test_stage.py`:
```python
import pytest

from dmodel.optim import build_optimizer
from dmodel.spec import build_blocks
from dmodel.stage import StageConfig, StageRuntime
from dmodel.transport import MailboxTimeout, MemoryHub
from tests.helpers import TupleSpec


def _opt(blocks):
    return build_optimizer("sgd", [p for b in blocks for p in b.parameters()], 0.1)


def test_stage_waiting_for_missing_input_times_out_instead_of_hanging():
    spec = TupleSpec()
    blocks = build_blocks(spec, 1, 4, seed=0)
    hub = MemoryHub()
    hub.transport("w0")
    cfg = StageConfig(1, 2, 1, "gpipe", prev_peer="w0", next_peer=None, recv_timeout=0.2)
    rt = StageRuntime(cfg, blocks, spec, hub.transport("w1"), _opt(blocks))
    with pytest.raises(MailboxTimeout):
        rt.run_step(0)


def test_stage_config_validation():
    spec = TupleSpec()
    blocks = build_blocks(spec, 0, 1, seed=0)
    hub = MemoryHub()
    with pytest.raises(ValueError, match="next_peer"):
        StageRuntime(StageConfig(0, 2, 1, "gpipe", None, None), blocks, spec, hub.transport("a"), _opt(blocks))
    with pytest.raises(ValueError, match="prev_peer"):
        StageRuntime(StageConfig(1, 2, 1, "gpipe", None, None), blocks, spec, hub.transport("b"), _opt(blocks))
    with pytest.raises(ValueError, match="unknown schedule"):
        StageRuntime(StageConfig(0, 1, 1, "nope", None, None), blocks, spec, hub.transport("c"), _opt(blocks))
    rt = StageRuntime(StageConfig(0, 1, 1, "gpipe", None, None), blocks, spec, hub.transport("d"), _opt(blocks))
    with pytest.raises(ValueError, match="needs the batch"):
        rt.run_step(0, None)
```

- [ ] **Step 3: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/equivalence/test_pipeline.py tests/unit/test_stage.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'dmodel.inprocess'` (ve `dmodel.stage`)

- [ ] **Step 4: `src/dmodel/stage.py`'yi yaz**

```python
"""One pipeline stage: runs its blocks' forward/backward for every micro-batch, then steps."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .batching import split_microbatches, to_device
from .schedule import get_schedule
from .spec import ModelSpec, forward_chain
from .transport import Message, Transport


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
        on_grads_ready: Callable[[int], None] | None = None,
    ) -> None:
        if not cfg.is_first and cfg.prev_peer is None:
            raise ValueError("a non-first stage needs prev_peer")
        if not cfg.is_last and cfg.next_peer is None:
            raise ValueError("a non-last stage needs next_peer")
        self.cfg = cfg
        self.blocks = blocks
        self.spec = spec
        self.transport = transport
        self.optimizer = optimizer
        self.device = torch.device(device)
        self.on_grads_ready = on_grads_ready
        self.actions = get_schedule(cfg.schedule)(cfg.num_stages, cfg.stage_id, cfg.num_microbatches)
        self._params = list({id(p): p for b in blocks for p in b.parameters()}.values())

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
            tensors = [t.to(self.device) for t in msg.tensors]
            grad_inputs = [t.requires_grad_() for t in tensors if t.is_floating_point()]
            x = tuple(tensors) if msg.header["is_tuple"] else tensors[0]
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
                {"key": ["act", step, mb], "is_tuple": isinstance(out, tuple)},
                tensors=[o.detach() for o in outs],
                aux=[labels],
            ),
        )
        saved[mb] = (grad_inputs, [o for o in outs if o.is_floating_point()])
        return None

    def _backward(self, step: int, mb: int, saved: dict) -> None:
        cfg = self.cfg
        grad_inputs, payload = saved.pop(mb)
        if cfg.is_last:
            payload.backward()
        else:
            msg = self.transport.mailbox.get(("grad", step, mb), cfg.recv_timeout)
            pairs = [
                (payload[i], g.to(self.device))
                for i, g in zip(msg.header["indices"], msg.tensors)
                if payload[i].requires_grad
            ]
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
        if self.on_grads_ready is not None:
            self.on_grads_ready(step)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
```

- [ ] **Step 5: `src/dmodel/inprocess.py`'yi yaz**

```python
"""Run a whole pipeline inside one process: one thread per stage, MemoryTransport between them.

Used by the equivalence tests and for debugging without sockets.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Any

import torch

from .optim import build_optimizer
from .partition import PartitionPlan, validate_plan
from .spec import ModelSpec, build_blocks
from .stage import StageConfig, StageRuntime
from .transport import MemoryHub
from .verify import TrainResult, named_block_params, snapshot_grads, snapshot_values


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
    device: torch.device | str = "cpu",
    recv_timeout: float = 30.0,
) -> TrainResult:
    batches = list(batches)
    validate_plan(plan, spec.num_blocks())
    hub = MemoryHub()
    num_stages = plan.num_stages
    peer_of_stage = {a.stage_id: a.worker_id for a in plan.stages}

    runtimes: list[StageRuntime] = []
    param_maps = []
    grads: dict[str, torch.Tensor | None] = {}
    grads_lock = threading.Lock()
    for a in plan.stages:  # build in this thread: block construction uses the global RNG
        blocks = build_blocks(spec, a.block_start, a.block_end, seed=seed, device=device)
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
        runtimes.append(
            StageRuntime(
                cfg,
                blocks,
                spec,
                hub.transport(a.worker_id),
                build_optimizer(optimizer, unique, lr),
                device,
                on_grads_ready=capture,
            )
        )

    losses: list[float] = []
    errors: list[BaseException] = []

    def run(rt: StageRuntime) -> None:
        try:
            for step, batch in enumerate(batches):
                loss = rt.run_step(step, batch if rt.cfg.is_first else None)
                if loss is not None:
                    losses.append(loss)
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller thread
            errors.append(e)  # record before closing, so the root cause is errors[0]
            hub.close_all(f"stage {rt.cfg.stage_id} failed: {e!r}")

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

- [ ] **Step 6: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/equivalence/test_pipeline.py tests/unit/test_stage.py -v`
Expected: PASS (tümü; eşdeğerlik matrisi 24 durum, toplam ~15 sn)

- [ ] **Step 7: Tüm testleri çalıştır**

Run: `.venv/Scripts/python -m pytest`
Expected: PASS (tümü)

- [ ] **Step 8: Commit**

```bash
git add src/dmodel/stage.py src/dmodel/inprocess.py tests/helpers.py tests/equivalence/test_pipeline.py tests/unit/test_stage.py
git commit -m "feat: add stage runtime and in-process pipeline, bitwise equal to reference" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Stage'ler arası bağlı ağırlıklar

**Files:**
- Modify: `src/dmodel/ties.py` (stage'ler arası bağlantılar eklenir)
- Modify: `src/dmodel/stage.py` (`tie_links` parametresi ve adım sonu senkronu)
- Modify: `src/dmodel/inprocess.py` (bağları çözme ve başlangıç değeri eşitleme)
- Test: `tests/equivalence/test_ties.py`

**Interfaces:**
- Consumes: Task 7'deki `set_parameter`, `tie_local_members`; `dmodel.partition.PartitionPlan`; `dmodel.transport.{Message, Transport}`; `dmodel.spec.{block_infos, get_tied_parameters, validate_tied_parameters}`
- Produces:
  - `TieLink(group: int, param: nn.Parameter, stages: tuple[int, ...], owner_stage: int, peers: dict[int, str])`
  - `resolve_ties(groups, plan, stage_id, blocks_by_index, peer_of_stage) -> list[TieLink]` (optimizer kurulmadan önce çağrılır)
  - `init_tied_values(links, transport, stage_id, timeout)`: anahtar `["tie_init", group]`
  - `sync_tied_grads(links, transport, stage_id, step, timeout)`: anahtar `["tie_grad", step, group, from_stage]`
  - `StageRuntime(..., *, tie_links: list[TieLink] | None = None, on_grads_ready=None)`, `.tie_links`
  - `train_pipeline_inprocess` imzası değişmez; bağlı ağırlıklı modelleri doğru eğitir

- [ ] **Step 1: Başarısız testleri yaz**

`tests/equivalence/test_ties.py`:
```python
import pytest
import torch

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.partition import ManualPartitioner, WorkerInfo
from dmodel.spec import block_infos, build_blocks
from dmodel.ties import resolve_ties
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, tiny_data


@pytest.mark.parametrize("boundaries", [[0, 1, 5, 6], [0, 3, 6], [0, 6]])
def test_tied_embeddings_across_stages_match_reference(boundaries):
    # SGD: the tied gradient is summed in a different order than autograd does it.
    spec = tiny_spec({**CFG, "tie_embeddings": True})
    workers = [WorkerInfo(f"w{i}") for i in range(len(boundaries) - 1)]
    plan = ManualPartitioner(boundaries).plan(block_infos(spec), workers)
    common = dict(seed=5, optimizer="sgd", lr=0.1, num_microbatches=2)
    ref = train_reference(spec, tiny_data(), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(), plan, schedule="1f1b", **common)
    report = compare_training(ref, pipe)
    assert report.passed, str(report)
    assert torch.equal(pipe.final_params["0.tok_emb.weight"], pipe.final_params["5.head.weight"])


def test_resolve_ties_links_only_groups_spanning_stages():
    spec = tiny_spec({**CFG, "tie_embeddings": True})
    plan = ManualPartitioner([0, 3, 6]).plan(block_infos(spec), [WorkerInfo("a"), WorkerInfo("b")])
    groups = [[(0, "tok_emb.weight"), (5, "head.weight")]]
    first = dict(enumerate(build_blocks(spec, 0, 3, seed=0)))
    last = {3 + i: b for i, b in enumerate(build_blocks(spec, 3, 6, seed=0))}
    (link0,) = resolve_ties(groups, plan, 0, first, {0: "a", 1: "b"})
    (link1,) = resolve_ties(groups, plan, 1, last, {0: "a", 1: "b"})
    assert link0.owner_stage == link1.owner_stage == 0
    assert link0.stages == link1.stages == (0, 1)
    assert link0.peers == {1: "b"} and link1.peers == {0: "a"}
    whole = dict(enumerate(build_blocks(spec, 0, 6, seed=0)))
    single = ManualPartitioner([0, 6]).plan(block_infos(spec), [WorkerInfo("a")])
    assert resolve_ties(groups, single, 0, whole, {0: "a"}) == []
    assert whole[0].tok_emb.weight is whole[5].head.weight  # tied locally instead
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/equivalence/test_ties.py -v`
Expected: FAIL — `ImportError: cannot import name 'resolve_ties' from 'dmodel.ties'`

- [ ] **Step 3: `src/dmodel/ties.py`'yi genişlet**

Import bloğunu şununla değiştirin:
```python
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
```

Dosyanın sonuna ekleyin:
```python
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
    copy receives the identical gradient and stays identical after the optimizer step."""
    local = {}
    for link in links:
        grad = link.param.grad if link.param.grad is not None else torch.zeros_like(link.param)
        local[link.group] = grad.detach()
        for _, peer in sorted(link.peers.items()):
            transport.send(
                peer, Message({"key": ["tie_grad", step, link.group, stage_id]}, tensors=[local[link.group]])
            )
    for link in links:
        parts = {stage_id: local[link.group]}
        for s in link.peers:
            msg = transport.mailbox.get(("tie_grad", step, link.group, s), timeout)
            parts[s] = msg.tensors[0].to(link.param.device)
        total = torch.zeros_like(link.param)
        for s in sorted(parts):
            total += parts[s]
        link.param.grad = total
```

- [ ] **Step 4: `src/dmodel/stage.py`'yi güncelle**

Import'lara ekleyin (diğer `from .` import'larının yanına):
```python
from .ties import TieLink, sync_tied_grads
```

`StageRuntime.__init__` imzasındaki
```python
        *,
        on_grads_ready: Callable[[int], None] | None = None,
    ) -> None:
```
kısmını şununla değiştirin:
```python
        *,
        tie_links: list[TieLink] | None = None,
        on_grads_ready: Callable[[int], None] | None = None,
    ) -> None:
```

`self.on_grads_ready = on_grads_ready` satırının hemen altına ekleyin:
```python
        self.tie_links = tie_links or []
```

`_finish_step`'i şununla değiştirin:
```python
    def _finish_step(self, step: int) -> None:
        if self.tie_links:
            sync_tied_grads(self.tie_links, self.transport, self.cfg.stage_id, step, self.cfg.recv_timeout)
        if self.on_grads_ready is not None:
            self.on_grads_ready(step)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
```

- [ ] **Step 5: `src/dmodel/inprocess.py`'yi güncelle**

Import'ları şununla değiştirin:
```python
from .optim import build_optimizer
from .partition import PartitionPlan, validate_plan
from .spec import ModelSpec, block_infos, build_blocks, get_tied_parameters, validate_tied_parameters
from .stage import StageConfig, StageRuntime
from .ties import init_tied_values, resolve_ties
from .transport import MemoryHub
from .verify import TrainResult, named_block_params, snapshot_grads, snapshot_values
```

Fonksiyonun başındaki
```python
    batches = list(batches)
    validate_plan(plan, spec.num_blocks())
```
kısmını şununla değiştirin:
```python
    batches = list(batches)
    infos = block_infos(spec)
    validate_plan(plan, len(infos))
    groups = get_tied_parameters(spec)
    validate_tied_parameters(groups, infos)
```

Döngüdeki
```python
        blocks = build_blocks(spec, a.block_start, a.block_end, seed=seed, device=device)
        params = named_block_params(blocks, a.block_start)
```
kısmını şununla değiştirin (bağlama, parametre haritası ve optimizer'dan **önce** yapılmalı):
```python
        blocks = build_blocks(spec, a.block_start, a.block_end, seed=seed, device=device)
        by_index = {a.block_start + i: b for i, b in enumerate(blocks)}
        links = resolve_ties(groups, plan, a.stage_id, by_index, peer_of_stage)
        params = named_block_params(blocks, a.block_start)
```

`StageRuntime(...)` çağrısındaki `on_grads_ready=capture,` satırının üstüne ekleyin:
```python
                tie_links=links,
```

`run` içindeki `try:` satırının hemen altına, döngüden önce ekleyin:
```python
            init_tied_values(rt.tie_links, rt.transport, rt.cfg.stage_id, recv_timeout)
```

- [ ] **Step 6: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest tests/equivalence/test_ties.py tests/equivalence/test_pipeline.py -v`
Expected: PASS (tümü)

- [ ] **Step 7: Commit**

```bash
git add src/dmodel/ties.py src/dmodel/stage.py src/dmodel/inprocess.py tests/equivalence/test_ties.py
git commit -m "feat: keep tied parameters in sync across pipeline stages" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Global gradyan normu kırpma

**Files:**
- Modify: `src/dmodel/stage.py`
- Modify: `src/dmodel/inprocess.py`
- Test: `tests/equivalence/test_clipping.py`, `tests/unit/test_stage.py` (bir test eklenir)

**Interfaces:**
- Consumes: Task 9'daki `StageRuntime`, `TieLink.owner_stage`
- Produces:
  - `dmodel.stage.GradNormReducer = Callable[[int, float], float]`: `(step, yerel kare toplamı) -> global kare toplamı`
  - `StageRuntime(..., *, tie_links=None, max_grad_norm: float | None = None, grad_norm_reducer: GradNormReducer | None = None, on_grads_ready=None)`. `max_grad_norm` verilip reducer verilmezse `ValueError("max_grad_norm needs a grad_norm_reducer")`. Kırpma `on_grads_ready`'den **sonra**, optimizer adımından önce yapılır. Bağlı parametrenin sahibi olmayan stage'deki kopyası norma katılmaz.
  - `dmodel.inprocess.SumReducer(parties, timeout)`: `__call__(step, value) -> float` (`math.fsum`), `.abort()`
  - `train_pipeline_inprocess(..., max_grad_norm: float | None = None, ...)`

- [ ] **Step 1: Başarısız testleri yaz**

`tests/equivalence/test_clipping.py`:
```python
import pytest

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, plan_for, tiny_data


@pytest.mark.parametrize("tie", [False, True])
def test_global_grad_norm_clipping_matches_reference(tie):
    # The global norm is summed in a different order than torch.nn.utils.clip_grad_norm_, so
    # results agree to float tolerance, not bit for bit. SGD because Adam would amplify those
    # last-bit differences in noise-level gradients.
    spec = tiny_spec({**CFG, "tie_embeddings": tie})
    common = dict(seed=9, optimizer="sgd", lr=0.5, num_microbatches=2, max_grad_norm=0.05)
    ref = train_reference(spec, tiny_data(), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(), plan_for(spec, 3), schedule="gpipe", **common)
    report = compare_training(ref, pipe)
    assert report.passed, str(report)
    unclipped = train_reference(spec, tiny_data(), **{**common, "max_grad_norm": None})
    assert not compare_training(unclipped, pipe).passed  # clipping really changed the result
```

`tests/unit/test_stage.py` dosyasının sonuna ekleyin:
```python
def test_max_grad_norm_requires_a_reducer():
    spec = TupleSpec()
    blocks = build_blocks(spec, 0, 4, seed=0)
    hub = MemoryHub()
    with pytest.raises(ValueError, match="reducer"):
        StageRuntime(
            StageConfig(0, 1, 1, "gpipe", None, None), blocks, spec, hub.transport("a"), _opt(blocks), max_grad_norm=1.0
        )
```

- [ ] **Step 2: Testlerin başarısız olduğunu gör**

Run: `.venv/Scripts/python -m pytest tests/equivalence/test_clipping.py tests/unit/test_stage.py -v`
Expected: FAIL — `TypeError: train_pipeline_inprocess() got an unexpected keyword argument 'max_grad_norm'` ve `TypeError: … unexpected keyword argument 'max_grad_norm'`

- [ ] **Step 3: `src/dmodel/stage.py`'yi güncelle**

Dosyanın en üstündeki import'lara `import math` ekleyin (`from collections.abc import Callable` satırının üstüne). `from .transport import Message, Transport` satırının altına ekleyin:
```python

GradNormReducer = Callable[[int, float], float]  # (step, local sum of squares) -> global sum
```

`__init__` imzasındaki
```python
        tie_links: list[TieLink] | None = None,
        on_grads_ready: Callable[[int], None] | None = None,
```
kısmını şununla değiştirin:
```python
        tie_links: list[TieLink] | None = None,
        max_grad_norm: float | None = None,
        grad_norm_reducer: GradNormReducer | None = None,
        on_grads_ready: Callable[[int], None] | None = None,
```

`raise ValueError("a non-last stage needs next_peer")` satırının altına ekleyin:
```python
        if max_grad_norm is not None and grad_norm_reducer is None:
            raise ValueError("max_grad_norm needs a grad_norm_reducer")
```

`self.tie_links = tie_links or []` satırının altına ekleyin:
```python
        self.max_grad_norm = max_grad_norm
        self.grad_norm_reducer = grad_norm_reducer
```

`self._params = …` satırının altına ekleyin:
```python
        # Tied copies on non-owner stages are left out of the norm so each tied parameter counts once.
        not_owned = {id(link.param) for link in self.tie_links if link.owner_stage != cfg.stage_id}
        self._norm_params = [p for p in self._params if id(p) not in not_owned]
```

`_finish_step`'i şununla değiştirin ve altına `_clip_grads`'ı ekleyin:
```python
    def _finish_step(self, step: int) -> None:
        if self.tie_links:
            sync_tied_grads(self.tie_links, self.transport, self.cfg.stage_id, step, self.cfg.recv_timeout)
        if self.on_grads_ready is not None:
            self.on_grads_ready(step)
        if self.max_grad_norm is not None:
            self._clip_grads(step)
        self.optimizer.step()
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

- [ ] **Step 4: `src/dmodel/inprocess.py`'yi güncelle**

`import threading` satırının üstüne `import math` ekleyin. `from .verify import …` satırının altına `SumReducer` sınıfını ekleyin:
```python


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
```

`train_pipeline_inprocess` imzasında `num_microbatches: int,` satırının altına ekleyin:
```python
    max_grad_norm: float | None = None,
```

`peer_of_stage = …` satırının altına ekleyin:
```python
    reducer = SumReducer(num_stages, recv_timeout) if max_grad_norm is not None else None
```

`StageRuntime(...)` çağrısındaki `tie_links=links,` satırının altına ekleyin:
```python
                max_grad_norm=max_grad_norm,
                grad_norm_reducer=reducer,
```

`run` içindeki `hub.close_all(...)` satırının altına ekleyin (bariyerde bekleyen stage'ler de uyansın):
```python
            if reducer is not None:
                reducer.abort()
```

- [ ] **Step 5: Testlerin geçtiğini gör**

Run: `.venv/Scripts/python -m pytest -v`
Expected: PASS (tümü)

- [ ] **Step 6: Commit**

```bash
git add src/dmodel/stage.py src/dmodel/inprocess.py tests/equivalence/test_clipping.py tests/unit/test_stage.py
git commit -m "feat: add global gradient-norm clipping across stages" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: GPU duman testi

**Files:**
- Test: `tests/equivalence/test_cuda.py`

**Interfaces:**
- Consumes: `train_pipeline_inprocess(..., device=…)`, `train_reference(..., device=…)`
- Produces: CUDA varken pipeline'ın GPU'da da doğru çalıştığının kanıtı; CUDA yoksa atlanır.

- [ ] **Step 1: Testi yaz**

`tests/equivalence/test_cuda.py`:
```python
import pytest
import torch

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, plan_for, tiny_data

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
def test_pipeline_on_cuda_matches_cuda_reference(schedule):
    # GPU kernels are not guaranteed bit-for-bit reproducible, so compare with a tolerance.
    spec = tiny_spec({**CFG, "tie_embeddings": True})
    common = dict(seed=11, optimizer="sgd", lr=0.1, num_microbatches=4, device="cuda")
    ref = train_reference(spec, tiny_data(), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(), plan_for(spec, 3), schedule=schedule, **common)
    report = compare_training(ref, pipe, rtol=1e-4, atol=1e-5)
    assert report.passed, str(report)


def test_cuda_pipeline_agrees_with_cpu_reference():
    spec = tiny_spec(CFG)
    common = dict(seed=3, optimizer="sgd", lr=0.1, num_microbatches=2)
    cpu = train_reference(spec, tiny_data(), **common)
    gpu = train_pipeline_inprocess(spec, tiny_data(), plan_for(spec, 2), schedule="1f1b", device="cuda", **common)
    report = compare_training(cpu, gpu, rtol=1e-3, atol=1e-4)
    assert report.passed, str(report)
```

- [ ] **Step 2: Testi çalıştır**

Run: `.venv/Scripts/python -m pytest tests/equivalence/test_cuda.py -v`
Expected: CUDA varsa PASS (3 test). CUDA yoksa 3 test SKIPPED. Bu testler önceki görevlerdeki kodu kullanır; başarısız olursa `superpowers:systematic-debugging` ile cihaz taşıma (`.to(device)`) yollarını inceleyin.

- [ ] **Step 3: Commit**

```bash
git add tests/equivalence/test_cuda.py
git commit -m "test: add CUDA smoke tests for the in-process pipeline" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Sürekli entegrasyon (GitHub Actions)

**Files:**
- Create: `.github/workflows/ci.yml`

**Interfaces:**
- Consumes: `pyproject.toml`'daki `dev` bağımlılıkları ve pytest ayarları
- Produces: `main`'e her push'ta ve her PR'da Linux (Python 3.11 ve 3.13) ve Windows (3.13) üzerinde CPU ile tüm testler

- [ ] **Step 1: İş akışını yaz**

`.github/workflows/ci.yml`:
```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    strategy:
      fail-fast: false
      matrix:
        include:
          - os: ubuntu-latest
            python: "3.11"
          - os: ubuntu-latest
            python: "3.13"
          - os: windows-latest
            python: "3.13"
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python }}
      - name: Install CPU PyTorch
        run: python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
      - name: Install package
        run: python -m pip install -e ".[dev]"
      - name: Test
        run: python -m pytest
```

- [ ] **Step 2: Yerelde tüm testlerin geçtiğini doğrula**

Run: `.venv/Scripts/python -m pytest`
Expected: PASS (CUDA testleri ortama göre PASS veya SKIPPED)

- [ ] **Step 3: Commit**

```bash
git add .github/workflows/ci.yml
git commit -m "ci: run the test suite on Linux and Windows" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 4: Push et ve CI'ı izle (kullanıcı onayıyla)**

Push GitHub'a yayın olduğu için önce kullanıcıya sorulur. Onay gelince:
```bash
git push
gh run watch --exit-status
```
Expected: üç iş (ubuntu 3.11, ubuntu 3.13, windows 3.13) yeşil. Not: Private depoda Actions dakikaları ücretsiz kotadan düşer (Windows dakikaları 2 kat sayılır).
