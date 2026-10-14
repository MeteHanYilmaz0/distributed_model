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
