"""Single-process reference training and result comparison (the equivalence checker)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .batching import split_microbatches, to_device
from .optim import build_optimizer, build_scheduler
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
    weight_decay: float = 0.0,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
    device: torch.device | str = "cpu",
) -> TrainResult:
    """Train the whole model in one process. With num_microbatches > 1 the batch is split exactly
    like the pipeline splits it and gradients are accumulated in micro-batch order."""
    batches = list(batches)
    blocks = build_blocks(spec, 0, spec.num_blocks(), seed=seed, device=device)
    tie_local_members(get_tied_parameters(spec), dict(enumerate(blocks)))
    params = named_block_params(blocks, 0)
    unique = list({id(p): p for p in params.values()}.values())
    opt = build_optimizer(optimizer, unique, lr, weight_decay)
    scheduler = build_scheduler(opt, lr_schedule, total_steps=len(batches), warmup_steps=warmup_steps)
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
        if scheduler is not None:
            scheduler.step()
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
