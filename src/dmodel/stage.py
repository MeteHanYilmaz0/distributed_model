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
        cuda = self.device.type == "cuda"  # a CPU stage leaves CUDA state alone
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device) if cuda else None
        buffers = [(b, b.detach().clone()) for block in self.blocks for b in block.buffers()]
        optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        scheduler_state = copy.deepcopy(self.scheduler.state_dict()) if self.scheduler is not None else None
        for group in self.optimizer.param_groups:
            group["lr"] = 0.0  # SGD and AdamW leave the weights exactly unchanged at lr 0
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
            torch.cuda.set_rng_state(cuda_rng, self.device)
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
