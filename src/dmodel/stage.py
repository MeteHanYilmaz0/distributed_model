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
from .ties import TieLink, sync_tied_grads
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
        tie_links: list[TieLink] | None = None,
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
        self.tie_links = tie_links or []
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
        if self.tie_links:
            sync_tied_grads(self.tie_links, self.transport, self.cfg.stage_id, step, self.cfg.recv_timeout)
        if self.on_grads_ready is not None:
            self.on_grads_ready(step)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
