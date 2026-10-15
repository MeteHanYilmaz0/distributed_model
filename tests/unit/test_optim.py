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
