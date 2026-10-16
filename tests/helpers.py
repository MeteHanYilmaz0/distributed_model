"""Shared fixtures-as-functions for the test suite."""

import itertools

import torch
from torch import nn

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
