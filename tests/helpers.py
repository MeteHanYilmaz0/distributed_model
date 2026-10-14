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
