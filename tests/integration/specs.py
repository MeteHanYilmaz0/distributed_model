"""Model specs used by integration tests; worker subprocesses import them by path."""

import itertools
import time

import torch

from examples.tiny_gpt.data import batches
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


def two_batches(cfg, seed, global_batch):
    """A finite data function: only two global batches."""
    return list(itertools.islice(batches(cfg, seed, global_batch), 2))


class _OutOfMemory(TinyGPTSpec):
    def loss(self, logits, labels):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")


def oom_spec(cfg):
    return _OutOfMemory(cfg)


class _VerySlow(TinyGPTSpec):
    def loss(self, logits, labels):
        time.sleep(1.5)  # longer than the heartbeat timeout used by the test
        return super().loss(logits, labels)


def very_slow_spec(cfg):
    return _VerySlow(cfg)
