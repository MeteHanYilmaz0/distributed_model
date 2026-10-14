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
