import json

import pytest
import torch

from dmodel.checkpoint import (
    CheckpointError,
    block_file,
    load_stage,
    optim_file,
    read_manifest,
    rng_file,
    save_stage,
    write_manifest,
)
from dmodel.optim import build_optimizer
from dmodel.spec import build_blocks
from dmodel.stage import StageConfig, StageRuntime
from dmodel.transport import MemoryHub
from dmodel.verify import named_block_params
from tests.helpers import CountingSpec, TupleSpec, regression_batches


def _stage(spec, start, end, *, seed=0, optimizer="adamw"):
    """A stand-alone stage owning blocks [start, end); only the first one is ever run."""
    blocks = build_blocks(spec, start, end, seed=seed)
    params = list({id(p): p for b in blocks for p in b.parameters()}.values())
    opt = build_optimizer(optimizer, params, 0.05, weight_decay=0.1)
    return StageRuntime(StageConfig(0, 1, 2, "gpipe", None, None), blocks, spec, MemoryHub().transport("x"), opt)


def _trained(spec, steps=3):
    stage = _stage(spec, 0, spec.num_blocks())
    for step, batch in enumerate(regression_batches(steps)):
        stage.run_step(step, batch)
    return stage


def test_save_writes_weights_and_optimizer_state_per_block(tmp_path):
    spec = CountingSpec()
    files = save_stage(tmp_path, _trained(spec), block_start=0)
    expected = [block_file(i) for i in range(4)] + [optim_file(i) for i in range(4)] + [rng_file(0)]
    assert sorted(files) == sorted(expected)
    assert all((tmp_path / f).is_file() for f in files)


def test_a_checkpoint_loads_into_a_different_partition(tmp_path):
    spec = CountingSpec()
    trained = _trained(spec)
    save_stage(tmp_path, trained, block_start=0)
    first, second = _stage(spec, 0, 2, seed=99), _stage(spec, 2, 4, seed=99)  # other weights
    load_stage(tmp_path, first, block_start=0, restore_rng=False)
    load_stage(tmp_path, second, block_start=2, restore_rng=False)

    want = named_block_params(trained.blocks, 0)
    got = {**named_block_params(first.blocks, 0), **named_block_params(second.blocks, 2)}
    assert want.keys() == got.keys()
    for key in want:
        assert torch.equal(got[key], want[key]), key
        for name, value in trained.optimizer.state[want[key]].items():
            loaded = (first if int(key.split(".")[0]) < 2 else second).optimizer.state[got[key]][name]
            assert torch.equal(loaded, value), (key, name)
    want_buffers = [b for blk in trained.blocks for b in blk.buffers()]
    got_buffers = [b for blk in first.blocks + second.blocks for b in blk.buffers()]
    assert all(torch.equal(a, b) for a, b in zip(want_buffers, got_buffers))  # e.g. BatchNorm statistics


def test_rng_state_is_restored_only_when_asked(tmp_path):
    spec = CountingSpec()
    stage = _trained(spec, steps=1)
    torch.manual_seed(123)
    saved = torch.get_rng_state()
    save_stage(tmp_path, stage, block_start=0)
    torch.manual_seed(456)
    load_stage(tmp_path, stage, block_start=0, restore_rng=False)
    assert not torch.equal(torch.get_rng_state(), saved)
    load_stage(tmp_path, stage, block_start=0, restore_rng=True)
    assert torch.equal(torch.get_rng_state(), saved)


def test_a_checkpoint_of_another_model_is_refused(tmp_path):
    save_stage(tmp_path, _trained(CountingSpec(), steps=1), block_start=0)
    other = _stage(TupleSpec(), 0, 4)
    with pytest.raises(CheckpointError, match="block 0 does not match"):
        load_stage(tmp_path, other, block_start=0, restore_rng=False)


def test_manifest_round_trip_and_incomplete_checkpoints(tmp_path):
    write_manifest(tmp_path, {"completed_steps": 3, "plan": [[0, "a", 0, 4]]})
    manifest = read_manifest(tmp_path)
    assert manifest["completed_steps"] == 3 and manifest["format"] == 1
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(CheckpointError, match="not a complete checkpoint"):
        read_manifest(tmp_path / "missing")
    (tmp_path / "manifest.json").write_text(json.dumps({"format": 99}))
    with pytest.raises(CheckpointError, match="format"):
        read_manifest(tmp_path)
