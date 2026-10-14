import pytest

from dmodel.optim import build_optimizer
from dmodel.spec import build_blocks
from dmodel.stage import StageConfig, StageRuntime
from dmodel.transport import MailboxTimeout, MemoryHub
from tests.helpers import TupleSpec


def _opt(blocks):
    return build_optimizer("sgd", [p for b in blocks for p in b.parameters()], 0.1)


def test_stage_waiting_for_missing_input_times_out_instead_of_hanging():
    spec = TupleSpec()
    blocks = build_blocks(spec, 1, 4, seed=0)
    hub = MemoryHub()
    hub.transport("w0")
    cfg = StageConfig(1, 2, 1, "gpipe", prev_peer="w0", next_peer=None, recv_timeout=0.2)
    rt = StageRuntime(cfg, blocks, spec, hub.transport("w1"), _opt(blocks))
    with pytest.raises(MailboxTimeout):
        rt.run_step(0)


def test_stage_config_validation():
    spec = TupleSpec()
    blocks = build_blocks(spec, 0, 1, seed=0)
    hub = MemoryHub()
    with pytest.raises(ValueError, match="next_peer"):
        StageRuntime(StageConfig(0, 2, 1, "gpipe", None, None), blocks, spec, hub.transport("a"), _opt(blocks))
    with pytest.raises(ValueError, match="prev_peer"):
        StageRuntime(StageConfig(1, 2, 1, "gpipe", None, None), blocks, spec, hub.transport("b"), _opt(blocks))
    with pytest.raises(ValueError, match="unknown schedule"):
        StageRuntime(StageConfig(0, 1, 1, "nope", None, None), blocks, spec, hub.transport("c"), _opt(blocks))
    rt = StageRuntime(StageConfig(0, 1, 1, "gpipe", None, None), blocks, spec, hub.transport("d"), _opt(blocks))
    with pytest.raises(ValueError, match="needs the batch"):
        rt.run_step(0, None)


def test_max_grad_norm_requires_a_reducer():
    spec = TupleSpec()
    blocks = build_blocks(spec, 0, 4, seed=0)
    hub = MemoryHub()
    with pytest.raises(ValueError, match="reducer"):
        StageRuntime(
            StageConfig(0, 1, 1, "gpipe", None, None), blocks, spec, hub.transport("a"), _opt(blocks), max_grad_norm=1.0
        )
