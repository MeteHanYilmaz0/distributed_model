import pytest
import torch

from dmodel.optim import build_optimizer
from dmodel.spec import build_blocks
from dmodel.stage import StageConfig, StageRuntime
from dmodel.transport import MailboxTimeout, MemoryHub, Message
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


def test_grad_message_only_covers_inputs_the_sender_marked_as_requiring_grad():
    # Stage 1 (last of 2) receives (h, mask, constant, side). Upstream only h and side require
    # grad; side is unused here. So exactly one gradient (for h) may travel back: none for the
    # float constant, none for the unused output.
    spec = TupleSpec()
    blocks = build_blocks(spec, 1, 4, seed=0)
    hub = MemoryHub()
    upstream = hub.transport("w0")
    cfg = StageConfig(1, 2, 1, "gpipe", prev_peer="w0", next_peer=None, recv_timeout=5)
    rt = StageRuntime(cfg, blocks, spec, hub.transport("w1"), _opt(blocks))
    upstream.send(
        "w1",
        Message(
            {"key": ["act", 0, 0], "is_tuple": True, "requires_grad": [True, False, False, True]},
            tensors=[torch.randn(8, 8), torch.ones(8, 1, dtype=torch.int64), torch.ones(8, 8), torch.randn(8, 8)],
            aux=[torch.randn(8, 4)],
        ),
    )
    rt.run_step(0)
    grad_msg = upstream.mailbox.get(("grad", 0, 0), timeout=5)
    assert grad_msg.header["indices"] == [0]
    assert [tuple(g.shape) for g in grad_msg.tensors] == [(8, 8)]
