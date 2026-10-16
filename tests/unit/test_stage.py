import pytest
import torch

from dmodel.optim import build_optimizer, build_scheduler
from dmodel.spec import build_blocks
from dmodel.stage import StageConfig, StageRuntime
from dmodel.transport import MailboxTimeout, MemoryHub, Message
from tests.helpers import CountingSpec, TupleSpec, regression_batches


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


def test_dry_run_undoes_every_side_effect():
    spec = CountingSpec(dropout=0.5)  # dropout makes the dry run consume random numbers
    blocks = build_blocks(spec, 0, 4, seed=0)
    params = [p for b in blocks for p in b.parameters()]
    opt = build_optimizer("adamw", params, 0.1, weight_decay=0.1)
    sched = build_scheduler(opt, "cosine", total_steps=10, warmup_steps=2)
    hub = MemoryHub()
    cfg = StageConfig(0, 1, 2, "gpipe", None, None)
    rt = StageRuntime(cfg, blocks, spec, hub.transport("a"), opt, scheduler=sched)
    before_params = [p.detach().clone() for p in params]
    before_buffers = [b.detach().clone() for blk in blocks for b in blk.buffers()]
    before_rng = torch.get_rng_state()
    before_lr = opt.param_groups[0]["lr"]

    peak = rt.dry_run(regression_batches(1)[0])

    assert peak is None  # CPU: no CUDA memory statistics
    assert all(torch.equal(a, p) for a, p in zip(before_params, params))
    assert all(torch.equal(a, b) for a, b in zip(before_buffers, [b for blk in blocks for b in blk.buffers()]))
    assert torch.equal(torch.get_rng_state(), before_rng)
    assert opt.state_dict()["state"] == {} and opt.param_groups[0]["lr"] == before_lr
    assert sched.last_epoch == 0
    assert all(p.grad is None for p in params)
