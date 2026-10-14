import pytest

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.partition import ManualPartitioner, WorkerInfo
from dmodel.spec import block_infos
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, TupleSpec, plan_for, tiny_data, tuple_batches


@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
@pytest.mark.parametrize("num_microbatches", [1, 2, 4, 8])
@pytest.mark.parametrize("num_stages", [2, 3, 4])
def test_pipeline_is_bitwise_equal_to_accumulating_reference(num_stages, num_microbatches, schedule):
    spec = tiny_spec(CFG)
    common = dict(seed=11, optimizer="adamw", lr=1e-3)
    ref = train_reference(spec, tiny_data(), num_microbatches=num_microbatches, **common)
    pipe = train_pipeline_inprocess(
        spec, tiny_data(), plan_for(spec, num_stages), schedule=schedule, num_microbatches=num_microbatches, **common
    )
    report = compare_training(ref, pipe, rtol=0.0, atol=0.0)
    assert report.passed, str(report)


def test_single_stage_pipeline_equals_reference():
    spec = tiny_spec(CFG)
    common = dict(seed=1, optimizer="adamw", lr=1e-3, num_microbatches=2)
    ref = train_reference(spec, tiny_data(), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(), plan_for(spec, 1), schedule="gpipe", **common)
    assert compare_training(ref, pipe, rtol=0.0, atol=0.0).passed


def test_loss_goes_down_on_learnable_data():
    spec = tiny_spec(CFG)
    result = train_pipeline_inprocess(
        spec, tiny_data(40), plan_for(spec, 3), seed=0, optimizer="adamw", lr=3e-3,
        schedule="1f1b", num_microbatches=4,
    )
    assert result.losses[-1] < 0.5 * result.losses[0]


@pytest.mark.parametrize("boundaries", [[0, 1, 4], [0, 1, 2, 4], [0, 2, 3, 4]])
@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
def test_tuple_outputs_passengers_and_unused_outputs_match_reference(boundaries, schedule):
    spec = TupleSpec()
    workers = [WorkerInfo(f"w{i}") for i in range(len(boundaries) - 1)]
    plan = ManualPartitioner(boundaries).plan(block_infos(spec), workers)
    common = dict(seed=4, optimizer="adamw", lr=1e-2, num_microbatches=4)
    ref = train_reference(spec, tuple_batches(3), **common)
    pipe = train_pipeline_inprocess(spec, tuple_batches(3), plan, schedule=schedule, **common)
    report = compare_training(ref, pipe, rtol=0.0, atol=0.0)
    assert report.passed, str(report)
    assert pipe.first_step_grads["0.side.weight"] is None  # unused output: no gradient, as in the reference


def test_failure_in_one_stage_stops_all_stages_with_its_error():
    class Exploding:
        def __init__(self):
            self.inner = tiny_spec(CFG)

        def num_blocks(self):
            return self.inner.num_blocks()

        def build_block(self, i):
            return self.inner.build_block(i)

        def loss(self, out, labels):
            raise RuntimeError("boom in loss")

    spec = Exploding()
    with pytest.raises(RuntimeError, match="boom in loss"):
        train_pipeline_inprocess(
            spec, tiny_data(), plan_for(spec, 3), seed=0, optimizer="sgd", lr=0.1,
            schedule="gpipe", num_microbatches=2, recv_timeout=10,
        )


def test_batch_not_divisible_by_microbatches_is_rejected():
    spec = tiny_spec(CFG)
    with pytest.raises(ValueError, match="not divisible"):
        train_pipeline_inprocess(
            spec, tiny_data(), plan_for(spec, 2), seed=0, optimizer="sgd", lr=0.1,
            schedule="gpipe", num_microbatches=3, recv_timeout=10,
        )


def test_zero_steps_returns_initial_weights_and_no_losses():
    spec = TupleSpec()
    plan = ManualPartitioner([0, 2, 4]).plan(block_infos(spec), [WorkerInfo("a"), WorkerInfo("b")])
    common = dict(seed=2, optimizer="sgd", lr=0.1)
    pipe = train_pipeline_inprocess(spec, [], plan, schedule="gpipe", num_microbatches=1, **common)
    ref = train_reference(spec, [], **common)
    assert pipe.losses == [] and pipe.first_step_grads == {}
    assert compare_training(ref, pipe, rtol=0.0, atol=0.0).passed
