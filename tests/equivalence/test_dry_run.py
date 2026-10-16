import pytest

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.partition import ManualPartitioner, WorkerInfo
from dmodel.spec import block_infos
from dmodel.verify import compare_training, train_reference
from tests.helpers import CountingSpec, regression_batches


@pytest.mark.parametrize("boundaries", [[0, 1, 4], [0, 2, 3, 4]])
@pytest.mark.parametrize("optimizer", ["adamw", "sgd"])
def test_a_dry_run_leaves_no_trace_in_the_training(boundaries, optimizer):
    spec = CountingSpec()
    workers = [WorkerInfo(f"w{i}") for i in range(len(boundaries) - 1)]
    plan = ManualPartitioner(boundaries).plan(block_infos(spec), workers)
    common = dict(
        seed=4, optimizer=optimizer, lr=1e-2, weight_decay=0.1, lr_schedule="cosine", warmup_steps=1,
        num_microbatches=2,
    )
    ref = train_reference(spec, regression_batches(3), **common)
    pipe = train_pipeline_inprocess(spec, regression_batches(3), plan, schedule="1f1b", dry_run=True, **common)
    report = compare_training(ref, pipe, rtol=0.0, atol=0.0)
    assert report.passed, str(report)
