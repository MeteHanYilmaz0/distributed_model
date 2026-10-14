import pytest
import torch

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, plan_for, tiny_data

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.mark.parametrize("schedule", ["gpipe", "1f1b"])
def test_pipeline_on_cuda_matches_cuda_reference(schedule):
    # GPU kernels are not guaranteed bit-for-bit reproducible, so compare with a tolerance.
    spec = tiny_spec({**CFG, "tie_embeddings": True})
    common = dict(seed=11, optimizer="sgd", lr=0.1, num_microbatches=4, device="cuda")
    ref = train_reference(spec, tiny_data(), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(), plan_for(spec, 3), schedule=schedule, **common)
    report = compare_training(ref, pipe, rtol=1e-4, atol=1e-5)
    assert report.passed, str(report)


def test_cuda_pipeline_agrees_with_cpu_reference():
    spec = tiny_spec(CFG)
    common = dict(seed=3, optimizer="sgd", lr=0.1, num_microbatches=2)
    cpu = train_reference(spec, tiny_data(), **common)
    gpu = train_pipeline_inprocess(spec, tiny_data(), plan_for(spec, 2), schedule="1f1b", device="cuda", **common)
    report = compare_training(cpu, gpu, rtol=1e-3, atol=1e-4)
    assert report.passed, str(report)
