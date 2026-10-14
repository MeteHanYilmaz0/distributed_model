import pytest

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, plan_for, tiny_data


@pytest.mark.parametrize("tie", [False, True])
def test_global_grad_norm_clipping_matches_reference(tie):
    # The global norm is summed in a different order than torch.nn.utils.clip_grad_norm_, so
    # results agree to float tolerance, not bit for bit. SGD because Adam would amplify those
    # last-bit differences in noise-level gradients.
    spec = tiny_spec({**CFG, "tie_embeddings": tie})
    common = dict(seed=9, optimizer="sgd", lr=0.5, num_microbatches=2, max_grad_norm=0.05)
    ref = train_reference(spec, tiny_data(), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(), plan_for(spec, 3), schedule="gpipe", **common)
    report = compare_training(ref, pipe)
    assert report.passed, str(report)
    unclipped = train_reference(spec, tiny_data(), **{**common, "max_grad_norm": None})
    assert not compare_training(unclipped, pipe).passed  # clipping really changed the result
