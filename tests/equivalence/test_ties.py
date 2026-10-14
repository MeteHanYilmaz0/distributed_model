import pytest
import torch
from torch import nn

from dmodel.inprocess import train_pipeline_inprocess
from dmodel.partition import ManualPartitioner, WorkerInfo
from dmodel.spec import block_infos, build_blocks
from dmodel.ties import resolve_ties
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, tiny_data


@pytest.mark.parametrize("boundaries", [[0, 1, 5, 6], [0, 3, 6], [0, 6]])
def test_tied_embeddings_across_stages_match_reference(boundaries):
    # SGD: the tied gradient is summed in a different order than autograd does it.
    spec = tiny_spec({**CFG, "tie_embeddings": True})
    workers = [WorkerInfo(f"w{i}") for i in range(len(boundaries) - 1)]
    plan = ManualPartitioner(boundaries).plan(block_infos(spec), workers)
    common = dict(seed=5, optimizer="sgd", lr=0.1, num_microbatches=2)
    ref = train_reference(spec, tiny_data(), **common)
    pipe = train_pipeline_inprocess(spec, tiny_data(), plan, schedule="1f1b", **common)
    report = compare_training(ref, pipe)
    assert report.passed, str(report)
    assert torch.equal(pipe.final_params["0.tok_emb.weight"], pipe.final_params["5.head.weight"])


def test_resolve_ties_links_only_groups_spanning_stages():
    spec = tiny_spec({**CFG, "tie_embeddings": True})
    plan = ManualPartitioner([0, 3, 6]).plan(block_infos(spec), [WorkerInfo("a"), WorkerInfo("b")])
    groups = [[(0, "tok_emb.weight"), (5, "head.weight")]]
    first = dict(enumerate(build_blocks(spec, 0, 3, seed=0)))
    last = {3 + i: b for i, b in enumerate(build_blocks(spec, 3, 6, seed=0))}
    (link0,) = resolve_ties(groups, plan, 0, first, {0: "a", 1: "b"})
    (link1,) = resolve_ties(groups, plan, 1, last, {0: "a", 1: "b"})
    assert link0.owner_stage == link1.owner_stage == 0
    assert link0.stages == link1.stages == (0, 1)
    assert link0.peers == {1: "b"} and link1.peers == {0: "a"}
    whole = dict(enumerate(build_blocks(spec, 0, 6, seed=0)))
    single = ManualPartitioner([0, 6]).plan(block_infos(spec), [WorkerInfo("a")])
    assert resolve_ties(groups, single, 0, whole, {0: "a"}) == []
    assert whole[0].tok_emb.weight is whole[5].head.weight  # tied locally instead


class _WithUnusedAux(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.aux = nn.Linear(4, 4)  # never used, so never receives a gradient

    def forward(self, x):
        return self.lin(x)


class TiedUnusedSpec:
    def num_blocks(self):
        return 2

    def build_block(self, i):
        return _WithUnusedAux()

    def loss(self, out, labels):
        return ((out - labels) ** 2).mean()

    def tied_parameters(self):
        return [[(0, "aux.weight"), (1, "aux.weight")]]


def test_tied_parameter_without_any_gradient_keeps_grad_none():
    # No copy gets a gradient (think of a frozen tied embedding under LoRA): the reference keeps
    # grad=None, so the pipeline must not invent a zero gradient that AdamW would step on.
    spec = TiedUnusedSpec()
    plan = ManualPartitioner([0, 1, 2]).plan(block_infos(spec), [WorkerInfo("a"), WorkerInfo("b")])
    g = torch.Generator().manual_seed(0)
    batches = [(torch.randn(8, 4, generator=g), torch.randn(8, 4, generator=g)) for _ in range(3)]
    common = dict(seed=2, optimizer="adamw", lr=1e-2, num_microbatches=2)
    ref = train_reference(spec, batches, **common)
    pipe = train_pipeline_inprocess(spec, batches, plan, schedule="1f1b", **common)
    report = compare_training(ref, pipe)
    assert report.passed, str(report)
    assert pipe.first_step_grads["0.aux.weight"] is None
