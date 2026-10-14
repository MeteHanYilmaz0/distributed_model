import pytest
import torch

from dmodel.batching import split_microbatches
from dmodel.optim import build_optimizer
from dmodel.verify import compare_training, train_reference
from examples.tiny_gpt.model import spec as tiny_spec
from tests.helpers import CFG, tiny_data


def test_split_microbatches_splits_inputs_and_labels_evenly():
    inputs, labels = tiny_data(1)[0]
    parts = split_microbatches(inputs, labels, 4)
    assert len(parts) == 4
    assert torch.equal(parts[1][0], inputs[2:4]) and torch.equal(parts[1][1], labels[2:4])
    with pytest.raises(ValueError, match="not divisible"):
        split_microbatches(inputs, labels, 3)


def test_build_optimizer_knows_adamw_and_sgd():
    p = [torch.nn.Parameter(torch.zeros(2))]
    assert isinstance(build_optimizer("adamw", p, 1e-3), torch.optim.AdamW)
    assert isinstance(build_optimizer("sgd", p, 1e-3), torch.optim.SGD)
    with pytest.raises(ValueError, match="unknown optimizer"):
        build_optimizer("lion", p, 1e-3)


def test_reference_training_is_deterministic_and_learns():
    spec = tiny_spec(CFG)
    a = train_reference(spec, tiny_data(40), seed=0, optimizer="adamw", lr=3e-3)
    b = train_reference(spec, tiny_data(40), seed=0, optimizer="adamw", lr=3e-3)
    assert compare_training(a, b, rtol=0.0, atol=0.0).passed
    assert a.losses[-1] < 0.5 * a.losses[0]
    assert set(a.first_step_grads) == set(a.final_params)
    assert "0.tok_emb.weight" in a.final_params


def test_microbatch_accumulation_matches_full_batch_training():
    # Splitting a batch only reorders float sums. SGD keeps that error tiny; Adam would amplify
    # noise-level gradients (e.g. attention key bias, mathematically zero), so SGD is used here.
    spec = tiny_spec(CFG)
    common = dict(seed=3, optimizer="sgd", lr=0.1)
    full = train_reference(spec, tiny_data(), num_microbatches=1, **common)
    accumulated = train_reference(spec, tiny_data(), num_microbatches=4, **common)
    report = compare_training(full, accumulated)
    assert report.passed, str(report)


def test_reference_ties_embedding_and_head_into_one_parameter():
    spec = tiny_spec({**CFG, "tie_embeddings": True})
    result = train_reference(spec, tiny_data(), seed=1, optimizer="sgd", lr=0.1)
    assert torch.equal(result.final_params["0.tok_emb.weight"], result.final_params["5.head.weight"])
    assert torch.equal(result.first_step_grads["0.tok_emb.weight"], result.first_step_grads["5.head.weight"])


def test_compare_training_reports_differences():
    spec = tiny_spec(CFG)
    a = train_reference(spec, tiny_data(), seed=1, optimizer="sgd", lr=0.1)
    b = train_reference(spec, tiny_data(), seed=2, optimizer="sgd", lr=0.1)
    report = compare_training(a, b)
    assert not report.passed
    assert "param" in str(report)
    shorter = train_reference(spec, tiny_data(2), seed=1, optimizer="sgd", lr=0.1)
    assert "2 vs 3 steps" in str(compare_training(a, shorter)) or "3 vs 2 steps" in str(compare_training(a, shorter))
