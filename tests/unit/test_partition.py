import pytest
from torch import nn

from dmodel.partition import (
    EqualParamsPartitioner,
    ManualPartitioner,
    PartitionPlan,
    StageAssignment,
    WorkerInfo,
    min_max_boundaries,
    plan_from_boundaries,
    validate_plan,
)
from dmodel.spec import block_infos
from examples.tiny_gpt.model import spec as tiny_spec


class Linears:
    def __init__(self, n=3):
        self.n = n

    def num_blocks(self):
        return self.n

    def build_block(self, i):
        return nn.Linear(4, 4)

    def loss(self, out, labels):
        return ((out - labels) ** 2).mean()


def workers(n):
    return [WorkerInfo(f"w{i}") for i in range(n)]


def test_min_max_boundaries_is_optimal():
    assert min_max_boundaries([1, 1, 1, 1], 2) == [0, 2, 4]
    assert min_max_boundaries([10, 1, 1, 1, 1, 10], 3) == [0, 1, 5, 6]
    assert min_max_boundaries([5, 5, 5], 1) == [0, 3]
    assert min_max_boundaries([3, 3, 3], 3) == [0, 1, 2, 3]


def test_min_max_boundaries_rejects_impossible_split():
    with pytest.raises(ValueError):
        min_max_boundaries([1, 2], 3)
    with pytest.raises(ValueError):
        min_max_boundaries([1, 2], 0)


def test_equal_params_partitioner_builds_valid_plan():
    spec = tiny_spec({"n_layers": 4})
    plan = EqualParamsPartitioner().plan(block_infos(spec), workers(3))
    assert plan.num_stages == 3
    validate_plan(plan, 6)
    assert [a.worker_id for a in plan.stages] == ["w0", "w1", "w2"]


def test_manual_partitioner_and_stage_lookup():
    plan = ManualPartitioner([0, 1, 3]).plan(block_infos(Linears(3)), workers(2))
    assert plan.stages[1] == StageAssignment(1, "w1", 1, 3)
    assert plan.stage_of_block(0) == 0
    assert plan.stage_of_block(2) == 1
    with pytest.raises(ValueError):
        plan.stage_of_block(3)


def test_manual_partitioner_rejects_boundaries_that_do_not_cover_model():
    with pytest.raises(ValueError, match="covers 2 blocks"):
        ManualPartitioner([0, 1, 2]).plan(block_infos(Linears(3)), workers(2))


@pytest.mark.parametrize(
    "stages, message",
    [
        ((), "no stages"),
        ((StageAssignment(0, "a", 0, 1), StageAssignment(1, "b", 2, 3)), "starts at block 2"),
        ((StageAssignment(0, "a", 0, 0), StageAssignment(1, "b", 0, 3)), "empty"),
        ((StageAssignment(0, "a", 0, 1), StageAssignment(1, "a", 1, 3)), "assigned twice"),
        ((StageAssignment(0, "a", 0, 2),), "covers 2 blocks"),
        ((StageAssignment(1, "a", 0, 3),), "in order"),
    ],
)
def test_validate_plan_rejects_bad_plans(stages, message):
    with pytest.raises(ValueError, match=message):
        validate_plan(PartitionPlan(stages), 3)


def test_plan_from_boundaries_needs_one_worker_per_stage():
    with pytest.raises(ValueError, match="2 stages but 3 workers"):
        plan_from_boundaries([0, 1, 3], workers(3))
