import pytest
import torch

from dmodel.worker import WorkerError, _dry_run


class _Stage:
    """Just enough of a StageRuntime for the dry-run message handling."""

    class cfg:
        stage_id = 1

    def __init__(self, error):
        self.error = error

    def dry_run(self, batch):
        raise self.error


class _Control:
    def send(self, header):
        raise AssertionError("nothing is sent when the dry run fails")


def test_out_of_memory_in_the_dry_run_names_the_stage_and_a_remedy():
    stage = _Stage(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB"))
    with pytest.raises(WorkerError, match="stage 1 ran out of memory during the dry run.*fewer micro-batches"):
        _dry_run(stage, None, _Control())


def test_other_dry_run_errors_pass_through_on_torch_2_3(monkeypatch):
    # torch 2.3 (allowed by torch>=2.3) has torch.cuda.OutOfMemoryError but no torch.OutOfMemoryError.
    monkeypatch.delattr(torch, "OutOfMemoryError")
    with pytest.raises(RuntimeError, match="boom"):
        _dry_run(_Stage(RuntimeError("boom")), None, _Control())
