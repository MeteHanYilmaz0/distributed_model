import pytest
import torch


@pytest.fixture(autouse=True, scope="session")
def _deterministic_torch():
    # One intra-op thread: CPU reductions then run in a fixed order, so pipeline and
    # reference runs can be compared bit for bit.
    torch.set_num_threads(1)
