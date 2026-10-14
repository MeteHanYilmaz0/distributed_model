import pytest

from dmodel.schedule import Action, get_schedule, gpipe, one_f_one_b, simulate, validate_schedule

F, B = "F", "B"


def kinds(actions):
    return [f"{a.kind}{a.mb}" for a in actions]


def test_gpipe_runs_all_forwards_then_all_backwards():
    assert kinds(gpipe(3, 1, 3)) == ["F0", "F1", "F2", "B0", "B1", "B2"]


@pytest.mark.parametrize(
    "stage, expected",
    [
        (0, ["F0", "F1", "F2", "B0", "F3", "B1", "B2", "B3"]),
        (1, ["F0", "F1", "B0", "F2", "B1", "F3", "B2", "B3"]),
        (2, ["F0", "B0", "F1", "B1", "F2", "B2", "F3", "B3"]),
    ],
)
def test_one_f_one_b_matches_hand_written_order(stage, expected):
    assert kinds(one_f_one_b(3, stage, 4)) == expected


def test_one_f_one_b_with_fewer_microbatches_than_stages():
    assert kinds(one_f_one_b(4, 0, 2)) == ["F0", "F1", "B0", "B1"]


@pytest.mark.parametrize("name", ["gpipe", "1f1b"])
@pytest.mark.parametrize("stages", [1, 2, 3, 4])
@pytest.mark.parametrize("micro", [1, 2, 3, 8])
def test_every_schedule_is_valid_and_deadlock_free(name, stages, micro):
    fn = get_schedule(name)
    schedules = [fn(stages, s, micro) for s in range(stages)]
    for actions in schedules:
        validate_schedule(actions, micro)
    simulate(schedules, [1.0] * stages, [1.0] * stages)


def test_bubble_ratio_matches_formula():
    s, m = 3, 4
    for fn in (gpipe, one_f_one_b):
        result = simulate([fn(s, i, m) for i in range(s)], [1.0] * s, [2.0] * s)
        assert result.total_time == pytest.approx((m + s - 1) * 3.0)
        assert result.bubble_ratio == pytest.approx((s - 1) / (m + s - 1))


def test_peak_in_flight_gpipe_is_m_and_1f1b_is_at_most_stage_count():
    s, m = 3, 8
    g = simulate([gpipe(s, i, m) for i in range(s)], [1.0] * s, [1.0] * s)
    o = simulate([one_f_one_b(s, i, m) for i in range(s)], [1.0] * s, [1.0] * s)
    assert g.peak_in_flight == [8, 8, 8]
    assert o.peak_in_flight == [3, 2, 1]


def test_simulate_detects_deadlock():
    # Stage 0 waits for B0 before sending F0 downstream: impossible.
    bad = [[Action(B, 0), Action(F, 0)], [Action(F, 0), Action(B, 0)]]
    with pytest.raises(ValueError, match="deadlock"):
        simulate(bad, [1.0, 1.0], [1.0, 1.0])


@pytest.mark.parametrize(
    "actions, message",
    [
        ([Action(B, 0), Action(F, 0)], "B before F"),
        ([Action(F, 0), Action(F, 0), Action(B, 0)], "duplicate F"),
        ([Action(F, 0)], "exactly once"),
        ([Action(F, 5), Action(B, 5)], "out of range"),
    ],
)
def test_validate_schedule_rejects_bad_lists(actions, message):
    with pytest.raises(ValueError, match=message):
        validate_schedule(actions, 1)


def test_bad_arguments_and_unknown_name():
    with pytest.raises(ValueError):
        gpipe(2, 2, 1)
    with pytest.raises(ValueError):
        one_f_one_b(2, 0, 0)
    with pytest.raises(ValueError, match="unknown schedule"):
        get_schedule("zero-bubble")
