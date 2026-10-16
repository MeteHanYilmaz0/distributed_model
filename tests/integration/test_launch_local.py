import dataclasses
import itertools
import time

import pytest

import dmodel.coordinator
from dmodel.config import ConfigError, parse_config
from dmodel.coordinator import CoordinatorError
from dmodel.launch import launch_local
from dmodel.verify import TrainResult, compare_training, train_reference
from examples.tiny_gpt.data import batches
from examples.tiny_gpt.model import spec as tiny_spec

MODEL = {"n_layers": 4, "d_model": 32, "n_heads": 4, "vocab": 64, "seq_len": 16}


def _cfg(tmp_path, steps=4, spec="examples.tiny_gpt.model:spec", model=MODEL, **training):
    return parse_config(
        {
            "run": {"name": "it", "steps": steps, "seed": 3, "output_dir": str(tmp_path)},
            "model": {"spec": spec, "config": model},
            "data": {"fn": "examples.tiny_gpt.data:batches"},
            "training": {"global_batch": 8, "micro_batches": 2, "lr": 0.003, "recv_timeout": 30, **training},
            "cluster": {"expected_workers": 3},
        }
    )


def _reference(cfg):
    t = cfg.training
    data = list(itertools.islice(batches(cfg.model.config, cfg.run.seed, t.global_batch), cfg.run.steps))
    return train_reference(
        tiny_spec(cfg.model.config),
        data,
        seed=cfg.run.seed,
        optimizer=t.optimizer,
        lr=t.lr,
        num_microbatches=t.micro_batches,
        max_grad_norm=t.max_grad_norm,
        weight_decay=t.weight_decay,
        lr_schedule=t.lr_schedule,
        warmup_steps=t.warmup_steps,
    )


def _quiet(_):
    pass


def test_three_worker_processes_match_the_reference_bit_for_bit(tmp_path):
    cfg = _cfg(tmp_path, schedule="1f1b")
    logs = []
    result = launch_local(cfg, threads=1, log=logs.append)
    assert any("dry run passed" in line for line in logs)  # and it left no trace: equal losses below
    assert result.losses == _reference(cfg).losses
    assert (result.run_dir / "metrics.jsonl").read_text().count("\n") == cfg.run.steps
    assert (result.run_dir / "plan.json").exists()


def test_ties_clipping_and_lr_schedule_across_processes(tmp_path):
    cfg = _cfg(
        tmp_path,
        model={**MODEL, "tie_embeddings": True},
        schedule="gpipe",
        optimizer="sgd",
        lr=0.5,
        max_grad_norm=0.05,
        lr_schedule="cosine",
        warmup_steps=1,
    )
    result = launch_local(cfg, threads=1, log=_quiet)
    ref = _reference(cfg)
    report = compare_training(TrainResult(ref.losses, {}, {}), TrainResult(result.losses, {}, {}), rtol=1e-5, atol=1e-6)
    assert report.passed, str(report)


def test_an_error_in_a_worker_stops_the_run_with_that_error(tmp_path):
    cfg = _cfg(tmp_path, spec="tests.integration.specs:exploding_spec")
    logs = []
    with pytest.raises(CoordinatorError, match="boom in loss"):
        launch_local(cfg, threads=1, log=logs.append)
    assert not any("did not exit" in line for line in logs)  # every worker stopped by itself


def test_a_killed_worker_stops_the_run_promptly(tmp_path):
    cfg = _cfg(tmp_path, steps=200, spec="tests.integration.specs:slow_spec")
    procs = []
    killed_at = []

    logs = []

    def log(line):
        logs.append(line)
        if line.startswith("step 2/") and not killed_at:
            procs[1].kill()
            killed_at.append(time.monotonic())

    with pytest.raises(CoordinatorError, match="local-1"):
        launch_local(cfg, threads=1, log=log, on_workers_started=procs.extend)
    assert time.monotonic() - killed_at[0] < 15
    assert not any("did not exit" in line for line in logs)  # the survivors stopped by themselves


def test_mismatched_model_code_is_reported_before_training(tmp_path, monkeypatch):
    real = dmodel.coordinator.source_hash
    monkeypatch.setattr(dmodel.coordinator, "source_hash", lambda path: "0" * 64 if "model" in path else real(path))
    with pytest.raises(CoordinatorError, match="differs from the coordinator's copy"):
        launch_local(_cfg(tmp_path), threads=1, log=_quiet)


def test_a_broken_run_configuration_fails_before_any_worker_starts(tmp_path):
    cfg = _cfg(tmp_path, spec="examples.tiny_gpt.modle:spec")  # typo in the module name
    started = []
    start = time.monotonic()
    with pytest.raises(CoordinatorError, match="cannot import"):
        launch_local(cfg, threads=1, log=_quiet, on_workers_started=started.append)
    assert started == []
    assert time.monotonic() - start < 10


def test_data_running_out_is_reported_plainly(tmp_path):
    cfg = _cfg(tmp_path)
    cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, fn="tests.integration.specs:two_batches"))
    with pytest.raises(CoordinatorError, match="data.fn produced only 2 batches but run.steps = 4"):
        launch_local(cfg, threads=1, log=_quiet)


@pytest.mark.parametrize("workers", [0, -1])
def test_launch_local_needs_at_least_one_worker(tmp_path, workers):
    with pytest.raises(ConfigError, match=">= 1"):
        launch_local(_cfg(tmp_path), workers=workers, log=_quiet)


def test_running_out_of_memory_is_reported_by_the_dry_run(tmp_path):
    cfg = _cfg(tmp_path, spec="tests.integration.specs:oom_spec")
    with pytest.raises(CoordinatorError, match="ran out of memory during the dry run.*fewer micro-batches"):
        launch_local(cfg, threads=1, log=_quiet)


def test_long_steps_do_not_look_like_a_dead_worker(tmp_path):
    # Heartbeats come from the IO thread, so a stage busy computing for longer than the
    # heartbeat timeout still counts as alive.
    cfg = _cfg(tmp_path, steps=2, spec="tests.integration.specs:very_slow_spec")
    cfg = dataclasses.replace(cfg, cluster=dataclasses.replace(cfg.cluster, heartbeat_timeout=1.0))
    assert len(launch_local(cfg, threads=1, log=_quiet).losses) == 2


def _with_checkpoints(cfg, tmp_path, every):
    return dataclasses.replace(
        cfg, checkpoint=dataclasses.replace(cfg.checkpoint, every_steps=every, dir=str(tmp_path / "ckpt"))
    )


def test_resuming_continues_bit_for_bit_even_with_fewer_workers(tmp_path):
    cfg = _with_checkpoints(_cfg(tmp_path, steps=6), tmp_path, every=3)
    full = launch_local(cfg, threads=1, log=_quiet)
    assert [p.name for p in full.checkpoints] == ["step_000003", "step_000006"]
    same = launch_local(cfg, threads=1, log=_quiet, resume=full.checkpoints[0])
    assert same.first_step == 3 and same.losses == full.losses[3:]
    fewer = launch_local(cfg, workers=2, threads=1, log=_quiet, resume=full.checkpoints[0])  # new partition
    assert fewer.losses == full.losses[3:]


def test_a_run_killed_mid_training_resumes_from_its_last_checkpoint(tmp_path):
    cfg = _with_checkpoints(_cfg(tmp_path, steps=8, spec="tests.integration.specs:slow_spec"), tmp_path, every=2)
    procs, killed = [], []

    def log(line):
        if line.startswith("step 5/") and not killed:
            procs[1].kill()
            killed.append(True)

    with pytest.raises(CoordinatorError, match="local-1"):
        launch_local(cfg, threads=1, log=log, on_workers_started=procs.extend)
    latest = max(p.parent for p in (tmp_path / "ckpt").glob("*/step_*/manifest.json"))
    assert latest.name == "step_000004"
    resumed = launch_local(cfg, threads=1, log=_quiet, resume=latest)
    assert resumed.losses == _reference(cfg).losses[4:]


def test_resume_refuses_incomplete_or_finished_checkpoints(tmp_path):
    cfg = _with_checkpoints(_cfg(tmp_path, steps=2), tmp_path, every=2)
    started = []
    with pytest.raises(CoordinatorError, match="not a complete checkpoint"):
        launch_local(cfg, log=_quiet, resume=tmp_path / "nothing", on_workers_started=started.append)
    done = launch_local(cfg, threads=1, log=_quiet)
    with pytest.raises(CoordinatorError, match="already completed 2 steps"):
        launch_local(cfg, log=_quiet, resume=done.checkpoints[-1], on_workers_started=started.append)
    assert started == []  # both refused before any worker started
