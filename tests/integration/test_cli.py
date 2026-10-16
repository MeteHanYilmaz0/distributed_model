import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def _dmodel(*args, env=None, timeout=180):
    return subprocess.run(
        [sys.executable, "-m", "dmodel", *args], capture_output=True, text=True, env=env, timeout=timeout
    )


def test_help_lists_the_three_commands():
    result = _dmodel("--help")
    assert result.returncode == 0
    for command in ("coordinator", "worker", "launch-local"):
        assert command in result.stdout


def test_launch_local_trains_and_reports_the_final_loss(tmp_path):
    config = tmp_path / "run.toml"
    text = Path("examples/tiny_gpt/run.toml").read_text()
    text = text.replace("steps = 30", "steps = 3").replace('output_dir = "runs"', f'output_dir = "{tmp_path.as_posix()}"')
    config.write_text(text)
    result = _dmodel("launch-local", "--config", str(config), "--workers", "2", "--threads", "1")
    assert result.returncode == 0, result.stderr
    assert "step 3/3" in result.stdout and "final loss" in result.stdout


def test_worker_without_a_token_says_what_to_set():
    env = {k: v for k, v in os.environ.items() if k != "DMODEL_TOKEN"}
    result = _dmodel("worker", "--coordinator", "127.0.0.1:1", env=env)
    assert result.returncode == 1
    assert "DMODEL_TOKEN is not set" in result.stderr


def test_bad_config_is_reported_without_a_traceback(tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text('[run]\nname = "x"\nsteps = 1\nbogus = 1\n')
    result = _dmodel("launch-local", "--config", str(bad))
    assert result.returncode == 1
    assert "unknown keys" in result.stderr and "Traceback" not in result.stderr


# The installed `dmodel` command, unlike `python -m dmodel`, does not put the working directory
# on sys.path. Simulate that and check that user modules ("examples...:spec") still import.
_AS_CONSOLE_SCRIPT = (
    "import os, sys; cwd = os.getcwd(); "
    "sys.path[:] = [p for p in sys.path if os.path.abspath(p or '.') != cwd]; "
    "from dmodel.cli import main; raise SystemExit(main(sys.argv[1:]))"
)


def test_installed_command_imports_user_code_from_the_working_directory(tmp_path):
    config = tmp_path / "run.toml"
    text = Path("examples/tiny_gpt/run.toml").read_text()
    text = text.replace("steps = 30", "steps = 2").replace('output_dir = "runs"', f'output_dir = "{tmp_path.as_posix()}"')
    config.write_text(text)
    result = subprocess.run(
        [sys.executable, "-c", _AS_CONSOLE_SCRIPT, "launch-local", "--config", str(config), "--workers", "2", "--threads", "1"],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "final loss" in result.stdout


def test_a_port_in_use_is_reported_without_a_traceback():
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        env = {**os.environ, "DMODEL_TOKEN": "t"}
        result = _dmodel("worker", "--coordinator", "127.0.0.1:1", "--listen", f"127.0.0.1:{port}", env=env)
    assert result.returncode == 1
    assert "dmodel: error:" in result.stderr and "Traceback" not in result.stderr


def test_launch_local_resumes_from_a_checkpoint(tmp_path):
    base = Path("examples/tiny_gpt/run.toml").read_text().replace('output_dir = "runs"', f'output_dir = "{tmp_path.as_posix()}"')
    checkpoints = f'\n[checkpoint]\nevery_steps = 2\ndir = "{(tmp_path / "ckpt").as_posix()}"\n'
    first, longer = tmp_path / "first.toml", tmp_path / "longer.toml"
    first.write_text(base.replace("steps = 30", "steps = 2") + checkpoints)
    longer.write_text(base.replace("steps = 30", "steps = 4") + checkpoints)
    assert _dmodel("launch-local", "--config", str(first), "--workers", "2", "--threads", "1").returncode == 0
    (saved,) = (tmp_path / "ckpt").glob("*/step_000002")
    result = _dmodel("launch-local", "--config", str(longer), "--workers", "2", "--threads", "1", "--resume", str(saved))
    assert result.returncode == 0, result.stderr
    assert "resumed from" in result.stdout and "step 4/4" in result.stdout and "step 1/4" not in result.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_workers_train_without_cuda_context_warnings(tmp_path):
    config = tmp_path / "run.toml"
    text = Path("examples/tiny_gpt/run.toml").read_text()
    config.write_text(text.replace("steps = 30", "steps = 2").replace('output_dir = "runs"', f'output_dir = "{tmp_path.as_posix()}"'))
    result = _dmodel("launch-local", "--config", str(config), "--workers", "2", "--threads", "1", "--device", "cuda:0")
    assert result.returncode == 0, result.stderr
    assert "peaked at" in result.stdout  # the dry run measured CUDA memory
    assert "no current CUDA context" not in result.stderr
