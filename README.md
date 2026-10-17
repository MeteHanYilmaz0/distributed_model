# dmodel

Pipeline-parallel training for a few ordinary computers on the same LAN: a model is split into
consecutive blocks, each machine trains its own blocks, and activations/gradients flow between them
over authenticated TCP. On the same platform and thread count, results are bit-for-bit identical to
single-process training with the same micro-batches (CPU, fp32).

Status: core engine, networking, orchestration, checkpoints and failure detection work; detailed
metrics/trace are next. Design: `docs/superpowers/specs/`.

## Install

    python -m venv .venv
    .venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    .venv/Scripts/python -m pip install -e ".[dev]"

(On Linux use `.venv/bin/...`; pick the PyTorch index that matches your GPU, or `/whl/cpu`.)

## One computer

    .venv/Scripts/dmodel launch-local --config examples/tiny_gpt/run.toml

Starts the coordinator and 3 worker processes that talk over 127.0.0.1, exactly as on a LAN.

## Several computers on a LAN

Every machine needs the same code (e.g. the same git commit) and the same secret token:

    export DMODEL_TOKEN=<shared secret>

On the coordinator machine:

    dmodel coordinator --config examples/tiny_gpt/run.toml --bind 0.0.0.0:29500

On each worker machine (unique names; allow the ports through the firewall):

    dmodel worker --coordinator <coordinator-ip>:29500 --name pc-1 --listen 0.0.0.0:29501

The token lets the coordinator tell workers which code to import: treat it like a password.
Before training, a dry run with learning rate 0 surfaces out-of-memory errors; workers send
heartbeats, so a machine that vanishes stops the run within `cluster.heartbeat_timeout` seconds.

## Docker: three Linux workers on one computer

    export DMODEL_TOKEN=<shared secret>
    docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit --exit-code-from coordinator

Metrics are written to `runs/<name>-<time>/metrics.jsonl`.

## Checkpoints and resuming

Add to the run configuration:

    [checkpoint]
    every_steps = 50        # and after the last step
    dir = "checkpoints"

Each worker writes its own blocks to `<dir>/<run>/step_<N>/` on its own disk; the coordinator
writes `manifest.json` last. On the same machines a run resumes directly: every worker gets back
the blocks it saved. To resume on other machines or with a different number of workers, first
merge every machine's copy of the folder and put the merged folder at the same path on each one:

    dmodel launch-local --config run.toml --resume checkpoints/<run>/step_000050
    dmodel coordinator --config run.toml --resume checkpoints/<run>/step_000050

## Your own model

Write a `ModelSpec` (an ordered list of blocks, see `examples/tiny_gpt/model.py`) and a data
function `batches(model_cfg, seed, global_batch)`, then point `model.spec` and `data.fn` of a run
configuration at them (`"mypackage.mymodule:attribute"`).

## Tests

    .venv/Scripts/python -m pytest
