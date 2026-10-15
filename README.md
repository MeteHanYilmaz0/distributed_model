# dmodel

Pipeline-parallel training for a few ordinary computers on the same LAN: a model is split into
consecutive blocks, each machine trains its own blocks, and activations/gradients flow between them
over authenticated TCP. Results are bit-for-bit identical to single-process training with the same
micro-batches (CPU, fp32).

Status: core engine, networking and orchestration work; checkpoints and metrics/trace are next.
Design: `docs/superpowers/specs/`.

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

## Docker: three Linux workers on one computer

    export DMODEL_TOKEN=<shared secret>
    docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit --exit-code-from coordinator

Metrics are written to `runs/<name>-<time>/metrics.jsonl`.

## Your own model

Write a `ModelSpec` (an ordered list of blocks, see `examples/tiny_gpt/model.py`) and a data
function `batches(model_cfg, seed, global_batch)`, then point `model.spec` and `data.fn` of a run
configuration at them (`"mypackage.mymodule:attribute"`).

## Tests

    .venv/Scripts/python -m pytest
