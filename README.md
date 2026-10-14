# dmodel

Pipeline-parallel training for a few ordinary computers on the same LAN: a model is split into
consecutive blocks, each machine trains its own blocks, and activations/gradients flow between them.

Status: early development (in-process core engine). Design: `docs/superpowers/specs/`.

## Development

    python -m venv .venv
    .venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    .venv/Scripts/python -m pip install -e ".[dev]"
    .venv/Scripts/python -m pytest
