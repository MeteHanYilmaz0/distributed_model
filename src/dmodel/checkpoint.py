"""Block-wise checkpoints: a run saved with one partition plan can resume with another.

Per block i: block_<i>.safetensors (weights and buffers, by name) and block_<i>.optim.safetensors
(optimizer state, by parameter name). Per stage: stage_<s>.rng.safetensors (the CPU generator and,
on a CUDA stage, that one device's generator). The coordinator
writes manifest.json last; a directory without it is an incomplete checkpoint.
No pickle anywhere: safetensors files and JSON only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .stage import StageRuntime

CHECKPOINT_FORMAT = 1
MANIFEST = "manifest.json"


class CheckpointError(ValueError):
    """The checkpoint is incomplete, of another format, or does not fit the model."""


def block_file(index: int) -> str:
    return f"block_{index:04d}.safetensors"


def optim_file(index: int) -> str:
    return f"block_{index:04d}.optim.safetensors"


def rng_file(stage_id: int) -> str:
    return f"stage_{stage_id}.rng.safetensors"


def _cpu(t: torch.Tensor) -> torch.Tensor:
    # Clones also split tied tensors, which safetensors refuses to store as shared memory.
    return t.detach().to("cpu").clone().contiguous()


def save_stage(directory: str | Path, stage: StageRuntime, block_start: int) -> list[str]:
    """Write this stage's blocks, their optimizer state and the stage's RNG state.
    Returns the names of the files written."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for offset, block in enumerate(stage.blocks):
        index = block_start + offset
        save_file({k: _cpu(v) for k, v in block.state_dict().items()}, directory / block_file(index))
        optimizer_state = {}
        for name, param in block.named_parameters(remove_duplicate=False):
            for key, value in stage.optimizer.state.get(param, {}).items():
                optimizer_state[f"{name}::{key}"] = _cpu(value if torch.is_tensor(value) else torch.tensor(value))
        save_file(optimizer_state, directory / optim_file(index))
        files += [block_file(index), optim_file(index)]
    # Only the stage's own device: a CPU stage creates no CUDA context, and the machine that
    # resumes the run may have fewer GPUs.
    rng = {"cpu": torch.get_rng_state()}
    if stage.device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(stage.device)
    save_file(rng, directory / rng_file(stage.cfg.stage_id))
    files.append(rng_file(stage.cfg.stage_id))
    return files


def load_stage(directory: str | Path, stage: StageRuntime, block_start: int, *, restore_rng: bool) -> None:
    """Load weights, buffers and optimizer state for this stage's blocks, whatever plan saved
    them. restore_rng: also restore the RNG (only meaningful when the plan is unchanged)."""
    directory = Path(directory)
    for offset, block in enumerate(stage.blocks):
        index = block_start + offset
        if not (directory / block_file(index)).is_file() or not (directory / optim_file(index)).is_file():
            raise CheckpointError(
                f"{directory} has no files for block {index} ({block_file(index)}); this worker now owns that "
                "block, so put a copy of the whole checkpoint folder at the same path on every machine"
            )
        try:
            block.load_state_dict(load_file(directory / block_file(index), device=str(stage.device)))
        except RuntimeError as e:
            raise CheckpointError(f"block {index} does not match the checkpoint in {directory}: {e}") from None
        saved = load_file(directory / optim_file(index))
        for name, param in block.named_parameters(remove_duplicate=False):
            entries = {
                key.split("::", 1)[1]: value if key.endswith("::step") else value.to(param.device)
                for key, value in saved.items()
                if key.split("::", 1)[0] == name
            }
            if entries:
                stage.optimizer.state[param] = entries
    if restore_rng:
        rng = load_file(directory / rng_file(stage.cfg.stage_id))
        torch.set_rng_state(rng["cpu"])
        if "cuda" in rng and stage.device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], stage.device)


def write_manifest(directory: str | Path, manifest: dict[str, Any]) -> None:
    """Write manifest.json atomically; only then does the directory count as a checkpoint."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / (MANIFEST + ".tmp")
    tmp.write_text(json.dumps({"format": CHECKPOINT_FORMAT, **manifest}, indent=2), encoding="utf-8")
    os.replace(tmp, directory / MANIFEST)


def read_manifest(directory: str | Path) -> dict[str, Any]:
    path = Path(directory) / MANIFEST
    if not path.is_file():
        raise CheckpointError(f"{directory} is not a complete checkpoint (no {MANIFEST})")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path} has checkpoint format {manifest.get('format')!r}, expected {CHECKPOINT_FORMAT}")
    return manifest
