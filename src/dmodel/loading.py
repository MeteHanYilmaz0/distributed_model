"""Loading user code by "module:attribute" path, fingerprinting it, and runtime versions.

Model code is never sent over the network: every machine imports it from its own copy, and
the coordinator compares source hashes so mismatched copies are caught before training.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import sys
from pathlib import Path
from typing import Any

import torch

from . import __version__


def load_object(path: str) -> Any:
    """Import "package.module:attr" (attr may be dotted) and return the attribute."""
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"expected 'package.module:attribute', got {path!r}")
    try:
        obj = importlib.import_module(module_name)
    except ImportError as e:
        raise ValueError(f"cannot import {module_name!r} for {path!r}: {e}") from None
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise ValueError(f"{module_name!r} has no attribute {attr!r}") from None
    return obj


def _module_tree(module: Any) -> list[tuple[str, Path]]:
    """Every .py file of the top-level package that module belongs to (any of them can be
    imported by the model code), or the single file of a top-level module."""
    top = sys.modules[module.__name__.partition(".")[0]]
    roots = [Path(r) for r in getattr(top, "__path__", [])]
    if roots:
        return [
            (f.relative_to(root).as_posix(), f)
            for root in roots
            for f in root.rglob("*.py")
            if "__pycache__" not in f.parts
        ]
    source = inspect.getsourcefile(top)
    if source is None:
        raise ValueError(f"cannot find the source file of {top.__name__!r}")
    return [("<module>", Path(source))]


def _tree_hash(entries: list[tuple[str, Path]]) -> str:
    digest = hashlib.sha256()
    for rel, path in sorted(entries):
        digest.update(rel.encode("utf-8") + b"\x00")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\x00")
    return digest.hexdigest()


def source_hash(path: str) -> str:
    """SHA-256 over the sources of the package that "package.module:attr" lives in, with line
    endings normalised so Windows and Linux checkouts of the same code agree."""
    return _tree_hash(_module_tree(importlib.import_module(path.partition(":")[0])))


@functools.lru_cache(maxsize=1)
def _dmodel_fingerprint() -> str:
    return _tree_hash(_module_tree(sys.modules[__package__]))[:12]


def runtime_versions() -> dict[str, str]:
    """What must agree between machines for bitwise-compatible training and wire format."""
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__.split("+")[0],  # 2.14.1+cu126 and 2.14.1+cpu are compatible
        "dmodel": f"{__version__}+{_dmodel_fingerprint()}",  # two dev checkouts of 0.1.0 can differ
        "byteorder": sys.byteorder,
    }


def version_mismatch(expected: dict[str, str], actual: Any) -> str | None:
    """None if compatible, otherwise a human-readable description of the difference."""
    if not isinstance(actual, dict):
        return "worker sent no version information"
    diffs = [f"{k}: coordinator {expected[k]} vs worker {actual.get(k)}" for k in expected if actual.get(k) != expected[k]]
    return "; ".join(diffs) or None
