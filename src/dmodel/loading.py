"""Loading user code by "module:attribute" path, fingerprinting it, and runtime versions.

Model code is never sent over the network: every machine imports it from its own copy, and
the coordinator compares source hashes so mismatched copies are caught before training.
"""

from __future__ import annotations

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


def source_hash(path: str) -> str:
    """SHA-256 of the source file of the module named in "package.module:attr", with line
    endings normalised so Windows and Linux checkouts of the same file agree."""
    module = importlib.import_module(path.partition(":")[0])
    source = inspect.getsourcefile(module)
    if source is None:
        raise ValueError(f"cannot find the source file of {module.__name__!r}")
    data = Path(source).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def runtime_versions() -> dict[str, str]:
    """What must agree between machines for bitwise-compatible training and wire format."""
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch.__version__.split("+")[0],  # 2.14.1+cu126 and 2.14.1+cpu are compatible
        "dmodel": __version__,
        "byteorder": sys.byteorder,
    }


def version_mismatch(expected: dict[str, str], actual: Any) -> str | None:
    """None if compatible, otherwise a human-readable description of the difference."""
    if not isinstance(actual, dict):
        return "worker sent no version information"
    diffs = [f"{k}: coordinator {expected[k]} vs worker {actual.get(k)}" for k in expected if actual.get(k) != expected[k]]
    return "; ".join(diffs) or None
