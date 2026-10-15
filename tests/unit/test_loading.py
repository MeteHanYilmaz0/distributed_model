import re

import pytest
import torch

from dmodel.loading import load_object, runtime_versions, source_hash, version_mismatch


def test_load_object_resolves_module_and_attribute():
    from examples.tiny_gpt.model import TinyGPTSpec

    assert load_object("examples.tiny_gpt.model:TinyGPTSpec") is TinyGPTSpec
    assert load_object("examples.tiny_gpt.model:TinyGPTSpec.num_blocks") is TinyGPTSpec.num_blocks


@pytest.mark.parametrize(
    "path, message",
    [
        ("examples.tiny_gpt.model", "expected"),
        ("examples.nope:spec", "cannot import"),
        ("examples.tiny_gpt.model:nope", "no attribute"),
    ],
)
def test_load_object_errors(path, message):
    with pytest.raises(ValueError, match=message):
        load_object(path)


def test_source_hash_ignores_line_endings(tmp_path, monkeypatch):
    (tmp_path / "lf_mod.py").write_bytes(b"x = 1\ny = 2\n")
    (tmp_path / "crlf_mod.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (tmp_path / "other_mod.py").write_bytes(b"x = 1\ny = 3\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert source_hash("lf_mod:x") == source_hash("crlf_mod:x")
    assert source_hash("lf_mod:x") != source_hash("other_mod:x")


def test_runtime_versions_strip_build_suffix():
    v = runtime_versions()
    assert set(v) == {"python", "torch", "dmodel", "byteorder"}
    assert "+" not in v["torch"] and torch.__version__.startswith(v["torch"])


def test_version_mismatch_describes_differences():
    mine = runtime_versions()
    assert version_mismatch(mine, dict(mine)) is None
    assert "torch: coordinator" in version_mismatch(mine, {**mine, "torch": "0.1"})
    assert version_mismatch(mine, None) == "worker sent no version information"


def _write_package(root, name, layers_source, eol=b"\n"):
    pkg = root / name
    pkg.mkdir()
    (pkg / "__init__.py").write_bytes(b"")
    (pkg / "model.py").write_bytes(b"from . import layers" + eol + b"x = layers.y" + eol)
    (pkg / "layers.py").write_bytes(layers_source.replace(b"\n", eol))


def test_source_hash_covers_every_module_of_the_package(tmp_path, monkeypatch):
    # A model split over several files must not train silently differently on two machines
    # just because a helper module differs.
    monkeypatch.syspath_prepend(str(tmp_path))
    _write_package(tmp_path, "pkg_same_a", b"y = 1\n")
    _write_package(tmp_path, "pkg_same_b", b"y = 1\n", eol=b"\r\n")
    _write_package(tmp_path, "pkg_other", b"y = 2\n")
    reference = source_hash("pkg_same_a.model:x")
    assert reference == source_hash("pkg_same_b.model:x")
    assert reference != source_hash("pkg_other.model:x")


def test_dmodel_version_carries_a_fingerprint_of_its_source():
    from dmodel import __version__

    assert re.fullmatch(re.escape(__version__) + r"\+[0-9a-f]{12}", runtime_versions()["dmodel"])
