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
