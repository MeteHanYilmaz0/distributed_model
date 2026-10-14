import gc

import pytest
import torch

from dmodel.transport.framing import (
    PREFIX,
    FramingError,
    Message,
    MsgType,
    decode,
    decode_prefix,
    encode,
)


def roundtrip(msg, **kw):
    return decode(b"".join(encode(msg, **kw)), **kw)


@pytest.mark.parametrize(
    "tensor",
    [
        torch.randn(3, 4),
        torch.randn(2, 3, dtype=torch.float64),
        torch.randn(5).to(torch.bfloat16),
        torch.randn(5).half(),
        torch.randint(0, 100, (4, 2)),
        torch.randint(0, 100, (3,), dtype=torch.int32),
        torch.tensor([True, False, True]),
        torch.tensor(2.5),
        torch.empty(0, 7),
        torch.randn(4, 6)[:, ::2],  # non-contiguous
    ],
)
def test_tensor_roundtrip_preserves_dtype_shape_and_values(tensor):
    out = roundtrip(Message({"key": ["act", 0, 0]}, tensors=[tensor], aux=[torch.arange(3)]))
    assert out.header == {"key": ["act", 0, 0]}
    assert out.tensors[0].dtype == tensor.dtype
    assert out.tensors[0].shape == tensor.shape
    assert torch.equal(out.tensors[0], tensor)
    assert torch.equal(out.aux[0], torch.arange(3))


def test_decoded_tensors_survive_after_buffer_is_dropped():
    data = b"".join(encode(Message({"key": ["k"]}, tensors=[torch.arange(1000.0)])))
    out = decode(data)
    del data
    gc.collect()
    assert torch.equal(out.tensors[0], torch.arange(1000.0))


def test_decoded_tensors_are_writable_and_independent():
    src = torch.zeros(3)
    out = roundtrip(Message({"key": ["k"]}, tensors=[src]))
    out.tensors[0].add_(1)
    assert torch.equal(src, torch.zeros(3))


def test_control_message_has_no_payload():
    parts = encode(Message({"type": "hello", "n": 1}))
    msg_type, header_len, payload_len = decode_prefix(bytes(parts[0]))
    assert msg_type is MsgType.CONTROL and payload_len == 0
    assert roundtrip(Message({"type": "hello", "n": 1})).header == {"type": "hello", "n": 1}


def _corrupt(data: bytes, **fields) -> bytes:
    magic, version, mtype, hlen, plen = PREFIX.unpack(data[: PREFIX.size])
    values = {"magic": magic, "version": version, "mtype": mtype, "hlen": hlen, "plen": plen, **fields}
    packed = PREFIX.pack(values["magic"], values["version"], values["mtype"], values["hlen"], values["plen"])
    return packed + data[PREFIX.size :]


def test_rejects_corrupt_prefixes():
    good = b"".join(encode(Message({"key": ["k"]}, tensors=[torch.ones(2)])))
    with pytest.raises(FramingError, match="magic"):
        decode(_corrupt(good, magic=b"XXXX"))
    with pytest.raises(FramingError, match="version"):
        decode(_corrupt(good, version=9))
    with pytest.raises(FramingError, match="message type"):
        decode(_corrupt(good, mtype=7))
    with pytest.raises(FramingError, match="length"):
        decode(good[:-1])
    with pytest.raises(FramingError, match="exceeds limit"):
        decode(good, max_payload_bytes=4)
    with pytest.raises(FramingError, match="header too large"):
        decode_prefix(PREFIX.pack(b"DMDL", 1, 1, 2 * 1024 * 1024, 0))


def _raw(header: bytes, payload: bytes = b"", mtype=MsgType.TENSOR) -> bytes:
    return PREFIX.pack(b"DMDL", 1, int(mtype), len(header), len(payload)) + header + payload


def test_rejects_bad_headers_and_metadata():
    with pytest.raises(FramingError, match="JSON"):
        decode(_raw(b"{not json", mtype=MsgType.CONTROL))
    with pytest.raises(FramingError, match="object"):
        decode(_raw(b"[1,2]", mtype=MsgType.CONTROL))
    with pytest.raises(FramingError, match="not allowed"):
        decode(_raw(b'{"tensors":[{"dtype":"complex64","shape":[1],"nbytes":8}]}', b"\x00" * 8))
    with pytest.raises(FramingError, match="nbytes"):
        decode(_raw(b'{"tensors":[{"dtype":"float32","shape":[2],"nbytes":4}]}', b"\x00" * 4))
    with pytest.raises(FramingError, match="non-negative"):
        decode(_raw(b'{"tensors":[{"dtype":"float32","shape":[-1],"nbytes":0}]}'))
    with pytest.raises(FramingError, match="shorter"):
        decode(_raw(b'{"tensors":[{"dtype":"float32","shape":[2],"nbytes":8}]}', b"\x00" * 4))
    with pytest.raises(FramingError, match="longer"):
        decode(_raw(b'{"tensors":[{"dtype":"float32","shape":[1],"nbytes":4}]}', b"\x00" * 8))
    with pytest.raises(FramingError, match="no payload"):
        decode(PREFIX.pack(b"DMDL", 1, int(MsgType.CONTROL), 2, 1) + b"{}" + b"\x00")


def test_encode_rejects_reserved_keys_and_unsupported_dtypes():
    with pytest.raises(FramingError, match="reserved"):
        encode(Message({"tensors": 1}))
    with pytest.raises(FramingError, match="cannot be sent"):
        encode(Message({"key": ["k"]}, tensors=[torch.zeros(2, dtype=torch.complex64)]))


def test_prefix_is_18_bytes():
    assert PREFIX.size == 18


def _meta_msg(meta: bytes, payload: bytes = b"") -> bytes:
    return _raw(b'{"tensors":[' + meta + b"]}", payload)


@pytest.mark.parametrize(
    "data",
    [
        _meta_msg(b'{"dtype":"float32","shape":[0,9223372036854775808],"nbytes":0}'),
        _meta_msg(b'{"dtype":"float32","shape":[0,4611686018427387904,4611686018427387904],"nbytes":0}'),
        _meta_msg(b'{"dtype":"float32","shape":[true,2],"nbytes":8}', b"\x00" * 8),
        _meta_msg(b'{"dtype":"bool","shape":[],"nbytes":true}', b"\x00"),
        _meta_msg(b'{"dtype":"float32","shape":[' + b",".join([b"0"] * 100_000) + b'],"nbytes":0}'),
        _raw(b"[" * 100_000 + b"]" * 100_000, mtype=MsgType.CONTROL),
        _raw(b'{"n":' + b"1" * 5000 + b"}", mtype=MsgType.CONTROL),
    ],
    ids=["dim-2^63", "stride-overflow", "bool-dim", "bool-nbytes", "rank-100000", "deep-nesting", "huge-int"],
)
def test_hostile_input_raises_only_framing_error(data):
    # Phase B decodes bytes straight from the network: anything malformed must surface as
    # FramingError, the one exception a connection handler catches to drop the peer.
    with pytest.raises(FramingError):
        decode(data)
