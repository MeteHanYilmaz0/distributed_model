"""Wire format shared by the control and data planes. Never uses pickle.

    prefix:  magic "DMDL" | version u8 | type u8 | header_len u32 LE | payload_len u64 LE
    header:  UTF-8 JSON object
    payload: raw bytes of the message tensors (then aux tensors), back to back
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import torch

MAGIC = b"DMDL"
VERSION = 1
PREFIX = struct.Struct("<4sBBIQ")
MAX_HEADER_BYTES = 1024 * 1024
DEFAULT_MAX_PAYLOAD_BYTES = 2 * 1024**3
MAX_RANK = 64
MAX_SHAPE_SPAN = 2**62  # product of max(dim, 1): keeps torch's size and stride arithmetic in int64

ALLOWED_DTYPES: dict[str, torch.dtype] = {
    "float64": torch.float64,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
_DTYPE_NAMES = {v: k for k, v in ALLOWED_DTYPES.items()}
_RESERVED_KEYS = ("tensors", "aux")


class MsgType(IntEnum):
    CONTROL = 1
    TENSOR = 2


class FramingError(ValueError):
    """The bytes are not a valid message."""


@dataclass
class Message:
    header: dict[str, Any]
    tensors: list[torch.Tensor] = field(default_factory=list)
    aux: list[torch.Tensor] = field(default_factory=list)

    @property
    def msg_type(self) -> MsgType:
        return MsgType.TENSOR if (self.tensors or self.aux) else MsgType.CONTROL


def _tensor_meta_and_bytes(t: torch.Tensor) -> tuple[dict[str, Any], memoryview]:
    if t.dtype not in _DTYPE_NAMES:
        raise FramingError(f"dtype {t.dtype} cannot be sent")
    cpu = t.detach().to("cpu").contiguous()
    raw = memoryview(cpu.reshape(-1).view(torch.uint8).numpy())
    meta = {"dtype": _DTYPE_NAMES[cpu.dtype], "shape": list(cpu.shape), "nbytes": raw.nbytes}
    return meta, raw


def encode(msg: Message, *, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> list[bytes | memoryview]:
    """Return the message as a list of buffers, ready for ``writer.writelines``."""
    for key in _RESERVED_KEYS:
        if key in msg.header:
            raise FramingError(f"header key {key!r} is reserved")
    header = dict(msg.header)
    chunks: list[memoryview] = []
    if msg.msg_type is MsgType.TENSOR:
        for key, group in (("tensors", msg.tensors), ("aux", msg.aux)):
            metas = []
            for t in group:
                meta, raw = _tensor_meta_and_bytes(t)
                metas.append(meta)
                chunks.append(raw)
            header[key] = metas
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise FramingError("header too large")
    payload_len = sum(c.nbytes for c in chunks)
    if payload_len > max_payload_bytes:
        raise FramingError(f"payload of {payload_len} bytes exceeds limit {max_payload_bytes}")
    prefix = PREFIX.pack(MAGIC, VERSION, int(msg.msg_type), len(header_bytes), payload_len)
    return [prefix, header_bytes, *chunks]


def decode_prefix(
    data: bytes, *, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES, max_header_bytes: int = MAX_HEADER_BYTES
) -> tuple[MsgType, int, int]:
    """Validate the fixed-size prefix; return (type, header_len, payload_len)."""
    if len(data) != PREFIX.size:
        raise FramingError(f"prefix must be {PREFIX.size} bytes")
    magic, version, type_code, header_len, payload_len = PREFIX.unpack(data)
    if magic != MAGIC:
        raise FramingError("bad magic")
    if version != VERSION:
        raise FramingError(f"unsupported version {version}")
    try:
        msg_type = MsgType(type_code)
    except ValueError:
        raise FramingError(f"unknown message type {type_code}") from None
    if header_len > max_header_bytes:
        raise FramingError("header too large")
    if payload_len > max_payload_bytes:
        raise FramingError(f"payload of {payload_len} bytes exceeds limit {max_payload_bytes}")
    if msg_type is MsgType.CONTROL and payload_len:
        raise FramingError("control messages carry no payload")
    return msg_type, header_len, payload_len


def _parse_meta(meta: Any) -> tuple[torch.dtype, list[int], int]:
    if not isinstance(meta, dict):
        raise FramingError("tensor metadata must be an object")
    dtype = ALLOWED_DTYPES.get(meta.get("dtype"))
    if dtype is None:
        raise FramingError(f"dtype {meta.get('dtype')!r} is not allowed")
    shape = meta.get("shape")
    # type(d) is int: JSON true/false would pass isinstance(d, int) as a bool.
    if not isinstance(shape, list) or not all(type(d) is int and d >= 0 for d in shape):
        raise FramingError("shape must be a list of non-negative integers")
    if len(shape) > MAX_RANK:
        raise FramingError(f"tensor rank {len(shape)} exceeds {MAX_RANK}")
    numel = 1
    span = 1
    for d in shape:
        numel *= d
        span *= max(d, 1)
        if span > MAX_SHAPE_SPAN:
            raise FramingError("shape too large")
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    if type(meta.get("nbytes")) is not int or meta["nbytes"] != nbytes:
        raise FramingError("nbytes does not match dtype and shape")
    return dtype, shape, nbytes


def decode_body(msg_type: MsgType, header_bytes: bytes, payload: bytes | bytearray | memoryview) -> Message:
    try:
        header = json.loads(bytes(header_bytes).decode("utf-8"))
    # ValueError covers JSONDecodeError and over-long integers; RecursionError covers deep nesting.
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise FramingError(f"header is not valid JSON: {e}") from None
    if not isinstance(header, dict):
        raise FramingError("header must be a JSON object")
    groups: dict[str, list[torch.Tensor]] = {"tensors": [], "aux": []}
    if msg_type is MsgType.TENSOR:
        buffer = bytearray(payload)  # writable copy owned by the decoded tensors
        offset = 0
        for key in _RESERVED_KEYS:
            metas = header.pop(key, [])
            if not isinstance(metas, list):
                raise FramingError(f"{key!r} must be a list")
            for meta in metas:
                dtype, shape, nbytes = _parse_meta(meta)
                if offset + nbytes > len(buffer):
                    raise FramingError("payload shorter than declared tensors")
                if nbytes == 0:  # torch.frombuffer rejects empty buffers
                    t = torch.empty(shape, dtype=dtype)
                else:
                    count = nbytes // torch.empty((), dtype=dtype).element_size()
                    t = torch.frombuffer(buffer, dtype=dtype, count=count, offset=offset).reshape(shape)
                groups[key].append(t)
                offset += nbytes
        if offset != len(buffer):
            raise FramingError("payload longer than declared tensors")
    elif len(payload):
        raise FramingError("control messages carry no payload")
    return Message(header=header, tensors=groups["tensors"], aux=groups["aux"])


def decode(data: bytes | bytearray | memoryview, *, max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> Message:
    """Decode one complete message held in a single buffer."""
    view = memoryview(data)
    if len(view) < PREFIX.size:
        raise FramingError("message shorter than prefix")
    msg_type, header_len, payload_len = decode_prefix(bytes(view[: PREFIX.size]), max_payload_bytes=max_payload_bytes)
    body = view[PREFIX.size :]
    if len(body) != header_len + payload_len:
        raise FramingError("message length does not match prefix")
    return decode_body(msg_type, body[:header_len], body[header_len:])
