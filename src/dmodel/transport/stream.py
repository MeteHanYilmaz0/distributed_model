"""Reading and writing framed messages on asyncio streams."""

from __future__ import annotations

import asyncio

from .framing import DEFAULT_MAX_PAYLOAD_BYTES, MAX_HEADER_BYTES, PREFIX, Message, decode_body, decode_prefix, encode


async def read_message(
    reader: asyncio.StreamReader,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    max_header_bytes: int = MAX_HEADER_BYTES,
) -> Message:
    """Read one message. Raises asyncio.IncompleteReadError at end of stream and FramingError
    on malformed bytes; the size limits are checked before the header and payload are read."""
    prefix = await reader.readexactly(PREFIX.size)
    msg_type, header_len, payload_len = decode_prefix(
        prefix, max_payload_bytes=max_payload_bytes, max_header_bytes=max_header_bytes
    )
    header = await reader.readexactly(header_len)
    payload = await reader.readexactly(payload_len) if payload_len else b""
    return decode_body(msg_type, header, payload)


async def write_message(writer: asyncio.StreamWriter, msg: Message) -> None:
    writer.writelines(encode(msg))
    await writer.drain()
