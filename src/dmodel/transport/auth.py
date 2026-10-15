"""Shared-token challenge/response run at the start of every connection.

The server sends a random nonce; the client answers HMAC-SHA256(token, nonce). The token itself
never crosses the network. This authenticates, it does not encrypt (use a VPN for that).
Messages before authentication may carry no payload, so a stranger cannot make us allocate.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import secrets

from .framing import Message
from .stream import read_message, write_message


class AuthError(ConnectionError):
    """The other side does not know the shared token."""


def compute_mac(token: bytes, nonce: str) -> str:
    return hmac.new(token, nonce.encode("ascii"), hashlib.sha256).hexdigest()


async def server_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: bytes, timeout: float
) -> None:
    nonce = secrets.token_hex(16)
    await write_message(writer, Message({"type": "challenge", "nonce": nonce}))
    reply = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    mac = reply.header.get("mac")
    # Compare bytes: compare_digest raises TypeError for non-ASCII str, which a stranger controls.
    if reply.header.get("type") != "auth" or not isinstance(mac, str) or not hmac.compare_digest(
        mac.encode("utf-8"), compute_mac(token, nonce).encode("ascii")
    ):
        await write_message(writer, Message({"type": "auth_failed"}))
        raise AuthError("peer sent a wrong token")
    await write_message(writer, Message({"type": "auth_ok"}))


async def client_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: bytes, timeout: float
) -> None:
    challenge = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    nonce = challenge.header.get("nonce")
    if challenge.header.get("type") != "challenge" or not isinstance(nonce, str):
        raise AuthError("server did not send a challenge")
    await write_message(writer, Message({"type": "auth", "mac": compute_mac(token, nonce)}))
    reply = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    if reply.header.get("type") != "auth_ok":
        raise AuthError("the other side rejected our token; all machines must use the same DMODEL_TOKEN")
