"""Shared-token mutual challenge/response run at the start of every connection.

Both sides send a random nonce and each proves it knows the token with an HMAC over the other
side's nonce. The two directions use different labels, so one side's answer cannot be reflected
back as the other's. The token itself never crosses the network. This authenticates, it does not
encrypt (use a VPN for that). Messages before authentication may carry no payload.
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


def compute_mac(token: bytes, role: str, nonce: str) -> str:
    """HMAC-SHA256 proving knowledge of token; role is "client" or "server"."""
    return hmac.new(token, f"dmodel-{role}:{nonce}".encode("utf-8"), hashlib.sha256).hexdigest()


def _matches(mac: object, token: bytes, role: str, nonce: str) -> bool:
    # Compare bytes: compare_digest raises TypeError for non-ASCII str, which a stranger controls.
    return isinstance(mac, str) and hmac.compare_digest(
        mac.encode("utf-8"), compute_mac(token, role, nonce).encode("ascii")
    )


async def server_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: bytes, timeout: float
) -> None:
    nonce = secrets.token_hex(16)
    await write_message(writer, Message({"type": "challenge", "nonce": nonce}))
    reply = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    client_nonce = reply.header.get("nonce")
    if (
        reply.header.get("type") != "auth"
        or not isinstance(client_nonce, str)
        or not _matches(reply.header.get("mac"), token, "client", nonce)
    ):
        await write_message(writer, Message({"type": "auth_failed"}))
        raise AuthError("peer sent a wrong token")
    await write_message(writer, Message({"type": "auth_ok", "mac": compute_mac(token, "server", client_nonce)}))


async def client_handshake(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: bytes, timeout: float
) -> None:
    challenge = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    nonce = challenge.header.get("nonce")
    if challenge.header.get("type") != "challenge" or not isinstance(nonce, str):
        raise AuthError("server did not send a challenge")
    client_nonce = secrets.token_hex(16)
    await write_message(
        writer, Message({"type": "auth", "mac": compute_mac(token, "client", nonce), "nonce": client_nonce})
    )
    reply = await asyncio.wait_for(read_message(reader, max_payload_bytes=0), timeout)
    if reply.header.get("type") != "auth_ok":
        raise AuthError("the other side rejected our token; all machines must use the same DMODEL_TOKEN")
    if not _matches(reply.header.get("mac"), token, "server", client_nonce):
        raise AuthError("the other side could not prove it knows the token; is this the right address?")
