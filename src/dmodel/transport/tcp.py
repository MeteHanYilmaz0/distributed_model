"""Data-plane transport over TCP: authenticated connections between workers.

Each transport listens for incoming connections (messages flowing *to* it) and opens one
outgoing connection per peer it sends to. Incoming messages go to the mailbox under their key.
"""

from __future__ import annotations

import asyncio

from .auth import MAX_PENDING_HANDSHAKES, AuthError, client_handshake, server_handshake
from .base import message_key
from .framing import DEFAULT_MAX_PAYLOAD_BYTES, FramingError, Message, encode
from .iothread import IOThread
from .mailbox import Mailbox
from .stream import read_message


class TcpTransport:
    def __init__(
        self,
        io: IOThread,
        token: bytes,
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        handshake_timeout: float = 10.0,
        max_pending_handshakes: int = MAX_PENDING_HANDSHAKES,
    ) -> None:
        self._io = io
        self._token = token
        self._max_payload = max_payload_bytes
        self._handshake_timeout = handshake_timeout
        self._mailbox = Mailbox()
        self._writers: dict[str, asyncio.StreamWriter] = {}
        self._server: asyncio.base_events.Server | None = None
        self._closed = False
        self._max_pending = max_pending_handshakes
        self._pending = 0

    @property
    def mailbox(self) -> Mailbox:
        return self._mailbox

    def listen(self, host: str, port: int) -> int:
        """Start accepting peers; returns the bound port (useful with port 0)."""
        return self._io.run(self._listen(host, port))

    async def _listen(self, host: str, port: int) -> int:
        self._server = await asyncio.start_server(self._handle_incoming, host, port)
        return self._server.sockets[0].getsockname()[1]

    async def _handle_incoming(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._pending >= self._max_pending:  # too many strangers at once: refuse, keep serving peers
            writer.close()
            return
        try:
            self._pending += 1
            try:
                await server_handshake(reader, writer, self._token, self._handshake_timeout)
            except Exception:  # noqa: BLE001 - before authentication anyone is a stranger: just drop them
                return
            finally:
                self._pending -= 1
            while True:
                msg = await read_message(reader, max_payload_bytes=self._max_payload)
                self._mailbox.put(message_key(msg), msg)
        except (asyncio.IncompleteReadError, ConnectionError, asyncio.TimeoutError, AuthError):
            pass  # peer closed, never authenticated, or went away: nothing to deliver
        except (FramingError, ValueError) as e:
            # An authenticated peer sent something we cannot route: fail loudly, not by timeout.
            self._mailbox.close(f"bad message from a peer: {e}")
        finally:
            writer.close()

    def connect(self, peer_id: str, host: str, port: int, timeout: float = 10.0) -> None:
        """Open and authenticate the connection used to send to peer_id."""
        self._io.run(self._connect(peer_id, host, port, timeout))

    async def _connect(self, peer_id: str, host: str, port: int, timeout: float) -> None:
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout)
        except (OSError, asyncio.TimeoutError) as e:
            raise ConnectionError(
                f"cannot reach peer {peer_id!r} at {host}:{port} ({e}); check the address and the firewall"
            ) from None
        await client_handshake(reader, writer, self._token, timeout)
        self._writers[peer_id] = writer

    def send(self, peer: str, msg: Message) -> None:
        """Serialise now (the caller may modify its tensors afterwards) and queue the bytes."""
        data = b"".join(encode(msg, max_payload_bytes=self._max_payload))
        writer = self._writers.get(peer)
        if writer is None:
            raise ValueError(f"not connected to peer {peer!r}")
        self._io.call_soon(self._write, peer, writer, data)

    def _write(self, peer: str, writer: asyncio.StreamWriter, data: bytes) -> None:
        if writer.is_closing():
            self._mailbox.close(f"connection to peer {peer!r} is closed")
            return
        writer.write(data)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._mailbox.close("transport closed")
        try:
            self._io.run(self._close(), timeout=5)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass

    async def _close(self) -> None:
        for writer in self._writers.values():
            writer.close()
        if self._server is not None:
            self._server.close()
