"""In-process transport for tests: same interface and same wire format as TCP, no sockets."""

from __future__ import annotations

import threading

from .base import message_key
from .framing import Message, decode, encode
from .mailbox import Mailbox


class MemoryHub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mailboxes: dict[str, Mailbox] = {}

    def transport(self, peer_id: str) -> MemoryTransport:
        with self._lock:
            if peer_id in self._mailboxes:
                raise ValueError(f"peer {peer_id!r} already exists")
            self._mailboxes[peer_id] = Mailbox()
        return MemoryTransport(self, peer_id)

    def mailbox_of(self, peer_id: str) -> Mailbox:
        with self._lock:
            try:
                return self._mailboxes[peer_id]
            except KeyError:
                raise ValueError(f"unknown peer {peer_id!r}") from None

    def close_all(self, reason: str) -> None:
        with self._lock:
            boxes = list(self._mailboxes.values())
        for box in boxes:
            box.close(reason)


class MemoryTransport:
    def __init__(self, hub: MemoryHub, peer_id: str) -> None:
        self._hub = hub
        self.peer_id = peer_id

    @property
    def mailbox(self) -> Mailbox:
        return self._hub.mailbox_of(self.peer_id)

    def send(self, peer: str, msg: Message) -> None:
        # Round-trip through the wire format so tests exercise the same serialisation as TCP.
        decoded = decode(b"".join(encode(msg)))
        self._hub.mailbox_of(peer).put(message_key(decoded), decoded)

    def close(self) -> None:
        self.mailbox.close(f"transport {self.peer_id!r} closed")
