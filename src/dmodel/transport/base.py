"""The narrow interface every transport implements."""

from __future__ import annotations

from typing import Protocol

from .framing import Message
from .mailbox import Mailbox


def message_key(msg: Message) -> tuple:
    """Every routed message carries its mailbox key as ``header["key"]`` (a JSON list)."""
    key = msg.header.get("key")
    if not isinstance(key, list) or not key:
        raise ValueError("message header needs a non-empty 'key' list")
    return tuple(key)


class Transport(Protocol):
    @property
    def mailbox(self) -> Mailbox: ...

    def send(self, peer: str, msg: Message) -> None:
        """Queue msg for delivery to peer's mailbox. Must not block on the receiver.

        The message is serialised before send returns, so the caller may modify or reuse its
        tensors afterwards."""
        ...

    def close(self) -> None: ...
