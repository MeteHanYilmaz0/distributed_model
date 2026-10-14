"""Thread-safe mailbox: received messages wait here under a key until someone asks for them."""

from __future__ import annotations

import threading

from .framing import Message


class MailboxTimeout(TimeoutError):
    pass


class MailboxClosed(RuntimeError):
    pass


class Mailbox:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._items: dict[tuple, Message] = {}
        self._closed_reason: str | None = None

    def put(self, key: tuple, msg: Message) -> None:
        with self._cond:
            if key in self._items:
                raise ValueError(f"duplicate message for key {key}")
            self._items[key] = msg
            self._cond.notify_all()

    def get(self, key: tuple, timeout: float) -> Message:
        with self._cond:
            self._cond.wait_for(lambda: key in self._items or self._closed_reason is not None, timeout=timeout)
            if key in self._items:
                return self._items.pop(key)
            if self._closed_reason is not None:
                raise MailboxClosed(self._closed_reason)
            raise MailboxTimeout(f"no message for {key} within {timeout} s")

    def close(self, reason: str) -> None:
        with self._cond:
            if self._closed_reason is None:
                self._closed_reason = reason
            self._cond.notify_all()
