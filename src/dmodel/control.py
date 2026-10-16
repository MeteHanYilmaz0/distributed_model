"""Worker side of the control plane: one authenticated connection to the coordinator.

Control messages are small JSON headers with a "type":
  worker -> coordinator: register, ready, step_done, norm, error, heartbeat
  coordinator -> worker: welcome, reject, assign, step, norm_total, shutdown, abort
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import queue
from collections.abc import Callable
from typing import Any

from .transport import IOThread, MailboxClosed, Message
from .transport.auth import client_handshake
from .transport.stream import read_message, write_message


class ControlClient:
    def __init__(self, io: IOThread, token: bytes, *, timeout: float = 10.0) -> None:
        self._io = io
        self._token = token
        self._timeout = timeout
        self._inbox: queue.Queue[Message] = queue.Queue()
        self._norms: queue.Queue[Message] = queue.Queue()
        self._writer: asyncio.StreamWriter | None = None
        self._reader_task: asyncio.Task | None = None
        self._heartbeat: concurrent.futures.Future | None = None
        self._abort_callbacks: list[Callable[[str], None]] = []
        self.local_host: str | None = None
        self.abort_reason: str | None = None

    def on_abort(self, fn: Callable[[str], None]) -> None:
        """fn(reason) runs on the IO thread when the run is aborted or the coordinator is lost."""
        self._abort_callbacks.append(fn)

    def connect(self, host: str, port: int, timeout: float) -> None:
        """Connect, retrying until timeout so workers may start before the coordinator."""
        self._io.run(self._connect(host, port, timeout))

    async def _connect(self, host: str, port: int, timeout: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            try:
                remaining = max(0.1, deadline - loop.time())
                reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), remaining)
                break
            except (OSError, asyncio.TimeoutError) as e:
                if loop.time() >= deadline:
                    raise ConnectionError(
                        f"cannot reach the coordinator at {host}:{port} within {timeout:.0f} s ({e})"
                    ) from None
                await asyncio.sleep(0.5)
        await client_handshake(reader, writer, self._token, self._timeout)
        self._writer = writer
        self.local_host = writer.get_extra_info("sockname")[0]
        self._reader_task = loop.create_task(self._read_loop(reader))

    async def _read_loop(self, reader: asyncio.StreamReader) -> None:
        try:
            while True:
                msg = await read_message(reader, max_payload_bytes=0)
                kind = msg.header.get("type")
                if kind == "abort":
                    self._abort(str(msg.header.get("reason", "aborted by the coordinator")))
                elif kind == "norm_total":
                    self._norms.put(msg)
                else:
                    self._inbox.put(msg)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - end of stream, reset or garbage all mean the same here
            self._abort("lost the connection to the coordinator")

    def _abort(self, reason: str) -> None:
        if self.abort_reason is None:
            self.abort_reason = reason
            for fn in self._abort_callbacks:
                fn(reason)
        msg = Message({"type": "abort", "reason": self.abort_reason})
        self._inbox.put(msg)
        self._norms.put(msg)

    def send(self, header: dict[str, Any]) -> None:
        """Send one control message and wait until it is handed to the socket."""
        if self._writer is None:
            raise ConnectionError("not connected to the coordinator")
        self._io.run(write_message(self._writer, Message(header)), timeout=self._timeout)

    def start_heartbeat(self, interval: float) -> None:
        """Send a heartbeat every `interval` seconds from the IO thread, so a stage busy computing
        still counts as alive while a vanished machine is noticed by the coordinator."""

        async def beat() -> None:
            try:
                while True:
                    await asyncio.sleep(interval)
                    await write_message(self._writer, Message({"type": "heartbeat"}))
            except (ConnectionError, RuntimeError):
                pass  # the coordinator is gone; the reader loop reports it

        self._heartbeat = self._io.submit(beat())

    def recv(self, timeout: float | None = None) -> Message:
        try:
            return self._inbox.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no message from the coordinator within {timeout} s") from None

    def reduce_norm(self, step: int, value: float, timeout: float) -> float:
        """Contribute this stage's squared gradient norm; returns the sum over all stages."""
        self.send({"type": "norm", "step": step, "value": value})
        try:
            msg = self._norms.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no gradient-norm total for step {step} within {timeout} s") from None
        if msg.header.get("type") == "abort":
            raise MailboxClosed(str(msg.header.get("reason")))
        if msg.header.get("step") != step:
            raise RuntimeError(f"gradient-norm total for step {msg.header.get('step')}, expected {step}")
        return float(msg.header["total"])

    def close(self) -> None:
        if self._heartbeat is not None:
            self._heartbeat.cancel()

        async def _close() -> None:
            if self._reader_task is not None:
                self._reader_task.cancel()
            if self._writer is not None:
                self._writer.close()

        try:
            self._io.run(_close(), timeout=5)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass
