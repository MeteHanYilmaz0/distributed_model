"""A background thread running an asyncio event loop for all network IO of a process.

Compute stays in the calling thread as plain synchronous PyTorch; network traffic proceeds in
parallel because heavy PyTorch ops release the GIL.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


class IOThread:
    def __init__(self, name: str = "dmodel-io") -> None:
        self.loop = asyncio.new_event_loop()
        self._stop_requested = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        while True:
            try:
                self.loop.run_forever()
                return
            except asyncio.InvalidStateError:
                # CPython's Windows proactor can complete an IO operation whose future was just
                # cancelled and then fail inside the loop. The loop itself is intact: keep serving.
                if self._stop_requested:
                    return

    def submit(self, coro: Coroutine[Any, Any, T]) -> concurrent.futures.Future[T]:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def run(self, coro: Coroutine[Any, Any, T], timeout: float | None = None) -> T:
        """Run coro on the IO loop and wait for its result from the calling thread."""
        return self.submit(coro).result(timeout)

    def call_soon(self, fn: Callable[..., Any], *args: Any) -> None:
        self.loop.call_soon_threadsafe(fn, *args)

    def stop(self) -> None:
        """Cancel every pending task, stop the loop and join the thread. Safe to call twice."""
        if self.loop.is_closed():
            return

        async def cancel_all() -> None:
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        try:
            self.run(cancel_all(), timeout=5)
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass
        self._stop_requested = True
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(5)
        if not self._thread.is_alive():
            self.loop.close()
