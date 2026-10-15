import asyncio
import threading
import time

from dmodel.transport import IOThread


def test_run_returns_results_and_stop_is_idempotent():
    io = IOThread()
    assert io.run(asyncio.sleep(0, result=7), timeout=5) == 7
    io.stop()
    io.stop()


def test_io_thread_survives_the_windows_proactor_invalid_state_race():
    # On Windows, CPython's proactor can complete an IO operation whose future was just cancelled
    # and raise InvalidStateError out of run_forever. The loop must keep serving afterwards.
    io = IOThread()
    original = io.loop._run_once
    raised = threading.Event()

    def flaky_run_once():
        if not raised.is_set():
            raised.set()
            raise asyncio.InvalidStateError("invalid state")
        original()

    io.call_soon(setattr, io.loop, "_run_once", flaky_run_once)
    assert raised.wait(5)
    time.sleep(0.1)
    assert io.run(asyncio.sleep(0, result=42), timeout=5) == 42
    io.stop()
