import asyncio
import socket

import pytest

from dmodel.config import parse_config
from dmodel.control import ControlClient
from dmodel.coordinator import Coordinator, CoordinatorError, make_run_dir
from dmodel.loading import runtime_versions
from dmodel.transport import AuthError, IOThread, Message
from dmodel.transport.auth import client_handshake, server_handshake
from dmodel.transport.stream import read_message, write_message


def _cfg(expected=2, heartbeat_timeout=10.0, **partition):
    data = {
        "run": {"name": "t", "steps": 1},
        "model": {"spec": "examples.tiny_gpt.model:spec"},
        "data": {"fn": "examples.tiny_gpt.data:batches"},
        "training": {"global_batch": 4, "micro_batches": 2, "lr": 0.01},
        "cluster": {"expected_workers": expected, "heartbeat_timeout": heartbeat_timeout},
    }
    if partition:
        data["partition"] = partition
    return parse_config(data)


async def _register(port, token, name, versions=None, host="127.0.0.1"):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    await client_handshake(reader, writer, token, 5)
    header = {
        "type": "register",
        "name": name,
        "data_addr": [host, 1],
        "device": "cpu",
        "versions": versions or runtime_versions(),
    }
    await write_message(writer, Message(header))
    reply = await read_message(reader, max_payload_bytes=0)
    return reply.header, writer


def test_registration_rules():
    async def scenario():
        logs = []
        coordinator = Coordinator(_cfg(expected=2), b"tok", host="127.0.0.1", port=0, log=logs.append)
        port = await coordinator.start()
        connected = []  # keep registered connections open, as live workers would
        with pytest.raises(AuthError):
            await _register(port, b"wrong", "x")
        ok, w = await _register(port, b"tok", "a")
        connected.append(w)
        assert ok["type"] == "welcome"
        dup, _ = await _register(port, b"tok", "a")
        assert dup["type"] == "reject" and "already registered" in dup["reason"]
        old, _ = await _register(port, b"tok", "b", versions={**runtime_versions(), "torch": "0.0.1"})
        assert old["type"] == "reject" and "incompatible versions" in old["reason"]
        ok2, w = await _register(port, b"tok", "b")
        connected.append(w)
        assert ok2["type"] == "welcome"
        full, _ = await _register(port, b"tok", "c")
        assert full["type"] == "reject" and "already has its 2 workers" in full["reason"]
        assert any("wrong token" in line for line in logs)
        await coordinator.close()

    asyncio.run(scenario())


def test_worker_order_rejects_unknown_names():
    async def scenario():
        coordinator = Coordinator(
            _cfg(expected=2, worker_order=["a", "b"]), b"tok", host="127.0.0.1", port=0, log=lambda _: None
        )
        port = await coordinator.start()
        reply, _ = await _register(port, b"tok", "z")
        assert reply["type"] == "reject" and "worker_order" in reply["reason"]
        await coordinator.close()

    asyncio.run(scenario())


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_worker_may_start_before_the_coordinator():
    io = IOThread()
    port = _free_port()

    async def late_server():
        await asyncio.sleep(1.0)

        async def handle(reader, writer):
            await server_handshake(reader, writer, b"tok", 5)
            await asyncio.sleep(5)

        return await asyncio.start_server(handle, "127.0.0.1", port)

    server_future = io.submit(late_server())
    client = ControlClient(io, b"tok")
    client.connect("127.0.0.1", port, timeout=10)
    assert client.local_host == "127.0.0.1"
    client.close()
    server_future.result(5).close()
    io.stop()


def test_unreachable_coordinator_gives_up_with_a_clear_error():
    io = IOThread()
    client = ControlClient(io, b"tok")
    with pytest.raises(ConnectionError, match="cannot reach the coordinator"):
        client.connect("127.0.0.1", _free_port(), timeout=1.5)
    io.stop()


def test_a_worker_that_leaves_before_the_run_frees_its_name_and_slot():
    async def scenario():
        logs = []
        coordinator = Coordinator(_cfg(expected=2), b"tok", host="127.0.0.1", port=0, log=logs.append)
        port = await coordinator.start()
        first, writer = await _register(port, b"tok", "pc-1")
        assert first["type"] == "welcome"
        writer.close()  # e.g. the user pressed Ctrl-C and restarts the worker
        for _ in range(50):
            again, _ = await _register(port, b"tok", "pc-1")
            if again["type"] == "welcome":
                break
            await asyncio.sleep(0.05)
        assert again["type"] == "welcome", again
        assert any("left before the run started" in line for line in logs)
        await coordinator.close()

    asyncio.run(scenario())


def test_mixing_loopback_and_lan_data_addresses_is_rejected_before_training():
    # A worker on the coordinator's machine that connected via 127.0.0.1 would advertise an address
    # the other machines cannot reach; say so up front instead of timing out mid-step.
    async def scenario():
        coordinator = Coordinator(_cfg(expected=2), b"tok", host="127.0.0.1", port=0, log=lambda _: None)
        port = await coordinator.start()
        connected = []
        for name, host in (("local", "127.0.0.1"), ("remote", "10.0.0.5")):
            reply, writer = await _register(port, b"tok", name, host=host)
            assert reply["type"] == "welcome"
            connected.append(writer)
        with pytest.raises(CoordinatorError, match="loopback.*--advertise"):
            await asyncio.wait_for(coordinator.run(), 10)
        await coordinator.close()

    asyncio.run(scenario())


def test_too_many_pending_connections_to_the_coordinator_are_refused():
    async def scenario():
        coordinator = Coordinator(
            _cfg(expected=1), b"tok", host="127.0.0.1", port=0, log=lambda _: None, max_pending_handshakes=1
        )
        port = await coordinator.start()
        r1, w1 = await asyncio.open_connection("127.0.0.1", port)  # holds the only slot, never answers
        await read_message(r1, max_payload_bytes=0)
        r2, w2 = await asyncio.open_connection("127.0.0.1", port)
        assert await asyncio.wait_for(r2.read(), 3) == b""
        w1.close()
        w2.close()
        await coordinator.close()

    asyncio.run(scenario())


def test_run_directories_never_collide(tmp_path):
    first = make_run_dir(tmp_path, "run")
    second = make_run_dir(tmp_path, "run")  # same name, same second
    assert first != second and first.is_dir() and second.is_dir()


def test_a_worker_that_falls_silent_during_the_run_stops_it():
    # A machine that loses power sends no TCP FIN; only the missing heartbeats reveal it.
    async def scenario():
        coordinator = Coordinator(_cfg(expected=1, heartbeat_timeout=1.0), b"tok", host="127.0.0.1", port=0,
                                  log=lambda _: None)
        port = await coordinator.start()
        reply, writer = await _register(port, b"tok", "mute")  # registers, then never speaks again
        assert reply["type"] == "welcome" and reply["heartbeat_interval"] == 0.25
        with pytest.raises(CoordinatorError, match="mute stopped responding"):
            await asyncio.wait_for(coordinator.run(), 10)
        writer.close()
        await coordinator.close()

    asyncio.run(scenario())


def test_a_worker_that_falls_silent_before_the_run_frees_its_slot():
    async def scenario():
        logs = []
        coordinator = Coordinator(_cfg(expected=2, heartbeat_timeout=0.5), b"tok", host="127.0.0.1", port=0,
                                  log=logs.append)
        port = await coordinator.start()
        _, writer = await _register(port, b"tok", "pc-1")
        await asyncio.sleep(1.5)
        again, writer2 = await _register(port, b"tok", "pc-1")
        assert again["type"] == "welcome", again
        assert any("pc-1 stopped responding before the run started" in line for line in logs)
        writer.close()
        writer2.close()
        await coordinator.close()

    asyncio.run(scenario())
