import asyncio
import contextlib
import socket

import pytest
import torch

from dmodel.transport import IOThread, MailboxClosed, Message, MsgType, TcpTransport
from dmodel.transport.auth import client_handshake
from dmodel.transport.framing import PREFIX
from dmodel.transport.stream import read_message, write_message


@pytest.fixture
def io():
    thread = IOThread()
    yield thread
    thread.stop()


def _pair(io, token_a=b"secret", token_b=b"secret"):
    a, b = TcpTransport(io, token_a), TcpTransport(io, token_b)
    port = b.listen("127.0.0.1", 0)
    return a, b, port


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_tensors_travel_between_two_transports(io):
    a, b, port = _pair(io)
    a.connect("b", "127.0.0.1", port)
    x = torch.randn(3, 4)
    a.send("b", Message({"key": ["act", 0, 0], "is_tuple": False}, tensors=[x], aux=[torch.arange(4)]))
    got = b.mailbox.get(("act", 0, 0), timeout=5)
    assert torch.equal(got.tensors[0], x) and torch.equal(got.aux[0], torch.arange(4))
    a.close()
    b.close()


def test_send_snapshots_tensors_so_the_caller_may_modify_them(io):
    a, b, port = _pair(io)
    a.connect("b", "127.0.0.1", port)
    x = torch.zeros(1000)
    a.send("b", Message({"key": ["k"]}, tensors=[x]))
    x.add_(1)
    assert torch.equal(b.mailbox.get(("k",), timeout=5).tensors[0], torch.zeros(1000))


def test_large_tensor_crosses_intact(io):
    a, b, port = _pair(io)
    a.connect("b", "127.0.0.1", port)
    x = torch.randn(8 * 1024 * 1024)  # 32 MiB
    a.send("b", Message({"key": ["big"]}, tensors=[x]))
    assert torch.equal(b.mailbox.get(("big",), timeout=30).tensors[0], x)


def test_wrong_token_is_rejected(io):
    a, b, port = _pair(io, token_a=b"wrong", token_b=b"right")
    with pytest.raises(ConnectionError, match="token"):
        a.connect("b", "127.0.0.1", port)


def test_unreachable_peer_error_names_the_address(io):
    a = TcpTransport(io, b"t")
    port = _free_port()
    with pytest.raises(ConnectionError, match=f"127.0.0.1:{port}.*firewall"):
        a.connect("b", "127.0.0.1", port, timeout=2)


def test_send_to_unknown_peer_is_an_error(io):
    a = TcpTransport(io, b"t")
    with pytest.raises(ValueError, match="not connected"):
        a.send("nobody", Message({"key": ["k"]}))


def test_corrupt_bytes_from_an_authenticated_peer_close_the_mailbox(io):
    b = TcpTransport(io, b"secret")
    port = b.listen("127.0.0.1", 0)

    async def send_garbage():
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        await client_handshake(reader, writer, b"secret", 5)
        writer.write(b"XXXX" + b"\0" * 14)
        await writer.drain()
        writer.close()

    io.run(send_garbage(), timeout=10)
    with pytest.raises(MailboxClosed, match="bad message"):
        b.mailbox.get(("k",), timeout=5)


def _raw_connect(io, port):
    async def connect():
        return await asyncio.open_connection("127.0.0.1", port)

    return io.run(connect(), timeout=5)


def test_unauthenticated_garbage_does_not_close_the_mailbox(io):
    # A port scanner or a browser hitting a worker's data port must not kill the training run.
    a, b, port = _pair(io)
    reader, writer = _raw_connect(io, port)

    async def probe():
        await read_message(reader, max_payload_bytes=0)  # the challenge
        writer.write(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
        await writer.drain()
        with contextlib.suppress(ConnectionError, asyncio.IncompleteReadError):
            await reader.read()  # wait until the server drops us
        writer.close()

    io.run(probe(), timeout=10)
    a.connect("b", "127.0.0.1", port)
    a.send("b", Message({"key": ["k"]}, tensors=[torch.ones(1)]))
    assert torch.equal(b.mailbox.get(("k",), timeout=5).tensors[0], torch.ones(1))


def test_a_non_ascii_mac_is_rejected_like_any_wrong_token(io):
    _, b, port = _pair(io)
    reader, writer = _raw_connect(io, port)

    async def bad_auth():
        await read_message(reader, max_payload_bytes=0)
        await write_message(writer, Message({"type": "auth", "mac": "\u00e9" * 64, "nonce": "00"}))
        return (await read_message(reader, max_payload_bytes=0)).header

    assert io.run(bad_auth(), timeout=10)["type"] == "auth_failed"


def test_client_rejects_a_server_that_does_not_know_the_token(io):
    # A worker must not obey whoever answers at the coordinator address: the server has to prove
    # it knows the token too, or the worker could be told to import and run arbitrary code.
    async def impostor(reader, writer):
        await write_message(writer, Message({"type": "challenge", "nonce": "ab" * 16}))
        await read_message(reader, max_payload_bytes=0)
        await write_message(writer, Message({"type": "auth_ok"}))

    async def start():
        return await asyncio.start_server(impostor, "127.0.0.1", 0)

    server = io.run(start(), timeout=5)
    port = server.sockets[0].getsockname()[1]
    a = TcpTransport(io, b"secret")
    with pytest.raises(ConnectionError, match="token"):
        a.connect("fake", "127.0.0.1", port)
    server.close()


def test_an_oversized_pre_auth_header_is_dropped_without_waiting_for_it(io):
    # Before authentication a stranger may not make us wait for (or allocate) a large header.
    a, b, port = _pair(io)
    reader, writer = _raw_connect(io, port)

    async def oversized():
        await read_message(reader, max_payload_bytes=0)
        writer.write(PREFIX.pack(b"DMDL", 1, int(MsgType.CONTROL), 100_000, 0))
        await writer.drain()
        return await asyncio.wait_for(reader.read(), 3)  # b"" once the server hangs up

    assert io.run(oversized(), timeout=10) == b""
    a.connect("b", "127.0.0.1", port)
    a.send("b", Message({"key": ["k"]}))
    assert b.mailbox.get(("k",), timeout=5).header == {"key": ["k"]}


def test_too_many_pending_handshakes_are_refused(io):
    b = TcpTransport(io, b"secret", max_pending_handshakes=2)
    port = b.listen("127.0.0.1", 0)
    silent = [_raw_connect(io, port) for _ in range(2)]  # hold both slots without answering

    async def third():
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        data = await asyncio.wait_for(reader.read(), 3)
        writer.close()
        return data

    assert io.run(third(), timeout=10) == b""
    for _, w in silent:
        w.close()
