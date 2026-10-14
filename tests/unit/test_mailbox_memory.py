import threading
import time

import pytest
import torch

from dmodel.transport import (
    Mailbox,
    MailboxClosed,
    MailboxTimeout,
    MemoryHub,
    Message,
    message_key,
)


def test_mailbox_get_waits_for_put_from_another_thread():
    box = Mailbox()
    msg = Message({"key": ["a"]})
    threading.Timer(0.05, box.put, args=(("a",), msg)).start()
    assert box.get(("a",), timeout=2) is msg


def test_mailbox_returns_messages_by_key_regardless_of_arrival_order():
    box = Mailbox()
    box.put(("act", 0, 1), Message({"n": 1}))
    box.put(("act", 0, 0), Message({"n": 0}))
    assert box.get(("act", 0, 0), timeout=1).header == {"n": 0}
    assert box.get(("act", 0, 1), timeout=1).header == {"n": 1}


def test_mailbox_timeout_close_and_duplicates():
    box = Mailbox()
    start = time.monotonic()
    with pytest.raises(MailboxTimeout):
        box.get(("x",), timeout=0.05)
    assert time.monotonic() - start < 1
    box.put(("y",), Message({}))
    with pytest.raises(ValueError, match="duplicate"):
        box.put(("y",), Message({}))
    box.close("bye")
    assert box.get(("y",), timeout=0.1) is not None  # already-delivered messages are still returned
    with pytest.raises(MailboxClosed, match="bye"):
        box.get(("z",), timeout=5)


def test_close_wakes_a_waiting_getter():
    box = Mailbox()
    threading.Timer(0.05, box.close, args=("stopped",)).start()
    start = time.monotonic()
    with pytest.raises(MailboxClosed, match="stopped"):
        box.get(("never",), timeout=10)
    assert time.monotonic() - start < 2


def test_message_key_requires_a_non_empty_list():
    assert message_key(Message({"key": ["grad", 3, 1]})) == ("grad", 3, 1)
    for header in ({}, {"key": []}, {"key": "act"}):
        with pytest.raises(ValueError, match="key"):
            message_key(Message(header))


def test_memory_transport_routes_by_key_through_the_wire_format():
    hub = MemoryHub()
    a, b = hub.transport("a"), hub.transport("b")
    sent = torch.ones(2)
    a.send("b", Message({"key": ["act", 1, 2], "is_tuple": False}, tensors=[sent]))
    got = b.mailbox.get(("act", 1, 2), timeout=1)
    assert torch.equal(got.tensors[0], sent)
    assert got.tensors[0].data_ptr() != sent.data_ptr()  # went through encode/decode, not shared
    with pytest.raises(ValueError, match="unknown peer"):
        a.send("c", Message({"key": ["x"]}))
    with pytest.raises(ValueError, match="key"):
        a.send("b", Message({"no": "key"}))
    with pytest.raises(ValueError, match="already exists"):
        hub.transport("a")


def test_hub_close_all_closes_every_mailbox():
    hub = MemoryHub()
    a, b = hub.transport("a"), hub.transport("b")
    hub.close_all("shutdown")
    for t in (a, b):
        with pytest.raises(MailboxClosed, match="shutdown"):
            t.mailbox.get(("k",), timeout=1)
