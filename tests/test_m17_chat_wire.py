# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Milestone 17, phase B: the cortex's chat wire (brain_vpa.cortex.chat).

Seeded tests with controls.

* Images: a frame's colour and depth as PNGs that a decoder written here reads back pixel for
  pixel (control: a changed byte fails its CRC).
* Endpoints: loopback by default; another host only with ``allow_remote`` and https; every
  server-specific value is a setting; the key travels by the name of its variable and never
  appears in a report.
* One request shape whatever the endpoint's settings: the same messages, the same image parts.
* The HTTP backend against the fake server: streamed and plain replies; token counts reported or
  counted; HTTP errors, malformed replies and a stream cut short are ``ChatError``; a deadline
  ends a call waiting for its first token (control: a later deadline gets the reply); a
  cancellation from another thread ends it during the prompt's processing and mid-stream, and the
  server sees the client hang up (control: without it the reply comes).
* The scripted double on a virtual clock: seconds of latency take no wall time; seeded latencies;
  each fault; the deadline's boundary to the microsecond; a cancellation at a virtual instant.
"""

from __future__ import annotations

import base64
import json
import struct
import threading
import time
import zlib
from typing import Any

import numpy as np
import pytest
from conftest import rng_for

from brain_vpa.cortex.chat import (
    CallControl,
    ChatCompletionsBackend,
    ChatEndpoint,
    ChatError,
    ChatMessage,
    ImagePart,
    ScriptedChatBackend,
    ScriptedTurn,
    TextPart,
    VirtualClock,
    WallClock,
    encode_png,
    frame_images,
    is_loopback_host,
    wire_message,
)
from brain_vpa.cortex.fake_server import FakeChatServer, FakeReply
from brain_vpa.cortex.planner import PlanCancelled, PlanError, PlanTimeout

PLAN = '{"milestones": [{"description": "go", "subgoal": {"forward_m": 3.0, "left_m": 0.0, "up_m": 0.0}}]}'


def decode_png(data: bytes) -> np.ndarray:
    """A PNG of filter type 0, 8-bit grey or RGB, read back (independent of the encoder)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, header = 8, b"", None
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])
        if zlib.crc32(tag + body) & 0xFFFFFFFF != crc:
            raise ValueError(f"bad CRC in {tag!r}")
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat += body
        pos += 12 + length
    assert header is not None
    width, height, depth, colour, compression, filtering, interlace = header
    assert (depth, compression, filtering, interlace) == (8, 0, 0, 0) and colour in (0, 2)
    channels = 3 if colour == 2 else 1
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(
        height, 1 + width * channels
    )
    assert (rows[:, 0] == 0).all()  # filter type 0 on every row
    pixels = rows[:, 1:].reshape(height, width, channels)
    return pixels[:, :, 0] if channels == 1 else pixels


def _frame(seed: int = 1) -> np.ndarray:
    return rng_for(17, seed).random((1, 4, 128, 160), dtype=np.float32)


def _messages(views: np.ndarray | None = None) -> list[ChatMessage]:
    frame = _frame() if views is None else views
    return [
        ChatMessage.system("You are the planning cortex."),
        ChatMessage.user("Frame 40, the newest:", *frame_images(frame, label="frame 40")),
    ]


# ===========================================================================
# 1. Images and messages
# ===========================================================================
def test_a_png_reads_back_pixel_for_pixel() -> None:
    rng = rng_for(17, 10)
    rgb = rng.integers(0, 256, (128, 160, 3), dtype=np.uint8)
    grey = rng.integers(0, 256, (7, 5), dtype=np.uint8)
    for image in (rgb, grey, np.zeros((1, 1), dtype=np.uint8)):
        data = encode_png(image)
        assert np.array_equal(decode_png(data), image)
        assert encode_png(image) == data  # deterministic
    # Control: one changed byte of the image data fails its CRC.
    data = bytearray(encode_png(rgb))
    data[60] ^= 0xFF
    with pytest.raises(ValueError, match="bad CRC"):
        decode_png(bytes(data))
    for bad in (rgb.astype(np.float32), rgb[:, :, :2], np.zeros((0, 4), dtype=np.uint8)):
        with pytest.raises(ValueError):
            encode_png(bad)


def test_a_frame_becomes_its_colour_and_its_depth() -> None:
    frame = _frame()
    frame[0, :, 0, 0] = (np.nan, 2.0, -1.0, np.inf)  # out of range values are clipped
    colour, depth = frame_images(frame, label="frame 7")
    assert (colour.label, depth.label) == ("frame 7 colour", "frame 7 depth")
    rgb = decode_png(colour.png)
    assert rgb.shape == (128, 160, 3) and rgb.dtype == np.uint8
    expected = np.clip(
        np.rint(np.nan_to_num(np.moveaxis(frame[0, :3], 0, 2), nan=0.0) * 255), 0, 255
    )
    assert np.array_equal(rgb, expected.astype(np.uint8))
    assert tuple(rgb[0, 0]) == (0, 255, 0) and decode_png(depth.png)[0, 0] == 255
    assert np.array_equal(
        decode_png(depth.png)[1:, 1:], np.rint(frame[0, 3, 1:, 1:] * 255).astype(np.uint8)
    )
    assert len(frame_images(frame, depth=False)) == 1
    assert len(frame_images(frame[:, :3])) == 1  # no depth channel
    with pytest.raises(ValueError):
        frame_images(frame[0])
    with pytest.raises(ValueError):
        frame_images(frame, view=1)


def test_messages_carry_images_in_user_messages_only() -> None:
    image = ImagePart(encode_png(np.zeros((2, 2), dtype=np.uint8)), label="frame 1 depth")
    user = ChatMessage.user("look:", image, TextPart(" there"))
    assert user.text == "look: there" and user.images == (image,)
    wire = wire_message(user)
    assert wire["role"] == "user" and [p["type"] for p in wire["content"]] == [
        "text",
        "image_url",
        "text",
    ]
    url = wire["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == image.png
    assert wire_message(ChatMessage.system("rules")) == {"role": "system", "content": "rules"}
    assert wire_message(ChatMessage.user("a", "b")) == {"role": "user", "content": "ab"}
    for role in ("system", "assistant"):
        with pytest.raises(ValueError, match="text only"):
            ChatMessage(role, (image,))
    with pytest.raises(ValueError, match="role"):
        ChatMessage("tool", (TextPart("x"),))
    with pytest.raises(ValueError):
        ChatMessage("user", ())
    with pytest.raises(ValueError, match="PNG"):
        ImagePart(b"GIF89a")


# ===========================================================================
# 2. Endpoints
# ===========================================================================
def test_the_endpoint_is_loopback_unless_it_opts_in(monkeypatch: pytest.MonkeyPatch) -> None:
    default = ChatEndpoint(model="gemma-4-e4b")
    assert default.url == "http://127.0.0.1:8080/v1/chat/completions" and not default.remote
    for host in ("localhost", "127.0.0.1", "127.9.9.9", "[::1]"):
        assert (
            is_loopback_host(host.strip("[]"))
            and not ChatEndpoint(model="m", base_url=f"http://{host}:11434").remote
        )
    for host in ("10.0.0.2", "192.168.1.20", "example.com", "0.0.0.0"):
        assert not is_loopback_host(host)
        with pytest.raises(ValueError, match="not a loopback address"):
            ChatEndpoint(model="m", base_url=f"https://{host}")
    with pytest.raises(ValueError, match="https"):
        ChatEndpoint(model="m", base_url="http://example.com", allow_remote=True)
    remote = ChatEndpoint(
        model="gemma-4-31b",
        base_url="https://api.example.com/openai",
        allow_remote=True,
        api_key_env="BRAIN_VPA_TEST_KEY",
    )
    assert remote.remote and remote.url == "https://api.example.com/openai/v1/chat/completions"
    monkeypatch.setenv("BRAIN_VPA_TEST_KEY", "sk-secret-123")
    assert remote.api_key() == "sk-secret-123"
    described = json.dumps(remote.describe())
    assert "sk-secret-123" not in described and "BRAIN_VPA_TEST_KEY" in described
    monkeypatch.delenv("BRAIN_VPA_TEST_KEY")
    with pytest.raises(ChatError, match="not set"):
        remote.api_key()
    assert default.api_key() is None


@pytest.mark.parametrize(
    "settings",
    [
        {"model": ""},
        {"model": "m", "base_url": "ftp://127.0.0.1"},
        {"model": "m", "base_url": "http://127.0.0.1:8080?x=1"},
        {"model": "m", "base_url": "http://user:pw@127.0.0.1"},
        {"model": "m", "base_url": "http://127.0.0.1:99999"},
        {"model": "m", "path": "v1/chat/completions"},
        {"model": "m", "token_limit_field": "n_predict"},
        {"model": "m", "temperature": -0.1},
        {"model": "m", "extra_body": {"messages": []}},
        {"model": "m", "extra_body": {"max_completion_tokens": 9}},
        {"model": "m", "extra_body": {"x": float("nan")}},
        {"model": "m", "extra_body": {"x": object()}},
        {"model": "m", "api_key_env": "not a name"},
        {"model": "m", "read_timeout_s": 0.0},
    ],
)
def test_a_malformed_endpoint_cannot_be_built(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ChatEndpoint(**settings)


def test_an_endpoint_from_a_configuration_refuses_unknown_settings() -> None:
    endpoint = ChatEndpoint.from_mapping(
        {"model": "gemma4:e4b", "base_url": "http://localhost:11434", "stream": False}
    )
    assert endpoint.model == "gemma4:e4b" and not endpoint.stream
    with pytest.raises(ValueError, match="unknown endpoint settings"):
        ChatEndpoint.from_mapping({"model": "m", "mmproj": "/models/mmproj.gguf"})


def test_one_request_shape_whatever_the_endpoints_settings() -> None:
    """The body differs between endpoints only in what their settings name: the model, the
    token field's name, streaming, the temperature and the extra fields."""
    messages = _messages()
    endpoints = [
        ChatEndpoint(model="gemma-4-e4b"),  # llama-server
        ChatEndpoint(model="gemma4:e4b", base_url="http://localhost:11434", stream=False),  # Ollama
        ChatEndpoint(
            model="google/gemma-4-E4B-it",
            base_url="http://127.0.0.1:8000",
            token_limit_field="max_completion_tokens",
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        ),  # vLLM
        ChatEndpoint(model="m", temperature=None),
    ]
    bodies = [ChatCompletionsBackend(e).body(messages, 384) for e in endpoints]
    for endpoint, body in zip(endpoints, bodies, strict=True):
        expected = {"model", "messages", "stream", endpoint.token_limit_field, *endpoint.extra_body}
        if endpoint.temperature is not None:
            expected.add("temperature")
        assert set(body) == expected
        assert body[endpoint.token_limit_field] == 384 and body["stream"] is endpoint.stream
        assert body["messages"] == bodies[0]["messages"]  # the same messages, byte for byte
    content = bodies[0]["messages"][1]["content"]
    assert [p["type"] for p in content] == ["text", "image_url", "image_url"]
    assert bodies[2]["chat_template_kwargs"] == {"enable_thinking": False}
    with pytest.raises(ValueError, match="max_tokens"):
        ChatCompletionsBackend(endpoints[0]).body(messages, 0)


# ===========================================================================
# 3. The HTTP backend against the fake server
# ===========================================================================
def _backend(server: FakeChatServer, **settings: Any) -> ChatCompletionsBackend:
    return ChatCompletionsBackend(
        ChatEndpoint(model="gemma-4-e4b", base_url=server.base_url, **settings)
    )


def test_streamed_and_plain_replies_carry_the_same_text_and_counts() -> None:
    replies = [FakeReply(text=PLAN), FakeReply(text=PLAN), FakeReply(text=PLAN, usage=False)]
    with FakeChatServer(replies) as server:
        streamed = _backend(server).chat(_messages(), max_tokens=256, control=CallControl())
        plain = _backend(server, stream=False).chat(
            _messages(), max_tokens=256, control=CallControl()
        )
        counted = _backend(server).chat(_messages(), max_tokens=256, control=CallControl())
        sent = server.requests
    assert streamed.text == plain.text == counted.text == PLAN
    chunks = -(-len(PLAN) // 4)
    assert (streamed.completion_tokens, streamed.prompt_tokens, streamed.tokens_reported) == (
        chunks,
        100,
        True,
    )
    assert (plain.completion_tokens, plain.tokens_reported, plain.finish_reason) == (
        chunks,
        True,
        "stop",
    )
    assert (counted.completion_tokens, counted.tokens_reported) == (chunks, False)  # one per chunk
    assert (
        streamed.first_token_us is not None and streamed.elapsed_us >= streamed.first_token_us >= 0
    )
    assert [r.body["stream"] for r in sent] == [True, False, True]
    assert all(r.path == "/v1/chat/completions" for r in sent)
    assert "authorization" not in sent[0].headers  # no key without api_key_env
    assert sent[0].headers["content-type"] == "application/json"


def test_a_key_travels_as_a_bearer_header(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN_VPA_TEST_KEY", "sk-local-1")
    with FakeChatServer([PLAN]) as server:
        _backend(server, api_key_env="BRAIN_VPA_TEST_KEY").chat(
            _messages(), max_tokens=64, control=CallControl()
        )
        assert server.requests[0].headers["authorization"] == "Bearer sk-local-1"


@pytest.mark.parametrize(
    ("reply", "settings", "match"),
    [
        (FakeReply(status=500), {}, "HTTP 500"),
        (FakeReply(status=429), {"stream": False}, "HTTP 429"),
        (FakeReply(text="x", done=False), {}, "without \\[DONE\\]"),
        (FakeReply(text=PLAN), {"path": "/v2/chat"}, "HTTP 404"),
    ],
)
def test_a_failed_call_is_a_chat_error(
    reply: FakeReply, settings: dict[str, Any], match: str
) -> None:
    with FakeChatServer([reply]) as server, pytest.raises(ChatError, match=match):
        _backend(server, **settings).chat(_messages(), max_tokens=64, control=CallControl())


def test_a_truncated_reply_says_so_and_a_closed_port_fails_at_once() -> None:
    with FakeChatServer([FakeReply(text=PLAN[:20], finish_reason="length")]) as server:
        reply = _backend(server).chat(_messages(), max_tokens=5, control=CallControl())
        port = server.base_url.rsplit(":", 1)[1]
    assert reply.finish_reason == "length" and reply.text == PLAN[:20]
    started = time.monotonic()
    with pytest.raises(ChatError, match="failed"):
        ChatCompletionsBackend(ChatEndpoint(model="m", base_url=f"http://127.0.0.1:{port}")).chat(
            _messages(), max_tokens=5, control=CallControl()
        )
    assert time.monotonic() - started < 2.0  # the server is gone: refused, not a timeout


def test_a_deadline_ends_a_call_that_waits_for_its_first_token() -> None:
    """The server takes 1.5 s over the prompt. With 0.3 s left the call ends at its deadline;
    control: with 3 s left the reply comes."""
    clock = WallClock()
    slow = FakeReply(text=PLAN, first_token_s=1.5)
    with FakeChatServer([slow]) as server:
        started = time.monotonic()
        with pytest.raises(PlanTimeout):
            _backend(server).chat(
                _messages(), max_tokens=64, control=CallControl(clock.now_us() + 300_000)
            )
        took = time.monotonic() - started
        assert 0.25 <= took < 1.2
        reply = _backend(server).chat(
            _messages(), max_tokens=64, control=CallControl(clock.now_us() + 3_000_000)
        )
        assert reply.text == PLAN and reply.elapsed_us >= 1_400_000
        with pytest.raises(PlanTimeout):  # a deadline already past: no request is sent
            _backend(server).chat(
                _messages(), max_tokens=64, control=CallControl(clock.now_us() - 1)
            )
        assert len(server.requests) == 2


def test_a_cancellation_ends_a_call_while_the_server_reads_the_prompt() -> None:
    """Cancelled from another thread 0.2 s into a 2 s prefill: the call ends at once with
    PlanCancelled and the server sees the client hang up. Control: the same call without the
    cancellation returns the reply after the prefill."""
    with FakeChatServer([FakeReply(text=PLAN, first_token_s=2.0)]) as server:
        control = CallControl()
        threading.Timer(0.2, control.cancel).start()
        started = time.monotonic()
        with pytest.raises(PlanCancelled):
            _backend(server).chat(_messages(), max_tokens=64, control=control)
        assert time.monotonic() - started < 1.0
        deadline = time.monotonic() + 4.0
        while server.disconnects < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert server.disconnects == 1
        started = time.monotonic()
        reply = _backend(server).chat(_messages(), max_tokens=64, control=CallControl())
        assert reply.text == PLAN and time.monotonic() - started >= 1.9
        assert server.disconnects == 1


def test_a_cancellation_ends_a_stream_between_chunks() -> None:
    long_text = "x" * 400  # 100 chunks, 50 ms apart: 5 s
    with FakeChatServer([FakeReply(text=long_text, token_s=0.05)]) as server:
        control = CallControl()
        threading.Timer(0.3, control.cancel).start()
        started = time.monotonic()
        with pytest.raises(PlanCancelled):
            _backend(server).chat(_messages(), max_tokens=512, control=control)
        assert time.monotonic() - started < 1.0
        # A cancelled control refuses the next call before anything is sent.
        with pytest.raises(PlanCancelled):
            _backend(server).chat(_messages(), max_tokens=64, control=control)
        assert len(server.requests) == 1


# ===========================================================================
# 4. The control of a call and the clocks
# ===========================================================================
def test_cancel_hooks_run_once_and_a_late_hook_runs_at_once() -> None:
    control = CallControl(10, clock=VirtualClock())
    calls: list[str] = []
    remove = control.on_cancel(lambda: calls.append("a"))
    control.on_cancel(lambda: calls.append("b"))
    removed = control.on_cancel(lambda: calls.append("c"))
    removed()
    assert not control.cancelled and control.remaining_us() == 10
    control.check()  # neither cancelled nor past the deadline
    control.cancel()
    control.cancel()
    assert calls == ["a", "b"] and control.cancelled
    control.on_cancel(lambda: calls.append("late"))
    assert calls == ["a", "b", "late"]
    remove()  # removing after the fact is harmless
    with pytest.raises(PlanCancelled):
        control.check()
    late = CallControl(0, clock=VirtualClock(5))
    with pytest.raises(PlanTimeout, match="5 us past"):
        late.check()
    assert issubclass(PlanTimeout, PlanError) and issubclass(PlanCancelled, PlanError)


def test_the_virtual_clock_runs_scheduled_actions_in_order() -> None:
    clock = VirtualClock(100)
    seen: list[tuple[str, int]] = []
    clock.at(300, lambda: seen.append(("b", clock.now_us())))
    clock.at(200, lambda: seen.append(("a", clock.now_us())))
    clock.at(200, lambda: seen.append(("a2", clock.now_us())))
    assert not clock.wait_until(250) and clock.now_us() == 250
    assert seen == [("a", 200), ("a2", 200)]
    control = CallControl(clock=clock)
    clock.at(400, control.cancel)
    assert clock.wait_until(1_000, control) and clock.now_us() == 400  # the wait ended there
    assert seen[-1] == ("b", 300)
    assert clock.wait_until(2_000, control) and clock.now_us() == 400  # already cancelled
    wall = WallClock()
    t0 = wall.now_us()
    assert not wall.wait_until(t0 + 20_000) and wall.now_us() >= t0 + 20_000


# ===========================================================================
# 5. The scripted double
# ===========================================================================
def test_scripted_latency_takes_virtual_time_only() -> None:
    clock = VirtualClock()
    backend = ScriptedChatBackend(
        [ScriptedTurn(reply=PLAN, latency_us=3_000_000, first_token_us=2_500_000)]
    )
    started = time.monotonic()
    reply = backend.chat(_messages(), max_tokens=256, control=CallControl(20_000_000, clock=clock))
    assert time.monotonic() - started < 0.5 and clock.now_us() == 3_000_000
    assert (reply.text, reply.elapsed_us, reply.first_token_us) == (PLAN, 3_000_000, 2_500_000)
    assert reply.completion_tokens == -(-len(PLAN) // 4) and not reply.tokens_reported
    call = backend.calls[0]
    assert (call.max_tokens, call.latency_us, call.outcome) == (256, 3_000_000, "reply")
    assert call.messages[1].images and call.messages[0].text == "You are the planning cortex."


def test_scripted_latencies_are_seeded() -> None:
    def draws(seed: int) -> list[int]:
        backend = ScriptedChatBackend(
            [ScriptedTurn(reply="{}", latency_us=(200_000, 8_000_000))], seed=seed
        )
        clock = VirtualClock()
        for _ in range(8):
            backend.chat(_messages(), max_tokens=8, control=CallControl(clock=clock))
        return [c.latency_us for c in backend.calls]

    first = draws(17)
    assert first == draws(17) and first != draws(18)
    assert all(200_000 <= v <= 8_000_000 for v in first) and len(set(first)) == 8


def test_the_scripted_deadline_is_exact_to_the_microsecond() -> None:
    """A reply that would arrive at the deadline or later is a timeout at the deadline; one a
    microsecond earlier arrives."""
    budget = 12_000_000
    for latency, arrives in ((budget - 1, True), (budget, False), (budget + 5_000_000, False)):
        clock = VirtualClock()
        backend = ScriptedChatBackend([ScriptedTurn(reply=PLAN, latency_us=latency)])
        control = CallControl(budget, clock=clock)
        if arrives:
            assert backend.chat(_messages(), max_tokens=64, control=control).text == PLAN
            assert clock.now_us() == budget - 1
        else:
            with pytest.raises(PlanTimeout):
                backend.chat(_messages(), max_tokens=64, control=control)
            assert clock.now_us() == budget and backend.calls[-1].outcome == "timeout"


@pytest.mark.parametrize(
    ("fault", "check"),
    [
        ("error", "error"),
        ("timeout", "timeout"),
        ("truncated", "truncated"),
    ],
)
def test_each_scripted_fault(fault: str, check: str) -> None:
    clock = VirtualClock()
    backend = ScriptedChatBackend([ScriptedTurn(reply=PLAN, latency_us=1_000, fault=fault)])
    control = CallControl(5_000_000, clock=clock)
    if check == "error":
        with pytest.raises(ChatError, match="HTTP 500"):
            backend.chat(_messages(), max_tokens=64, control=control)
        assert clock.now_us() == 1_000
    elif check == "timeout":
        with pytest.raises(PlanTimeout):
            backend.chat(_messages(), max_tokens=64, control=control)
        assert clock.now_us() == 5_000_000  # it never answers: the deadline ends the call
        with pytest.raises(ValueError, match="deadline"):
            ScriptedChatBackend([ScriptedTurn(fault="timeout")]).chat(
                _messages(), max_tokens=8, control=CallControl(clock=VirtualClock())
            )
    else:
        reply = backend.chat(_messages(), max_tokens=64, control=control)
        assert reply.finish_reason == "length" and reply.text == PLAN[: len(PLAN) // 2]
    assert backend.calls[0].outcome == fault


def test_a_scripted_reply_stops_at_the_token_limit_and_can_read_its_messages() -> None:
    backend = ScriptedChatBackend(
        [ScriptedTurn(reply=lambda messages: f"seen {len(messages[1].images)} images " * 20)]
    )
    reply = backend.chat(_messages(), max_tokens=5, control=CallControl(clock=VirtualClock()))
    assert (reply.completion_tokens, reply.finish_reason, reply.text) == (
        5,
        "length",
        "seen 2 images seen 2",
    )
    with pytest.raises(ValueError):
        ScriptedTurn(fault="meltdown")
    with pytest.raises(ValueError):
        ScriptedTurn(latency_us=(5, 2))
    with pytest.raises(ValueError):
        ScriptedChatBackend([])


def test_a_scripted_call_cancelled_at_a_virtual_instant() -> None:
    clock = VirtualClock()
    control = CallControl(10_000_000, clock=clock)
    clock.at(1_250_000, control.cancel)
    backend = ScriptedChatBackend([ScriptedTurn(reply=PLAN, latency_us=4_000_000)])
    with pytest.raises(PlanCancelled):
        backend.chat(_messages(), max_tokens=64, control=control)
    assert clock.now_us() == 1_250_000 and backend.calls[0].outcome == "cancelled"
    # Control: the same turn without the cancellation answers at 4 s.
    clock2 = VirtualClock()
    ScriptedChatBackend([ScriptedTurn(reply=PLAN, latency_us=4_000_000)]).chat(
        _messages(), max_tokens=64, control=CallControl(10_000_000, clock=clock2)
    )
    assert clock2.now_us() == 4_000_000
