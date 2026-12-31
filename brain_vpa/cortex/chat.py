# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The cortex's chat wire (Milestone 17, phase B): OpenAI-compatible chat completions with
images, the same for every server.

* Messages are text and images (:class:`TextPart`, :class:`ImagePart`). An image travels as a
  ``data:image/png;base64`` URL in an ``image_url`` part of a user message, the form that
  OpenAI-compatible servers with a multimodal model read (llama-server, Ollama, vLLM).
* :class:`ChatEndpoint` holds what differs between servers, as settings: the base URL and path,
  the model's name, the name of the token-limit field, streaming, extra body fields, and the
  API key by the name of an environment variable (the key itself is never in a setting or a
  report). Loopback is the default. Another host is refused unless the endpoint opts in
  (``allow_remote``), and then only over https: the cortex runs on the device (C3), and an
  offboard cortex is a choice made in a setting of its own (decision 8; J2, G4, stage S4).
* :class:`ChatCompletionsBackend` speaks that route over ``http.client``, streamed (server-sent
  events) or not. A :class:`CallControl` bounds a call: past its deadline it raises
  :class:`~brain_vpa.cortex.planner.PlanTimeout`; cancelled from another thread, it shuts the
  socket down and raises :class:`~brain_vpa.cortex.planner.PlanCancelled`, also while the
  server is still reading the prompt.
* :class:`ScriptedChatBackend` replays scripted turns with seeded latencies and faults, on the
  call's clock: :class:`WallClock`, or :class:`VirtualClock`, which moves only when a call
  waits, so that seconds of latency take no time in a test.
* :func:`encode_png` and :func:`frame_images`: a frame ``(B_v, 4, H, W)`` float32 in ``[0, 1]``
  as an RGB and a depth image, PNG-encoded with the standard library.

Nothing here imports torch or an imaging package: the module runs in the cortex worker.
"""

from __future__ import annotations

import base64
import contextlib
import http.client
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import struct
import threading
import time
import urllib.parse
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt

from .planner import PlanCancelled, PlanError, PlanTimeout

__all__ = [
    "FAULTS",
    "ROLES",
    "TOKEN_LIMIT_FIELDS",
    "CallControl",
    "ChatBackend",
    "ChatCompletionsBackend",
    "ChatEndpoint",
    "ChatError",
    "ChatMessage",
    "ChatReply",
    "Clock",
    "ImagePart",
    "ScriptedChatBackend",
    "ScriptedTurn",
    "TextPart",
    "VirtualClock",
    "WallClock",
    "encode_png",
    "frame_images",
    "is_loopback_host",
    "wire_message",
]

#: Roles of a chat message.
ROLES: Final[tuple[str, ...]] = ("system", "user", "assistant")
#: Names servers give the token limit of a reply (``max_completion_tokens`` is OpenAI's newer
#: name; llama-server, Ollama and vLLM read ``max_tokens``).
TOKEN_LIMIT_FIELDS: Final[tuple[str, ...]] = ("max_tokens", "max_completion_tokens")
#: Faults a scripted turn can inject.
FAULTS: Final[tuple[str, ...]] = ("error", "timeout", "truncated")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PNG_SIGNATURE: Final[bytes] = b"\x89PNG\r\n\x1a\n"


class ChatError(PlanError):
    """A chat call failed: transport, an HTTP status other than 200, or a malformed reply."""


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TextPart:
    """Text of a message."""

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("a text part holds a string")


@dataclass(frozen=True, slots=True, eq=False)
class ImagePart:
    """A PNG image of a user message.

    Attributes:
        png: the encoded image (:func:`encode_png`).
        label: what it shows, for logs and scripted doubles; never sent.
    """

    png: bytes
    label: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.png, bytes) or not self.png.startswith(_PNG_SIGNATURE):
            raise ValueError("an image part holds PNG bytes")

    @property
    def data_url(self) -> str:
        """``data:image/png;base64,...``: how an ``image_url`` part carries the image."""
        return "data:image/png;base64," + base64.b64encode(self.png).decode("ascii")


@dataclass(frozen=True, slots=True, eq=False)
class ChatMessage:
    """One message: a role and its parts, in order. Only a user message carries images."""

    role: str
    parts: tuple[TextPart | ImagePart, ...]

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, got {self.role!r}")
        parts = tuple(self.parts)
        if not parts or not all(isinstance(p, (TextPart, ImagePart)) for p in parts):
            raise ValueError("a message needs one or more text or image parts")
        if self.role != "user" and any(isinstance(p, ImagePart) for p in parts):
            raise ValueError(f"a {self.role} message carries text only")
        object.__setattr__(self, "parts", parts)

    @classmethod
    def system(cls, text: str) -> ChatMessage:
        return cls("system", (TextPart(text),))

    @classmethod
    def user(cls, *parts: TextPart | ImagePart | str) -> ChatMessage:
        return cls("user", tuple(TextPart(p) if isinstance(p, str) else p for p in parts))

    @classmethod
    def assistant(cls, text: str) -> ChatMessage:
        return cls("assistant", (TextPart(text),))

    @property
    def text(self) -> str:
        """The message's text parts, joined."""
        return "".join(p.text for p in self.parts if isinstance(p, TextPart))

    @property
    def images(self) -> tuple[ImagePart, ...]:
        return tuple(p for p in self.parts if isinstance(p, ImagePart))


def wire_message(message: ChatMessage) -> dict[str, Any]:
    """The JSON of one message on the chat-completions route: a text-only message as a string,
    one with images as a list of ``text`` and ``image_url`` parts."""
    if not message.images:
        return {"role": message.role, "content": message.text}
    content: list[dict[str, Any]] = []
    for part in message.parts:
        if isinstance(part, TextPart):
            content.append({"type": "text", "text": part.text})
        else:
            content.append({"type": "image_url", "image_url": {"url": part.data_url}})
    return {"role": message.role, "content": content}


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_png(pixels: npt.NDArray[np.uint8]) -> bytes:
    """An 8-bit grey ``(H, W)`` or RGB ``(H, W, 3)`` image as PNG bytes (filter type 0 on every
    row, zlib level 6): deterministic, and readable by every image decoder."""
    a = np.ascontiguousarray(pixels)
    if a.dtype != np.uint8 or a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] != 3):
        raise ValueError(f"expected uint8 (H, W) or (H, W, 3), got {a.dtype} {a.shape}")
    if 0 in a.shape:
        raise ValueError("an image needs at least one pixel")
    height, width = int(a.shape[0]), int(a.shape[1])
    colour = 2 if a.ndim == 3 else 0
    rows = np.concatenate([np.zeros((height, 1), dtype=np.uint8), a.reshape(height, -1)], axis=1)
    header = struct.pack(">IIBBBBB", width, height, 8, colour, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + _png_chunk(b"IEND", b"")
    )


def _to_bytes(values: npt.NDArray[Any]) -> npt.NDArray[np.uint8]:
    clean = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    return np.asarray(np.clip(np.rint(clean * 255.0), 0, 255), dtype=np.uint8)


def frame_images(
    views: npt.NDArray[np.float32], *, view: int = 0, depth: bool = True, label: str = ""
) -> tuple[ImagePart, ...]:
    """A frame ``(B_v, C, H, W)`` float32 in ``[0, 1]`` as images: its colour (channels 0-2)
    and, with ``depth`` and a fourth channel, its depth as grey (the range along the ray in
    units of the depth range: black at the camera, white at the range or beyond)."""
    frame = np.asarray(views)
    if frame.ndim != 4 or not 0 <= view < frame.shape[0] or frame.shape[1] < 3:
        raise ValueError(
            f"expected (views, >= 3 channels, H, W) and a view in range, got {frame.shape}"
        )
    rgb = _to_bytes(np.moveaxis(frame[view, :3], 0, 2))
    parts = [ImagePart(encode_png(rgb), label=f"{label} colour".strip())]
    if depth and frame.shape[1] >= 4:
        parts.append(
            ImagePart(encode_png(_to_bytes(frame[view, 3])), label=f"{label} depth".strip())
        )
    return tuple(parts)


# ---------------------------------------------------------------------------
# Time and the control of one call
# ---------------------------------------------------------------------------
class Clock(Protocol):
    """The time a chat call is measured and bounded in [us]."""

    def now_us(self) -> int: ...

    def wait_until(self, t_us: int, control: CallControl | None = None) -> bool:
        """Wait until ``t_us``; True if ``control`` was cancelled first (the wait ends there)."""
        ...


class WallClock:
    """``time.monotonic_ns`` in integer microseconds (system-wide on Linux: the stack's
    :class:`~brain_vpa.contracts.clock.SystemMonotonicClock` reads the same line up to its
    origin); a wait ends early when its call is cancelled."""

    def now_us(self) -> int:
        return time.monotonic_ns() // 1_000

    def wait_until(self, t_us: int, control: CallControl | None = None) -> bool:
        while True:
            remaining = t_us - self.now_us()
            if control is not None and control.cancelled:
                return True
            if remaining <= 0:
                return False
            if control is None:
                time.sleep(remaining / 1e6)
                return False
            if control.wait(remaining / 1e6):
                return True


class VirtualClock:
    """A clock that moves only when someone waits on it: seconds of scripted latency take no
    time, and a test can schedule what happens at an instant (:meth:`at`), a cancellation say.
    One thread only."""

    def __init__(self, start_us: int = 0) -> None:
        self._now = int(start_us)
        self._events: list[tuple[int, int, Callable[[], None]]] = []
        self._order = 0

    def now_us(self) -> int:
        return self._now

    def at(self, t_us: int, action: Callable[[], None]) -> None:
        """Run ``action`` when a wait reaches ``t_us`` (or at once if a wait is past it)."""
        self._order += 1
        self._events.append((int(t_us), self._order, action))
        self._events.sort()

    def advance(self, dt_us: int) -> None:
        self.wait_until(self._now + int(dt_us))

    def wait_until(self, t_us: int, control: CallControl | None = None) -> bool:
        if control is not None and control.cancelled:
            return True
        while self._events and self._events[0][0] <= t_us:
            when, _, action = self._events.pop(0)
            self._now = max(self._now, when)
            action()
            if control is not None and control.cancelled:
                return True
        self._now = max(self._now, int(t_us))
        return False


class CallControl:
    """Deadline and cancellation of one chat call, shared by the caller and a canceller.

    ``cancel()`` may be called from any thread: it marks the call cancelled and runs the hooks
    the backend registered (:meth:`on_cancel`), which shut its socket down.

    Args:
        deadline_us: the instant on ``clock`` past which the call fails, or None.
        clock: the clock of the deadline and of every wait (a wall clock by default).
    """

    def __init__(self, deadline_us: int | None = None, *, clock: Clock | None = None) -> None:
        self._clock: Clock = clock if clock is not None else WallClock()
        self._deadline = None if deadline_us is None else int(deadline_us)
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._hooks: list[Callable[[], None]] = []

    @property
    def clock(self) -> Clock:
        return self._clock

    @property
    def deadline_us(self) -> int | None:
        return self._deadline

    def now_us(self) -> int:
        return self._clock.now_us()

    def remaining_us(self) -> int | None:
        """Time to the deadline [us] (negative past it), or None without one."""
        return None if self._deadline is None else self._deadline - self._clock.now_us()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._event.set()
            hooks = list(self._hooks)
        for hook in hooks:
            with contextlib.suppress(OSError):
                hook()

    def on_cancel(self, hook: Callable[[], None]) -> Callable[[], None]:
        """Run ``hook`` on cancellation (at once if already cancelled); returns its removal."""
        with self._lock:
            if not self._event.is_set():
                self._hooks.append(hook)

                def remove() -> None:
                    with self._lock:
                        if hook in self._hooks:
                            self._hooks.remove(hook)

                return remove
        hook()
        return lambda: None

    def wait(self, seconds: float) -> bool:
        """Wall-time wait that ends on cancellation; True if cancelled."""
        return self._event.wait(max(float(seconds), 0.0))

    def check(self) -> None:
        """Raise ``PlanCancelled`` if cancelled, ``PlanTimeout`` if past the deadline."""
        if self._event.is_set():
            raise PlanCancelled("the request was superseded")
        remaining = self.remaining_us()
        if remaining is not None and remaining <= 0:
            raise PlanTimeout(f"the call is {-remaining} us past its deadline")


# ---------------------------------------------------------------------------
# Replies and backends
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ChatReply:
    """What a chat call returned.

    Attributes:
        text: the reply's content.
        completion_tokens: decoded tokens (the server's count, or the stream's chunks).
        prompt_tokens: the server's count of the prompt's tokens, or None.
        tokens_reported: ``completion_tokens`` is the server's count.
        finish_reason: why decoding stopped (``"stop"``, ``"length"``, ...).
        first_token_us: from the call's start to the first content [us], or None.
        elapsed_us: from the call's start to its end [us].
    """

    text: str
    completion_tokens: int
    prompt_tokens: int | None
    tokens_reported: bool
    finish_reason: str
    first_token_us: int | None
    elapsed_us: int


class ChatBackend(Protocol):
    """A chat-completions call. Raises ``PlanTimeout`` past the control's deadline,
    ``PlanCancelled`` once it is cancelled, and ``ChatError`` when the call fails."""

    def chat(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, control: CallControl
    ) -> ChatReply: ...


def is_loopback_host(host: str) -> bool:
    """``localhost`` or a loopback address (127.0.0.0/8, ::1)."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ChatEndpoint:
    """An OpenAI-compatible chat-completions endpoint (decision 8): everything that differs
    between servers is a setting here, and nothing else in the client knows a server.

    Attributes:
        model: the model's name as the server expects it (vLLM's served name, an Ollama tag).
        base_url: scheme, host, port and an optional path prefix (``http://127.0.0.1:8080``).
        path: the route under ``base_url``.
        token_limit_field: the name of the reply's token limit (:data:`TOKEN_LIMIT_FIELDS`).
        stream: read the reply as server-sent events (cancellable between chunks).
        temperature: sampling temperature, or None to send none.
        extra_body: further JSON fields of every request (a server's own options, say
            ``chat_template_kwargs``); none may replace a field the client sets.
        api_key_env: the environment variable holding a bearer key, or None for no key.
        allow_remote: accept a host other than loopback (https only).
        connect_timeout_s: bound of the connection's setup [s].
        read_timeout_s: bound of each read of a call without a deadline [s].
    """

    model: str
    base_url: str = "http://127.0.0.1:8080"
    path: str = "/v1/chat/completions"
    token_limit_field: str = "max_tokens"
    stream: bool = True
    temperature: float | None = 0.0
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    api_key_env: str | None = None
    allow_remote: bool = False
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must name the served model")
        parsed = urllib.parse.urlsplit(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"base_url must be an http(s) URL with a host, got {self.base_url!r}")
        if parsed.query or parsed.fragment or parsed.username or parsed.password:
            raise ValueError("base_url takes no query, fragment or credentials")
        _ = parsed.port  # raises ValueError for a port out of range
        if not isinstance(self.path, str) or not self.path.startswith("/"):
            raise ValueError("path must start with '/'")
        if self.token_limit_field not in TOKEN_LIMIT_FIELDS:
            raise ValueError(f"token_limit_field must be one of {TOKEN_LIMIT_FIELDS}")
        if self.temperature is not None and not (
            math.isfinite(float(self.temperature)) and float(self.temperature) >= 0.0
        ):
            raise ValueError("temperature must be finite and >= 0, or None")
        extra = dict(self.extra_body)
        reserved = {"model", "messages", "stream", "temperature", *TOKEN_LIMIT_FIELDS}
        if reserved & set(extra):
            raise ValueError(f"extra_body may not set {sorted(reserved & set(extra))}")
        try:
            json.dumps(extra, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"extra_body must be JSON: {exc}") from exc
        object.__setattr__(self, "extra_body", extra)
        if self.api_key_env is not None and not _ENV_NAME.fullmatch(self.api_key_env):
            raise ValueError("api_key_env must be the name of an environment variable")
        if min(float(self.connect_timeout_s), float(self.read_timeout_s)) <= 0.0:
            raise ValueError("timeouts must be positive")
        if not is_loopback_host(parsed.hostname):
            if not self.allow_remote:
                raise ValueError(
                    f"{parsed.hostname!r} is not a loopback address: the cortex runs on the "
                    "device; set allow_remote to use an offboard endpoint"
                )
            if parsed.scheme != "https":
                raise ValueError("an offboard endpoint must use https")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ChatEndpoint:
        """From a configuration mapping; an unknown key is an error."""
        names = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"unknown endpoint settings {sorted(unknown)}")
        return cls(**dict(data))

    @property
    def remote(self) -> bool:
        """The host is not on the device."""
        return not is_loopback_host(urllib.parse.urlsplit(self.base_url).hostname or "")

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + self.path

    def describe(self) -> dict[str, Any]:
        """The endpoint for reports: where, which model, how; the key's variable, never the key."""
        return {
            "url": self.url,
            "model": self.model,
            "remote": self.remote,
            "stream": self.stream,
            "token_limit_field": self.token_limit_field,
            "api_key_env": self.api_key_env,
        }

    def api_key(self) -> str | None:
        """The bearer key from ``api_key_env``, or None without one."""
        if self.api_key_env is None:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ChatError(f"the API key variable {self.api_key_env} is not set")
        return key


def _shut(conn: http.client.HTTPConnection) -> None:
    sock = conn.sock
    if sock is not None:
        sock.shutdown(socket.SHUT_RDWR)


class ChatCompletionsBackend:
    """:class:`ChatBackend` on an OpenAI-compatible endpoint (:class:`ChatEndpoint`).

    Each read waits at most for the time left to the call's deadline (or the endpoint's read
    timeout), so a call never outlasts its deadline by more than the setup of its connection.
    A cancellation shuts the socket down, which ends a read that waits for the server, and
    closing the connection is how a server learns to stop decoding. Without usage counts in
    the reply, a streamed reply's tokens are its content chunks (one token per chunk on
    llama-server, vLLM and Ollama).
    """

    def __init__(self, endpoint: ChatEndpoint) -> None:
        self.endpoint = endpoint
        self.calls = 0

    def body(self, messages: Sequence[ChatMessage], max_tokens: int) -> dict[str, Any]:
        """The JSON body of a call: the same shape whatever the server, its own fields from
        ``extra_body`` only."""
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        ep = self.endpoint
        body: dict[str, Any] = {
            "model": ep.model,
            "messages": [wire_message(m) for m in messages],
            ep.token_limit_field: int(max_tokens),
            "stream": bool(ep.stream),
        }
        if ep.temperature is not None:
            body["temperature"] = float(ep.temperature)
        body.update(ep.extra_body)
        return body

    def _timeout_s(self, control: CallControl) -> float:
        remaining = control.remaining_us()
        if remaining is None:
            return float(self.endpoint.read_timeout_s)
        if remaining <= 0:
            raise PlanTimeout(f"the call is {-remaining} us past its deadline")
        return max(remaining / 1e6, 1e-3)

    def _arm(self, conn: http.client.HTTPConnection, control: CallControl) -> None:
        control.check()
        if conn.sock is not None:
            conn.sock.settimeout(self._timeout_s(control))

    def chat(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, control: CallControl
    ) -> ChatReply:
        control.check()
        ep = self.endpoint
        payload = json.dumps(self.body(messages, max_tokens), allow_nan=False).encode("utf-8")
        parsed = urllib.parse.urlsplit(ep.base_url)
        host, port = parsed.hostname or "", parsed.port
        path = (parsed.path.rstrip("/") + ep.path) or "/"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if ep.stream else "application/json",
        }
        key = ep.api_key()
        if key is not None:
            headers["Authorization"] = f"Bearer {key}"
        timeout = min(float(ep.connect_timeout_s), self._timeout_s(control))
        conn: http.client.HTTPConnection
        if parsed.scheme == "https":
            conn = http.client.HTTPSConnection(
                host, port, timeout=timeout, context=ssl.create_default_context()
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        remove = control.on_cancel(lambda: _shut(conn))
        started = control.now_us()
        self.calls += 1
        try:
            conn.request("POST", path, body=payload, headers=headers)
            self._arm(conn, control)
            response = conn.getresponse()
            if response.status != 200:
                snippet = response.read(2048).decode("utf-8", "replace").strip()
                raise ChatError(f"HTTP {response.status} from {ep.url}: {snippet[:300]}")
            if ep.stream:
                return self._read_stream(conn, response, control, started)
            return self._read_whole(conn, response, control, started)
        except (PlanCancelled, PlanTimeout, ChatError):
            raise
        except (TimeoutError, OSError, http.client.HTTPException, ValueError) as exc:
            if control.cancelled:
                raise PlanCancelled("the request was superseded") from exc
            remaining = control.remaining_us()
            if remaining is not None and remaining <= 0:
                raise PlanTimeout(f"no reply from {ep.url} before the deadline") from exc
            if isinstance(exc, TimeoutError):
                raise ChatError(f"{ep.url} did not answer within {timeout:.1f} s") from exc
            raise ChatError(f"chat call to {ep.url} failed: {type(exc).__name__}: {exc}") from exc
        finally:
            remove()
            conn.close()

    def _read_whole(
        self,
        conn: http.client.HTTPConnection,
        response: http.client.HTTPResponse,
        control: CallControl,
        started: int,
    ) -> ChatReply:
        chunks: list[bytes] = []
        while True:
            self._arm(conn, control)
            chunk = response.read(65_536)
            if not chunk:
                break
            chunks.append(chunk)
        if control.cancelled:
            raise PlanCancelled("the request was superseded")
        try:
            payload = json.loads(b"".join(chunks).decode("utf-8"))
            choice = payload["choices"][0]
            text = choice["message"].get("content") or ""
            finish = str(choice.get("finish_reason") or "stop")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ChatError(f"malformed reply from {self.endpoint.url}") from exc
        if not isinstance(text, str):
            raise ChatError(f"malformed reply from {self.endpoint.url}: content is not text")
        usage = payload.get("usage") if isinstance(payload, dict) else None
        completion, prompt = _usage(usage)
        now = control.now_us()
        return ChatReply(
            text=text,
            completion_tokens=completion if completion is not None else max(1, -(-len(text) // 4)),
            prompt_tokens=prompt,
            tokens_reported=completion is not None,
            finish_reason=finish,
            first_token_us=now - started,
            elapsed_us=now - started,
        )

    def _read_stream(
        self,
        conn: http.client.HTTPConnection,
        response: http.client.HTTPResponse,
        control: CallControl,
        started: int,
    ) -> ChatReply:
        pieces: list[str] = []
        chunks = 0
        first: int | None = None
        finish = "stop"
        completion: int | None = None
        prompt: int | None = None
        while True:
            self._arm(conn, control)
            raw = response.readline()
            if not raw:
                if control.cancelled:
                    raise PlanCancelled("the request was superseded")
                raise ChatError(f"the stream from {self.endpoint.url} ended without [DONE]")
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue  # blank lines end events; comments and other fields carry no content
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError as exc:
                raise ChatError(f"malformed event from {self.endpoint.url}: {data[:120]}") from exc
            if not isinstance(event, dict):
                raise ChatError(f"malformed event from {self.endpoint.url}")
            if event.get("error") is not None:
                raise ChatError(f"{self.endpoint.url} reported an error: {event['error']}")
            used, prompted = _usage(event.get("usage"))
            completion = used if used is not None else completion
            prompt = prompted if prompted is not None else prompt
            for choice in event.get("choices") or ():
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                content = delta.get("content") if isinstance(delta, dict) else None
                reasoning = delta.get("reasoning_content") if isinstance(delta, dict) else None
                if isinstance(content, str) and content:
                    pieces.append(content)
                    if first is None:
                        first = control.now_us() - started
                if (isinstance(content, str) and content) or (
                    isinstance(reasoning, str) and reasoning
                ):
                    chunks += 1
                if choice.get("finish_reason"):
                    finish = str(choice["finish_reason"])
        if control.cancelled:
            raise PlanCancelled("the request was superseded")
        return ChatReply(
            text="".join(pieces),
            completion_tokens=completion if completion is not None else max(chunks, 1),
            prompt_tokens=prompt,
            tokens_reported=completion is not None,
            finish_reason=finish,
            first_token_us=first,
            elapsed_us=control.now_us() - started,
        )


def _usage(usage: Any) -> tuple[int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None
    completion, prompt = usage.get("completion_tokens"), usage.get("prompt_tokens")
    return (
        int(completion)
        if isinstance(completion, int) and not isinstance(completion, bool)
        else None,
        int(prompt) if isinstance(prompt, int) and not isinstance(prompt, bool) else None,
    )


# ---------------------------------------------------------------------------
# The scripted double
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class ScriptedTurn:
    """One scripted reply.

    Attributes:
        reply: the reply's text, or a function of the messages that returns it.
        latency_us: the time the call takes [us]: fixed, or ``(low, high)`` drawn uniformly
            from the backend's seeded generator.
        first_token_us: time to the first token [us] (default: the whole latency).
        fault: ``"error"`` (the server answers 500 after the latency), ``"timeout"`` (it never
            answers: the call waits for its deadline), ``"truncated"`` (the reply stops at half
            its length with ``finish_reason`` ``"length"``), or None.
        completion_tokens: the tokens the server reports (default: a token per four characters).
        finish_reason: how the reply ends, as given (a replayed tape's): the text is kept as it
            is. Default: ``"stop"``, or ``"length"`` for a truncated or cut reply.
    """

    reply: str | Callable[[Sequence[ChatMessage]], str] = ""
    latency_us: int | tuple[int, int] = 0
    first_token_us: int | None = None
    fault: str | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None

    def __post_init__(self) -> None:
        if self.fault is not None and self.fault not in FAULTS:
            raise ValueError(f"fault must be one of {FAULTS} or None")
        latency = self.latency_us
        bounds = latency if isinstance(latency, tuple) else (latency, latency)
        if len(bounds) != 2 or not 0 <= int(bounds[0]) <= int(bounds[1]):
            raise ValueError("latency_us must be >= 0, or a range (low, high) with low <= high")


@dataclass(frozen=True, slots=True, eq=False)
class ScriptedCall:
    """One call the scripted double answered: its messages, its token limit, the latency drawn
    and how it ended (``"reply"``, a fault, ``"cancelled"``, ``"timeout"``)."""

    messages: tuple[ChatMessage, ...]
    max_tokens: int
    latency_us: int
    outcome: str


class ScriptedChatBackend:
    """:class:`ChatBackend` that replays scripted turns in order (the last one repeats). It
    waits on the clock of the call's control: with a :class:`VirtualClock` a latency of seconds
    costs no time, and the call's deadline and cancellation act exactly as they would.

    Args:
        turns: the replies, as :class:`ScriptedTurn` or plain text.
        seed: seed of the latencies drawn from ranges.
        chars_per_token: characters per token when a turn states no token count.
    """

    def __init__(
        self, turns: Sequence[ScriptedTurn | str], *, seed: int = 0, chars_per_token: int = 4
    ) -> None:
        if not turns:
            raise ValueError("need at least one turn")
        if chars_per_token < 1:
            raise ValueError("chars_per_token must be >= 1")
        self._turns = [t if isinstance(t, ScriptedTurn) else ScriptedTurn(reply=t) for t in turns]
        self._rng = np.random.default_rng(seed)
        self._chars = chars_per_token
        self.calls: list[ScriptedCall] = []

    def _latency(self, turn: ScriptedTurn) -> int:
        value = turn.latency_us
        if isinstance(value, tuple):
            low, high = int(value[0]), int(value[1])
            return int(self._rng.integers(low, high + 1))
        return int(value)

    def chat(
        self, messages: Sequence[ChatMessage], *, max_tokens: int, control: CallControl
    ) -> ChatReply:
        control.check()
        turn = self._turns[min(len(self.calls), len(self._turns) - 1)]
        latency = self._latency(turn)
        clock = control.clock
        started = clock.now_us()
        deadline = control.deadline_us
        target = started + latency
        if turn.fault == "timeout":
            if deadline is None:
                raise ValueError("a scripted timeout needs a call with a deadline")
            target = max(target, deadline)

        def record(outcome: str) -> None:
            self.calls.append(ScriptedCall(tuple(messages), int(max_tokens), latency, outcome))

        if deadline is not None and target >= deadline:
            if clock.wait_until(deadline, control):
                record("cancelled")
                raise PlanCancelled("the request was superseded")
            record("timeout")
            raise PlanTimeout(f"no reply within the call's {deadline - started} us")
        if clock.wait_until(target, control):
            record("cancelled")
            raise PlanCancelled("the request was superseded")
        if turn.fault == "error":
            record("error")
            raise ChatError("HTTP 500 from the scripted server: internal error")
        text = turn.reply(messages) if callable(turn.reply) else turn.reply
        finish = "stop"
        if turn.fault == "truncated":
            text, finish = text[: len(text) // 2], "length"
        tokens = turn.completion_tokens or max(1, -(-len(text) // self._chars))
        if tokens > max_tokens:
            text, tokens, finish = text[: max_tokens * self._chars], int(max_tokens), "length"
        if turn.finish_reason is not None:
            finish = turn.finish_reason
        record(turn.fault or "reply")
        elapsed = clock.now_us() - started
        first = turn.first_token_us if turn.first_token_us is not None else elapsed
        return ChatReply(
            text=text,
            completion_tokens=int(tokens),
            prompt_tokens=None,
            tokens_reported=turn.completion_tokens is not None,
            finish_reason=finish,
            first_token_us=min(int(first), elapsed),
            elapsed_us=elapsed,
        )
