# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""A local OpenAI-compatible chat-completions server without a model (Milestone 17, phase B).

:class:`FakeChatServer` answers ``POST`` on its route on the loopback interface with scripted
replies, as plain JSON or as server-sent events (one chunk per few characters), after a delay
before the first token and between tokens, or with an HTTP error. It records every request (its
headers and JSON body) and counts the clients that hung up before their reply was complete,
which is how a cancelled call shows on the server's side. Tests of the chat wire and dry runs of
a VLM cortex run against it; nothing in a flight does.

    python -m brain_vpa.cortex.fake_server --port 8080 --reply-file plan.json --first-token-s 1.5

serves until interrupted.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

__all__ = ["FakeChatServer", "FakeReply", "RecordedRequest", "main"]


@dataclass(frozen=True, slots=True, kw_only=True)
class FakeReply:
    """One scripted answer.

    Attributes:
        text: the reply's content.
        status: the HTTP status; anything but 200 answers ``{"error": ...}``.
        first_token_s: delay before the first token (the prompt's processing) [s].
        token_s: delay between streamed chunks [s].
        chars_per_chunk: characters per streamed chunk (one token each).
        finish_reason: the final chunk's ``finish_reason``.
        usage: report token counts (in the reply, or the stream's last chunk).
        done: end a stream with ``data: [DONE]`` (False: the stream just stops).
    """

    text: str = ""
    status: int = 200
    first_token_s: float = 0.0
    token_s: float = 0.0
    chars_per_chunk: int = 4
    finish_reason: str = "stop"
    usage: bool = True
    done: bool = True


@dataclass(frozen=True, slots=True)
class RecordedRequest:
    """A request the server received: its path, headers (lower-case names) and JSON body."""

    path: str
    headers: dict[str, str]
    body: dict[str, Any]


@dataclass(slots=True)
class _State:
    replies: list[FakeReply]
    path: str
    requests: list[RecordedRequest] = field(default_factory=list)
    disconnects: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    counter: itertools.count[int] = field(default_factory=itertools.count)

    def next_reply(self) -> FakeReply:
        with self.lock:
            index = next(self.counter)
            return self.replies[min(index, len(self.replies) - 1)]


def _handler(state: _State) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # silence the access log
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._send_json(400, {"error": {"message": "the body is not JSON"}})
                return
            headers = {k.lower(): v for k, v in self.headers.items()}
            with state.lock:
                state.requests.append(RecordedRequest(self.path, headers, body))
            if self.path != state.path:
                self._send_json(404, {"error": {"message": f"no route {self.path}"}})
                return
            reply = state.next_reply()
            try:
                time.sleep(reply.first_token_s)
                if reply.status != 200:
                    self._send_json(reply.status, {"error": {"message": "scripted failure"}})
                elif body.get("stream"):
                    self._stream(reply)
                else:
                    self._whole(reply)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                with state.lock:
                    state.disconnects += 1

        def _usage(self, reply: FakeReply) -> dict[str, int]:
            chunks = max(1, -(-len(reply.text) // max(reply.chars_per_chunk, 1)))
            return {"prompt_tokens": 100, "completion_tokens": chunks, "total_tokens": 100 + chunks}

        def _whole(self, reply: FakeReply) -> None:
            time.sleep(reply.token_s * max(1, len(reply.text) // max(reply.chars_per_chunk, 1)))
            payload: dict[str, Any] = {
                "id": "fake-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply.text},
                        "finish_reason": reply.finish_reason,
                    }
                ],
            }
            if reply.usage:
                payload["usage"] = self._usage(reply)
            self._send_json(200, payload)

        def _event(self, payload: dict[str, Any] | str) -> None:
            data = payload if isinstance(payload, str) else json.dumps(payload)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

        def _stream(self, reply: FakeReply) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            step = max(reply.chars_per_chunk, 1)
            for n, i in enumerate(range(0, len(reply.text), step)):
                if n:
                    time.sleep(reply.token_s)
                if n == 1:
                    self.wfile.write(b": keep-alive\n\n")  # a comment line, which clients skip
                self._event(
                    {
                        "id": "fake-1",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": reply.text[i : i + step]}}],
                    }
                )
            last: dict[str, Any] = {
                "id": "fake-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": reply.finish_reason}],
            }
            if reply.usage:
                last["usage"] = self._usage(reply)
            self._event(last)
            if reply.done:
                self._event("[DONE]")

    return Handler


class FakeChatServer:
    """The server of the module docstring, on ``127.0.0.1`` (an ephemeral port by default).

    Args:
        replies: the answers in order (the last one repeats), as :class:`FakeReply` or text.
        path: the route it serves.
        port: the port (0: any free one).
    """

    def __init__(
        self,
        replies: Sequence[FakeReply | str] = ('{"milestones": []}',),
        *,
        path: str = "/v1/chat/completions",
        port: int = 0,
    ) -> None:
        if not replies:
            raise ValueError("need at least one reply")
        self._state = _State(
            [r if isinstance(r, FakeReply) else FakeReply(text=r) for r in replies], path
        )
        self._server = ThreadingHTTPServer(("127.0.0.1", port), _handler(self._state))
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}"

    @property
    def requests(self) -> list[RecordedRequest]:
        with self._state.lock:
            return list(self._state.requests)

    @property
    def disconnects(self) -> int:
        with self._state.lock:
            return self._state.disconnects

    def start(self) -> FakeChatServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> FakeChatServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m brain_vpa.cortex.fake_server", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--path", default="/v1/chat/completions")
    parser.add_argument("--reply", help="the reply's text")
    parser.add_argument("--reply-file", type=Path, help="a file holding the reply's text")
    parser.add_argument("--first-token-s", type=float, default=0.0)
    parser.add_argument("--token-s", type=float, default=0.0)
    args = parser.parse_args(argv)
    text = args.reply_file.read_text(encoding="utf-8") if args.reply_file else (args.reply or "")
    reply = FakeReply(text=text, first_token_s=args.first_token_s, token_s=args.token_s)
    server = FakeChatServer([reply], path=args.path, port=args.port).start()
    print(f"serving {server.base_url}{args.path}", flush=True)
    try:
        with contextlib.suppress(KeyboardInterrupt):
            threading.Event().wait()
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
