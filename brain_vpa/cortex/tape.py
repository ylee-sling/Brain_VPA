# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""A tape of the cortex's chat calls (Milestone 17, phase C): a live exchange, replayable.

:class:`RecordingChatBackend` wraps any chat backend and appends one JSON line per call to a
tape: the messages (their text; each image by its label, size and SHA-256, never its bytes),
the token limit, the reply's text and tokens, how it ended, and its timing on the planner's
clock. :func:`replay_turns` turns a tape back into the scripted turns of
:class:`~brain_vpa.cortex.chat.ScriptedChatBackend`, so that a VLM's live replies can be
played to the same planner in lockstep: the same texts, the same latencies, the same faults.
Subgoals are stated in the frames the planner was shown, so a replay anchors them at the
replaying flight's own capture poses.

Like the rest of the cortex it runs in the worker process: standard library and the contracts.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from ..contracts.cortical import CORTICAL_CONTRACT_VERSION
from .chat import ChatBackend, ChatMessage, ChatReply, ImagePart, ScriptedTurn
from .planner import PlanCancelled, PlanError, PlanTimeout

__all__ = ["TAPE_FAULTS", "RecordingChatBackend", "TapeEntry", "load_tape", "replay_turns"]

#: How a taped call ended when it returned no reply.
TAPE_FAULTS: Final = ("error", "timeout", "cancelled")


@dataclass(frozen=True, slots=True, kw_only=True)
class TapeEntry:
    """One chat call on a tape.

    Attributes:
        call: its number on the tape (0-based).
        t_us: the planner's clock when the call started [us].
        max_tokens: the call's token limit.
        messages: each message as ``{"role", "text", "images": [{"label", "bytes", "sha256"}]}``.
        reply: the reply's text, or None for a call that ended without one.
        completion_tokens, prompt_tokens, tokens_reported: the reply's tokens as the backend
            gave them.
        finish_reason: how the reply ended (``"stop"``, ``"length"``), or None.
        first_token_us, elapsed_us: time to the first token and the call's time [us].
        fault: ``"error"``, ``"timeout"``, ``"cancelled"``, or None for a reply.
        error: the error's message, if any.
        version: the cortical contract's version the tape was written with.
    """

    call: int
    t_us: int
    max_tokens: int
    messages: tuple[dict[str, Any], ...]
    reply: str | None
    completion_tokens: int | None
    prompt_tokens: int | None
    tokens_reported: bool | None
    finish_reason: str | None
    first_token_us: int | None
    elapsed_us: int
    fault: str | None
    error: str | None
    version: int = CORTICAL_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.fault is not None and self.fault not in TAPE_FAULTS:
            raise ValueError(f"fault must be one of {TAPE_FAULTS} or None")
        if (self.reply is None) != (self.fault is not None):
            raise ValueError("a taped call has a reply or a fault, not both")
        if self.elapsed_us < 0 or self.max_tokens < 1:
            raise ValueError("need elapsed_us >= 0 and max_tokens >= 1")


def _message_record(message: ChatMessage) -> dict[str, Any]:
    images = [
        {
            "label": part.label,
            "bytes": len(part.png),
            "sha256": hashlib.sha256(part.png).hexdigest(),
        }
        for part in message.parts
        if isinstance(part, ImagePart)
    ]
    return {"role": message.role, "text": message.text, "images": images}


class RecordingChatBackend:
    """A chat backend that tapes every call of ``inner`` to ``path`` (appended, one JSON line per
    call, flushed). The calls and their outcomes are ``inner``'s: a fault is taped and raised
    again."""

    def __init__(self, inner: ChatBackend, path: str | Path) -> None:
        self._inner = inner
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._calls = 0

    @property
    def path(self) -> Path:
        return self._path

    def _write(self, entry: TapeEntry) -> None:
        line = json.dumps(dataclasses.asdict(entry), allow_nan=False, sort_keys=True)
        with self._lock, self._path.open("a", encoding="utf-8") as tape:
            tape.write(line + "\n")

    def chat(self, messages: Sequence[ChatMessage], *, max_tokens: int, control: Any) -> ChatReply:
        with self._lock:
            call = self._calls
            self._calls += 1
        started = int(control.now_us())
        records = tuple(_message_record(m) for m in messages)
        try:
            reply = self._inner.chat(messages, max_tokens=max_tokens, control=control)
        except (PlanCancelled, PlanTimeout, PlanError) as exc:
            fault = (
                "cancelled"
                if isinstance(exc, PlanCancelled)
                else "timeout"
                if isinstance(exc, PlanTimeout)
                else "error"
            )
            self._write(
                TapeEntry(
                    call=call,
                    t_us=started,
                    max_tokens=int(max_tokens),
                    messages=records,
                    reply=None,
                    completion_tokens=None,
                    prompt_tokens=None,
                    tokens_reported=None,
                    finish_reason=None,
                    first_token_us=None,
                    elapsed_us=int(control.now_us()) - started,
                    fault=fault,
                    error=str(exc),
                )
            )
            raise
        self._write(
            TapeEntry(
                call=call,
                t_us=started,
                max_tokens=int(max_tokens),
                messages=records,
                reply=reply.text,
                completion_tokens=reply.completion_tokens,
                prompt_tokens=reply.prompt_tokens,
                tokens_reported=reply.tokens_reported,
                finish_reason=reply.finish_reason,
                first_token_us=reply.first_token_us,
                elapsed_us=reply.elapsed_us,
                fault=None,
                error=None,
            )
        )
        return reply


def load_tape(path: str | Path) -> list[TapeEntry]:
    """The calls on a tape, in order. A line of another contract version is refused."""
    entries: list[TapeEntry] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        data = json.loads(line)
        if data.get("version") != CORTICAL_CONTRACT_VERSION:
            raise ValueError(
                f"{path}:{number}: tape of contract version {data.get('version')}, this code "
                f"reads {CORTICAL_CONTRACT_VERSION}"
            )
        data["messages"] = tuple(data["messages"])
        entries.append(TapeEntry(**data))
    return entries


def replay_turns(
    entries: Sequence[TapeEntry], *, include_cancelled: bool = False
) -> list[ScriptedTurn]:
    """The scripted turns that replay a tape: each reply with its text, tokens, finish and
    latency; an error after its latency; a timeout as a call that never answers. A cancelled
    call is left out unless ``include_cancelled`` (then it replays as an error after the time it
    ran): whether a replay supersedes a call is the replaying flight's own business."""
    turns: list[ScriptedTurn] = []
    for entry in entries:
        if entry.fault == "cancelled" and not include_cancelled:
            continue
        if entry.fault == "timeout":
            turns.append(ScriptedTurn(fault="timeout"))
        elif entry.fault is not None:
            turns.append(ScriptedTurn(latency_us=entry.elapsed_us, fault="error"))
        else:
            turns.append(
                ScriptedTurn(
                    reply=entry.reply or "",
                    latency_us=entry.elapsed_us,
                    first_token_us=entry.first_token_us,
                    completion_tokens=entry.completion_tokens,
                    finish_reason=entry.finish_reason,
                )
            )
    return turns
