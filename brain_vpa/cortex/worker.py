# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Cortex worker process: the planner and the text encoder behind a pipe.

The cortex runs in its own process so that a slow, crashed or killed planner cannot touch the
timing of the fast loop. The parent talks to it through one duplex pipe:

* parent -> worker: ``("plan", request_id, PlanRequest)`` and ``("stop",)``
* worker -> parent: ``("alive",)`` heartbeats, ``("plan", request_id, EncodedPlan)`` and
  ``("error", request_id, message)``

Messages are pickled by ``multiprocessing``; the pipe connects a parent and the child it
spawned on the same host and is not a network protocol.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Mapping
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from ..contracts.rules import EncodedPlan, PlanRequest
from .planner import PlanError, Planner
from .text import TextEncoder

__all__ = ["plan_and_encode", "resolve", "serve"]


def resolve(path: str) -> Any:
    """Import ``"package.module:attribute"``."""
    module_name, _, attribute = path.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"expected 'package.module:attribute', got {path!r}")
    return getattr(importlib.import_module(module_name), attribute)


def plan_and_encode(planner: Planner, encoder: TextEncoder, request: PlanRequest) -> EncodedPlan:
    """Run ``C_Theta`` and embed the instruction and the milestone descriptions."""
    response = planner.plan(request)
    codes = np.stack([encoder.encode(ms.description) for ms in response.milestones])
    return EncodedPlan(response, codes.astype(np.float32), encoder.encode(request.instruction))


def serve(
    conn: Connection,
    planner_path: str,
    planner_kwargs: Mapping[str, Any],
    encoder_path: str,
    encoder_kwargs: Mapping[str, Any],
    heartbeat_s: float = 0.2,
) -> None:
    """Entry point of the worker process."""
    planner: Planner = resolve(planner_path)(**planner_kwargs)
    encoder: TextEncoder = resolve(encoder_path)(**encoder_kwargs)
    send_lock = threading.Lock()
    stop = threading.Event()

    def send(message: tuple[Any, ...]) -> None:
        with send_lock:
            conn.send(message)

    def heartbeat() -> None:
        while not stop.wait(heartbeat_s):
            try:
                send(("alive",))
            except (OSError, ValueError):
                return

    threading.Thread(target=heartbeat, name="cortex-heartbeat", daemon=True).start()
    try:
        send(("alive",))
        while True:
            message = conn.recv()
            if message[0] == "stop":
                return
            _, request_id, request = message
            try:
                send(("plan", request_id, plan_and_encode(planner, encoder, request)))
            except PlanError as exc:
                send(("error", request_id, str(exc)))
    except (EOFError, OSError):
        return
    finally:
        stop.set()
