# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Local language-model backends for the cortex and the throttled planner built on them.

Backends (all on the device, no cloud dependency):

* ``LlamaCppBackend``: in-process ``llama-cpp-python`` on a local GGUF file (INT4 on 8 GB
  boards). Needs the optional ``llama`` extra.
* ``OpenAICompatBackend``: an OpenAI-compatible completion server on the loopback interface,
  which is what ``llama-server`` and TensorRT-LLM's ``trtllm-serve`` expose. Non-loopback
  hosts are refused.
* ``ScriptedBackend``: fixed replies, for tests.

``LlmPlanner`` decodes in slices and waits between slices so that the mean number of weight
passes per second stays under the budget the governor publishes (Proposition 1). The fast
loop is protected by capping the cortex, never by slowing the loop. The two model backends
are thin adapters; they are covered by tests against a scripted backend and a local fake
server, not against real model weights.
"""

from __future__ import annotations

import ipaddress
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..contracts.packets import InterfaceSpec
from ..contracts.rules import PlanRequest, PlanResponse
from .planner import PlanError
from .prompt import PlanDefaults, parse_plan, render_request

__all__ = [
    "BackendUnavailable",
    "Completion",
    "LlamaCppBackend",
    "LlmBackend",
    "LlmPlanner",
    "OpenAICompatBackend",
    "ScriptedBackend",
    "TokenBucket",
]


class BackendUnavailable(RuntimeError):
    """The backend cannot be used on this machine (missing package, weights or server)."""


@dataclass(frozen=True, slots=True)
class Completion:
    """A slice of generated text.

    Attributes:
        text: generated text.
        tokens: decoded tokens in this slice.
        finished: the model stopped by itself (end of sequence or stop string).
    """

    text: str
    tokens: int
    finished: bool


class LlmBackend(Protocol):
    def complete(self, prompt: str, *, max_tokens: int) -> Completion: ...


class ScriptedBackend:
    """Replays fixed replies, a few characters per token. For tests and dry runs."""

    def __init__(self, replies: Sequence[str], *, chars_per_token: int = 4) -> None:
        if not replies:
            raise ValueError("need at least one reply")
        self._replies = list(replies)
        self._chars = chars_per_token
        self._index = 0
        self._offset = 0
        self.calls = 0
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, max_tokens: int) -> Completion:
        self.calls += 1
        self.prompts.append(prompt)
        reply = self._replies[min(self._index, len(self._replies) - 1)]
        piece = reply[self._offset : self._offset + max_tokens * self._chars]
        self._offset += len(piece)
        finished = self._offset >= len(reply)
        if finished:
            self._index, self._offset = self._index + 1, 0
        return Completion(piece, max(1, -(-len(piece) // self._chars)), finished)


class LlamaCppBackend:
    """In-process llama.cpp on a local GGUF file.

    Args:
        model_path: local GGUF file (for example an INT4 ``Q4_K_M`` quantisation).
        n_ctx: context length [tokens].
        n_gpu_layers: layers offloaded to the GPU (``-1`` for all).
    """

    def __init__(
        self, model_path: str | Path, *, n_ctx: int = 2048, n_gpu_layers: int = -1, seed: int = 0
    ) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise BackendUnavailable(f"model file not found: {path}")
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise BackendUnavailable(
                "install the 'llama' extra to use LlamaCppBackend (pip install brain-vpa[llama])"
            ) from exc
        self._llm: Any = Llama(
            model_path=str(path), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, seed=seed, verbose=False
        )

    def complete(self, prompt: str, *, max_tokens: int) -> Completion:
        out = self._llm.create_completion(prompt, max_tokens=max_tokens, temperature=0.0)
        choice = out["choices"][0]
        tokens = int(out.get("usage", {}).get("completion_tokens", max_tokens))
        return Completion(
            str(choice["text"]), max(tokens, 1), choice.get("finish_reason") == "stop"
        )


def _require_loopback(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    if parsed.scheme not in ("http", "https") or not host:
        raise BackendUnavailable(f"not an http(s) URL: {url!r}")
    loopback = host == "localhost"
    if not loopback:
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
    if not loopback:
        raise BackendUnavailable(
            f"{host!r} is not a loopback address; the cortex must run on the device"
        )
    return url.rstrip("/")


class OpenAICompatBackend:
    """OpenAI-compatible ``/v1/completions`` endpoint on the loopback interface.

    Args:
        base_url: for example ``http://127.0.0.1:8080`` (``llama-server``) or
            ``http://127.0.0.1:8000`` (``trtllm-serve``).
        model: model name the server expects.
        timeout_s: request timeout [s].
    """

    def __init__(self, base_url: str, *, model: str = "local", timeout_s: float = 60.0) -> None:
        self._url = _require_loopback(base_url) + "/v1/completions"
        self._model = model
        self._timeout = timeout_s

    def complete(self, prompt: str, *, max_tokens: int) -> Completion:
        body = json.dumps(
            {"model": self._model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}
        ).encode("utf-8")
        request = urllib.request.Request(
            self._url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise BackendUnavailable(f"completion request to {self._url} failed: {exc}") from exc
        try:
            choice = payload["choices"][0]
            text = str(choice["text"])
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendUnavailable(f"unexpected reply from {self._url}") from exc
        tokens = int(payload.get("usage", {}).get("completion_tokens", max_tokens))
        return Completion(text, max(tokens, 1), choice.get("finish_reason") == "stop")


class TokenBucket:
    """Rate limiter for cortical weight passes (one pass per decoded token).

    ``reserve(n, now_us)`` books ``n`` passes and returns how long the caller must wait before
    using them [us]. With a rate of zero nothing may be decoded and ``None`` is returned.
    """

    def __init__(self, rate_per_s: float, *, burst: float = 8.0) -> None:
        if burst <= 0.0:
            raise ValueError("burst must be positive")
        self._rate = max(float(rate_per_s), 0.0)
        self._burst = burst
        self._level = burst
        self._t_us: int | None = None
        self.passes = 0

    @property
    def rate_per_s(self) -> float:
        return self._rate

    def set_rate(self, rate_per_s: float) -> None:
        self._rate = max(float(rate_per_s), 0.0)

    def reserve(self, n: int, now_us: int) -> int | None:
        if n <= 0:
            raise ValueError("n must be positive")
        if self._t_us is not None:
            elapsed = max(now_us - self._t_us, 0) / 1e6
            self._level = min(self._burst, self._level + elapsed * self._rate)
        self._t_us = now_us
        if self._rate <= 0.0:
            return None
        self._level -= n
        self.passes += n
        return 0 if self._level >= 0.0 else round(-self._level / self._rate * 1e6)


class LlmPlanner:
    """``Planner`` on top of a language-model backend, with throttling and one repair round.

    Args:
        backend: local model backend.
        spec: interface specification.
        defaults: values for fields the model leaves out.
        pass_budget: returns the current cortical pass budget [passes/s] (the governor's
            ``cortical_passes_per_s``); ``None`` disables throttling.
        slice_tokens: tokens decoded between two throttle checks.
        max_tokens: decode budget per attempt.
        max_attempts: attempts per request; a failed parse is fed back once per attempt.
        clock_us, sleep_s: time source and sleep (injectable for tests).
    """

    def __init__(
        self,
        backend: LlmBackend,
        spec: InterfaceSpec,
        defaults: PlanDefaults,
        *,
        primitive_names: tuple[str, ...] = (),
        pass_budget: Callable[[], float] | None = None,
        slice_tokens: int = 16,
        max_tokens: int = 512,
        max_attempts: int = 2,
        clock_us: Callable[[], int] | None = None,
        sleep_s: Callable[[float], None] = time.sleep,
    ) -> None:
        if slice_tokens < 1 or max_tokens < slice_tokens or max_attempts < 1:
            raise ValueError("need 1 <= slice_tokens <= max_tokens and max_attempts >= 1")
        self._backend = backend
        self._spec = spec
        self._defaults = defaults
        self._names = primitive_names
        self._budget = pass_budget
        self._slice = slice_tokens
        self._max_tokens = max_tokens
        self._attempts = max_attempts
        self._clock = clock_us or (lambda: time.monotonic_ns() // 1_000)
        self._sleep = sleep_s
        self.bucket = TokenBucket(0.0 if pass_budget is None else pass_budget())
        self.waited_us = 0
        self.failures = 0

    def _throttle(self, passes: int) -> None:
        if self._budget is None:
            return
        self.bucket.set_rate(self._budget())
        wait = self.bucket.reserve(passes, self._clock())
        if wait is None:
            raise PlanError("the governor has denied cortical compute")
        if wait > 0:
            self.waited_us += wait
            self._sleep(wait / 1e6)

    def _generate(self, prompt: str) -> tuple[str, int]:
        text, tokens = "", 0
        self._throttle(1)  # one pass over the weights for the prompt
        while tokens < self._max_tokens:
            budget = min(self._slice, self._max_tokens - tokens)
            self._throttle(budget)  # passes are booked before they are spent
            piece = self._backend.complete(prompt + text, max_tokens=budget)
            text += piece.text
            tokens += piece.tokens
            if piece.finished:
                break
        return text, tokens

    def plan(self, request: PlanRequest) -> PlanResponse:
        prompt = render_request(request, self._spec, self._names)
        spent, error = 0, "no attempt was made"
        for _ in range(self._attempts):
            text, tokens = self._generate(prompt)
            spent += tokens
            try:
                return parse_plan(text, self._spec, request, self._defaults, tokens=spent)
            except PlanError as exc:
                error = str(exc)
                prompt = (
                    f"{prompt}\nYour previous reply was rejected: {error}. Reply again with one "
                    "valid JSON object."
                )
        self.failures += 1
        raise PlanError(f"no valid plan after {self._attempts} attempts: {error}")
