# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""A vision-language cortex (Milestone 17, phase B): ``C_Theta`` on a chat backend with frames.

:class:`VlmPlanner` renders a :class:`~brain_vpa.contracts.rules.PlanRequest` as a system
message (the frames' convention, the limits, the reply's schema) and a user message (the
instruction, the task's goals and the active waypoint in the snapshot's heading frame, the
interrupt and the subcortex's status, ``b_t``, then the snapshot's colour and depth images and
those of its newest keyframes, each with its pose relative to the snapshot). It asks the backend
within a reply budget, parses the reply strictly (:func:`parse_vlm_reply`), admits it
(:mod:`~brain_vpa.cortex.admission`) and, while attempts remain, sends a refusal back with its
reasons for a repair. When the repairs run out and only the legs' lengths were refused, the legs
are split. A plan the planner cannot make raises ``PlanError``; one its deadline ends raises
``PlanTimeout``; one cancelled from another thread raises ``PlanCancelled``.

The planner plans from the snapshot and reads its frames (``requires_snapshot`` and
``requires_frames``): the assembly refuses to attach it to a cortex service without
``require_snapshot`` and ``frames``, and a request without them is refused here too
(``MissingSnapshot``).

Proposition 1 on a chat server. A server decodes at its own rate, so the planner keeps its mean
pass rate under the governor's budget by spacing its calls through a token bucket (one pass for
the prompt before a call, the decoded tokens after it) and by its token limit; the server's own
rate during a call is what the load cell measures (block 3).

The reply's schema (times in seconds, angles in radians)::

    {"milestones": [{"description": str,
                     "subgoal": {"forward_m": num, "left_m": num, "up_m": num},
                     "frame_id": int?, "yaw_rad": num?, "dwell_timeout_s": num?}
                    | {"description": str, "odom_m": {"x": num, "y": num, "z": num},
                       "yaw_rad": num?, "dwell_timeout_s": num?}, ...],
     "enabled_primitives": [int, ...]?, "shield_param_index": int?, "ttl_s": num?}

A ``subgoal`` is in the heading frame of ``frame_id`` (the snapshot's by default); ``odom_m``
in the odometry frame. ``yaw_rad`` is kept only for a leg shorter than ``reaim_min_leg_m``.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from ..contracts.cortical import CortexSnapshot, PlanVerdict, heading_offset
from ..contracts.packets import (
    AllostaticEnvelope,
    InterfaceSpec,
    SymbolicPrecondition,
    quadrotor_px4_sitl_spec,
)
from ..contracts.rules import MilestoneSpec, PlanRequest, PlanResponse
from .admission import AdmissionBounds, AdmissionError, Proposal, admit_request
from .backends import TokenBucket
from .chat import (
    CallControl,
    ChatBackend,
    ChatCompletionsBackend,
    ChatEndpoint,
    ChatMessage,
    ChatReply,
    Clock,
    ImagePart,
    TextPart,
    WallClock,
    frame_images,
)
from .planner import (
    CallScope,
    FallbackPlanner,
    MissingSnapshot,
    MockCortex,
    PlanCancelled,
    PlanError,
    Planner,
    PlanTimeout,
    PreconditionPlanner,
    planner_requirements,
)
from .prompt import (
    PlanDefaults,
    extract_json,
    parse_number,
    parse_plan_fields,
    parse_shield_index,
)
from .tape import RecordingChatBackend

__all__ = [
    "DEFAULT_ENVELOPE",
    "SCHEMA_EXAMPLE",
    "VlmAttempt",
    "VlmPlanner",
    "VlmPrompt",
    "VlmReply",
    "VlmTrace",
    "parse_vlm_reply",
    "render_vlm_request",
    "vlm_mission_planner",
]

SCHEMA_EXAMPLE: Final[str] = (
    '{"milestones":[{"description":"pass left of the pillar",'
    '"subgoal":{"forward_m":2.5,"left_m":1.0,"up_m":0.0}},'
    '{"description":"reach the goal","subgoal":{"forward_m":4.0,"left_m":0.0,"up_m":0.0}}],'
    '"ttl_s":5}'
)
#: The allostatic envelope of a VLM's plan unless its reply states one.
DEFAULT_ENVELOPE = AllostaticEnvelope(
    energy_budget_j=5.0e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=120_000_000
)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _offset_words(offset: npt.ArrayLike) -> str:
    forward, left, up = (float(v) for v in np.asarray(offset, dtype=np.float64)[:3])
    return f"forward {forward:.2f} m, left {left:.2f} m, up {up:.2f} m"


def _goal_line(snapshot: CortexSnapshot, waypoint: npt.ArrayLike) -> str:
    offset = heading_offset(snapshot.pose, np.asarray(waypoint, dtype=np.float64))
    distance = math.hypot(float(offset[0]), float(offset[1]))
    return (
        f"{_offset_words(offset)} ({distance:.2f} m away, yaw {math.degrees(offset[3]):+.0f} deg)"
    )


def _frame_text(snapshot: CortexSnapshot, frame: CortexSnapshot) -> str:
    """Where ``frame`` was captured, in the heading frame of ``snapshot``."""
    pose = frame.pose
    offset = heading_offset(snapshot.pose, np.array([*pose.position_m, pose.yaw_rad]))
    seconds = (snapshot.t_cap_us - frame.t_cap_us) / 1e6
    return (
        f"Frame {frame.frame_id}, captured {seconds:.1f} s before frame {snapshot.frame_id}, "
        f"from {_offset_words(offset)} of frame {snapshot.frame_id}'s position, heading "
        f"{math.degrees(offset[3]):+.0f} deg from its heading:"
    )


@dataclass(frozen=True, slots=True, eq=False)
class VlmPrompt:
    """A rendered request: its two messages and the frames whose images they carry (the
    snapshot's first), which are the frames a subgoal may name."""

    system: ChatMessage
    user: ChatMessage
    frames: tuple[CortexSnapshot, ...]

    @property
    def messages(self) -> tuple[ChatMessage, ChatMessage]:
        return self.system, self.user

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return tuple(frame.frame_id for frame in self.frames)


def render_vlm_request(
    request: PlanRequest,
    spec: InterfaceSpec,
    bounds: AdmissionBounds,
    *,
    primitive_names: Sequence[str] = (),
    keyframe_images: int = 2,
    keyframe_depth: bool = False,
    depth_range_m: float = 8.0,
    sigma_crit: float = 0.30,
) -> VlmPrompt:
    """The system and the user message of a request (module docstring). The request must hold
    a snapshot with its frame; up to ``keyframe_images`` of its newest keyframes with frames
    follow the snapshot's, colour only unless ``keyframe_depth``."""
    snapshot = request.snapshot
    if snapshot is None or snapshot.views is None:
        raise MissingSnapshot("the request holds no snapshot with a frame")
    names = tuple(primitive_names) or tuple(f"primitive {i}" for i in range(spec.n_primitives))
    low, high = bounds.altitude_band_m
    system = ChatMessage.system(
        "You are the planning cortex of an autonomous quadrotor. A fast controller flies the "
        "milestones you give, one after another; a safety shield overrides any unsafe motion. "
        "Reply with one JSON object and nothing else.\n"
        "Frames: you are shown camera frames, each with an id, as a colour image and, for the "
        f"newest, a depth image (brighter is farther; white is {depth_range_m:.0f} m or more). "
        "State each milestone in the heading frame of one of them: forward_m along the camera's "
        "heading, left_m to its left, up_m upward, in metres from where the vehicle was when "
        f"that frame was captured. Without frame_id a subgoal is in frame {snapshot.frame_id}, "
        "the newest. Each milestone's yaw becomes the direction of the leg that reaches it; give "
        f"yaw_rad (relative to the frame's heading, counter-clockwise) only for a leg shorter "
        f"than {bounds.reaim_min_leg_m:.1f} m, a turn on the spot.\n"
        f"Limits: at most {bounds.max_milestones} milestones. Each leg (from the vehicle to the "
        f"first milestone, then from one milestone to the next) at most {bounds.max_leg_m:.1f} m "
        f"long and {bounds.max_leg_climb_m:.1f} m up or down. Every milestone within "
        f"{bounds.fence_radius_m:.0f} m of the odometry origin and between {low:.1f} m and "
        f"{high:.1f} m altitude. The first leg must not head into a sector whose free range is "
        f"below {bounds.min_free_range_m:.1f} m.\n"
        "Primitives: " + "; ".join(f"{i}={name}" for i, name in enumerate(names)) + ". "
        f"Shield parameter sets: 0 (nominal) to {spec.n_shield_param_sets - 1}.\n"
        f"JSON schema by example: {SCHEMA_EXAMPLE}. Optional per milestone: frame_id, yaw_rad, "
        'dwell_timeout_s, or "odom_m": {"x":..,"y":..,"z":..} in the odometry frame instead of '
        "a subgoal. Optional per plan: enabled_primitives, shield_param_index, ttl_s."
    )
    status = snapshot.status
    pose = snapshot.pose
    lines = [f"Instruction: {request.instruction}"]
    task = request.task
    if task is not None and task.goals is not None:
        goals = "; ".join(
            f"{i + 1}: {_goal_line(snapshot, goal)}" for i, goal in enumerate(task.goals)
        )
        lines.append(f"Task goals in the heading frame of frame {snapshot.frame_id}: {goals}.")
    interrupt = request.interrupt
    if interrupt is None:
        lines.append("Situation: mission start, or a plan that answers no interrupt.")
    else:
        origin = f", requested by {request.origin}" if request.origin else ""
        lines.append(
            f"Interrupt: {interrupt.cause.name} (epoch {interrupt.j}){origin}; the controller "
            f"was on milestone {interrupt.m} of the previous plan."
        )
    if status.n_milestones and snapshot.waypoint is not None and snapshot.waypoint.shape[0] >= 4:
        lines.append(
            f"Active milestone {status.m} of {status.n_milestones}: "
            f"{_goal_line(snapshot, snapshot.waypoint)}."
        )
    flags = [f"ladder L{status.level}"]
    if status.attempt:
        flags.append(f"attempt {status.attempt}")
    if status.waiting:
        flags.append("waiting for your plan")
    if status.hold:
        flags.append("holding")
    if status.complete:
        flags.append("plan complete")
    lines.append(
        "Status: " + ", ".join(flags) + f"; {status.since_progress_us / 1e6:.1f} s since the "
        f"last progress; {status.backoffs} shield back-offs since then; "
        f"{status.dwell_us / 1e6:.1f} s on the milestone of {status.dwell_timeout_us / 1e6:.0f} s "
        f"allowed. Altitude {float(pose.position_m[2]):.2f} m, "
        f"{math.hypot(float(pose.position_m[0]), float(pose.position_m[1])):.1f} m from the origin."
    )
    b = snapshot.b
    if b.n_sectors:
        width = math.degrees((b.azimuth_max_rad - b.azimuth_min_rad) / b.n_sectors)
        free = ", ".join(f"{v:.1f}" for v in b.free_range_m)
        lines.append(
            f"Free range per sector of frame {snapshot.frame_id}'s heading ({b.n_sectors} sectors "
            f"of {width:.0f} deg from {math.degrees(b.azimuth_min_rad):.0f} deg, counter-"
            f"clockwise, left positive) [m]: [{free}]; a retrace path "
            f"{'exists' if b.retrace_available else 'does not exist'}."
        )
    lines.append(
        f"Uncertainty: dispersion {status.sigma_bar:.2f} (critical {sigma_crit:.2f}); novelty "
        f"{status.ood:.2f} (above 1: unlike the training data)."
    )
    if request.feedback:
        lines.append(
            "Your last plans, oldest first: "
            + "; ".join(_verdict_text(v) for v in request.feedback)
            + "."
        )
    parts: list[TextPart | ImagePart] = [TextPart("\n".join(lines) + "\n")]
    parts.append(TextPart(f"Frame {snapshot.frame_id}, the newest:"))
    parts.extend(frame_images(snapshot.views, depth=True, label=f"frame {snapshot.frame_id}"))
    older = [
        kf for kf in request.keyframes if kf.views is not None and kf.frame_id != snapshot.frame_id
    ]
    shown = older[len(older) - min(keyframe_images, len(older)) :]
    for frame in shown:
        views = frame.views
        if views is None:  # filtered above; kept for the type checker
            continue
        parts.append(TextPart(_frame_text(snapshot, frame)))
        parts.extend(frame_images(views, depth=keyframe_depth, label=f"frame {frame.frame_id}"))
    return VlmPrompt(system, ChatMessage("user", tuple(parts)), (snapshot, *shown))


def _verdict_text(verdict: PlanVerdict) -> str:
    """One verdict of the D-bus as the model reads it."""
    text = f"plan {verdict.k} (epoch {verdict.ack}) "
    if verdict.accepted:
        text += "was installed"
    else:
        text += f"was refused: {verdict.verdict.replace('_', ' ')}"
    if verdict.d_stale is not None:
        text += f", scene change {verdict.d_stale:.2f}"
    if verdict.retrieved:
        text += ", milestones " + ", ".join(str(i + 1) for i in verdict.retrieved)
        text += " replaced from memory"
    return text


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class VlmReply:
    """A reply that parsed: its proposals and its plan-level fields."""

    proposals: tuple[Proposal, ...]
    enabled_primitives: tuple[int, ...] | None
    envelope: AllostaticEnvelope
    ttl_us: int
    shield_param_index: int


def _xyz(value: Any, keys: tuple[str, str, str], name: str) -> tuple[float, float, float]:
    if not isinstance(value, dict):
        raise PlanError(f"{name} must be an object with {', '.join(keys)}")
    missing = [k for k in keys if k not in value]
    if missing:
        raise PlanError(f"{name} needs {', '.join(missing)}")
    a, b, c = (parse_number(value[k], f"{name}.{k}") for k in keys)
    return a, b, c


def _proposal(item: Any, index: int, default_frame: int, defaults: PlanDefaults) -> Proposal:
    name = f"milestones[{index}]"
    if not isinstance(item, dict):
        raise PlanError(f"{name} must be an object")
    description = item.get("description")
    if not isinstance(description, str) or not description.strip():
        raise PlanError(f"{name}.description must be a non-empty string")
    subgoal, odom = item.get("subgoal"), item.get("odom_m")
    if (subgoal is None) == (odom is None):
        raise PlanError(f"{name} needs exactly one of subgoal and odom_m")
    frame: int | None
    if subgoal is not None:
        position = _xyz(subgoal, ("forward_m", "left_m", "up_m"), f"{name}.subgoal")
        raw_frame = item.get("frame_id", default_frame)
        if isinstance(raw_frame, bool) or not isinstance(raw_frame, int) or raw_frame < 0:
            raise PlanError(f"{name}.frame_id must be the id of a frame shown")
        frame = raw_frame
    else:
        if item.get("frame_id") is not None:
            raise PlanError(f"{name}: odom_m is in the odometry frame and takes no frame_id")
        position = _xyz(odom, ("x", "y", "z"), f"{name}.odom_m")
        frame = None
    yaw = None if item.get("yaw_rad") is None else parse_number(item["yaw_rad"], f"{name}.yaw_rad")
    timeout_us = defaults.dwell_timeout_us
    if item.get("dwell_timeout_s") is not None:
        timeout_us = round(
            parse_number(item["dwell_timeout_s"], f"{name}.dwell_timeout_s", low=0.1) * 1e6
        )
    return Proposal(description.strip(), position, frame, yaw, timeout_us)


def parse_vlm_reply(
    text: str,
    spec: InterfaceSpec,
    defaults: PlanDefaults,
    *,
    default_frame: int,
    max_milestones: int,
) -> VlmReply:
    """Parse a reply of the module's schema. Raises ``PlanError`` with a reason for the repair
    round; where the milestones are is admission's to judge."""
    data = extract_json(text)
    raw = data.get("milestones")
    if not isinstance(raw, list) or not raw:
        raise PlanError("milestones must be a non-empty list")
    if len(raw) > max_milestones:
        raise PlanError(f"at most {max_milestones} milestones are allowed")
    proposals = tuple(_proposal(item, i, default_frame, defaults) for i, item in enumerate(raw))
    fields = parse_plan_fields(data, spec, defaults)
    return VlmReply(
        proposals=proposals,
        enabled_primitives=fields.enabled_primitives,
        envelope=fields.envelope,
        ttl_us=fields.ttl_us,
        shield_param_index=parse_shield_index(data, spec),
    )


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class VlmAttempt:
    """One call of a plan: its time [us], tokens and what became of its reply."""

    elapsed_us: int
    first_token_us: int | None
    completion_tokens: int
    prompt_tokens: int | None
    finish_reason: str
    outcome: str


@dataclass(frozen=True, slots=True)
class VlmTrace:
    """One plan of the planner, for reports: the request it answered, its attempts, whether a
    leg was split, and how it ended (``admitted``, ``split``, ``refused``, ``unparsable``,
    ``timeout``, ``cancelled``, ``failed``)."""

    epoch: int
    t_us: int
    frames: tuple[int, ...]
    images: int
    attempts: tuple[VlmAttempt, ...]
    outcome: str
    error: str | None
    elapsed_us: int
    waited_us: int


class VlmPlanner:
    """``Planner`` on a chat backend with frames (module docstring).

    Args:
        backend: the chat backend (:class:`~brain_vpa.cortex.chat.ChatCompletionsBackend`, or a
            scripted double).
        spec: interface specification.
        defaults: values for fields the reply leaves out.
        bounds: admission's limits; the request's task narrows them, the specification caps
            the milestones.
        primitive_names: a name per primitive token.
        max_tokens: the token limit of a call.
        max_attempts: calls per plan, the first and its repairs.
        reply_budget_us: time a plan may take, waits and repairs included [us]: 12 s, below the
            15 s ``T_C^max`` of an L3 replan, which also covers composition and the pipe.
        clock: the time of the budget and of every wait (a wall clock by default).
        pass_budget: the governor's cortical passes per second (Proposition 1), or None.
        keyframe_images, keyframe_depth: keyframes shown after the snapshot.
        depth_range_m: the depth range of the frames [m].
        sigma_crit: the dispersion stated as critical in the prompt.
    """

    requires_snapshot: Final = True
    requires_frames: Final = True

    def __init__(
        self,
        backend: ChatBackend,
        spec: InterfaceSpec,
        defaults: PlanDefaults,
        *,
        bounds: AdmissionBounds | None = None,
        primitive_names: Sequence[str] = (),
        max_tokens: int = 512,
        max_attempts: int = 2,
        reply_budget_us: int = 12_000_000,
        clock: Clock | None = None,
        pass_budget: Callable[[], float] | None = None,
        keyframe_images: int = 2,
        keyframe_depth: bool = False,
        depth_range_m: float = 8.0,
        sigma_crit: float = 0.30,
    ) -> None:
        if max_tokens < 1 or max_attempts < 1 or reply_budget_us <= 0 or keyframe_images < 0:
            raise ValueError(
                "need max_tokens >= 1, max_attempts >= 1, reply_budget_us > 0, keyframe_images >= 0"
            )
        self._backend = backend
        self._spec = spec
        self._defaults = defaults
        self._bounds = bounds if bounds is not None else AdmissionBounds()
        self._names = tuple(primitive_names)
        self._max_tokens = int(max_tokens)
        self._attempts = int(max_attempts)
        self._budget_us = int(reply_budget_us)
        self._clock: Clock = clock if clock is not None else WallClock()
        self._pass_budget = pass_budget
        self.bucket = TokenBucket(0.0 if pass_budget is None else float(pass_budget()))
        self._keyframes = int(keyframe_images)
        self._keyframe_depth = bool(keyframe_depth)
        self._depth_range_m = float(depth_range_m)
        self._sigma_crit = float(sigma_crit)
        self._lock = threading.Lock()
        self._control: CallControl | None = None
        self._scope: CallScope | None = None
        self.traces: collections.deque[VlmTrace] = collections.deque(maxlen=64)

    @property
    def bounds(self) -> AdmissionBounds:
        return self._bounds

    @property
    def last_trace(self) -> VlmTrace | None:
        return self.traces[-1] if self.traces else None

    def cancel(self) -> None:
        """Cancel the plan being made (any thread): its call ends with ``PlanCancelled``."""
        with self._lock:
            control = self._control
        if control is not None:
            control.cancel()

    def last_call(self) -> dict[str, Any]:
        """What the last plan was: its outcome, its attempts, the time to the first token of
        its first call and the waits of Proposition 1 [us] (the worker's report)."""
        trace = self.last_trace
        if trace is None:
            return {}
        first = trace.attempts[0].first_token_us if trace.attempts else None
        return {
            "outcome": trace.outcome,
            "attempts": len(trace.attempts),
            "first_token_us": first,
            "waited_us": trace.waited_us,
            "elapsed_us": trace.elapsed_us,
        }

    def bind_scope(self, scope: CallScope | None) -> None:
        """Bind a caller's scope to the next plans (:func:`~brain_vpa.cortex.planner.bound_call`):
        cancelling it cancels the plan, and the plan ends by its deadline."""
        self._scope = scope

    def _before_call(self, control: CallControl) -> int:
        """Book the prompt's pass and wait until the bucket allows it (the decoded tokens of
        earlier calls included); the wait [us]."""
        if self._pass_budget is None:
            return 0
        self.bucket.set_rate(float(self._pass_budget()))
        wait = self.bucket.reserve(1, control.now_us())
        if wait is None:
            raise PlanError("the governor has denied cortical compute")
        if wait > 0:
            if control.clock.wait_until(control.now_us() + wait, control):
                raise PlanCancelled("the request was superseded")
            control.check()
        return wait

    def _after_call(self, tokens: int, control: CallControl) -> None:
        """Book the decoded tokens: the next call waits for them, this plan does not."""
        if self._pass_budget is not None:
            self.bucket.set_rate(float(self._pass_budget()))
            self.bucket.reserve(max(int(tokens), 1), control.now_us())

    def plan(self, request: PlanRequest) -> PlanResponse:
        snapshot = request.snapshot
        if snapshot is None or snapshot.views is None:
            raise MissingSnapshot(
                "this planner plans from the snapshot's frame: attach it with "
                "require_snapshot=True and frames=True"
            )
        bounds = self._bounds.narrowed(request.task).capped(self._spec.max_milestones)
        prompt = render_vlm_request(
            request,
            self._spec,
            bounds,
            primitive_names=self._names,
            keyframe_images=self._keyframes,
            keyframe_depth=self._keyframe_depth,
            depth_range_m=self._depth_range_m,
            sigma_crit=self._sigma_crit,
        )
        frames = {frame.frame_id: frame.pose for frame in prompt.frames}
        messages: list[ChatMessage] = list(prompt.messages)
        start = self._clock.now_us()
        budget = self._budget_us
        if request.reply_budget_us is not None:
            budget = min(budget, request.reply_budget_us)
        scope = self._scope
        left = None if scope is None else scope.remaining_us()
        if left is not None:  # a duration: the scope's clock may not be this planner's
            budget = min(budget, max(int(left), 0))
        control = CallControl(start + budget, clock=self._clock)
        unbind = None if scope is None else scope.on_cancel(control.cancel)
        with self._lock:
            self._control = control
        attempts: list[VlmAttempt] = []
        record = {"spent": 0, "waited": 0}

        def finish(result: str, message: str | None) -> None:
            self.traces.append(
                VlmTrace(
                    epoch=request.epoch,
                    t_us=request.t_us,
                    frames=prompt.frame_ids,
                    images=len(prompt.user.images),
                    attempts=tuple(attempts),
                    outcome=result,
                    error=message,
                    elapsed_us=self._clock.now_us() - start,
                    waited_us=record["waited"],
                )
            )

        try:
            return self._attempts_for(
                request, prompt, bounds, frames, messages, control, attempts, record, finish
            )
        except PlanCancelled as exc:
            finish("cancelled", str(exc))
            raise
        except PlanTimeout as exc:
            finish("timeout", str(exc))
            raise
        except AdmissionError:
            raise  # its trace is written
        except PlanError as exc:
            finish("failed", str(exc))
            raise
        finally:
            with self._lock:
                self._control = None
            if unbind is not None:
                unbind()

    def _attempts_for(
        self,
        request: PlanRequest,
        prompt: VlmPrompt,
        bounds: AdmissionBounds,
        frames: Mapping[int, Any],
        messages: list[ChatMessage],
        control: CallControl,
        attempts: list[VlmAttempt],
        record: dict[str, int],
        finish: Callable[[str, str | None], None],
    ) -> PlanResponse:
        """The calls of one plan: each reply parsed and admitted, a refusal sent back."""
        snapshot = prompt.frames[0]
        error, outcome = "no attempt was made", "failed"
        refused: VlmReply | None = None
        refusals: tuple[Any, ...] = ()
        for attempt in range(self._attempts):
            record["waited"] += self._before_call(control)
            reply = self._backend.chat(messages, max_tokens=self._max_tokens, control=control)
            record["spent"] += reply.completion_tokens
            self._after_call(reply.completion_tokens, control)
            try:
                parsed = parse_vlm_reply(
                    reply.text,
                    self._spec,
                    self._defaults,
                    default_frame=snapshot.frame_id,
                    max_milestones=bounds.max_milestones,
                )
            except PlanError as exc:
                cut = (
                    " (the reply was cut off at the token limit: shorten it)"
                    if reply.finish_reason == "length"
                    else ""
                )
                error, outcome = f"{exc}{cut}", "unparsable"
                attempts.append(_attempt(reply, f"unparsable: {error}"))
            else:
                verdict = admit_request(parsed.proposals, request, bounds, frames=frames)
                if verdict.plan is not None:
                    attempts.append(_attempt(reply, "admitted"))
                    finish("admitted", None)
                    return _response(verdict.plan, parsed, record["spent"])
                refused, refusals = parsed, verdict.refusals
                error, outcome = verdict.message(), "refused"
                attempts.append(_attempt(reply, f"refused: {error}"))
            if attempt + 1 < self._attempts:
                messages += [
                    ChatMessage.assistant(reply.text),
                    ChatMessage.user(
                        f"Your plan was refused: {error}. Reply again with one corrected JSON "
                        "object."
                    ),
                ]
        if refused is not None and outcome == "refused" and bounds.split:
            verdict = admit_request(refused.proposals, request, bounds, frames=frames, split=True)
            if verdict.plan is not None:
                finish("split", error)
                return _response(verdict.plan, refused, record["spent"])
            error, refusals = verdict.message(), verdict.refusals
        finish(outcome, error)
        raise AdmissionError(
            f"no admissible plan after {self._attempts} attempts: {error}", refusals
        )


def _attempt(reply: ChatReply, outcome: str) -> VlmAttempt:
    return VlmAttempt(
        elapsed_us=reply.elapsed_us,
        first_token_us=reply.first_token_us,
        completion_tokens=reply.completion_tokens,
        prompt_tokens=reply.prompt_tokens,
        finish_reason=reply.finish_reason,
        outcome=outcome,
    )


def _response(plan: Any, parsed: VlmReply, tokens: int) -> PlanResponse:
    milestones = tuple(
        MilestoneSpec(
            description=description,
            waypoint=tuple(float(v) for v in waypoint),
            dwell_timeout_us=int(dwell),
        )
        for description, waypoint, dwell in zip(
            plan.descriptions, plan.waypoints, plan.dwell_timeouts_us, strict=True
        )
    )
    return PlanResponse(
        milestones=milestones,
        envelope=parsed.envelope,
        enabled_primitives=parsed.enabled_primitives,
        shield_param_index=parsed.shield_param_index,
        ttl_us=parsed.ttl_us,
        tokens=int(tokens),
    )


@planner_requirements(snapshot=True, frames=True)
def vlm_mission_planner(
    waypoints: Sequence[Sequence[float]],
    *,
    endpoint: Mapping[str, Any],
    min_free_range_m: float = 1.0,
    precondition: SymbolicPrecondition | None = None,
    bounds: Mapping[str, Any] | None = None,
    primitive_names: Sequence[str] = (),
    n_primitives: int | None = None,
    max_tokens: int = 512,
    max_attempts: int = 2,
    reply_budget_us: int = 12_000_000,
    keyframe_images: int = 2,
    pass_budget: Callable[[], float] | None = None,
    tape_path: str | None = None,
) -> Planner:
    """The cortex of a mission with a VLM: :class:`VlmPlanner` on the chat endpoint
    ``endpoint`` (:class:`~brain_vpa.cortex.chat.ChatEndpoint`'s settings), then
    :class:`~brain_vpa.cortex.planner.MockCortex` over the mission's waypoints when the VLM has
    no plan, with ``precondition`` on every milestone when it is given. A process cortex builds
    it in its worker (``planner_path="brain_vpa.cortex.vlm:vlm_mission_planner"``), which never
    imports torch; the factory says it needs the snapshot and its frames. The worker passes the
    governor's pass budget as ``pass_budget`` (Proposition 1); with ``tape_path`` every chat call
    is appended to that tape (:mod:`brain_vpa.cortex.tape`), for a replay in lockstep."""
    spec = quadrotor_px4_sitl_spec()
    if n_primitives is not None:
        spec = dataclasses.replace(spec, n_primitives=int(n_primitives))
    settings = {"min_free_range_m": float(min_free_range_m), **dict(bounds or {})}
    backend: ChatBackend = ChatCompletionsBackend(ChatEndpoint.from_mapping(endpoint))
    if tape_path is not None:
        backend = RecordingChatBackend(backend, tape_path)
    vlm = VlmPlanner(
        backend,
        spec,
        PlanDefaults(envelope=DEFAULT_ENVELOPE),
        bounds=AdmissionBounds(**settings),
        primitive_names=primitive_names,
        max_tokens=max_tokens,
        max_attempts=max_attempts,
        reply_budget_us=reply_budget_us,
        keyframe_images=keyframe_images,
        pass_budget=pass_budget,
    )
    mock = MockCortex(
        [(float(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in waypoints],
        min_free_range_m=min_free_range_m,
    )
    chain: Planner = FallbackPlanner((vlm, mock), names=("vlm", "mock"))
    return chain if precondition is None else PreconditionPlanner(chain, precondition)
