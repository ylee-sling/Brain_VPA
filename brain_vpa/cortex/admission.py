# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Metric admission of a cortical plan (Milestone 17, phase B): where a VLM's milestones are,
checked before anything reaches the flying process.

A VLM states each milestone as a point in the heading frame of a frame it was shown (x forward,
y left, z up from where the vehicle was at that frame's capture), or in the odometry frame.
Admission

1. anchors each point at its frame's capture pose (:func:`~brain_vpa.contracts.cortical.
   anchor_waypoint`), once, into the odometry frame, where a waypoint stays valid while the
   vehicle moves (I3);
2. gives each milestone the yaw of the leg that approaches it (Y2, as ``MockCortex.aimed``): a
   vehicle that faces its travel then arrives facing the waypoint's yaw, which the pose test
   asks for. A leg shorter than ``reaim_min_leg_m`` keeps the stated yaw (a turn on the spot),
   else the heading before it;
3. checks what neither the composer nor the D-bus checks (finding 3 of the audit): the count
   of milestones against the specification; the fence and the altitude band (the PX4 envelope's,
   narrowed by the task's); each leg's horizontal length and climb against the lower pilot's
   training (the support of the goal feature in run 5's held-out episodes, the data run 6's
   weights were calibrated on: block 2, 2026-12-31); and the first leg's sector against
   ``b_t``, A3's rule at planning time.

A bound is met within ``BOUND_TOLERANCE_M``: the calibrated leg of 4.0 m is the mission's own
leg, and float64 anchoring puts a stated 4.0 m up to a few 1e-15 m past it.

Every refusal carries a reason, worded for the planner's repair round. An over-long leg (or a
steep one) is split into equal parts, only when the repairs have run out: every part is an
approach, and the approaches are where run 6's flights stalled (J41).

Like the rest of the cortex it runs in the worker process, on NumPy and the contracts only.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from ..contracts.cortical import TaskSpec, anchor_waypoint
from ..contracts.packets import ShieldConstraintSummary
from ..contracts.rules import PlanRequest
from ..contracts.world import Pose, leg_bearing
from .planner import PlanError

__all__ = [
    "BOUND_TOLERANCE_M",
    "SPLITTABLE",
    "AdmissionBounds",
    "AdmissionError",
    "AdmissionReason",
    "AdmissionVerdict",
    "AdmittedPlan",
    "Proposal",
    "Refusal",
    "admit",
    "admit_request",
    "shown_frames",
]

F64 = npt.NDArray[np.float64]


class AdmissionReason(enum.Enum):
    """Why admission refused a plan or one of its milestones."""

    MILESTONE_COUNT = "milestone_count"  #: none, or more than the specification allows
    NOT_FINITE = "not_finite"  #: a coordinate or a yaw that is not a finite number
    UNKNOWN_FRAME = "unknown_frame"  #: a frame the planner was not shown
    OUTSIDE_FENCE = "outside_fence"  #: farther from the odometry origin than the fence
    OUTSIDE_ALTITUDE = "outside_altitude"  #: outside the altitude band
    LEG_TOO_LONG = "leg_too_long"  #: a leg longer horizontally than the pilot was trained on
    CLIMB_TOO_STEEP = "climb_too_steep"  #: a leg that climbs or descends more than that
    FIRST_LEG_BLOCKED = "first_leg_blocked"  #: the first leg heads into a blocked sector (A3)


#: Refusals that a split of the leg resolves.
SPLITTABLE: Final[frozenset[AdmissionReason]] = frozenset(
    {AdmissionReason.LEG_TOO_LONG, AdmissionReason.CLIMB_TOO_STEEP}
)


@dataclass(frozen=True, slots=True)
class Refusal:
    """One reason a plan was refused.

    Attributes:
        reason: the check that failed.
        milestone: the milestone's index (0-based), or -1 for the plan as a whole.
        detail: what was found, in words for the planner.
    """

    reason: AdmissionReason
    milestone: int
    detail: str

    def message(self) -> str:
        if self.milestone < 0:
            return self.detail
        return f"milestone {self.milestone + 1}: {self.detail}"


class AdmissionError(PlanError):
    """No admissible plan: the refusals of the last attempt."""

    def __init__(self, message: str, refusals: Sequence[Refusal] = ()) -> None:
        super().__init__(message)
        self.refusals = tuple(refusals)


BOUND_TOLERANCE_M: Final = 1e-9
"""A bound is met within this [m]: far above float64's rounding in anchoring (about 1e-14 m at
the fence) and far below anything a vehicle does. Without it a stated 4.0 m leg is refused from
one capture pose in five, and a split adds a part to a leg it leaves whole."""


@dataclass(frozen=True, slots=True, kw_only=True)
class AdmissionBounds:
    """What an admitted plan stays within.

    Attributes:
        fence_radius_m: horizontal distance from the odometry origin [m] (the PX4 envelope's
            ``fence_radius_m``).
        altitude_band_m: lowest and highest altitude [m] (the PX4 envelope's).
        max_leg_m: horizontal length of a leg [m]. Block 2 (2026-12-31): the 99th percentile of
            the goal feature's horizontal length at the leg starts of run 5's held-out episodes,
            4.01 m (111 legs), rounded down to 0.1 m. A later leg starts where the gate fired,
            up to the arrival radius short; the held-out legs were seen at most 0.44 m longer
            than planned, inside both training rounds' support (4.48 and 5.04 m at the 99th
            percentile), so the bound takes no margin for it.
        max_leg_climb_m: climb or descent of a leg [m]. Block 2: the 99th percentile of the
            goal feature's height at the same leg starts, 0.04 m, rounded up to 0.1 m: the
            pilot was trained at 1.51 m (1.56 m at most) and never climbed.
        min_free_range_m: free range of the first leg's sector in ``b_t`` [m] (A3; the D-bus's
            ``min_free_range_m``).
        max_milestones: milestones of a plan (the specification's ``max_milestones``).
        reaim_min_leg_m: a shorter leg keeps the stated yaw (Y2) [m].
        split: split over-long and steep legs once the repairs have run out.
    """

    fence_radius_m: float = 50.0
    altitude_band_m: tuple[float, float] = (0.3, 10.0)
    max_leg_m: float = 4.0
    max_leg_climb_m: float = 0.1
    min_free_range_m: float = 1.0
    max_milestones: int = 8
    reaim_min_leg_m: float = 1.0
    split: bool = True

    def __post_init__(self) -> None:
        for name in ("fence_radius_m", "max_leg_m", "max_leg_climb_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("min_free_range_m", "reaim_min_leg_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        band = tuple(float(v) for v in self.altitude_band_m)
        if len(band) != 2 or not all(math.isfinite(v) for v in band) or not band[0] < band[1]:
            raise ValueError("altitude_band_m must be (lowest, highest) with lowest < highest")
        object.__setattr__(self, "altitude_band_m", band)
        if isinstance(self.max_milestones, bool) or int(self.max_milestones) < 1:
            raise ValueError("max_milestones must be >= 1")

    def narrowed(self, task: TaskSpec | None) -> AdmissionBounds:
        """These bounds within the task's fence and altitude band: a task narrows the
        platform's limits and never widens them. A band that leaves no altitude is a
        ``PlanError``."""
        if task is None:
            return self
        fence = self.fence_radius_m
        if task.fence_radius_m is not None:
            fence = min(fence, task.fence_radius_m)
        low, high = self.altitude_band_m
        if task.altitude_band_m is not None:
            low, high = max(low, task.altitude_band_m[0]), min(high, task.altitude_band_m[1])
            if not low < high:
                raise PlanError(
                    f"the task's altitude band {task.altitude_band_m} leaves no altitude inside "
                    f"the platform's {self.altitude_band_m}"
                )
        return dataclasses.replace(self, fence_radius_m=fence, altitude_band_m=(low, high))

    def capped(self, max_milestones: int) -> AdmissionBounds:
        """These bounds with at most ``max_milestones`` milestones."""
        return dataclasses.replace(self, max_milestones=min(self.max_milestones, max_milestones))


@dataclass(frozen=True, slots=True)
class Proposal:
    """One milestone as a planner states it, before admission.

    Attributes:
        description: the milestone in words.
        position_m: ``(forward, left, up)`` in the heading frame of ``frame_id`` [m], or
            ``(x, y, z)`` in the odometry frame when ``frame_id`` is None.
        frame_id: the frame whose capture pose the position is relative to, or None.
        yaw_rad: the milestone's yaw relative to that frame's heading (absolute in the odometry
            frame), used for a leg shorter than ``reaim_min_leg_m``; None: no stated yaw.
        dwell_timeout_us: ``T_dw`` of the milestone [us].
    """

    description: str
    position_m: tuple[float, float, float]
    frame_id: int | None
    yaw_rad: float | None
    dwell_timeout_us: int


@dataclass(frozen=True, slots=True, eq=False)
class AdmittedPlan:
    """An admitted plan, in the odometry frame.

    Attributes:
        waypoints: ``(M, 4)`` float64, ``(x, y, z, yaw)`` [m, m, m, rad].
        descriptions: a description per milestone.
        dwell_timeouts_us: ``T_dw`` per milestone [us].
        sources: the proposal each milestone came from (several after a split).
        split: a leg was split.
    """

    waypoints: F64
    descriptions: tuple[str, ...]
    dwell_timeouts_us: tuple[int, ...]
    sources: tuple[int, ...]
    split: bool


@dataclass(frozen=True, slots=True)
class AdmissionVerdict:
    """The admitted plan, or the refusals (every one found, so that a repair can fix them all)."""

    plan: AdmittedPlan | None
    refusals: tuple[Refusal, ...]

    @property
    def admitted(self) -> bool:
        return self.plan is not None

    @property
    def splittable(self) -> bool:
        """Refused only for legs that a split would resolve."""
        return bool(self.refusals) and all(r.reason in SPLITTABLE for r in self.refusals)

    def message(self) -> str:
        return "; ".join(r.message() for r in self.refusals)


def _refused(*refusals: Refusal) -> AdmissionVerdict:
    return AdmissionVerdict(None, tuple(refusals))


def _wrap(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def _approach_yaws(
    start: Pose, points: F64, stated: Sequence[float | None], reaim_min_leg_m: float
) -> F64:
    """Y2: the bearing of each milestone's approach leg; a shorter leg than ``reaim_min_leg_m``
    keeps the stated yaw, or the heading before it."""
    yaws = np.empty(points.shape[0], dtype=np.float64)
    previous_xy = start.position_m[:2]
    heading = float(start.yaw_rad)
    for i in range(points.shape[0]):
        bearing = leg_bearing(previous_xy, points[i, :2], min_length_m=reaim_min_leg_m)
        given = stated[i]
        heading = bearing if bearing is not None else (heading if given is None else given)
        yaws[i] = _wrap(heading)
        previous_xy = points[i, :2]
    return yaws


def _split(
    start: Pose, points: F64, yaws: F64, proposals: Sequence[Proposal], bounds: AdmissionBounds
) -> AdmittedPlan:
    """Each over-long or steep leg in equal parts, each within the bounds; a part keeps its
    leg's yaw (the parts of a leg are collinear)."""
    out_points: list[F64] = []
    out_yaws: list[float] = []
    descriptions: list[str] = []
    dwell: list[int] = []
    sources: list[int] = []
    previous = start.position_m.astype(np.float64)
    for i, proposal in enumerate(proposals):
        delta = points[i] - previous
        horizontal = math.hypot(float(delta[0]), float(delta[1]))
        parts = max(
            1,
            math.ceil((horizontal - BOUND_TOLERANCE_M) / bounds.max_leg_m),
            math.ceil((abs(float(delta[2])) - BOUND_TOLERANCE_M) / bounds.max_leg_climb_m),
        )
        while (
            horizontal / parts > bounds.max_leg_m + BOUND_TOLERANCE_M
            or abs(float(delta[2])) / parts > bounds.max_leg_climb_m + BOUND_TOLERANCE_M
        ):
            parts += 1  # guards the division's rounding
        for k in range(1, parts + 1):
            out_points.append(previous + delta * (k / parts))
            out_yaws.append(float(yaws[i]))
            text = proposal.description
            descriptions.append(text if parts == 1 else f"{text} (part {k} of {parts})")
            dwell.append(proposal.dwell_timeout_us)
            sources.append(i)
        previous = points[i]
    stacked = np.column_stack([np.stack(out_points), np.asarray(out_yaws, dtype=np.float64)])
    return AdmittedPlan(stacked, tuple(descriptions), tuple(dwell), tuple(sources), True)


def admit(
    proposals: Sequence[Proposal],
    *,
    start: Pose,
    frames: Mapping[int, Pose],
    summary: ShieldConstraintSummary | None,
    bounds: AdmissionBounds,
    split: bool = False,
) -> AdmissionVerdict:
    """Anchor, aim and check ``proposals`` (module docstring).

    Args:
        proposals: the milestones in order.
        start: where the first leg starts: the snapshot's capture pose.
        frames: the capture pose of every frame the planner was shown, by ``frame_id``.
        summary: ``b_t`` at the snapshot, for the first leg's sector (None: not checked).
        bounds: the limits.
        split: split over-long and steep legs instead of refusing them (the fallback).
    """
    n = len(proposals)
    if not 1 <= n <= bounds.max_milestones:
        return _refused(
            Refusal(
                AdmissionReason.MILESTONE_COUNT,
                -1,
                f"the plan has {n} milestones; between 1 and {bounds.max_milestones} are allowed",
            )
        )
    refusals: list[Refusal] = []
    points = np.zeros((n, 3), dtype=np.float64)
    stated: list[float | None] = [None] * n
    for i, proposal in enumerate(proposals):
        values = np.asarray(proposal.position_m, dtype=np.float64)
        yaw = proposal.yaw_rad
        if (
            values.shape != (3,)
            or not bool(np.isfinite(values).all())
            or (yaw is not None and not math.isfinite(float(yaw)))
        ):
            refusals.append(
                Refusal(
                    AdmissionReason.NOT_FINITE, i, "its position and yaw must be finite numbers"
                )
            )
            continue
        if proposal.frame_id is None:
            points[i] = values
            stated[i] = None if yaw is None else _wrap(float(yaw))
            continue
        pose = frames.get(proposal.frame_id)
        if pose is None:
            shown = ", ".join(str(f) for f in sorted(frames)) or "none"
            refusals.append(
                Refusal(
                    AdmissionReason.UNKNOWN_FRAME,
                    i,
                    f"frame {proposal.frame_id} is not one of the frames shown ({shown})",
                )
            )
            continue
        anchored = anchor_waypoint(
            pose, values, relative_yaw_rad=0.0 if yaw is None else float(yaw)
        )
        points[i] = anchored[:3]
        stated[i] = None if yaw is None else float(anchored[3])
    if refusals:
        return _refused(*refusals)
    yaws = _approach_yaws(start, points, stated, bounds.reaim_min_leg_m)
    low, high = bounds.altitude_band_m
    previous = start.position_m.astype(np.float64)
    for i in range(n):
        x, y, z = (float(v) for v in points[i])
        radius = math.hypot(x, y)
        if radius > bounds.fence_radius_m + BOUND_TOLERANCE_M:
            refusals.append(
                Refusal(
                    AdmissionReason.OUTSIDE_FENCE,
                    i,
                    f"it lies {radius:.2f} m from the origin, outside the fence of "
                    f"{bounds.fence_radius_m:.2f} m",
                )
            )
        if not low - BOUND_TOLERANCE_M <= z <= high + BOUND_TOLERANCE_M:
            refusals.append(
                Refusal(
                    AdmissionReason.OUTSIDE_ALTITUDE,
                    i,
                    f"its altitude {z:.2f} m is outside {low:.2f}-{high:.2f} m",
                )
            )
        leg = math.hypot(x - float(previous[0]), y - float(previous[1]))
        if leg > bounds.max_leg_m + BOUND_TOLERANCE_M:
            refusals.append(
                Refusal(
                    AdmissionReason.LEG_TOO_LONG,
                    i,
                    f"its leg is {leg:.2f} m long, more than {bounds.max_leg_m:.2f} m",
                )
            )
        climb = z - float(previous[2])
        if abs(climb) > bounds.max_leg_climb_m + BOUND_TOLERANCE_M:
            refusals.append(
                Refusal(
                    AdmissionReason.CLIMB_TOO_STEEP,
                    i,
                    f"its leg climbs {climb:+.2f} m, more than {bounds.max_leg_climb_m:.2f} m "
                    "up or down",
                )
            )
        previous = points[i]
    if summary is not None and summary.n_sectors:
        dx = float(points[0, 0] - start.position_m[0])
        dy = float(points[0, 1] - start.position_m[1])
        if math.hypot(dx, dy) >= 1e-6:
            bearing = math.atan2(dy, dx) - float(start.yaw_rad)
            free = summary.free_range_at(bearing)
            if free is not None and free < bounds.min_free_range_m - BOUND_TOLERANCE_M:
                refusals.append(
                    Refusal(
                        AdmissionReason.FIRST_LEG_BLOCKED,
                        0,
                        f"the first leg heads {math.degrees(_wrap(bearing)):+.0f} deg from the "
                        f"heading into a sector with {free:.2f} m of free range, less than "
                        f"{bounds.min_free_range_m:.2f} m",
                    )
                )
    verdict = _refused(*refusals) if refusals else None
    if verdict is not None and not (split and verdict.splittable):
        return verdict
    if verdict is not None:
        plan = _split(start, points, yaws, proposals, bounds)
        if plan.waypoints.shape[0] > bounds.max_milestones:
            return _refused(
                Refusal(
                    AdmissionReason.MILESTONE_COUNT,
                    -1,
                    f"splitting the long legs gives {plan.waypoints.shape[0]} milestones, more "
                    f"than {bounds.max_milestones}",
                ),
                *refusals,
            )
        return AdmissionVerdict(plan, ())
    return AdmissionVerdict(
        AdmittedPlan(
            np.column_stack([points, yaws]),
            tuple(p.description for p in proposals),
            tuple(p.dwell_timeout_us for p in proposals),
            tuple(range(n)),
            False,
        ),
        (),
    )


def shown_frames(request: PlanRequest) -> dict[int, Pose]:
    """The capture pose of each frame the request holds: its snapshot and its keyframes."""
    frames: dict[int, Pose] = {kf.frame_id: kf.pose for kf in request.keyframes}
    if request.snapshot is not None:
        frames[request.snapshot.frame_id] = request.snapshot.pose
    return frames


def admit_request(
    proposals: Sequence[Proposal],
    request: PlanRequest,
    bounds: AdmissionBounds,
    *,
    frames: Mapping[int, Pose] | None = None,
    split: bool = False,
) -> AdmissionVerdict:
    """:func:`admit` for a request: the first leg from the snapshot's capture pose, ``b_t`` of
    the snapshot, and the frames it holds (or ``frames``, those shown of them)."""
    snapshot = request.snapshot
    if snapshot is None:
        raise PlanError("admission needs the request's snapshot (its capture pose and b_t)")
    return admit(
        proposals,
        start=snapshot.pose,
        frames=shown_frames(request) if frames is None else frames,
        summary=snapshot.b,
        bounds=bounds,
        split=split,
    )
