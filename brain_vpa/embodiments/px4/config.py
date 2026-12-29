# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Configuration of the PX4 adapter (``configs/sitl_px4.yaml``).

All times are integer microseconds. Defaults suit PX4 SITL on the same machine; on a vehicle
review every value, in particular the safety envelope and the fallback timeouts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..rendering import GAZEBO_RENDERER, RECORDED_RENDERERS, RENDERER_VERSION, RENDERERS

__all__ = ["SHIELD_POINTS", "PerceptionConfig", "Px4LinkConfig", "Px4SitlConfig", "SafetyEnvelope"]

#: What the shield can read on Gazebo (Milestone 14, D3): the known map's points, or the depth
#: camera's.
SHIELD_POINTS: tuple[str, ...] = ("known", "depth")


@dataclass(frozen=True, slots=True, kw_only=True)
class Px4LinkConfig:
    """MAVLink link and offboard bring-up.

    Attributes:
        connection: ``udpin:HOST:PORT`` binds and replies to whoever sends first (PX4 SITL's
            onboard link sends to UDP 14540); ``udpout:HOST:PORT`` sends to a fixed peer.
        system_id, component_id: this endpoint's MAVLink ids (191 = onboard computer).
        target_system, target_component: PX4's ids; 0 learns them from the first autopilot
            heartbeat.
        heartbeat_type: the MAVLink type this endpoint's heartbeat claims: ``"gcs"`` (the
            default) or ``"onboard_controller"``. PX4 streams ``STATUSTEXT`` only on a link
            that receives a ground-station heartbeat, and its data-link arming check
            (``NAV_DLL_ACT`` > 0, 2 in the x500's SITL airframe) refuses to arm until one
            arrives; with ``"gcs"``, PX4's data-link-loss failsafe also covers this process.
        heartbeat_period_us: period of this endpoint's heartbeat.
        keepalive_period_us: largest gap between two setpoints; PX4 leaves offboard mode
            when setpoints stop for ``COM_OF_LOSS_T``.
        poll_period_us: how often the I/O thread looks for a new command when no datagram
            wakes it; bounds the forwarding latency.
        status_period_us: how often link status is republished when nothing else changes.
        heartbeat_timeout_us: PX4 counts as gone after this silence.
        telemetry_timeout_us: pose telemetry older than this is stale.
        command_timeout_us: a runtime command older than this is stale.
        prestream_us: setpoints streamed before offboard mode is requested.
        command_retry_us, max_command_retries: retry policy of ``COMMAND_LONG`` that PX4
            does not answer.
        ready_timeout_us: how long the bring-up keeps repeating a command that PX4 answers
            with ``TEMPORARILY_REJECTED`` (arming before its estimator and checks are ready)
            or ``IN_PROGRESS``; a refusal (``DENIED``, ``FAILED``, ...) still ends it at once.
        timesync_period_us: period of ``TIMESYNC`` requests (0: none); the link also answers
            PX4's own requests.
        clock_window_us: window of the clock map from ``ODOMETRY`` timestamps (PX4 time).
        odometry_interval_us: requested ``ODOMETRY`` period (0: leave PX4's default).
        takeoff_altitude_m, climb_rate_mps, altitude_tolerance_m: offboard climb after arming.
        descent_rate_mps: offboard descent when PX4 refuses its land mode.
        fallback_fade_us: linear fade between two setpoint sources (runtime, hover, takeoff,
            descent), as the brainstem's cross-fade window ``w``.
    """

    connection: str = "udpin:0.0.0.0:14540"
    system_id: int = 1
    component_id: int = 191
    target_system: int = 0
    target_component: int = 0
    heartbeat_type: str = "gcs"
    heartbeat_period_us: int = 500_000
    keepalive_period_us: int = 50_000
    poll_period_us: int = 1_000
    status_period_us: int = 10_000
    heartbeat_timeout_us: int = 3_000_000
    telemetry_timeout_us: int = 300_000
    command_timeout_us: int = 100_000
    prestream_us: int = 1_000_000
    command_retry_us: int = 500_000
    max_command_retries: int = 10
    ready_timeout_us: int = 60_000_000
    timesync_period_us: int = 1_000_000
    clock_window_us: int = 10_000_000
    odometry_interval_us: int = 10_000
    takeoff_altitude_m: float = 1.5
    climb_rate_mps: float = 0.8
    altitude_tolerance_m: float = 0.1
    descent_rate_mps: float = 0.5
    fallback_fade_us: int = 10_000

    def __post_init__(self) -> None:
        for name in (
            "heartbeat_period_us",
            "keepalive_period_us",
            "poll_period_us",
            "status_period_us",
            "heartbeat_timeout_us",
            "telemetry_timeout_us",
            "command_timeout_us",
            "command_retry_us",
            "clock_window_us",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.ready_timeout_us < self.command_retry_us:
            raise ValueError("ready_timeout_us must be at least command_retry_us")
        if self.timesync_period_us < 0:
            raise ValueError("timesync_period_us must be non-negative")
        if self.keepalive_period_us >= 500_000:
            raise ValueError("keepalive_period_us must stay below 0.5 s (PX4 needs > 2 Hz)")
        if self.prestream_us < 0 or self.fallback_fade_us < 0 or self.odometry_interval_us < 0:
            raise ValueError("prestream, fade and odometry interval must be non-negative")
        if min(self.takeoff_altitude_m, self.climb_rate_mps, self.descent_rate_mps) <= 0.0:
            raise ValueError("takeoff altitude, climb rate and descent rate must be positive")
        if self.altitude_tolerance_m <= 0.0:
            raise ValueError("altitude_tolerance_m must be positive")
        if self.max_command_retries < 0:
            raise ValueError("max_command_retries must be non-negative")
        if self.heartbeat_type not in ("gcs", "onboard_controller"):
            raise ValueError("heartbeat_type must be 'gcs' or 'onboard_controller'")
        if not (0 < self.system_id < 256 and 0 < self.component_id < 256):
            raise ValueError("system_id and component_id must lie in 1..255")
        if not (0 <= self.target_system < 256 and 0 <= self.target_component < 256):
            raise ValueError("target_system and target_component must lie in 0..255")


@dataclass(frozen=True, slots=True, kw_only=True)
class SafetyEnvelope:
    """Platform limits applied after the shield, and the fallback timeouts.

    The limits only ever reduce motion: speeds are scaled uniformly (which keeps every
    half-space constraint of the shield satisfied), the yaw rate is clipped, and a command
    that points out of the fence is replaced by zero.

    Attributes:
        max_horizontal_speed_mps, max_vertical_speed_mps, max_yaw_rate_rps: platform limits.
        min_altitude_m, max_altitude_m: altitude fence relative to the EKF origin [m].
        fence_radius_m: horizontal fence around the EKF origin [m].
        command_loss_land_us: land after runtime commands have been stale this long.
        telemetry_loss_land_us: land after telemetry has been stale this long.
        terminal_hover_us: land after the stack has been in its terminal level (L4) this long.
    """

    max_horizontal_speed_mps: float = 3.0
    max_vertical_speed_mps: float = 1.0
    max_yaw_rate_rps: float = 1.5
    min_altitude_m: float = 0.3
    max_altitude_m: float = 10.0
    fence_radius_m: float = 50.0
    command_loss_land_us: int = 5_000_000
    telemetry_loss_land_us: int = 3_000_000
    terminal_hover_us: int = 10_000_000

    def __post_init__(self) -> None:
        if min(self.max_horizontal_speed_mps, self.max_vertical_speed_mps) <= 0.0:
            raise ValueError("speed limits must be positive")
        if self.max_yaw_rate_rps <= 0.0 or self.fence_radius_m <= 0.0:
            raise ValueError("yaw-rate limit and fence radius must be positive")
        if not self.min_altitude_m < self.max_altitude_m:
            raise ValueError("min_altitude_m must lie below max_altitude_m")
        if min(self.command_loss_land_us, self.telemetry_loss_land_us) <= 0:
            raise ValueError("loss timeouts must be positive")
        if self.terminal_hover_us < 0:
            raise ValueError("terminal_hover_us must be non-negative")


@dataclass(frozen=True, slots=True, kw_only=True)
class PerceptionConfig:
    """Where the views and the shield's obstacle points come from.

    Attributes:
        source: ``"known_map"`` renders RGB-D views and senses obstacle points from a list of
            cylinders and the PX4 pose (the obstacles must match the simulator world);
            ``"gazebo"`` takes Gazebo's camera frames from the camera bridge (renderer 3) and
            the obstacle points of the listed cylinders (Milestone 14, D3);
            ``"external"`` takes frames and points that another bridge publishes.
        obstacles_xy: cylinder centres in the ENU world frame [m].
        obstacle_radius_m, fov_rad, depth_range_m: cylinder radius, camera field of view and
            depth range, as in the mock plant.
        renderer, texture_seed: renderer version and the world's texture seed, as in the mock
            plant (renderer 1 for checkpoints trained before Milestone 13); ``"gazebo"`` frames
            are renderer 3.
        shield_points: with ``"gazebo"``, what the shield reads: ``"depth"`` (the camera's
            depth memory: J22, from Milestone 15) or ``"known"`` (the listed cylinders' nearest
            surface points, run 5's). ``None`` is the source's default: ``"depth"`` with
            ``"gazebo"``, ``"known"`` otherwise; the other sources have no choice
            (``"known"``). :attr:`shield_reads` is the value in effect.
    """

    source: str = "known_map"
    obstacles_xy: tuple[tuple[float, float], ...] = ()
    obstacle_radius_m: float = 0.3
    fov_rad: float = 1.5
    depth_range_m: float = 8.0
    renderer: int = RENDERER_VERSION
    texture_seed: int = 0
    shield_points: str | None = None

    def __post_init__(self) -> None:
        if self.source not in ("known_map", "gazebo", "external"):
            raise ValueError("perception source must be 'known_map', 'gazebo' or 'external'")
        if self.shield_points is not None and self.shield_points not in SHIELD_POINTS:
            raise ValueError(f"shield_points must be one of {SHIELD_POINTS}")
        if self.shield_points == "depth" and self.source != "gazebo":
            raise ValueError("the shield reads depth only from Gazebo's camera (source 'gazebo')")
        if self.source == "gazebo" and self.renderer != GAZEBO_RENDERER:
            raise ValueError(
                f"Gazebo's frames are renderer {GAZEBO_RENDERER}; set perception.renderer: "
                f"{GAZEBO_RENDERER} with source 'gazebo'"
            )
        if self.source == "known_map" and self.renderer not in RENDERERS:
            raise ValueError(
                f"the known-map perception draws renderers {RENDERERS}, not {self.renderer}"
            )
        if self.renderer not in RECORDED_RENDERERS:
            raise ValueError(f"perception renderer must be one of {RECORDED_RENDERERS}")

    @property
    def shield_reads(self) -> str:
        """What the shield reads: ``shield_points``, or the source's default (``"depth"`` on
        Gazebo's camera, J22; ``"known"`` otherwise)."""
        if self.shield_points is not None:
            return self.shield_points
        return "depth" if self.source == "gazebo" else "known"


@dataclass(frozen=True, slots=True, kw_only=True)
class Px4SitlConfig:
    """Everything the PX4 adapter needs (``configs/sitl_px4.yaml``)."""

    link: Px4LinkConfig = field(default_factory=Px4LinkConfig)
    safety: SafetyEnvelope = field(default_factory=SafetyEnvelope)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)

    def __post_init__(self) -> None:
        link, safety = self.link, self.safety
        if max(link.climb_rate_mps, link.descent_rate_mps) > safety.max_vertical_speed_mps:
            raise ValueError("climb and descent rates must respect max_vertical_speed_mps")
        if not safety.min_altitude_m <= link.takeoff_altitude_m <= safety.max_altitude_m:
            raise ValueError("the takeoff altitude must lie inside the altitude fence")
        if safety.command_loss_land_us <= link.command_timeout_us:
            raise ValueError("command_loss_land_us must exceed command_timeout_us")
        if safety.telemetry_loss_land_us <= link.telemetry_timeout_us:
            raise ValueError("telemetry_loss_land_us must exceed telemetry_timeout_us")
