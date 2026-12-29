# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Closed loop against PX4 SITL: the threaded stack behind the PX4 plant adapter.

Dry run without PX4 (the built-in fake vehicle over loopback UDP)::

    brain-vpa-sitl --fake --engage --tiny --duration 10

Against PX4 SITL (see ``docs/PX4_SITL.md``)::

    make px4_sitl gz_x500                         # in a PX4-Autopilot checkout
    brain-vpa-sitl --engage --duration 30 --waypoints "4,0,1.5,0"

Without ``--engage`` the link connects but never streams, mode-switches or arms: the stack
runs on PX4's telemetry and its commands stay in the mailbox (a shadow run). With
``--engage`` the link takes offboard control, arms and climbs to the takeoff altitude; the
runtime starts once the link is ACTIVE, its commands are forwarded for ``--duration``
seconds, and then the vehicle lands. The cortex is the
mock planner in a worker process, so ``--kill-cortex-after`` exercises the LINK path:
the stack finishes the milestones it holds, goes terminal (L4, hold), and the plant
supervisor lands after ``safety.terminal_hover_us``.

Bring-up tests (Milestone 14, Phase A):

* ``--stall-runtime-after S`` stops the runtime's threads mid-flight: the link must hover
  once its commands are stale (``command_timeout_us``) and land after
  ``safety.command_loss_land_us``, on its own;
* ``--drop-telemetry S,D`` discards everything PX4 sends for ``D`` seconds, ``S`` seconds into
  the flight: the link must hover once telemetry is stale (``telemetry_timeout_us``), and land
  if the loss outlasts ``safety.telemetry_loss_land_us``;
* ``--step-response PATH`` flies a velocity step sequence instead of the stack and writes
  the log ``brain-vpa-calibrate --delay-log`` reads (``T_dead`` and ``T_lag`` for
  Proposition 4); the fit is in the summary;
* ``--timing-report PATH`` writes the run's timing: lateness, period and compute of each
  runtime thread, chunk ages, the I/O thread, ODOMETRY's inter-arrival and gaps, the clock
  map of PX4's clock and the TIMESYNC round trips, and PX4's messages.

The summary lists every change of the link's state and override with its time
(``transitions``), so a fallback test shows the sequence it went through.

Gazebo's camera (Milestone 14, phase B): ``--gazebo-world DIR`` flies a world written by
``brain-vpa-gz-world`` and started by ``scripts/sitl_sim.sh`` on its frames (renderer 3, from
the camera bridge at ``--camera-socket``, default ``$BVGZ_SOCKET``), with the world's cylinders
as the shield's known map (D3), its waypoints and instruction, and the points from depth in
shadow. The launcher waits up to ``--camera-wait`` seconds for frames before it engages. The
summary's ``camera`` block has the receiver's counters, the simulation clock's real-time factor,
how frames were paired with poses, the decisions missed for want of a new frame, and the
shadow's comparison with the known map.

Recording (Milestone 14, phase C): ``--record DIR`` flies the Gazebo world's mission once as a
DAgger collection flight through the real-time mission harness (:mod:`brain_vpa.eval.realtime`:
the vehicle ferried to the start, the stack with a process cortex, the recorder on the slow
thread, the outcome from Gazebo's true pose, the flight's timing record), writes the shard
``DIR/dagger-TAG-SEED.npz`` and its sidecar as ``brain-vpa-collect --plant px4_gazebo`` does,
and lands::

    brain-vpa-sitl --gazebo-world worlds/7 --engage --tiny --record data/sitl --beta 1
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import from_mapping, load_yaml
from ..contracts.clock import SystemMonotonicClock
from ..contracts.timing import TimingRecorder
from ..cortex.text import HashTextEncoder
from ..drivers.fake_px4_udp import FakePx4UdpServer
from ..drivers.gz_camera import DepthShadow, GazeboCameraReceiver
from ..drivers.mavlink_udp import MavlinkUdpDriver
from ..embodiments.gazebo.camera import PinholeCamera
from ..embodiments.gazebo.world import GazeboCamera
from ..embodiments.px4.adapter import PX4SITLPlantAdapter
from ..embodiments.px4.config import SHIELD_POINTS, Px4SitlConfig
from ..embodiments.px4.fake import FakePx4Vehicle
from ..embodiments.px4.frames import swap_enu_ned
from ..embodiments.px4.link import Px4Link
from ..embodiments.px4.perception import GazeboPerception, make_perception
from ..embodiments.px4.ports import Fallback, LinkState
from ..embodiments.px4.supervisor import PlantSupervisor
from ..embodiments.rendering import GAZEBO_RENDERER
from ..platform.jetson import device_profile, online_memory_plan
from ..runtime.cortex_link import ProcessCortexLink
from ..runtime.lockstep import ThreadedRunner
from ..training.calibrate import identify_delay
from .assembly import Stack, attach_governor, build_stack, cortex_service
from .realtime_options import (
    add_inference_arguments,
    add_realtime_arguments,
    inference_placement,
    realtime_settings,
)
from .run_brain_vpa import load_stack_inputs, parse_waypoints

__all__ = ["SitlRuntime", "build_sitl_runtime", "load_sitl_config", "main"]

_DONE = (LinkState.LANDED, LinkState.PREEMPTED, LinkState.FAILED)
_FLYING = (LinkState.ENGAGING, LinkState.TAKEOFF, LinkState.ACTIVE, LinkState.LANDING)
#: Forward velocity steps of ``--step-response``: ``(v_x [m/s], duration [s])``, 20 s, about
#: 3 m of net travel; sampled every ``_STEP_PERIOD_US``.
STEP_SEQUENCE: tuple[tuple[float, float], ...] = (
    (0.0, 2.0), (0.5, 3.0), (0.0, 3.0), (1.0, 3.0), (0.0, 3.0), (-0.5, 3.0), (0.0, 3.0),
)  # fmt: skip
_STEP_PERIOD_US = 10_000


def load_sitl_config(path: str | Path | None) -> Px4SitlConfig:
    """``configs/sitl_px4.yaml`` (or the defaults) as a :class:`Px4SitlConfig`."""
    return from_mapping(Px4SitlConfig, load_yaml(path) if path is not None else {})


@dataclass(slots=True)
class SitlRuntime:
    """Everything a SITL run starts and stops."""

    stack: Stack
    sitl: Px4SitlConfig
    adapter: PX4SITLPlantAdapter
    link: Px4Link
    driver: MavlinkUdpDriver
    cortex: ProcessCortexLink
    supervisor: PlantSupervisor
    timing: TimingRecorder
    fake: FakePx4UdpServer | None = None
    camera: GazeboCameraReceiver | None = None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Brain-VPA against PX4 SITL (MAVLink offboard)")
    parser.add_argument("--config", type=Path, help="stack YAML (configs/quadrotor_px4_sitl.yaml)")
    parser.add_argument("--sitl-config", type=Path, help="adapter YAML (configs/sitl_px4.yaml)")
    parser.add_argument("--connection", help="override link.connection, e.g. udpin:0.0.0.0:14540")
    parser.add_argument("--fake", action="store_true", help="fly the built-in fake PX4 instead")
    parser.add_argument("--engage", action="store_true", help="take offboard control and arm")
    parser.add_argument("--duration", type=float, default=20.0, help="seconds of flight")
    parser.add_argument(
        "--waypoints",
        help='"x,y,z,yaw;..." [m, rad], ENU (default: the Gazebo world\'s, or "4,0,1.5,0")',
    )
    parser.add_argument(
        "--instruction", help="default: the Gazebo world's, or 'fly the waypoints in order'"
    )
    parser.add_argument(
        "--gazebo-world",
        type=Path,
        metavar="DIR",
        help="a world of brain-vpa-gz-world that sitl_sim.sh runs: Gazebo's camera frames "
        "(renderer 3), its cylinders as the known map, its waypoints and instruction",
    )
    parser.add_argument(
        "--camera-socket",
        default=os.environ.get("BVGZ_SOCKET"),
        help="the camera bridge's socket (default $BVGZ_SOCKET; sitl_sim.sh env prints it)",
    )
    parser.add_argument(
        "--camera-wait", type=float, default=60.0, help="seconds to wait for camera frames"
    )
    parser.add_argument(
        "--no-depth-shadow", action="store_true", help="no points from depth in shadow"
    )
    parser.add_argument(
        "--shield-points",
        choices=SHIELD_POINTS,
        help="with Gazebo's camera: what the shield reads, depth (the depth camera's memory; "
        "the default, J22; needs the depth shadow) or known (the world's cylinders, run 5's; "
        "say it to fly with --no-depth-shadow)",
    )
    parser.add_argument("--obstacles", help='"x,y;x,y" cylinder centres [m]; overrides the YAML')
    parser.add_argument("--checkpoint", type=Path, help="fast-loop models.pt")
    parser.add_argument("--calibration", type=Path, help="directory written by brain-vpa-calibrate")
    parser.add_argument("--registry", type=Path, help="registry of consolidated skills and rules")
    parser.add_argument("--tiny", action="store_true", help="tiny random models, for smoke runs")
    parser.add_argument("--seed", type=int, help="override the configured seed")
    parser.add_argument("--device-profile", default="jetson-orin-nano-super-8gb")
    parser.add_argument("--connect-timeout", type=float, default=15.0, help="seconds")
    parser.add_argument("--engage-timeout", type=float, default=30.0, help="seconds")
    parser.add_argument("--land-timeout", type=float, default=60.0, help="seconds")
    parser.add_argument("--kill-cortex-after", type=float, help="kill the cortex worker [s]")
    parser.add_argument(
        "--stall-runtime-after",
        type=float,
        metavar="S",
        help="stop the runtime's threads after S seconds of flight: the link must hover, then "
        "land on its own",
    )
    parser.add_argument(
        "--drop-telemetry",
        metavar="S,D",
        help="discard what PX4 sends for D seconds, S seconds into the flight: the link must "
        "hover, and land if D exceeds safety.telemetry_loss_land_us",
    )
    parser.add_argument(
        "--step-response",
        type=Path,
        metavar="NPZ",
        help="fly a forward-velocity step sequence instead of the stack and write the "
        "command/response log for brain-vpa-calibrate --delay-log (needs --engage)",
    )
    parser.add_argument(
        "--timing-report", type=Path, metavar="JSON", help="write the run's timing report here"
    )
    parser.add_argument(
        "--transitions-log",
        type=Path,
        metavar="JSONL",
        help="append each change of the link's state and override here as it happens",
    )
    parser.add_argument("--json", type=Path, help="write the run summary to this file")
    record = parser.add_argument_group("recording (Milestone 14, phase C)")
    record.add_argument(
        "--record",
        type=Path,
        metavar="DIR",
        help="fly the --gazebo-world's mission as a DAgger collection flight (the privileged "
        "expert labels, drives with probability --beta, the recorder on the slow thread) and "
        "write its shard to DIR, as brain-vpa-collect --plant px4_gazebo does; needs --engage",
    )
    record.add_argument("--beta", type=float, help="the expert's share (default: the config's, 1)")
    record.add_argument("--tag", default="sitl", help="the shard's tag (dagger-TAG-SEED.npz)")
    record.add_argument("--dagger-config", type=Path, help="collection YAML (configs/dagger.yaml)")
    record.add_argument(
        "--threads",
        type=int,
        help="torch threads of this process, with one BLAS thread (default: torch's own)",
    )
    add_realtime_arguments(record)
    add_inference_arguments(record)
    return parser


class _Watch:
    """Records every change of the link's state and override, with its time (a thread of
    the launcher, off the runtime's paths); with ``log``, also as JSON lines while it runs,
    so a script can wait for a state."""

    def __init__(
        self,
        rt: SitlRuntime,
        clock: SystemMonotonicClock,
        period_s: float = 0.01,
        log: Path | None = None,
    ):
        self._rt, self._clock, self._period = rt, clock, period_s
        self._t0 = clock.now_us()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="link-watch", daemon=True)
        self.transitions: list[dict[str, Any]] = []
        self._key: tuple[str, str] | None = None
        self._log = None if log is None else log.open("w", encoding="utf-8")

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sample()
        if self._log is not None:
            self._log.close()

    def _sample(self) -> None:
        status = self._rt.adapter.status
        key = (status.state.value, status.override.name)
        if key != self._key:
            self._key = key
            transition = {
                "t_s": round((self._clock.now_us() - self._t0) / 1e6, 3),
                "state": key[0],
                "override": key[1],
                "reason": status.override_reason or status.reason,
            }
            self.transitions.append(transition)
            if self._log is not None:
                self._log.write(json.dumps(transition) + "\n")
                self._log.flush()

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            self._sample()


def _gazebo_world(args: argparse.Namespace) -> dict[str, Any] | None:
    """The manifest of ``--gazebo-world``; fills ``--waypoints`` and ``--instruction`` from it
    when they were not given."""
    if args.gazebo_world is None:
        if args.waypoints is None:
            args.waypoints = "4,0,1.5,0"
        if args.instruction is None:
            args.instruction = "fly the waypoints in order"
        return None
    manifest: dict[str, Any] = json.loads(
        (args.gazebo_world / "world.json").read_text(encoding="utf-8")
    )
    if manifest.get("renderer") != GAZEBO_RENDERER:
        raise SystemExit(f"{args.gazebo_world}: not a world of brain-vpa-gz-world")
    mission = manifest.get("mission") or {}
    if args.waypoints is None:
        waypoints = mission.get("waypoints") or [[4.0, 0.0, 1.5, 0.0]]
        args.waypoints = ";".join(",".join(f"{v:.6g}" for v in w) for w in waypoints)
    if args.instruction is None:
        args.instruction = mission.get("instruction", "fly the waypoints in order")
    return manifest


def build_sitl_runtime(args: argparse.Namespace) -> SitlRuntime:
    """Assemble stack, adapter, link, UDP driver, cortex worker and supervisor (not started),
    and the camera receiver with ``--gazebo-world``."""
    manifest = _gazebo_world(args)
    inputs = load_stack_inputs(args)
    cfg, models = inputs.cfg, inputs.models
    sitl = load_sitl_config(args.sitl_config)
    link_cfg, perception_cfg = sitl.link, sitl.perception
    camera_cfg = GazeboCamera()
    if manifest is not None:
        scene = manifest["scene"]
        camera_cfg = GazeboCamera(**{k: v for k, v in scene["camera"].items() if k != "focal_px"})
        perception_cfg = dataclasses.replace(
            perception_cfg,
            source="gazebo",
            renderer=GAZEBO_RENDERER,
            obstacles_xy=tuple((float(x), float(y)) for x, y in scene["obstacles_xy"]),
            obstacle_radius_m=float(scene["obstacle_radius_m"]),
            fov_rad=camera_cfg.hfov_rad,
            depth_range_m=camera_cfg.depth_far_m,
            texture_seed=int(scene["seed"]),
        )
    if args.fake:
        link_cfg = dataclasses.replace(link_cfg, connection="udpin:127.0.0.1:0")
    elif args.connection is not None:
        link_cfg = dataclasses.replace(link_cfg, connection=args.connection)
    if args.obstacles is not None:
        centres = tuple(
            (float(x), float(y))
            for x, y in (item.split(",") for item in args.obstacles.split(";") if item)
        )
        perception_cfg = dataclasses.replace(perception_cfg, obstacles_xy=centres)
    if args.shield_points is not None:
        try:
            perception_cfg = dataclasses.replace(perception_cfg, shield_points=args.shield_points)
        except ValueError as exc:
            raise SystemExit(f"--shield-points: {exc}") from exc
    if perception_cfg.shield_reads == "depth" and args.no_depth_shadow:
        # Without the shadow nothing would publish the shield's points: it would see nothing.
        raise SystemExit(
            "the shield reads depth from the depth shadow: drop --no-depth-shadow, or say "
            "--shield-points known to fly without it"
        )
    sitl = dataclasses.replace(sitl, link=link_cfg, perception=perception_cfg)
    if perception_cfg.source in ("known_map", "gazebo"):  # an external bridge records none
        inputs.require_renderer(perception_cfg.renderer)
    inputs.require_chunk_tail()
    spec = cfg.spec()
    device = device_profile(args.device_profile)
    report = models.parameter_report()
    online_memory_plan(
        device, fast_loop_params=18.13e6 if args.tiny else sum(report.values()), cortex=None
    ).require()
    clock = SystemMonotonicClock()
    timing = TimingRecorder()
    perception = make_perception(spec, sitl.perception)
    adapter = PX4SITLPlantAdapter(spec, perception)
    camera: GazeboCameraReceiver | None = None
    if isinstance(perception, GazeboPerception):
        if not args.camera_socket:
            raise SystemExit("Gazebo's camera needs --camera-socket (or BVGZ_SOCKET)")
        _, height, width = spec.obs_shape
        pinhole = PinholeCamera(
            width, height, camera_cfg.hfov_rad, camera_cfg.near_m, camera_cfg.depth_far_m
        )

        def pose_at(t_us: int) -> tuple[np.ndarray, np.ndarray] | None:
            sample = adapter.sample_at(t_us)
            if sample is None:
                return None
            return np.asarray(sample.position_enu), np.asarray(sample.attitude)

        camera = GazeboCameraReceiver(
            args.camera_socket,
            perception,
            clock=clock,
            camera=pinhole,
            n_views=spec.n_views,
            timing=timing,
            pose_at=pose_at,
            shadow=None if args.no_depth_shadow else DepthShadow(pinhole, perception.clearance_m),
        )
    link = Px4Link(sitl, adapter.ports)
    driver = MavlinkUdpDriver(
        link, sitl.link.connection, clock.now_us, poll_period_us=sitl.link.poll_period_us
    )
    stack = build_stack(
        cfg,
        adapter,
        clock=clock,
        models=models.eval(),
        rules=inputs.rules,
        ood=inputs.ood,
        admissibility=inputs.support,
    )
    attach_governor(stack, device=device)
    fast = stack.fast
    supervisor = PlantSupervisor(
        adapter.ports.supervisor_fallback,
        terminal=lambda: fast.terminal,
        terminal_hover_us=sitl.safety.terminal_hover_us,
    )
    stack.background.append(supervisor)
    cortex = ProcessCortexLink(
        cortex_service(stack, instruction=args.instruction, support=inputs.support),
        clock.now_us,
        planner_path="brain_vpa.cortex.planner:MockCortex",
        planner_kwargs={"waypoints": parse_waypoints(args.waypoints)},
    )
    return SitlRuntime(
        stack, sitl, adapter, link, driver, cortex, supervisor, timing, camera=camera
    )


def _until(condition: Callable[[], bool], timeout_s: float, period_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(period_s)
    return condition()


def _summary(rt: SitlRuntime, runner: ThreadedRunner | None, notes: list[str]) -> dict[str, Any]:
    status = rt.adapter.status
    clock = rt.stack.clock
    now = clock.now_us()
    stats = rt.cortex.service.stats
    result: dict[str, Any] = {
        "link": {
            "state": status.state.value,
            "reason": status.reason,
            "override": status.override.name,
            "override_reason": status.override_reason,
            "target": [status.target_system, status.target_component],
            "armed": status.armed,
            "setpoints_sent": status.setpoints_sent,
            "commands_forwarded": status.commands_forwarded,
            "envelope_interventions": status.envelope_interventions,
            "telemetry_age_ms": None
            if status.telemetry_rx_us is None
            else round((now - status.telemetry_rx_us) / 1e3, 1),
            "odometry_interval": rt.link.interval_outcome,
            "odometry_missing": rt.link.odometry_missing,
            "bad_packets": rt.link.codec.bad_packets,
            "px4_text": status.px4_text,
            "clock": None if status.clock is None else status.clock.summary(),
            "timesync": None if status.timesync is None else status.timesync.summary(),
        },
        "driver": {
            "datagrams_in": rt.driver.datagrams_in,
            "datagrams_dropped": rt.driver.datagrams_dropped,
            "datagrams_out": rt.driver.datagrams_out,
            "send_errors": rt.driver.send_errors,
            "errors": rt.driver.errors,
        },
        "runtime": None
        if runner is None
        else {
            "reflex_ticks": runner.reflex_ticks,
            "decisions": runner.decisions,
            "governor_steps": runner.governor_steps,
            "max_reflex_lateness_us": runner.max_reflex_lateness_us,
            "terminal": rt.stack.fast.terminal,
            "complete": rt.stack.fast.complete,
            "interrupt_epoch": rt.stack.buses.i.epoch,
        },
        "cortex": {**dataclasses.asdict(stats), "worker_alive": rt.cortex.worker_alive()},
        "supervisor_land_requested": rt.supervisor.land_requested_us is not None,
        "notes": notes,
    }
    if rt.camera is not None:
        result["camera"] = {
            **rt.camera.status(),
            "pairings": dict(rt.adapter.pairings),
            "missed_decisions": None if runner is None else runner.missed_decisions,
        }
    if rt.fake is not None:
        vehicle = rt.fake.vehicle
        result["fake_vehicle"] = {
            "position_enu_m": [round(float(v), 3) for v in swap_enu_ned(vehicle.position_ned)],
            "armed": vehicle.armed,
            "main_mode": vehicle.main_mode,
            "failsafes": [reason for _, reason in vehicle.failsafes],
        }
    return result


def _heading_vx(rt: SitlRuntime) -> float:
    """Forward velocity in the heading frame from PX4's latest pose telemetry [m/s]."""
    telemetry = rt.adapter.ports.telemetry.read()
    if telemetry is None:
        return float("nan")
    v_x, v_y, _ = telemetry.velocity_enu
    return float(np.cos(telemetry.yaw_enu) * v_x + np.sin(telemetry.yaw_enu) * v_y)


def fly_step_response(rt: SitlRuntime, clock: SystemMonotonicClock) -> dict[str, Any]:
    """Command ``STEP_SEQUENCE`` (forward velocity, heading frame) every ``_STEP_PERIOD_US``
    and log it with the measured forward velocity; this thread writes the commands."""
    ends = np.cumsum([round(seconds * 1e6) for _, seconds in STEP_SEQUENCE])
    t0, k = clock.now_us(), 0
    rows: list[tuple[int, float, float]] = []
    while True:
        due = t0 + k * _STEP_PERIOD_US
        elapsed = due - t0
        if elapsed >= int(ends[-1]) or rt.link.state is not LinkState.ACTIVE:
            break
        remaining = due - clock.now_us()
        if remaining > 0:
            time.sleep(remaining / 1e6)
        v_x = STEP_SEQUENCE[int(np.searchsorted(ends, elapsed, side="right"))][0]
        rt.adapter.shield_observation()  # the yaw the command is rotated with
        rows.append((due, v_x, _heading_vx(rt)))
        rt.adapter.write(np.array([v_x, 0.0, 0.0, 0.0]), clock.now_us())
        k += 1
    rt.adapter.write(np.zeros(4), clock.now_us())
    return {
        "t_us": np.array([r[0] for r in rows], dtype=np.int64),
        "command": np.array([r[1] for r in rows], dtype=np.float64),
        "response": np.array([r[2] for r in rows], dtype=np.float64),
    }


def _timing_report(rt: SitlRuntime, runner: ThreadedRunner | None) -> dict[str, Any]:
    status = rt.adapter.status
    x_stats = rt.stack.buses.x.stats()
    clock_map = rt.link.clock
    camera = None
    if rt.camera is not None:
        camera = {
            **rt.camera.status(),
            "pairings": dict(rt.adapter.pairings),
            "missed_decisions": None if runner is None else runner.missed_decisions,
        }
    return {
        "runtime": rt.timing.report(),
        "camera": camera,
        "link": {name: snap.summary() for name, snap in rt.link.timing().items()},
        "io": {name: snap.summary() for name, snap in rt.driver.timing().items()},
        "x_bus": {
            "published": x_stats.published,
            "late": x_stats.late,
            "max_age_us": x_stats.max_age_us,
            "ell_max_us": rt.stack.buses.x.timing.ell_max_us,
        },
        "odometry": {
            "interval": rt.link.interval_outcome,
            "missing": rt.link.odometry_missing,
            "out_of_order": clock_map.out_of_order,
            "restarts": clock_map.restarts,
        },
        "clock": None if status.clock is None else status.clock.summary(),
        "timesync": None if status.timesync is None else status.timesync.summary(),
        "px4_messages": [
            {"rx_us": t, "severity": severity, "text": text}
            for t, severity, text in rt.link.px4_messages
        ],
    }


def _drop_window(text: str | None) -> tuple[float, int] | None:
    """``"S,D"`` of ``--drop-telemetry``: seconds into the flight, and the loss [us]."""
    if text is None:
        return None
    try:
        after_s, duration_s = (float(v) for v in text.split(","))
    except ValueError:
        raise SystemExit(f"--drop-telemetry expects S,D in seconds, got {text!r}") from None
    if not (after_s >= 0.0 and duration_s > 0.0):
        raise SystemExit("--drop-telemetry: S must be non-negative and D positive")
    return after_s, round(duration_s * 1e6)


def record_mission(args: argparse.Namespace) -> int:
    """``--record``: fly the Gazebo world's mission once through the real-time mission harness
    (:mod:`brain_vpa.eval.realtime`) on the running simulator (or, with ``--fake``, the fake
    one) and write its DAgger shard; lands at the end. Returns the exit status."""
    from ..eval.dagger import (
        assemble_episode,
        episode_metadata,
        fly_realtime_episode,
        save_episode,
    )
    from ..eval.expert import PrivilegedExpert
    from ..eval.realtime import (
        AttachedSimulator,
        FakeSimulator,
        GazeboPlantConfig,
        RealtimeSession,
        Simulator,
        WorldCache,
    )
    from ..eval.recorder import RunRecorder
    from ..eval.registry import apply_overrides
    from ..eval.scenarios import Scenario
    from ..runtime.placement import place_models
    from ..threads import configure_process
    from .collect_dagger import load_dagger_config

    if args.gazebo_world is None or not args.engage:
        raise SystemExit(
            "--record flies a Gazebo world's mission: pass --gazebo-world and --engage"
        )
    for name in ("step_response", "stall_runtime_after", "drop_telemetry", "kill_cortex_after"):
        if getattr(args, name) is not None:
            raise SystemExit(f"--{name.replace('_', '-')} does not go with --record")
    if args.threads is not None:
        if args.threads < 1:
            raise SystemExit("--threads must be at least 1")
        configure_process(args.threads)
    manifest = json.loads((args.gazebo_world / "world.json").read_text(encoding="utf-8"))
    if manifest.get("renderer") != GAZEBO_RENDERER or not manifest.get("mission"):
        raise SystemExit(f"{args.gazebo_world}: not a world of brain-vpa-gz-world")
    scenario = Scenario.from_json(manifest["mission"])
    dagger = load_dagger_config(args.dagger_config)
    dagger = dataclasses.replace(
        dagger,
        tag=args.tag,
        plant="px4_gazebo",
        scenario=dataclasses.replace(dagger.scenario, renderer=GAZEBO_RENDERER),
        mixing=dagger.mixing
        if args.beta is None
        else dataclasses.replace(dagger.mixing, beta=args.beta),
    )
    inputs = load_stack_inputs(args)
    inputs.require_renderer(GAZEBO_RENDERER)
    placement = inference_placement(args, dagger.inference)
    if placement is not None:
        dagger = dataclasses.replace(dagger, inference=placement)
    place_models(inputs.models, dagger.inference)
    cfg = apply_overrides(inputs.cfg, dagger.stack_overrides)
    inputs.require_chunk_tail(cfg)
    spec = cfg.spec()
    camera_json = {k: v for k, v in manifest["scene"]["camera"].items() if k != "focal_px"}
    simulator: Simulator
    if args.fake:
        plant = GazeboPlantConfig(simulator="fake")
        simulator = FakeSimulator()
    else:
        if not args.camera_socket:
            raise SystemExit("Gazebo's camera needs --camera-socket (or BVGZ_SOCKET)")
        connection = args.connection or load_sitl_config(args.sitl_config).link.connection
        plant = GazeboPlantConfig(
            simulator="attached", connection=connection, camera_socket=args.camera_socket
        )
        simulator = AttachedSimulator(connection, args.camera_socket)
    if args.sitl_config is not None:
        plant = dataclasses.replace(plant, sitl_config=str(args.sitl_config))
    realtime = realtime_settings(args, plant.realtime)
    if realtime is not None:
        plant = dataclasses.replace(plant, realtime=realtime)
    session = RealtimeSession(
        spec,
        plant,
        simulator,
        WorldCache(args.record / ".worlds", None, given={scenario.seed: args.gazebo_world}),
        camera=GazeboCamera(**camera_json),
    )
    encoder = HashTextEncoder(spec.d_text)
    expert = PrivilegedExpert(scenario.obstacles_xy, scenario.obstacle_radius_m, dagger.expert)
    summary: dict[str, Any] = {"world": str(args.gazebo_world), "seed": scenario.seed}
    code = 1
    try:
        episode = fly_realtime_episode(
            session,
            scenario,
            dagger,
            stack_config=cfg,
            models=inputs.models.eval(),
            options=dagger.runtime_options(),
            support=inputs.support,
            ood=inputs.ood,
            expert=expert,
            recorder=RunRecorder(spec),
        )
        result = episode.result
        record = assemble_episode(
            episode.log,
            spec,
            expert=expert,
            c_text=encoder.encode(scenario.instruction),
            labels=dagger.labels,
            shield_tolerance=dagger.shield_tolerance,
            decision_period_us=episode.stack.schedule.t_d_us,
        )
        summary.update(
            outcome=result.outcome.value,
            duration_s=round(result.duration_s, 3),
            timing_valid=episode.real_time["timing_valid"],
            timing_reasons=episode.real_time["timing_reasons"],
            timing=episode.real_time["timing"],
            min_clearance_m=episode.real_time["min_clearance_m"],
        )
        if record is None or len(record.episode) < dagger.min_decisions:
            summary["shard"] = None
            summary["notes"] = ["too few decisions with a milestone for a shard"]
        else:
            metadata = episode_metadata(dagger, scenario, result, episode.real_time)
            path = save_episode(
                args.record / f"dagger-{dagger.tag}-{scenario.seed:07d}.npz", record, metadata
            )
            summary.update(shard=str(path), decisions=len(record.episode))
            code = 0
    finally:
        session.close(land=True)
        state = session.link_state
        summary["link_after"] = None if state is None else state.value
    text = json.dumps(summary, indent=2, default=lambda v: np.asarray(v).tolist())
    print(text)
    if args.json is not None:
        args.json.write_text(text + "\n", encoding="utf-8")
    return code


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.record is not None:
        return record_mission(args)
    if args.step_response is not None and not args.engage:
        raise SystemExit("--step-response flies the vehicle: pass --engage as well")
    drop = _drop_window(args.drop_telemetry)
    rt = build_sitl_runtime(args)
    clock = rt.stack.clock
    assert isinstance(clock, SystemMonotonicClock)
    notes: list[str] = []
    runner: ThreadedRunner | None = None
    flight: threading.Thread | None = None
    failures: list[BaseException] = []
    extra: dict[str, Any] = {}
    watch = _Watch(rt, clock, log=args.transitions_log)
    code = 0
    rt.driver.start()
    if rt.camera is not None:
        rt.camera.start()
    watch.start()
    try:
        if args.fake:
            port = rt.driver.local_address[1]
            rt.fake = FakePx4UdpServer(FakePx4Vehicle(), ("127.0.0.1", port), clock.now_us)
            rt.fake.start()
        # The cortex worker starts first: its heartbeats keep the D-bus link alive during the
        # bring-up, and it plans nothing before the fast loop has published a latent. A step
        # response flies without the stack, so without a cortex.
        if args.step_response is None:
            rt.cortex.start()
        ports = rt.adapter.ports
        if not _until(
            lambda: ports.telemetry.read() is not None and rt.link.state is not LinkState.WAITING,
            args.connect_timeout,
        ):
            notes.append(f"no PX4 heartbeat and telemetry on {rt.sitl.link.connection}")
            return 2
        if rt.camera is not None and not rt.camera.wait_for_frames(1, args.camera_wait):
            notes.append(f"no camera frames on {args.camera_socket} in {args.camera_wait:.0f} s")
            return 2
        if args.engage:
            # The runtime takes over in ACTIVE: during the bring-up its commands would not be
            # forwarded, and its escalation ladder would count the climb as a stall.
            rt.adapter.engage()
            if not _until(
                lambda: rt.link.state is LinkState.ACTIVE or rt.link.state in _DONE,
                args.engage_timeout,
            ):
                notes.append("the link did not reach ACTIVE in time")
            if rt.link.state is not LinkState.ACTIVE:
                notes.append(f"not flying: {rt.link.reason}")
                if rt.link.state in _FLYING:
                    rt.adapter.request_fallback(Fallback.LAND)
                    _until(lambda: rt.link.state in _DONE, args.land_timeout)
                return 1
        if args.step_response is not None:
            log = fly_step_response(rt, clock)
            np.savez(args.step_response, **log)
            extra["step_response"] = {"path": str(args.step_response), "samples": len(log["t_us"])}
            try:
                delay = identify_delay(log["t_us"], log["command"], log["response"])
                extra["step_response"].update(
                    t_dead_us=delay.t_dead_us, t_lag_us=delay.t_lag_us, residual=delay.residual
                )
            except ValueError as exc:
                notes.append(f"step response not identified: {exc}")
        else:
            runner = rt.stack.threaded(timing=rt.timing)
            budget = args.duration + args.land_timeout + 10.0

            def fly(the_runner: ThreadedRunner = runner) -> None:
                try:
                    the_runner.run(budget)
                except BaseException as exc:
                    failures.append(exc)

            flight = threading.Thread(target=fly, name="brain-vpa-runner", daemon=True)
            flight.start()
            start, killed, dropped = time.monotonic(), False, False
            stalled: float | None = None
            while True:
                elapsed = time.monotonic() - start
                if stalled is None and (elapsed >= args.duration or not flight.is_alive()):
                    break
                if (
                    args.kill_cortex_after is not None
                    and not killed
                    and elapsed >= args.kill_cortex_after
                ):
                    rt.cortex.kill_worker()
                    killed = True
                    notes.append(f"cortex worker killed after {elapsed:.1f} s")
                if drop is not None and not dropped and elapsed >= drop[0]:
                    rt.driver.drop_received(clock.now_us() + drop[1])
                    dropped = True
                    notes.append(
                        f"telemetry dropped for {drop[1] / 1e6:.1f} s after {elapsed:.1f} s"
                    )
                if (
                    args.stall_runtime_after is not None
                    and stalled is None
                    and elapsed >= args.stall_runtime_after
                ):
                    runner.stop()  # the runtime falls silent; the link has to cope alone
                    stalled = elapsed
                    notes.append(f"runtime stalled after {elapsed:.1f} s")
                if rt.link.state in _DONE:
                    break
                if stalled is not None and elapsed - stalled > args.land_timeout:
                    notes.append("the link did not land on its own after the stall")
                    break
                time.sleep(0.05)
        if args.engage and rt.link.state in _FLYING:
            rt.adapter.request_fallback(Fallback.LAND)
            if not _until(lambda: rt.link.state in _DONE, args.land_timeout):
                notes.append("not landed within the land timeout")
        final = rt.link.state
        if args.engage and final is not LinkState.LANDED:
            code = 1
    finally:
        if runner is not None:
            runner.stop()
        if flight is not None:
            flight.join(timeout=10.0)
        rt.cortex.stop()
        rt.driver.stop()
        if rt.camera is not None:
            rt.camera.stop()
        if rt.fake is not None:
            rt.fake.stop()
        watch.stop()
        result = _summary(rt, runner, notes)
        result["transitions"] = watch.transitions
        result.update(extra)
        if failures:
            result["runtime_error"] = repr(failures[0])
            code = 1
        text = json.dumps(result, indent=2, default=lambda v: np.asarray(v).tolist())
        print(text)
        if args.json is not None:
            args.json.write_text(text + "\n", encoding="utf-8")
        if args.timing_report is not None:
            report = json.dumps(_timing_report(rt, runner), indent=2)
            args.timing_report.write_text(report + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
