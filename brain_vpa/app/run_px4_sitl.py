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
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import from_mapping, load_yaml
from ..contracts.clock import SystemMonotonicClock
from ..drivers.fake_px4_udp import FakePx4UdpServer
from ..drivers.mavlink_udp import MavlinkUdpDriver
from ..embodiments.px4.adapter import PX4SITLPlantAdapter
from ..embodiments.px4.config import Px4SitlConfig
from ..embodiments.px4.fake import FakePx4Vehicle
from ..embodiments.px4.frames import swap_enu_ned
from ..embodiments.px4.link import Px4Link
from ..embodiments.px4.perception import make_perception
from ..embodiments.px4.ports import Fallback, LinkState
from ..embodiments.px4.supervisor import PlantSupervisor
from ..platform.jetson import device_profile, online_memory_plan
from ..runtime.cortex_link import ProcessCortexLink
from ..runtime.lockstep import ThreadedRunner
from .assembly import Stack, attach_governor, build_stack, cortex_service
from .run_brain_vpa import load_stack_inputs, parse_waypoints

__all__ = ["SitlRuntime", "build_sitl_runtime", "load_sitl_config", "main"]

_DONE = (LinkState.LANDED, LinkState.PREEMPTED, LinkState.FAILED)
_FLYING = (LinkState.ENGAGING, LinkState.TAKEOFF, LinkState.ACTIVE, LinkState.LANDING)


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
    fake: FakePx4UdpServer | None = None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Brain-VPA against PX4 SITL (MAVLink offboard)")
    parser.add_argument("--config", type=Path, help="stack YAML (configs/quadrotor_px4_sitl.yaml)")
    parser.add_argument("--sitl-config", type=Path, help="adapter YAML (configs/sitl_px4.yaml)")
    parser.add_argument("--connection", help="override link.connection, e.g. udpin:0.0.0.0:14540")
    parser.add_argument("--fake", action="store_true", help="fly the built-in fake PX4 instead")
    parser.add_argument("--engage", action="store_true", help="take offboard control and arm")
    parser.add_argument("--duration", type=float, default=20.0, help="seconds of flight")
    parser.add_argument("--waypoints", default="4,0,1.5,0", help='"x,y,z,yaw;..." [m, rad], ENU')
    parser.add_argument("--instruction", default="fly the waypoints in order")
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
    parser.add_argument("--json", type=Path, help="write the run summary to this file")
    return parser


def build_sitl_runtime(args: argparse.Namespace) -> SitlRuntime:
    """Assemble stack, adapter, link, UDP driver, cortex worker and supervisor (not started)."""
    inputs = load_stack_inputs(args)
    cfg, models = inputs.cfg, inputs.models
    sitl = load_sitl_config(args.sitl_config)
    link_cfg, perception_cfg = sitl.link, sitl.perception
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
    sitl = dataclasses.replace(sitl, link=link_cfg, perception=perception_cfg)
    if perception_cfg.source == "known_map":  # frames of a bridge carry no renderer record
        inputs.require_renderer(perception_cfg.renderer)
    spec = cfg.spec()
    device = device_profile(args.device_profile)
    report = models.parameter_report()
    online_memory_plan(
        device, fast_loop_params=18.13e6 if args.tiny else sum(report.values()), cortex=None
    ).require()
    clock = SystemMonotonicClock()
    adapter = PX4SITLPlantAdapter(spec, make_perception(spec, sitl.perception))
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
    return SitlRuntime(stack, sitl, adapter, link, driver, cortex, supervisor)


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
            "bad_packets": rt.link.codec.bad_packets,
        },
        "driver": {
            "datagrams_in": rt.driver.datagrams_in,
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
    if rt.fake is not None:
        vehicle = rt.fake.vehicle
        result["fake_vehicle"] = {
            "position_enu_m": [round(float(v), 3) for v in swap_enu_ned(vehicle.position_ned)],
            "armed": vehicle.armed,
            "main_mode": vehicle.main_mode,
            "failsafes": [reason for _, reason in vehicle.failsafes],
        }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    rt = build_sitl_runtime(args)
    clock = rt.stack.clock
    assert isinstance(clock, SystemMonotonicClock)
    notes: list[str] = []
    runner: ThreadedRunner | None = None
    flight: threading.Thread | None = None
    failures: list[BaseException] = []
    code = 0
    rt.driver.start()
    try:
        if args.fake:
            port = rt.driver.local_address[1]
            rt.fake = FakePx4UdpServer(FakePx4Vehicle(), ("127.0.0.1", port), clock.now_us)
            rt.fake.start()
        # The cortex worker starts first: its heartbeats keep the D-bus link alive during the
        # bring-up, and it plans nothing before the fast loop has published a latent.
        rt.cortex.start()
        ports = rt.adapter.ports
        if not _until(
            lambda: ports.telemetry.read() is not None and rt.link.state is not LinkState.WAITING,
            args.connect_timeout,
        ):
            notes.append(f"no PX4 heartbeat and telemetry on {rt.sitl.link.connection}")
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
        runner = rt.stack.threaded()
        budget = args.duration + args.land_timeout + 10.0

        def fly(the_runner: ThreadedRunner = runner) -> None:
            try:
                the_runner.run(budget)
            except BaseException as exc:
                failures.append(exc)

        flight = threading.Thread(target=fly, name="brain-vpa-runner", daemon=True)
        flight.start()
        start, killed = time.monotonic(), False
        while time.monotonic() - start < args.duration and flight.is_alive():
            elapsed = time.monotonic() - start
            if (
                args.kill_cortex_after is not None
                and not killed
                and elapsed >= args.kill_cortex_after
            ):
                rt.cortex.kill_worker()
                killed = True
                notes.append(f"cortex worker killed after {elapsed:.1f} s")
            if rt.link.state in _DONE:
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
        if rt.fake is not None:
            rt.fake.stop()
        result = _summary(rt, runner, notes)
        if failures:
            result["runtime_error"] = repr(failures[0])
            code = 1
        text = json.dumps(result, indent=2, default=lambda v: np.asarray(v).tolist())
        print(text)
        if args.json is not None:
            args.json.write_text(text + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
