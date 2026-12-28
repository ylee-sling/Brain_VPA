# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end local runtime: all eight parts in one closed loop.

Stage S0 dry run on the mock plant (no hardware, no model weights needed)::

    brain-vpa-run --config configs/quadrotor_px4_sitl.yaml --duration 20 \\
        --waypoints "4,0,1.5,0;4,4,1.5,0" --store runs/episodes

With trained weights and a local planner::

    brain-vpa-run --config configs/quadrotor_px4_sitl.yaml --checkpoint runs/stage2/models.pt \\
        --calibration runs/calibration --cortex server --cortex-url http://127.0.0.1:8080 \\
        --registry runs/registry --store runs/episodes --device-profile jetson-orin-nano-super-8gb

The loop runs in lockstep (virtual time, reproducible). The plant here is the kinematic mock;
a PX4 SITL or hardware plant implements the same ``Plant`` protocol and replaces it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..association.projectors import LatentSupport
from ..basal_ganglia.escalation import RuleEngine
from ..config import StackConfig, from_mapping, load_yaml
from ..contracts.packets import AllostaticEnvelope
from ..cortex.backends import LlamaCppBackend, LlmBackend, LlmPlanner, OpenAICompatBackend
from ..cortex.planner import MockCortex, Planner
from ..cortex.prompt import PlanDefaults
from ..diencephalon.thalamus.ood import OodMonitor
from ..embodiments.quadrotor import MockQuadConfig, MockQuadrotor
from ..embodiments.rendering import (
    LEGACY_RENDERER,
    RENDERER_VERSION,
    RENDERERS,
    require_renderer,
)
from ..hippocampus.swr.registry import Registry
from ..models import TINY_MODEL, SubcorticalModels, require_chunk_tail
from ..platform.jetson import CortexFootprint, device_profile, online_memory_plan
from ..platform.traffic import GB
from .assembly import (
    Stack,
    attach_cortex,
    attach_governor,
    attach_hippocampus,
    build_stack,
    load_models,
)
from .calibration import load_calibration

__all__ = ["StackInputs", "build_runtime", "load_stack_inputs", "main", "parse_waypoints"]


def parse_waypoints(text: str) -> list[tuple[float, float, float, float]]:
    """``"x,y,z,yaw;x,y,z,yaw"`` -> list of waypoints [m, m, m, rad]."""
    out = []
    for part in text.split(";"):
        values = [float(v) for v in part.split(",")]
        if len(values) != 4:
            raise ValueError(f"a waypoint needs four numbers, got {part!r}")
        out.append((values[0], values[1], values[2], values[3]))
    if not out:
        raise ValueError("no waypoints")
    return out


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Brain-VPA closed-loop runtime (Stage S0)")
    parser.add_argument("--config", type=Path, help="stack YAML (configs/*.yaml)")
    parser.add_argument("--checkpoint", type=Path, help="fast-loop models.pt")
    parser.add_argument(
        "--calibration", type=Path, help="directory written by brain-vpa-calibrate (or its YAML)"
    )
    parser.add_argument("--registry", type=Path, help="registry of consolidated skills and rules")
    parser.add_argument("--store", type=Path, help="episodic store directory")
    parser.add_argument("--duration", type=float, default=20.0, help="virtual seconds to run")
    parser.add_argument("--waypoints", default="4,0,1.5,0", help='"x,y,z,yaw;..." [m, rad]')
    parser.add_argument("--instruction", default="fly the waypoints in order")
    parser.add_argument(
        "--obstacles", default="2.0,0.4;3.0,-1.6", help='"x,y;x,y" obstacle centres [m]'
    )
    parser.add_argument("--cortex", choices=("mock", "llama", "server"), default="mock")
    parser.add_argument("--cortex-model", type=Path, help="GGUF file for --cortex llama")
    parser.add_argument("--cortex-url", default="http://127.0.0.1:8080", help="for --cortex server")
    parser.add_argument("--cortex-bits", type=float, default=4.0, help="bits per cortical weight")
    parser.add_argument("--device-profile", default="jetson-orin-nano-super-8gb")
    parser.add_argument("--tiny", action="store_true", help="tiny random models, for smoke tests")
    parser.add_argument("--seed", type=int, help="override the configured seed")
    parser.add_argument(
        "--renderer",
        type=int,
        choices=RENDERERS,
        default=RENDERER_VERSION,
        help=f"camera renderer of the mock world (default {RENDERER_VERSION}; "
        f"{LEGACY_RENDERER} for checkpoints trained before Milestone 13)",
    )
    parser.add_argument(
        "--texture-seed", type=int, default=0, help="colours and textures of the mock world"
    )
    parser.add_argument("--json", type=Path, help="write the run summary to this file")
    return parser


def _planner(args: argparse.Namespace, stack: Stack, waypoints: Sequence[Any]) -> Planner:
    if args.cortex == "mock":
        return MockCortex(waypoints, min_free_range_m=stack.cfg.bus.min_free_range_m)
    backend: LlmBackend
    if args.cortex == "llama":
        if args.cortex_model is None:
            raise SystemExit("--cortex llama needs --cortex-model FILE.gguf")
        backend = LlamaCppBackend(args.cortex_model)
    else:
        backend = OpenAICompatBackend(args.cortex_url)
    envelope = AllostaticEnvelope(
        energy_budget_j=5.0e4, theta_max_c=85.0, v_ref_mps=2.0, time_budget_us=120_000_000
    )
    settings = stack.ports.settings
    return LlmPlanner(
        backend,
        stack.spec,
        PlanDefaults(envelope=envelope),
        pass_budget=lambda: settings.read().cortical_passes_per_s,
    )


@dataclass(slots=True)
class StackInputs:
    """Configuration, models, consolidated rules and calibrated banks of a run."""

    cfg: StackConfig
    models: SubcorticalModels
    rules: RuleEngine | None
    support: LatentSupport | None
    ood: OodMonitor | None
    calibration_renderer: int | None = None

    def require_renderer(self, renderer: int) -> None:
        """Refuse models or a calibration made from frames of another renderer than the
        camera's."""
        try:
            require_renderer(self.models.renderer, renderer, source="the checkpoint")
            require_renderer(self.calibration_renderer, renderer, source="the calibration")
        except ValueError as exc:
            raise SystemExit(str(exc)) from None

    def require_chunk_tail(self, cfg: StackConfig | None = None) -> str | None:
        """Refuse models whose ``L_swap`` tail starts after the stack's (``cfg``, default the
        inputs' own; Milestone 15, D9); print and return the note of one that starts before."""
        stack = cfg if cfg is not None else self.cfg
        try:
            note = require_chunk_tail(
                self.models.chunk_tail, stack.chunk.build(stack.spec()), source="the checkpoint"
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        if note is not None:
            print(f"note: {note}", file=sys.stderr, flush=True)
        return note


def load_stack_inputs(args: argparse.Namespace) -> StackInputs:
    """Read ``--config``, ``--calibration``, ``--registry``, ``--checkpoint``, ``--tiny`` and
    ``--seed``: the stack configuration, the fast-loop models with consolidated skills, the
    recovery rules, and the calibrated support and OOD banks."""
    data: dict[str, Any] = load_yaml(args.config) if args.config is not None else {}
    calibration = load_calibration(args.calibration) if args.calibration is not None else None
    if calibration is not None:
        data = calibration.merge_into(data)
    if args.tiny:
        data["model"] = {**dict(data.get("model", {})), **TINY_MODEL}
    if args.checkpoint is not None:
        data["checkpoint"] = str(args.checkpoint)
    if args.seed is not None:
        data["seed"] = args.seed
    cfg: StackConfig = from_mapping(StackConfig, data)
    torch.manual_seed(cfg.seed)
    models = load_models(cfg.spec(), cfg)
    rules: RuleEngine | None = None
    if args.registry is not None and Registry(args.registry).current is not None:
        registry = Registry(args.registry)
        registry.load_into(models)
        rules = RuleEngine(registry.rules())
    support = None if calibration is None else calibration.support()
    ood = None if calibration is None else calibration.ood_monitor()
    renderer = None if calibration is None else calibration.renderer
    return StackInputs(cfg, models, rules, support, ood, renderer)


def build_runtime(args: argparse.Namespace) -> tuple[Stack, dict[str, Any]]:
    """Assemble the full stack from command-line arguments; returns it with a memory report."""
    inputs = load_stack_inputs(args)
    cfg, models, rules, support, ood = (
        inputs.cfg,
        inputs.models,
        inputs.rules,
        inputs.support,
        inputs.ood,
    )
    spec = cfg.spec()
    device = device_profile(args.device_profile)
    report = models.parameter_report()
    footprint = CortexFootprint(bits_per_param=args.cortex_bits)
    plan = online_memory_plan(
        device,
        fast_loop_params=sum(report.values()) if not args.tiny else 18.13e6,
        cortex=footprint if args.cortex != "mock" else None,
    )
    plan.require()
    obstacles = np.array(
        [[float(v) for v in item.split(",")] for item in args.obstacles.split(";") if item]
    ).reshape(-1, 2)
    inputs.require_renderer(args.renderer)
    inputs.require_chunk_tail()
    plant = MockQuadrotor(
        spec, obstacles, MockQuadConfig(renderer=args.renderer, texture_seed=args.texture_seed)
    )
    stack = build_stack(
        cfg,
        plant,
        models=models.eval(),
        rules=rules,
        ood=ood,
        admissibility=support,
    )
    attach_governor(
        stack,
        device=device,
        cfg=None,
    )
    if args.store is not None:
        attach_hippocampus(stack, args.store)
    waypoints = parse_waypoints(args.waypoints)
    attach_cortex(
        stack,
        _planner(args, stack, waypoints),
        instruction=args.instruction,
        support=support,
    )
    memory = {
        "device": device.name,
        "limit_gb": round(plan.limit_bytes / GB, 2),
        "planned_gb": round(plan.total_bytes / GB, 2),
        "items_gb": {name: round(size / GB, 3) for name, size in plan.items.items()},
    }
    return stack, memory


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    stack, memory = build_runtime(args)
    runner = stack.lockstep()
    n_ticks = round(args.duration * 1e6 / stack.schedule.delta_b_us)
    summary = runner.run(n_ticks)
    if stack.hippocampus is not None:
        stack.hippocampus.close()
    plant = stack.plant
    assert isinstance(plant, MockQuadrotor)
    settings = stack.ports.settings.read()
    state = stack.ports.energy.read()
    last = parse_waypoints(args.waypoints)[-1]
    remaining = float(np.linalg.norm(plant.position - np.array(last[:3])))
    cortex = stack.cortex.service.stats if stack.cortex is not None else None
    result: dict[str, Any] = {
        "virtual_seconds": args.duration,
        "ticks": summary.ticks,
        "decisions": summary.decisions,
        "plans_installed": summary.installs,
        "milestone_advances": summary.milestone_advances,
        "interrupts": summary.interrupts,
        "max_escalation_level": summary.max_level,
        "plan_complete": summary.complete,
        "distance_to_last_waypoint_m": round(remaining, 3),
        "terminal_safe_behavior": summary.terminal,
        "shield_interventions": summary.shield_interventions,
        "min_clearance_m": round(plant.min_clearance_m, 3),
        "contact": plant.crashed,
        "final_position_m": [round(float(v), 3) for v in plant.position],
        "governor": {
            "power_mode": settings.chi.power_mode,
            "euler_steps": settings.chi.euler_steps,
            "speed_cap_mps": round(settings.speed_cap_mps, 3),
            "cortical_passes_per_s": round(settings.cortical_passes_per_s, 2),
            "junction_c": round(state.theta_c, 2),
            "energy_j": round(state.energy_j, 1),
        },
        "cortex": None if cortex is None else dataclasses.asdict(cortex),
        "episodic_records": 0 if stack.hippocampus is None else stack.hippocampus.records,
        "memory_plan": memory,
        "trained_weights": args.checkpoint is not None,
        "note": (
            "plan_complete means every latent milestone gate fired; compare it with the distance "
            "to the last waypoint"
            if args.checkpoint is not None
            else "random weights: gates and commands carry no meaning; this run only exercises "
            "the loop"
        ),
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.json is not None:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
