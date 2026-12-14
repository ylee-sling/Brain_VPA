# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Offline consolidation from the command line (run while docked or idle).

    brain-vpa-consolidate --store runs/episodes --registry runs/registry \\
        --checkpoint runs/stage2/models.pt --config configs/quadrotor_px4_sitl.yaml

The cortical VLM must be unloaded before this runs; the memory plan printed at the start is
checked against the device limit under that assumption. Canary missions use the lockstep
suite on the mock plant unless ``--suite module:Class`` names another ``MissionSuite``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..config import StackConfig, from_mapping, load_yaml
from ..cortex.worker import resolve
from ..hippocampus.episodes import EpisodeBook
from ..hippocampus.store import EpisodicStore
from ..hippocampus.swr.daemon import ConsolidationConfig, consolidate
from ..hippocampus.swr.promotion import MissionSuite
from ..hippocampus.swr.registry import Registry
from ..models import TINY_MODEL
from ..platform.jetson import consolidation_memory_plan, device_profile
from ..platform.traffic import GB
from ..verification.suites import LockstepSuite
from .assembly import load_models

__all__ = ["main"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Brain-VPA offline consolidation (Algorithm 2)")
    parser.add_argument("--store", type=Path, required=True, help="episodic store directory")
    parser.add_argument("--registry", type=Path, required=True, help="registry directory")
    parser.add_argument("--config", type=Path, help="stack YAML")
    parser.add_argument("--consolidation", type=Path, help="YAML overriding ConsolidationConfig")
    parser.add_argument("--checkpoint", type=Path, help="factory models.pt (first cycle only)")
    parser.add_argument("--suite", help="module:Class of a MissionSuite (default: lockstep mock)")
    parser.add_argument("--device-profile", default="jetson-orin-nano-super-8gb")
    parser.add_argument("--tiny", action="store_true", help="tiny model, for smoke tests")
    args = parser.parse_args(argv)
    data: dict[str, Any] = load_yaml(args.config) if args.config is not None else {}
    if args.tiny:
        data["model"] = {**dict(data.get("model", {})), **TINY_MODEL}
    if args.checkpoint is not None:
        data["checkpoint"] = str(args.checkpoint)
    stack_cfg: StackConfig = from_mapping(StackConfig, data)
    cycle_cfg: ConsolidationConfig = from_mapping(
        ConsolidationConfig, load_yaml(args.consolidation) if args.consolidation else {}
    )
    spec = stack_cfg.spec()
    models = load_models(spec, stack_cfg)
    registry = Registry(args.registry)
    if registry.current is not None:
        registry.load_into(models)
    store = EpisodicStore(args.store, spec)
    book = EpisodeBook(args.store / "episodes.jsonl")
    report_params = models.parameter_report()
    plan = consolidation_memory_plan(
        device_profile(args.device_profile),
        fast_loop_params=float(sum(report_params.values())),
        adapter_params=251_296.0,
        replay_latents=len(store),
        record_bytes=float(store.dtype.itemsize),
    )
    print(f"memory plan: {plan.total_bytes / GB:.2f} GB of {plan.limit_bytes / GB:.2f} GB")
    suite: MissionSuite = resolve(args.suite)() if args.suite else LockstepSuite(stack_cfg)
    report = consolidate(store, book, models.eval(), registry, suite, cycle_cfg, memory_plan=plan)
    summary = {
        "reason": report.reason,
        "episodes_replayed": report.episodes_replayed,
        "segments": report.segments,
        "novel_segments": report.novel_segments,
        "clusters": list(report.clusters),
        "installs": [dataclasses.asdict(r) for r in report.installs],
        "rules": {v.rule_id: list(v.failed()) for v in report.verdicts},
        "promotion": None if report.decision is None else report.decision.detail,
        "committed_version": report.committed_version,
        "registry_current": registry.current,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
