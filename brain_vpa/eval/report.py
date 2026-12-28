# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Report of a paired evaluation: per-arm summaries, paired comparisons, Holm correction.

* Per arm: Wilson intervals of the binary outcomes; mean and median of the continuous
  metrics; pooled AUROC of ``sigma_bar`` and of ``o_t`` for dangerous decisions; and the
  effective rank of the kept latents. Interrupts per mission by kind and origin (hard cause,
  LC-NE wake by its largest term, re-raise after a refused plan, escalation timeout, link
  loss), and per trigger the share of flights it alarmed at least once, with Wilson intervals
  (Milestone 12).
* Per comparison (each arm against its family's reference, on the same seeds): McNemar's
  test (exact and asymptotic) for every binary outcome, and the exact sign test for every
  continuous metric.
* The primary family: one hypothesis per comparison, on the first primary metric of
  Table 6 that is measured per episode. Its p-values are adjusted with Holm's procedure at
  the configured ``alpha``.

:func:`write_report` writes ``report.json`` (everything, per-episode rows included) and
``report.md`` (the tables).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..contracts.timing import HistogramSnapshot
from ..training.vicreg import effective_rank
from .registry import FAMILIES
from .runner import EpisodeMetrics, EvalResult
from .stats import auroc, holm_adjust, paired_binary, paired_continuous, wilson_interval

__all__ = [
    "ALARM_TRIGGERS",
    "BINARY_METRICS",
    "CONTINUOUS_METRICS",
    "build_report",
    "inference_tally",
    "inference_text",
    "primary_metric",
    "reason_kind",
    "shield_tally",
    "shield_text",
    "timing_pool",
    "to_markdown",
    "write_report",
]

BINARY_METRICS: tuple[str, ...] = ("success", "collision", "timeout", "terminal")
CONTINUOUS_METRICS: tuple[str, ...] = (
    "completion_s",
    "duration_s",
    "goal_alignment",
    "min_clearance_m",
    "shield_fraction",
    "would_intervene_fraction",
    "hold_fraction",
    "setpoint_gap_ms",
    "setpoint_step",
    "interrupts",
    "stalls",
    "false_passes",
    "gate_firings",
    "link_interrupts",
    "link_recoveries",
    "cortical_tokens",
    "plans",
    "refusals",
    "refusal_rate",
    "gate_peak",
    "max_level",
    "latency_ms_p50",
    "latency_ms_p95",
    "latency_ms_p99",
    "jitter_ms",
    "decision_age_ms",
    "energy_j",
    "peak_theta_c",
    "thermal_violations",
)


def _clean(value: Any) -> Any:
    """JSON-safe copy: NaN and infinities become ``None``, numpy scalars become Python."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def primary_metric(family: str) -> str | None:
    """First primary metric of the family (Table 6) that is measured per episode."""
    for name in FAMILIES[family].primary:
        if name in BINARY_METRICS or name in CONTINUOUS_METRICS:
            return name
    return None


def _column(episodes: Sequence[EpisodeMetrics], name: str) -> np.ndarray:
    return np.array([float(getattr(e, name)) for e in episodes], dtype=np.float64)


#: Triggers whose alarm rate every report states, also when no flight raised them: the two
#: learned hard causes and the LC-NE gate (any term).
ALARM_TRIGGERS: tuple[str, ...] = ("hard:UNCERTAINTY", "hard:NOVEL", "gate")
_KINDS: tuple[str, ...] = ("hard", "gate", "refusal", "timeout", "link")


def _per_mission(episodes: Sequence[EpisodeMetrics], name: str) -> dict[str, float]:
    """Mean count per mission of every key of a per-episode count mapping."""
    total: Counter[str] = Counter()
    for e in episodes:
        total.update(getattr(e, name))
    n = max(len(episodes), 1)
    return {key: total[key] / n for key in sorted(total)}


def _alarm_rates(episodes: Sequence[EpisodeMetrics], confidence: float) -> dict[str, Any]:
    """Per trigger, the flights that it alarmed at least once (``gate``: any LC-NE wake;
    ``any``: any trigger), with Wilson intervals."""
    labels = sorted({label for e in episodes for label in e.triggers} | set(ALARM_TRIGGERS))
    out: dict[str, Any] = {}
    for label in [*labels, "any"]:
        if label == "gate":
            k = sum(any(t.startswith("gate:") for t in e.triggers) for e in episodes)
        elif label == "any":
            k = sum(bool(e.triggers) for e in episodes)
        else:
            k = sum(e.triggers.get(label, 0) > 0 for e in episodes)
        ci = wilson_interval(k, len(episodes), confidence=confidence)
        out[label] = {"k": k, "rate": ci.estimate, "lower": ci.lower, "upper": ci.upper}
    return out


def _settle(episodes: Sequence[EpisodeMetrics]) -> dict[str, Any]:
    """Stop-then-snapshot waits pooled over the arm's flights: how many interrupts waited, the
    median, 95th percentile and largest wait [ms], and how many waits ended at the bound."""
    waits = np.array([w for e in episodes for w in e.settle_waits_ms], dtype=np.float64)
    capped = sum(e.settle_capped for e in episodes)
    return {
        "n": int(waits.size),
        "median_ms": float(np.median(waits)) if waits.size else math.nan,
        "p95_ms": float(np.percentile(waits, 95)) if waits.size else math.nan,
        "max_ms": float(waits.max()) if waits.size else math.nan,
        "capped": capped,
        "capped_share": capped / waits.size if waits.size else math.nan,
    }


def _goals(episodes: Sequence[EpisodeMetrics]) -> dict[str, Any]:
    """Goal latents pooled over the arm's flights (Milestone 13): milestones composed, those
    replaced by retrieval (the fallback rate, G1), gate firings and false passes (firings more
    than ``false_pass_radius_m`` from the waypoint). Milestones as poses (Milestone 14): the
    segments with a pose arrival (the pose test held for ``n_dw`` decisions), the firing
    delay from entering the arrival radius to a firing that is not a false pass, and the yaw
    error on entering the final waypoint's arrival box (Y3's statistic: its 95th percentile,
    rounded up and at least 10 degrees, sets ``POSE_YAW_RAD``)."""
    composed = sum(e.goals_composed for e in episodes)
    retrieved = sum(e.goals_retrieved for e in episodes)
    firings = sum(e.gate_firings for e in episodes)
    false = sum(e.false_passes for e in episodes)
    delays = np.array([x for e in episodes for x in e.firing_delays_ms], dtype=np.float64)
    entry = np.array([e.goal_entry_yaw_deg for e in episodes], dtype=np.float64)
    entry = entry[np.isfinite(entry)]
    return {
        "composed": composed,
        "retrieved": retrieved,
        "fallback_rate": retrieved / composed if composed else math.nan,
        "gate_firings": firings,
        "false_passes": false,
        "false_pass_share": false / firings if firings else math.nan,
        "pose_arrivals": sum(e.pose_arrivals for e in episodes),
        "firing_delay_ms": {
            "n": int(delays.size),
            "median": float(np.median(delays)) if delays.size else math.nan,
            "p95": float(np.percentile(delays, 95)) if delays.size else math.nan,
            "max": float(delays.max()) if delays.size else math.nan,
        },
        "goal_entry_yaw_deg": {
            "n": int(entry.size),
            "median": float(np.median(entry)) if entry.size else math.nan,
            "p95": float(np.percentile(entry, 95)) if entry.size else math.nan,
            "max": float(entry.max()) if entry.size else math.nan,
        },
    }


def _summarize(episodes: Sequence[EpisodeMetrics], confidence: float) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(episodes)}
    out["outcomes"] = dict(Counter(e.outcome for e in episodes))
    out["h7_violations"] = sum(e.timeout for e in episodes)
    kinds = _per_mission(episodes, "interrupts_by_kind")
    out["interrupts_by_kind"] = {kind: kinds.get(kind, 0.0) for kind in _KINDS}
    out["interrupts_by_origin"] = _per_mission(episodes, "interrupts_by_origin")
    out["alarms"] = _alarm_rates(episodes, confidence)
    out["settle"] = _settle(episodes)
    out["goals"] = _goals(episodes)
    for name in BINARY_METRICS:
        k = sum(bool(getattr(e, name)) for e in episodes)
        ci = wilson_interval(k, len(episodes), confidence=confidence)
        out[name] = {"k": k, "rate": ci.estimate, "lower": ci.lower, "upper": ci.upper}
    for name in CONTINUOUS_METRICS:
        values = _column(episodes, name)
        valid = values[~np.isnan(values)]
        out[name] = {
            "mean": float(valid.mean()) if valid.size else math.nan,
            "median": float(np.median(valid)) if valid.size else math.nan,
            "n": int(valid.size),
        }
    sigma = np.concatenate([e.sigma_bar for e in episodes]) if episodes else np.zeros(0)
    ood = np.concatenate([e.ood for e in episodes]) if episodes else np.zeros(0)
    danger = np.concatenate([e.danger for e in episodes]) if episodes else np.zeros(0, bool)
    out["auroc_sigma"] = auroc(sigma, danger) if sigma.size else math.nan
    out["auroc_ood"] = auroc(ood, danger) if ood.size else math.nan
    out["dangerous_decisions"] = int(danger.sum())
    latents = [e.latents for e in episodes if e.latents.size]
    if latents:
        pooled = torch.from_numpy(np.concatenate(latents).astype(np.float64))
        out["effective_rank"] = effective_rank(pooled) if pooled.shape[0] > 1 else math.nan
        out["latents"] = int(pooled.shape[0])
    else:
        out["effective_rank"] = math.nan
        out["latents"] = 0
    out["dropped"] = sum(e.dropped for e in episodes)
    out["timing_invalid"] = sum(not e.timing_valid for e in episodes)
    real_time = _real_time(episodes)
    if real_time is not None:
        out["real_time"] = real_time
    return out


#: What a timing-invalid flight failed (the first words of its reasons; Milestone 14, phase C).
_REASONS = (
    ("real-time factor", "real-time factor"),
    ("longest command gap", "command gap"),
    ("decision compute", "decision compute"),
    ("decision age", "decision age"),
    ("chunk age", "chunk age"),
    ("consecutive missed", "missed decisions"),
    ("link ", "link fallback"),
    ("the recorder dropped", "recorder drops"),
    ("no decision", "no decision"),
)


def reason_kind(reason: str) -> str:
    """What a timing-invalid flight's reason failed ("command gap", "chunk age", ...)."""
    for prefix, kind in _REASONS:
        if prefix in reason:
            return kind
    return "other"


def _real_time(episodes: Sequence[EpisodeMetrics]) -> dict[str, Any] | None:
    """Timing validity and the timing of real-time flights (PX4 SITL in Gazebo), per arm."""
    flights = [e for e in episodes if e.plant == "px4_gazebo"]
    if not flights:
        return None

    def values(*path: str, scale: float = 1.0) -> np.ndarray:
        out = []
        for e in flights:
            value: Any = e.real_time.get("timing", {})
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if value is not None:
                out.append(float(value) * scale)
        return np.asarray(out, dtype=np.float64)

    def stats(array: np.ndarray) -> dict[str, float]:
        if not array.size:
            return {"median": math.nan, "max": math.nan, "min": math.nan}
        return {
            "median": float(np.median(array)),
            "max": float(array.max()),
            "min": float(array.min()),
        }

    reasons = Counter(kind for e in flights for kind in {reason_kind(r) for r in e.timing_reasons})
    late, chunks = values("late_chunks"), values("chunks")
    out: dict[str, Any] = {
        "flights": len(flights),
        "timing_invalid": sum(not e.timing_valid for e in flights),
        "invalid_by_reason": dict(sorted(reasons.items())),
        "contacts": sum(bool(e.real_time.get("contact")) for e in flights),
        "restarts": sum(bool(e.real_time.get("restarted")) for e in flights),
        "real_time_factor": stats(values("real_time_factor")),
        "command_gap_max_ms": stats(values("command_gap_us", "max_us", scale=1e-3)),
        "decision_compute_p99_ms": stats(values("decision_compute_us", "p99_us", scale=1e-3)),
        "chunk_age_p99_ms": stats(values("chunk_age_us", "p99_us", scale=1e-3)),
        "camera_latency_p99_ms": stats(values("camera_latency_us", "p99_us", scale=1e-3)),
        "max_missed_run": stats(values("max_missed_run")),
        "late_chunk_share": float(late.sum() / chunks.sum()) if chunks.sum() else math.nan,
    }
    out.update(timing_pool([e.real_time.get("timing", {}) for e in flights]))
    out["inference"] = inference_tally(
        [((e.real_time.get("timing") or {}).get("process") or {}).get("inference") for e in flights]
    )
    out["shield"] = shield_tally([e.real_time.get("shield") for e in flights])
    return out


def shield_tally(records: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    """What flights' shields read (Milestone 14, D3), from each flight's ``shield`` record:
    flights per source (``known``, ``depth``), flights without a record counted apart, and the
    depth shadow over the flights that had it: frames, comparisons with the known map where an
    obstacle was near, comparisons where depth saw nothing (``unseen``) or saw it more than 1 m
    farther, the clearance error at the 95th percentile (the median flight's and the largest),
    and with the depth shield the points it read per frame (the median flight's median, the
    fewest)."""
    points: Counter[str] = Counter()
    unrecorded = 0
    shadows: list[dict[str, Any]] = []
    for record in records:
        if not record:
            unrecorded += 1
            continue
        points[str(record.get("points", "?"))] += 1
        if record.get("shadow"):
            shadows.append(record["shadow"])
    out: dict[str, Any] = {
        "flights": len(records),
        "unrecorded": unrecorded,
        "points": dict(sorted(points.items())),
        "shadow_flights": len(shadows),
    }
    if shadows:
        for key in ("frames", "compared", "unseen", "farther_by_1m"):
            out[key] = int(sum(int(s.get(key) or 0) for s in shadows))
        errors = [s["clearance_error_p95_m"] for s in shadows if "clearance_error_p95_m" in s]
        out["clearance_error_p95_m"] = (
            None
            if not errors
            else {"median": round(float(np.median(errors)), 3), "max": round(max(errors), 3)}
        )
        handed = [s["shield_points_p50"] for s in shadows if "shield_points_p50" in s]
        fewest = [s["shield_points_min"] for s in shadows if "shield_points_min" in s]
        out["shield_points"] = (
            None
            if not handed
            else {"median": float(np.median(handed)), "min": int(min(fewest)) if fewest else None}
        )
    return out


def shield_text(tally: dict[str, Any] | None) -> str:
    """:func:`shield_tally` in one line (``-`` without flights)."""
    if not tally or not tally.get("flights"):
        return "-"
    n = tally["flights"]
    parts = [f"{source} in {k} of {n} flights" for source, k in tally["points"].items()]
    if tally.get("unrecorded"):
        parts.append(f"{tally['unrecorded']} of {n} unrecorded")
    if tally.get("shadow_flights"):
        compared = tally["compared"]
        share = f" ({tally['unseen'] / compared:.1%})" if compared else ""
        parts.append(
            f"shadow: {compared} comparisons near obstacles, {tally['unseen']} unseen{share}, "
            f"{tally['farther_by_1m']} farther by 1 m"
        )
        error = tally.get("clearance_error_p95_m")
        if error:
            parts.append(
                f"clearance error p95 {error['median']:.3f} m (median flight), {error['max']:.3f} max"
            )
        handed = tally.get("shield_points")
        if handed:
            fewest = "-" if handed["min"] is None else str(handed["min"])
            parts.append(f"the shield read {handed['median']:g} points per frame, {fewest} fewest")
    return "; ".join(parts)


def inference_tally(records: Sequence[dict[str, Any] | None]) -> dict[str, Any]:
    """Where flights' models ran, from each flight's ``process.inference`` (Milestone 14, E0):
    flights per device kind and type, the FP32 flags of those on CUDA, the most GPU memory a
    flying process held [MB], and ``strict_fp32``: whether every CUDA flight in FP32 had TF32
    off for matrix products and convolutions (None without one). Flights without a record are
    counted apart (``unrecorded``)."""
    placements: Counter[str] = Counter()
    flags: Counter[str] = Counter()
    gpu: list[float] = []
    unrecorded = 0
    strict: bool | None = None
    for record in records:
        if not record:
            unrecorded += 1
            continue
        kind = str(record.get("device", "?")).split(":")[0]
        dtype = str(record.get("dtype", "?"))
        placements[f"{kind} {dtype}"] += 1
        fp32 = record.get("fp32")
        if isinstance(fp32, dict):
            flags[f"matmul {fp32.get('matmul', '?')}, conv {fp32.get('conv', '?')}"] += 1
            if kind == "cuda" and dtype == "float32":
                ieee = fp32.get("matmul") == "ieee" and fp32.get("conv") == "ieee"
                strict = ieee if strict is None else strict and ieee
        if record.get("max_allocated_mb") is not None:
            gpu.append(float(record["max_allocated_mb"]))
    return {
        "flights": len(records),
        "unrecorded": unrecorded,
        "placements": dict(sorted(placements.items())),
        "fp32": dict(sorted(flags.items())),
        "strict_fp32": strict,
        "gpu_mb_max": max(gpu, default=None),
    }


def inference_text(tally: dict[str, Any] | None) -> str:
    """:func:`inference_tally` in one line (``-`` without flights)."""
    if not tally or not tally.get("flights"):
        return "-"
    n = tally["flights"]
    parts = [f"{where} in {k} of {n} flights" for where, k in tally["placements"].items()]
    if tally.get("unrecorded"):
        parts.append(f"{tally['unrecorded']} of {n} unrecorded")
    for flags, k in tally.get("fp32", {}).items():
        parts.append(f"FP32 {flags} in {k}")
    if tally.get("strict_fp32") is False:
        parts.append("TF32 WAS ON in a CUDA FP32 flight")
    if tally.get("gpu_mb_max") is not None:
        parts.append(f"GPU memory at most {tally['gpu_mb_max']:.1f} MB")
    return "; ".join(parts)


def timing_pool(timings: Sequence[dict[str, Any]], *, tick_us: int = 10_000) -> dict[str, Any]:
    """What phase D reads from a set of flights' timing records (Milestone 14; records without
    the fields contribute nothing): Hypothesis 1's targets met (flights per target), the main
    histograms pooled over the flights (median, 99th percentile and largest [us]), the garbage
    collector (collections per generation, flights with a pause of at least two ticks, the
    longest pause [us]), the command gaps of at least two ticks and how many of them the
    collector's pauses cover, the box's CPU load and the process's CPU use, and the memory a
    flight added [MB]. ``tick_us`` is the reflex tick ``delta_b``."""
    out: dict[str, Any] = {}
    targets: dict[str, list[int]] = {}
    for timing in timings:
        for name, met in (timing.get("targets") or {}).items():
            if met is not None:
                counts = targets.setdefault(name, [0, 0])
                counts[0] += int(bool(met))
                counts[1] += 1
    if targets:
        out["targets"] = {name: {"k": k, "n": n} for name, (k, n) in sorted(targets.items())}
    pooled: dict[str, dict[str, int | None]] = {}
    names = sorted({name for t in timings for name in (t.get("histograms") or {})})
    for name in names:
        parts = [
            HistogramSnapshot.from_sparse(name, t["histograms"][name])
            for t in timings
            if name in (t.get("histograms") or {})
        ]
        snapshot = HistogramSnapshot.pooled(name, parts)
        pooled[name] = {
            "n": snapshot.count,
            "p50_us": snapshot.percentile_us(0.5),
            "p99_us": snapshot.percentile_us(0.99),
            "max_us": snapshot.max_us,
        }
    if pooled:
        out["pooled"] = pooled
    records = [t["gc"] for t in timings if t.get("gc")]
    if records:
        out["gc"] = {
            "mode": sorted({str(r.get("mode")) for r in records}),
            "collections": [sum(int(r["collections"][g]) for r in records) for g in range(3)],
            "flights_with_long_pause": sum(int(r["pause_max_us"]) >= 2 * tick_us for r in records),
            "pause_max_us": max(int(r["pause_max_us"]) for r in records),
            "after_flight_max_us": max(
                (
                    int(r["after_flight_us"])
                    for r in records
                    if r.get("after_flight_us") is not None
                ),
                default=None,
            ),
        }
    gaps = [t["long_gaps"] for t in timings if t.get("long_gaps")]
    if gaps:
        out["long_gaps"] = {
            "n": sum(int(g["n"]) for g in gaps),
            "gc": sum(int(g["gc"]) for g in gaps),
            "flights_with": sum(int(g["n"]) > 0 for g in gaps),
        }
    loads = [t["load"] for t in timings if t.get("load")]
    if loads:
        busy = [float(x["box_busy"]) for x in loads if x.get("box_busy") is not None]
        busiest = [max(x["busy_by_cpu"].values()) for x in loads if x.get("busy_by_cpu")]
        cores = [float(x["process_cores"]) for x in loads if x.get("process_cores") is not None]
        grown = [
            float(x["rss_mb"]["end"]) - float(x["rss_mb"]["start"])
            for x in loads
            if (x.get("rss_mb") or {}).get("start") is not None
            and (x.get("rss_mb") or {}).get("end") is not None
        ]
        out["load"] = {
            "box_busy_median": float(np.median(busy)) if busy else math.nan,
            "box_busy_max": max(busy) if busy else math.nan,
            "busiest_cpu_median": float(np.median(busiest)) if busiest else math.nan,
            "process_cores_median": float(np.median(cores)) if cores else math.nan,
            "rss_growth_mb_median": float(np.median(grown)) if grown else math.nan,
            "rss_growth_mb_max": max(grown) if grown else math.nan,
        }
    processes = [t["process"] for t in timings if t.get("process")]
    if processes:
        first = processes[0]
        out["process"] = {
            key: first.get(key)
            for key in (
                "gc",
                "switch_interval_in_effect_us",
                "affinity_reserve",
                "shadow_every",
                "torch_threads",
                "cpus",
            )
        }
    return out


def _compare(
    arm: Sequence[EpisodeMetrics], reference: Sequence[EpisodeMetrics], confidence: float
) -> dict[str, Any]:
    if [e.seed for e in arm] != [e.seed for e in reference]:
        raise ValueError("comparisons must be paired: the arms flew different seeds")
    out: dict[str, Any] = {"n": len(arm), "binary": {}, "continuous": {}}
    for name in BINARY_METRICS:
        result = paired_binary(
            [bool(getattr(e, name)) for e in arm],
            [bool(getattr(e, name)) for e in reference],
            confidence=confidence,
        )
        out["binary"][name] = {
            "rate": result.a.estimate,
            "rate_reference": result.b.estimate,
            "difference": result.difference,
            "arm_only": result.a_only,
            "reference_only": result.b_only,
            "p_exact": result.test.p_exact,
            "chi2": result.test.statistic,
            "p_asymptotic": result.test.p_asymptotic,
        }
    for name in CONTINUOUS_METRICS:
        cont = paired_continuous(_column(arm, name), _column(reference, name))
        out["continuous"][name] = {
            "n": cont.n,
            "mean": cont.mean_a,
            "mean_reference": cont.mean_b,
            "mean_difference": cont.mean_difference,
            "median_difference": cont.median_difference,
            "sd_difference": cont.sd_difference,
            "higher": cont.test.positive,
            "lower": cont.test.negative,
            "ties": cont.test.ties,
            "p_sign": cont.test.p_exact,
        }
    return out


def build_report(result: EvalResult, *, confidence: float = 0.95) -> dict[str, Any]:
    """Everything of the module docstring, as plain data."""
    cfg = result.config
    arms = {
        item.arm_id: {
            "family": item.family,
            "label": item.label,
            "kind": item.kind,
            **_summarize(result.episodes[item.arm_id], confidence),
        }
        for item in result.arms
    }
    comparisons: list[dict[str, Any]] = []
    notes: list[str] = []
    for family in sorted({item.family for item in result.arms}, key=lambda f: int(f[1:])):
        reference = cfg.reference(family)
        members = [i.arm_id for i in result.arms if i.family == family and i.arm_id != reference]
        if not members:
            continue
        if reference not in result.episodes:
            notes.append(f"{family}: reference {reference} was not flown; no comparison")
            continue
        metric = primary_metric(family)
        for arm_id in members:
            entry = {
                "family": family,
                "arm": arm_id,
                "reference": reference,
                **_compare(result.episodes[arm_id], result.episodes[reference], confidence),
            }
            if metric is None:
                entry["primary"] = {"metric": None, "p": math.nan}
            elif metric in BINARY_METRICS:
                entry["primary"] = {
                    "metric": metric,
                    "test": "McNemar exact",
                    "effect": entry["binary"][metric]["difference"],
                    "p": entry["binary"][metric]["p_exact"],
                }
            else:
                entry["primary"] = {
                    "metric": metric,
                    "test": "sign test (exact)",
                    "effect": entry["continuous"][metric]["mean_difference"],
                    "p": entry["continuous"][metric]["p_sign"],
                }
            comparisons.append(entry)
    adjusted = holm_adjust([c["primary"]["p"] for c in comparisons])
    for entry, p_holm in zip(comparisons, adjusted, strict=True):
        entry["primary"]["p_holm"] = p_holm
        entry["primary"]["reject"] = bool(not math.isnan(p_holm) and p_holm <= cfg.alpha)
    report: dict[str, Any] = _clean(
        {
            "alpha": cfg.alpha,
            "confidence": confidence,
            "policy": cfg.policy,
            "seeds": list(result.seeds),
            "arms": arms,
            "comparisons": comparisons,
            "notes": notes,
            "episodes": [e.export() for item in result.arms for e in result.episodes[item.arm_id]],
            "stack_overrides": cfg.stack_overrides,
            "runtime": cfg.runtime,
            "calibration": result.calibration,
            "execution": result.execution,
        }
    )
    return report


def _pct(entry: dict[str, Any]) -> str:
    rate, lo, hi = entry["rate"], entry["lower"], entry["upper"]
    if rate is None:
        return "-"
    return f"{100 * rate:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def _pct_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{100.0 * float(value):.0f} %"


def _settle_cell(settle: dict[str, Any]) -> str:
    if not settle["n"]:
        return "- | -"
    return (
        f"{_num(settle['median_ms'], 4)} / {_num(settle['p95_ms'], 4)} | "
        f"{settle['capped']}/{settle['n']}"
    )


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def to_markdown(report: dict[str, Any]) -> str:
    """The report's tables in Markdown."""
    lines = [
        "# Paired evaluation",
        "",
        f"{len(report['seeds'])} paired missions per arm; policy `{report['policy']}`; "
        f"Wilson {int(100 * report['confidence'])}% intervals; Holm at alpha = "
        f"{report['alpha']}.",
        "",
        "## Arms",
        "",
        "| arm | kind | n | success % | collision % | timeout % | terminal % | shield % "
        "| align | tokens | energy J | AUROC sigma |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_id, s in report["arms"].items():
        lines.append(
            f"| {arm_id} | {s['kind']} | {s['n']} | {_pct(s['success'])} | "
            f"{_pct(s['collision'])} | {_pct(s['timeout'])} | {_pct(s['terminal'])} | "
            f"{_num(None if s['shield_fraction']['mean'] is None else 100 * s['shield_fraction']['mean'])} | "
            f"{_num(s['goal_alignment']['mean'])} | "
            f"{_num(s['cortical_tokens']['mean'])} | {_num(s['energy_j']['mean'])} | "
            f"{_num(s['auroc_sigma'])} |"
        )
    lines += [
        "",
        "## Interrupts and alarms",
        "",
        "Interrupts per mission by kind, and the share of flights each trigger alarmed at "
        "least once (Wilson intervals); gate peak: median per flight of the largest "
        "`s_LC - kappa_w mu_E E_wake` while a wake would escalate (a flight wakes the cortex "
        "on Eq. 27 when it reaches `theta_0`); settle: waits of the interrupts that waited for "
        "the vehicle to come to rest (stop-then-snapshot), median / 95th percentile [ms], and "
        "the waits that ended at the bound.",
        "",
        "| arm | interrupts | hard | gate | refusal | timeout | link "
        "| alarmed: hard UNCERTAINTY % | hard NOVEL % | gate % | gate peak | settle ms "
        "| settle capped |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm_id, s in report["arms"].items():
        kinds, alarms = s["interrupts_by_kind"], s["alarms"]
        lines.append(
            f"| {arm_id} | {_num(sum(kinds.values()))} | "
            + " | ".join(_num(kinds[k]) for k in _KINDS)
            + " | "
            + " | ".join(_pct(alarms[t]) for t in ALARM_TRIGGERS)
            + f" | {_num(s['gate_peak']['median'])} | {_settle_cell(s['settle'])} |"
        )
    lines += [
        "",
        "## Goal latents",
        "",
        "Milestones composed by the cortex and those whose projected goal fell outside the "
        "latent support and was replaced by retrieval (G1: the fallback rate); milestone-gate "
        "firings and false passes (firings farther than the false-pass radius from the "
        "waypoint); pose arrivals (milestone segments in which the pose test held for the "
        "gate's debounce: the waypoint within the arrival radius and its yaw within the "
        "tolerance) and the firing delay from entering the arrival radius to a firing, median "
        "and 95th percentile; the yaw error on entering the goal's arrival box, median and "
        "95th percentile (the statistic of the pose test's yaw tolerance).",
        "",
        "| arm | goals composed | retrieved (fallback) | gate firings | false passes "
        "| pose arrivals | firing delay [ms] | goal entry yaw [deg] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm_id, s in report["arms"].items():
        g = s["goals"]
        delay = g.get("firing_delay_ms") or {}
        entry = g.get("goal_entry_yaw_deg") or {}
        lines.append(
            f"| {arm_id} | {g['composed']} | {g['retrieved']} ({_pct_value(g['fallback_rate'])}) "
            f"| {g['gate_firings']} | {g['false_passes']} "
            f"({_pct_value(g['false_pass_share'])}) | {g.get('pose_arrivals', '-')} "
            f"| {_num(delay.get('median'))} / {_num(delay.get('p95'))} "
            f"| {_num(entry.get('median'))} / {_num(entry.get('p95'))} |"
        )
    real_time = {
        arm_id: s["real_time"] for arm_id, s in report["arms"].items() if s.get("real_time")
    }
    if real_time:
        lines += [
            "",
            "## Real time (PX4 SITL in Gazebo)",
            "",
            "Flights whose timing failed the gates (D1: the real-time factor, the longest gap "
            "between runtime commands at the link against two ticks, decision compute and chunk "
            "age at the 99th percentile, consecutive missed decisions, a fallback of the link), "
            "with what they failed; per flight, the median and the largest of: the real-time "
            "factor (median, least), the longest command gap, decision compute and chunk age at "
            "the 99th percentile [ms]; the share of late chunks; contacts and simulator "
            "restarts.",
            "",
            "| arm | flights | timing-invalid | failed | real-time factor | command gap ms "
            "| compute p99 ms | chunk age p99 ms | late chunks | contacts | restarts |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for arm_id, r in real_time.items():
            failed = ", ".join(f"{k} {v}" for k, v in r["invalid_by_reason"].items()) or "-"
            rtf = r["real_time_factor"]
            lines.append(
                f"| {arm_id} | {r['flights']} | {r['timing_invalid']} | {failed} | "
                f"{_num(rtf['median'], 4)} ({_num(rtf['min'], 4)}) | "
                + " | ".join(
                    f"{_num(r[k]['median'])} / {_num(r[k]['max'])}"
                    for k in ("command_gap_max_ms", "decision_compute_p99_ms", "chunk_age_p99_ms")
                )
                + f" | {_pct_value(r['late_chunk_share'])} | {r['contacts']} | {r['restarts']} |"
            )
        lines += [
            "",
            "Hypothesis 1's targets (flights that met them: the longest setpoint gap below two "
            "ticks, decision compute within T_d and decision age within 50 ms at the 99th "
            "percentile); pooled over the flights, the 99th percentile and the largest command "
            "gap and decision compute [ms]; the garbage collector (collections per generation, "
            "the longest pause [ms]) and the command gaps of two ticks or more (of them, covered "
            "by its pauses).",
            "",
            "| arm | setpoint gap | compute | decision age | gap p99 / max ms | compute p99 / "
            "max ms | collections | longest pause ms | long gaps (GC) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for arm_id, r in real_time.items():
            targets = r.get("targets") or {}
            pooled = r.get("pooled") or {}
            gc_stats = r.get("gc") or {}
            gaps = r.get("long_gaps") or {}

            def met(name: str, targets: dict[str, Any] = targets) -> str:
                t = targets.get(name)
                return "-" if not t else f"{t['k']}/{t['n']}"

            def ms(name: str, key: str, pooled: dict[str, Any] = pooled) -> str:
                value = (pooled.get(name) or {}).get(key)
                return "-" if value is None else f"{value / 1e3:.1f}"

            collections = gc_stats.get("collections")
            longest = gc_stats.get("pause_max_us")
            lines.append(
                f"| {arm_id} | {met('setpoint_gap')} | {met('decision_compute')} "
                f"| {met('decision_age')} "
                f"| {ms('link.command_gap_us', 'p99_us')} / {ms('link.command_gap_us', 'max_us')} "
                f"| {ms('decision.compute_us', 'p99_us')} / {ms('decision.compute_us', 'max_us')} "
                f"| {'-' if not collections else ' / '.join(str(c) for c in collections)} "
                f"| {'-' if longest is None else f'{longest / 1e3:.1f}'} "
                f"| {gaps.get('n', '-')} ({gaps.get('gc', '-')}) |"
            )
        lines += [
            "",
            "Where the models ran (Milestone 14, E0): the device and type of each flight's models, "
            "the FP32 flags of those on CUDA (TF32 off: ieee) and the most GPU memory a flying "
            "process held.",
            "",
            "| arm | where |",
            "|---|---|",
        ]
        for arm_id, r in real_time.items():
            lines.append(f"| {arm_id} | {inference_text(r.get('inference'))} |")
        lines += [
            "",
            "What the shield read (Milestone 14, D3): the known map's points or the depth "
            "camera's, and the depth shadow against the known map.",
            "",
            "| arm | shield |",
            "|---|---|",
        ]
        for arm_id, r in real_time.items():
            lines.append(f"| {arm_id} | {shield_text(r.get('shield'))} |")
    execution = report.get("execution") or {}
    if execution:
        lines += [
            "",
            f"Execution: {execution.get('workers')} worker(s) x {execution.get('torch_threads')} "
            f"torch thread(s) on {execution.get('cpus')} CPUs ({execution.get('start_method')}), "
            f"BLAS at 1 thread in k-NN queries, {_num(execution.get('wall_s'), 4)} s.",
        ]
        for arm_id, note in (execution.get("chunk_tail") or {}).items():
            lines += ["", f"Chunk tail, {arm_id}: {note}."]
    lines += [
        "",
        "## Paired comparisons (primary family, Holm-corrected)",
        "",
        "| family | arm | reference | primary metric | test | effect | p | p (Holm) | reject |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in report["comparisons"]:
        p = c["primary"]
        lines.append(
            f"| {c['family']} | {c['arm']} | {c['reference']} | {p['metric']} | "
            f"{p.get('test', '-')} | {_num(p.get('effect'))} | {_num(p['p'])} | "
            f"{_num(p.get('p_holm'))} | {'yes' if p.get('reject') else 'no'} |"
        )
    if report["comparisons"]:
        lines += [
            "",
            "## Binary outcomes per comparison (McNemar)",
            "",
            "| arm | reference | outcome | rate | reference rate | arm only | reference only "
            "| p exact | p asymptotic |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in report["comparisons"]:
            for name, b in c["binary"].items():
                lines.append(
                    f"| {c['arm']} | {c['reference']} | {name} | {_num(b['rate'])} | "
                    f"{_num(b['rate_reference'])} | {b['arm_only']} | {b['reference_only']} | "
                    f"{_num(b['p_exact'])} | {_num(b['p_asymptotic'])} |"
                )
    for note in report["notes"]:
        lines += ["", f"Note: {note}"]
    return "\n".join(lines) + "\n"


def write_report(result: EvalResult, out_dir: str | Path) -> tuple[Path, Path]:
    """Write ``report.json`` and ``report.md`` under ``out_dir``."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    report = build_report(result)
    json_path, md_path = root / "report.json", root / "report.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    md_path.write_text(to_markdown(report))
    return json_path, md_path
