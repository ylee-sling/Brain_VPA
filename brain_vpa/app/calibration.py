# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The output of ``brain-vpa-calibrate``, as every launcher applies it.

``brain-vpa-run``, ``brain-vpa-eval`` and ``brain-vpa-collect`` take ``--calibration`` with
one meaning: the directory written by ``brain-vpa-calibrate`` (or the ``calibration.yaml``
in it). The thresholds of ``calibration.yaml`` (the conformal gate threshold ``tau`` of
Lemma 1, the dispersion thresholds ``sigma_lo`` and ``sigma_crit``) override the stack
configuration section by section, and the k-NN banks of ``calibration.npz``, when present,
become the latent support test (G1) and the thalamic OOD monitor (G2).

The k-NN scores are immutable and shared; :meth:`Calibration.ood_monitor` returns a fresh
monitor on every call, because a monitor counts consecutive novel decisions and must not
carry that count from one mission into the next.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..association.projectors import LatentSupport
from ..config import StackConfig, from_mapping, to_mapping
from ..diencephalon.thalamus.ood import NOVEL_SUSTAIN, OodMonitor
from ..embodiments.rendering import LEGACY_RENDERER, RECORDED_RENDERERS
from ..numerics import KnnScore
from ..training.calibrate import clamp_uncertainty_sustain

__all__ = [
    "CALIBRATION_BANKS",
    "CALIBRATION_SUMMARY",
    "CALIBRATION_YAML",
    "Calibration",
    "calibrated_uncertainty_sustain",
    "calibration_renderer",
    "load_calibration",
]

CALIBRATION_YAML = "calibration.yaml"
CALIBRATION_BANKS = "calibration.npz"
CALIBRATION_SUMMARY = "summary.json"
MAX_NEIGHBOURS = 5


@dataclass(frozen=True, slots=True, eq=False)
class Calibration:
    """Calibrated thresholds and banks.

    Attributes:
        source: the ``calibration.yaml`` that was read.
        overrides: ``section -> field -> value`` overrides of :class:`StackConfig`.
        support_knn, ood_knn: k-NN scores over the support and OOD banks (``None`` without
            ``calibration.npz``).
        banks: shapes, ``k`` and scales of the banks, for reports.
        ood_sustain: decisions ``o_t`` must exceed 1 before ``NOVEL``: the trigger the OOD
            scale was calibrated for (older calibrations: the monitor's default).
        renderer: renderer of the frames it was calibrated on (``summary.json``; 1 for a
            calibration written before Milestone 13, ``None`` without a summary or for
            synthetic data).
    """

    source: Path
    overrides: dict[str, dict[str, Any]]
    support_knn: KnnScore | None = None
    ood_knn: KnnScore | None = None
    banks: dict[str, Any] | None = None
    ood_sustain: int = NOVEL_SUSTAIN
    renderer: int | None = None

    @property
    def has_banks(self) -> bool:
        return self.support_knn is not None

    def merge_into(self, data: dict[str, Any]) -> dict[str, Any]:
        """A stack mapping (as read from YAML) with the calibrated values merged into its
        sections; other keys of a section are kept."""
        merged = dict(data)
        for section, values in self.overrides.items():
            merged[section] = {**dict(merged.get(section, {})), **values}
        return merged

    def apply(self, cfg: StackConfig) -> StackConfig:
        """``cfg`` with the calibrated values (an unknown key is a ``KeyError``)."""
        result: StackConfig = from_mapping(StackConfig, self.merge_into(to_mapping(cfg)))
        return result

    def flat(self) -> dict[str, Any]:
        """The overrides as dotted paths, e.g. ``{"fast.gate_threshold": 0.31}``."""
        return {
            f"{section}.{key}": value
            for section, values in self.overrides.items()
            for key, value in values.items()
        }

    def support(self) -> LatentSupport | None:
        """The latent support test (G1) over the calibrated bank."""
        return None if self.support_knn is None else LatentSupport(self.support_knn)

    def ood_monitor(self) -> OodMonitor | None:
        """A fresh thalamic OOD monitor (G2) over the calibrated bank."""
        if self.ood_knn is None:
            return None
        return OodMonitor(self.ood_knn, sustain=self.ood_sustain)

    def summary(self) -> dict[str, Any]:
        """What a report records about the calibration that was applied."""
        out: dict[str, Any] = {
            "source": str(self.source),
            "overrides": self.flat(),
            "renderer": self.renderer,
        }
        if self.banks is not None:
            out["banks"] = dict(self.banks)
        return out


def calibration_renderer(folder: Path) -> int | None:
    """Renderer of the frames a calibration was made on, from its ``summary.json``: the
    recorded value, :data:`~brain_vpa.embodiments.rendering.LEGACY_RENDERER` for a summary
    written before Milestone 13, ``None`` without a summary."""
    path = folder / CALIBRATION_SUMMARY
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or "renderer" not in summary:
        return LEGACY_RENDERER
    value = summary["renderer"]
    if value is None:
        return None
    if int(value) not in RECORDED_RENDERERS:
        raise ValueError(f"{path}: unknown renderer {value!r}")
    return int(value)


def calibrated_uncertainty_sustain(path: str | Path) -> int:
    """The per-flight sustain of UNCERTAINTY that ``brain-vpa-calibrate`` reported for a
    calibration (``summary.json``, block ``uncertainty``; Milestone 13), in decisions, clamped to
    ``UNCERTAINTY_SUSTAIN_RANGE`` as the calibration writes it (Milestone 14; a summary of
    Milestone 13 has no clamped value and is clamped here)."""
    given = Path(path)
    folder = given if given.is_dir() else given.parent
    summary_path = folder / CALIBRATION_SUMMARY
    if not summary_path.is_file():
        raise FileNotFoundError(f"no {CALIBRATION_SUMMARY} at {summary_path}")
    block = json.loads(summary_path.read_text(encoding="utf-8")).get("uncertainty")
    if not isinstance(block, dict) or "conformal_sustain" not in block:
        raise ValueError(
            f"{summary_path} reports no per-flight UNCERTAINTY sustain: calibrate with "
            "brain-vpa-calibrate from Milestone 13 on"
        )
    value = int(block["conformal_sustain"])
    if value < 1:
        raise ValueError(f"{summary_path}: the per-flight sustain must be at least 1")
    if "clamped_sustain" in block:
        return int(block["clamped_sustain"])
    return clamp_uncertainty_sustain(value)[0]


def load_calibration(path: str | Path) -> Calibration:
    """Read a directory written by ``brain-vpa-calibrate``, or a ``calibration.yaml`` (its
    banks are then looked up next to it). The banks are optional; the YAML is not."""
    given = Path(path)
    yaml_path = given / CALIBRATION_YAML if given.is_dir() else given
    if not yaml_path.is_file():
        raise FileNotFoundError(f"no {CALIBRATION_YAML} at {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or not all(isinstance(v, dict) for v in raw.values()):
        raise ValueError(f"{yaml_path}: expected a mapping of configuration sections")
    overrides = {str(section): dict(values) for section, values in raw.items()}
    renderer = calibration_renderer(yaml_path.parent)
    banks_path = yaml_path.with_name(CALIBRATION_BANKS)
    if not banks_path.is_file():
        return Calibration(yaml_path, overrides, renderer=renderer)
    with np.load(banks_path) as banks:
        # One k for both banks unless the OOD calibration recorded its own (Milestone 11),
        # together with the NOVEL trigger it was calibrated for.
        k = min(MAX_NEIGHBOURS, int(banks["support_bank"].shape[0]) - 1)
        ood_k = int(banks["ood_k"]) if "ood_k" in banks.files else k
        sustain = int(banks["ood_sustain"]) if "ood_sustain" in banks.files else NOVEL_SUSTAIN
        support = KnnScore(banks["support_bank"], k=k, scale=float(banks["support_scale"]))
        ood = KnnScore(banks["ood_bank"], k=ood_k, scale=float(banks["ood_scale"]))
        info = {
            "path": str(banks_path),
            "k": k,
            "support": list(banks["support_bank"].shape),
            "support_scale": support.scale,
            "ood": list(banks["ood_bank"].shape),
            "ood_k": ood_k,
            "ood_scale": ood.scale,
            "ood_sustain": sustain,
        }
    return Calibration(yaml_path, overrides, support, ood, info, sustain, renderer)
