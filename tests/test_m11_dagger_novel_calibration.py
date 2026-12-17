# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Fixes from the second NCP pilot run (Milestone 11).

* NOVEL: the OOD scale is a split-conformal quantile, over whole held-out episodes, of the
  statistic the runtime trigger acts on. New in-distribution episodes rarely raise NOVEL and
  out-of-distribution ones do; the leave-one-out scale (negative control) fires on nearly all.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from conftest import rng_for

from brain_vpa.app.calibration import load_calibration
from brain_vpa.diencephalon.thalamus.ood import NOVEL_SUSTAIN, OodMonitor
from brain_vpa.numerics import KnnScore
from brain_vpa.training import calibrate
from brain_vpa.training.calibrate import calibrate_novelty


# ===========================================================================
# NOVEL: split-conformal on the sustained trigger
# ===========================================================================
def _worlds(
    rng: np.random.Generator, n: int, *, dim: int = 16, length: int = 60, offset: float = 0.0
) -> list[np.ndarray]:
    """Class-token episodes: a world of its own (a random point) plus a slow walk through it.
    Frames of one episode lie close together; another world is a new draw of the same law,
    unless ``offset`` moves it out of distribution."""
    out = []
    for _ in range(n):
        world = rng.standard_normal(dim) + offset
        walk = np.cumsum(rng.standard_normal((length, dim)) * 0.05, axis=0)
        out.append((world + walk + 0.02 * rng.standard_normal((length, dim))).astype(np.float32))
    return out


def _alarms(knn: KnnScore, episodes: list[np.ndarray], sustain: int) -> list[bool]:
    """Whether each episode raises NOVEL, through the runtime monitor itself."""
    out = []
    for tokens in episodes:
        monitor = OodMonitor(knn, sustain=sustain)
        raised = False
        for token in tokens:
            monitor.update(token)
            raised = raised or monitor.novel
        out.append(raised)
    return out


def test_novel_scale_bounds_false_alarms_on_new_in_distribution_worlds() -> None:
    rng = rng_for(111)
    held_out = _worlds(rng, 120)
    eps = 0.1
    novelty, warnings = calibrate_novelty(held_out, eps=eps, bank_frames=2048, seed=0)
    assert warnings == [] and novelty.sustain == NOVEL_SUSTAIN and novelty.k == 5
    assert (novelty.bank_episodes, novelty.calibration_episodes) == (60, 60)
    assert novelty.bank.shape == (2048, 16) and novelty.rank == math.ceil(61 * (1 - eps))
    assert novelty.level == pytest.approx(1 - novelty.rank / 61) and novelty.level <= eps
    knn = KnnScore(novelty.bank, k=novelty.k, scale=novelty.scale)
    # The statistic is the trigger: an episode alarms exactly when it exceeds the scale.
    some = held_out[:20]
    distance = KnnScore(novelty.bank, k=novelty.k, scale=1.0)
    statistic = [
        np.lib.stride_tricks.sliding_window_view(distance.distances(e), NOVEL_SUSTAIN)
        .min(axis=1)
        .max()
        for e in some
    ]
    assert _alarms(knn, some, NOVEL_SUSTAIN) == [s > novelty.scale for s in statistic]
    fresh = _worlds(rng_for(112), 300)
    rate = float(np.mean(_alarms(knn, fresh, NOVEL_SUSTAIN)))
    assert rate <= 2 * eps, rate  # new worlds of the same law: about eps, by exchangeability
    shifted = _worlds(rng_for(113), 100, offset=3.0)
    assert float(np.mean(_alarms(knn, shifted, NOVEL_SUSTAIN))) >= 0.98  # still detected
    # Negative control: the leave-one-out quantile inside the bank (the scale before M11) is
    # set by neighbours from the same episode, so nearly every new world raises NOVEL.
    old = KnnScore(novelty.bank, k=novelty.k, scale=novelty.loo_scale)
    assert novelty.loo_scale < novelty.scale
    assert float(np.mean(_alarms(old, fresh, NOVEL_SUSTAIN))) >= 0.8


def test_novel_calibration_reports_what_few_episodes_can_certify() -> None:
    six = _worlds(rng_for(114), 6)
    novelty, warnings = calibrate_novelty(six, eps=0.05)
    assert novelty.calibration_episodes == 3 and novelty.rank == 3
    assert novelty.level == pytest.approx(0.25) and len(warnings) == 1
    assert "1/(n+1) = 0.250" in warnings[0] and "at least 38 held-out episodes" in warnings[0]
    assert novelty.statistics.shape == (3,) and np.isfinite(novelty.statistics).all()
    assert novelty.scale == pytest.approx(float(novelty.statistics.max()))
    with pytest.raises(ValueError, match="at least two held-out episodes"):
        calibrate_novelty(six[:1])
    with pytest.raises(ValueError, match="0 < eps < 1"):
        calibrate_novelty(six, eps=1.0)


def test_calibration_file_carries_the_novel_trigger_to_the_runtime(tmp_path: Path) -> None:
    out = tmp_path / "cal"
    assert calibrate.main(["--synthetic", "--tiny", "--out", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text())
    novelty = summary["novelty"]
    assert novelty["sustain"] == NOVEL_SUSTAIN and novelty["calibration_episodes"] == 2
    assert novelty["bank_episodes"] == 2 and 0.0 <= novelty["level"] < 1.0
    assert any(w.startswith("NOVEL: 2 calibration episodes") for w in summary["warnings"])
    with np.load(out / "calibration.npz") as banks:
        arrays = dict(banks)
    assert int(arrays["ood_sustain"]) == NOVEL_SUSTAIN and int(arrays["ood_k"]) == 5
    assert float(arrays["ood_scale"]) == pytest.approx(novelty["scale"])
    calibration = load_calibration(out)
    monitor = calibration.ood_monitor()
    assert monitor is not None and monitor.sustain == NOVEL_SUSTAIN
    assert calibration.banks is not None and calibration.banks["ood_sustain"] == NOVEL_SUSTAIN
    # A token far from every bank entry raises NOVEL after `sustain` decisions; bank entries
    # themselves never do.
    bank = arrays["ood_bank"]
    far = bank.mean(axis=0) + 100.0 * (float(bank.std()) + 1.0)
    for step in range(NOVEL_SUSTAIN):
        assert monitor.update(far) > 1.0 and monitor.novel == (step == NOVEL_SUSTAIN - 1)
    fresh = calibration.ood_monitor()
    assert fresh is not None
    for row in bank[:50]:
        fresh.update(row)
        assert not fresh.novel
    # A calibration written before M11 (no ood_k, no ood_sustain) still loads with defaults.
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "calibration.yaml").write_text((out / "calibration.yaml").read_text())
    np.savez(
        legacy / "calibration.npz",
        **{k: v for k, v in arrays.items() if k not in ("ood_k", "ood_sustain")},
    )
    old = load_calibration(legacy)
    assert old.ood_sustain == NOVEL_SUSTAIN and old.ood_monitor() is not None
