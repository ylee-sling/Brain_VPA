# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Small NumPy utilities shared by several regions (no region imports another region)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from .threads import single_thread_blas

F64 = npt.NDArray[np.float64]

__all__ = ["F64", "KnnScore", "rot_z", "wrap_angle"]


def wrap_angle(angle: float) -> float:
    """Wrap an angle to ``[-pi, pi)`` [rad]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def rot_z(yaw_rad: float) -> F64:
    """Rotation matrix about z that maps body-frame vectors to the odometry frame."""
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class KnnScore:
    """k-nearest-neighbour distance to a feature bank, normalised by a calibrated quantile.

    Used for the latent support test of goals (Section 3.4.3, G1) and for the thalamic
    out-of-distribution score ``o_t`` (G2). ``score(x) <= 1`` means "inside the support".

    A single query (:meth:`score`, :meth:`distance`, :meth:`nearest`) runs its matrix-vector
    product with NumPy's BLAS pool at one thread (:func:`~brain_vpa.threads.single_thread_blas`):
    on a bank of a few thousand rows a multi-threaded product competes with torch's threads in
    the decision step, and its value is the same either way.

    Args:
        bank: reference features, shape ``(N, D)``.
        k: neighbour order.
        quantile: quantile of the leave-one-out k-NN distances used as the scale.
        scale: precomputed scale; skips calibration when given.
        min_scale: lower bound of the scale (the resolution of the stored features), so that
            a bank of near-duplicates still yields a usable test.
    """

    def __init__(
        self,
        bank: npt.NDArray[Any],
        *,
        k: int = 5,
        quantile: float = 0.95,
        scale: float | None = None,
        min_scale: float = 0.0,
    ) -> None:
        data = np.ascontiguousarray(bank, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] <= k or k < 1:
            raise ValueError(f"bank must be (N, D) with N > k >= 1, got {data.shape} and k={k}")
        if not 0.0 < quantile <= 1.0:
            raise ValueError("quantile must lie in (0, 1]")
        self._bank = data
        self._sq = np.einsum("ij,ij->i", data, data)
        self.k = k
        self._loo: F64 | None = None
        calibrated = float(scale) if scale is not None else self._calibrate(quantile)
        self.scale = max(calibrated, float(min_scale))
        if not np.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("the calibrated k-NN scale must be finite and positive")

    @property
    def dim(self) -> int:
        return int(self._bank.shape[1])

    def _sq_dists(self, x: npt.NDArray[Any]) -> F64:
        query = np.asarray(x, dtype=np.float64).reshape(-1)
        if query.shape[0] != self._bank.shape[1]:
            raise ValueError(f"query has width {query.shape[0]}, bank has {self._bank.shape[1]}")
        with single_thread_blas():
            product = self._bank @ query
        return np.asarray(self._sq - 2.0 * product + float(query @ query))

    def distance(self, x: npt.NDArray[Any]) -> float:
        """Distance to the k-th nearest bank entry."""
        kth = np.partition(self._sq_dists(x), self.k - 1)[self.k - 1]
        return float(np.sqrt(max(float(kth), 0.0)))

    def score(self, x: npt.NDArray[Any]) -> float:
        """Distance divided by the calibrated scale."""
        return self.distance(x) / self.scale

    def distances(self, queries: npt.NDArray[Any], *, block: int = 512) -> F64:
        """:meth:`distance` of every row of ``queries`` ``(M, D)``, computed in blocks."""
        data = np.asarray(queries, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != self._bank.shape[1]:
            raise ValueError(f"queries must be (M, {self._bank.shape[1]}), got {data.shape}")
        out = np.empty(data.shape[0], dtype=np.float64)
        for start in range(0, data.shape[0], block):
            rows = data[start : start + block]
            d2 = self._sq[None, :] - 2.0 * (rows @ self._bank.T)
            d2 += np.einsum("ij,ij->i", rows, rows)[:, None]
            kth = np.partition(d2, self.k - 1, axis=1)[:, self.k - 1]
            out[start : start + block] = np.sqrt(np.maximum(kth, 0.0))
        return out

    def nearest(self, x: npt.NDArray[Any], *, core: bool = False) -> tuple[int, F64]:
        """Index and value of the nearest bank entry (retrieval fallback of G1).

        With ``core=True`` only entries whose own leave-one-out score is at most ``margin``
        are considered. Such an entry passes the support test when it is queried itself: with
        the entry in the bank its k-th neighbour is no farther than its leave-one-out k-th
        neighbour, so its score cannot exceed its leave-one-out score.
        """
        d2 = self._sq_dists(x)
        if core:
            d2 = np.where(self.core_mask(), d2, np.inf)
        index = int(np.argmin(d2))
        return index, self._bank[index].copy()

    def core_mask(self, margin: float = 0.95) -> npt.NDArray[np.bool_]:
        """Bank entries whose leave-one-out k-NN distance is at most ``margin * scale``."""
        mask = self._loo_kth() <= margin * self.scale
        if not bool(mask.any()):
            mask = self._loo_kth() <= float(self._loo_kth().min())
        return np.asarray(mask)

    def _loo_kth(self) -> F64:
        if self._loo is None:
            n = self._bank.shape[0]
            kth = np.empty(n, dtype=np.float64)
            for start in range(0, n, 512):
                block = self._bank[start : start + 512]
                d2 = self._sq[start : start + 512, None] - 2.0 * (block @ self._bank.T)
                d2 = d2 + self._sq[None]
                d2[np.arange(block.shape[0]), np.arange(start, start + block.shape[0])] = np.inf
                kth[start : start + 512] = np.partition(d2, self.k - 1, axis=1)[:, self.k - 1]
            self._loo = np.sqrt(np.maximum(kth, 0.0))
        return self._loo

    def _calibrate(self, quantile: float) -> float:
        return float(np.quantile(self._loo_kth(), quantile))
