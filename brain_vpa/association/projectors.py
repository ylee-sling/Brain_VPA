# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Association tracts: cross-modal projectors and the latent support test (Eq. 9; G1).

``P_down`` and ``P_up`` are the only learned components that touch both representation
spaces. ``P_down(h^(m), z_snap)`` maps a cortical milestone code and the snapshot latent to a
goal latent ``z_g^(m)``; ``P_up(I_j)`` maps an interrupt to a cortical summary vector. A
proposed goal is admitted only if its k-nearest-neighbour distance to the latents in the
episodic store is below a calibrated quantile; otherwise the system falls back to retrieval.

The cortex is a black box. With a text-only planner the cortical code ``h^(m)`` is the frozen
text embedding of the milestone description, and ``P_up`` is complemented by a plain-text
rendering of the interrupt (see ``cortex.planner``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..contracts.buses import LatestValue
from ..contracts.packets import GoalPacket, InterfaceSpec, InterruptCause, InterruptPacket
from ..contracts.world import Pose
from ..numerics import KnnScore

__all__ = [
    "BodyBearing",
    "GoalProjector",
    "LatentSupport",
    "SummaryProjector",
    "interrupt_feature_dim",
    "interrupt_features",
]


class GoalProjector(nn.Module):
    """``P_down``: ``(h^(m) in R^{d_h}, z_snap in R^d) -> z_g^(m) in R^d``, as a residual on
    the snapshot latent so that an untrained projector proposes "stay where you are"."""

    def __init__(self, d_cortex: int, d_latent: int, hidden: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_cortex + d_latent, hidden)
        self.fc2 = nn.Linear(hidden, d_latent)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: Tensor, z_snap: Tensor) -> Tensor:
        hidden: Tensor = F.gelu(self.fc1(torch.cat([h, z_snap], dim=-1)))
        delta: Tensor = self.fc2(hidden)
        return z_snap + delta


class SummaryProjector(nn.Module):
    """``P_up``: interrupt features ``-> R^{d_h}`` (for planners that accept soft inputs)."""

    def __init__(self, in_dim: int, d_cortex: int, hidden: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, d_cortex)

    def forward(self, features: Tensor) -> Tensor:
        hidden: Tensor = F.gelu(self.fc1(features))
        out: Tensor = self.fc2(hidden)
        return out


def interrupt_feature_dim(spec: InterfaceSpec) -> int:
    """Width of :func:`interrupt_features`."""
    return spec.d_latent + spec.sigma_window + len(InterruptCause) + 4 + spec.n_sectors


def interrupt_features(packet: InterruptPacket) -> npt.NDArray[np.float32]:
    """Flatten ``I_j`` for ``P_up``: ``[z_t, sigma_bar window, cause one-hot, m, retrace flag,
    E_t in kJ, Theta_t in units of 100 deg C, free range per sector in m]``."""
    cause = np.zeros(len(InterruptCause), dtype=np.float32)
    cause[int(packet.cause) - 1] = 1.0
    scalars = np.array(
        [
            float(packet.m),
            1.0 if packet.b.retrace_available else 0.0,
            packet.energy_thermal.energy_j / 1_000.0,
            packet.energy_thermal.theta_c / 100.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            packet.z.astype(np.float32),
            packet.sigma_bar_window.astype(np.float32),
            cause,
            scalars,
            packet.b.free_range_m.astype(np.float32),
        ]
    )


class LatentSupport:
    """Admissibility check of the D-bus (G1): every milestone of a goal packet must lie
    inside the latent support, ``knn.score(z_g^(m)) <= 1``. Bounded time: one matrix-vector
    product per milestone."""

    def __init__(self, knn: KnnScore) -> None:
        self._knn = knn

    def score(self, z_goal: npt.NDArray[Any]) -> float:
        return self._knn.score(z_goal)

    def __call__(self, packet: GoalPacket) -> bool:
        return all(self._knn.score(z_goal) <= 1.0 for z_goal in packet.z_goals)

    def retrieve(self, z_goal: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
        """Retrieval fallback: the nearest stored latent that passes the support test itself,
        so that a retrieved goal is admissible by construction."""
        return self._knn.nearest(z_goal, core=True)[1]


class BodyBearing:
    """Bearing of the first milestone for the sector check of rule (A3).

    Uses the optional goal feature of the packet (a waypoint in the odometry frame) and the
    latest pose. Returns ``None`` when the packet has no goal features or the waypoint is at
    the vehicle, in which case the sector check does not apply.
    """

    def __init__(
        self,
        pose: LatestValue[Pose | None],
        bearing: Callable[[Pose, npt.NDArray[np.float32]], float | None],
    ) -> None:
        self._pose = pose
        self._bearing = bearing

    def __call__(self, packet: GoalPacket) -> float | None:
        pose = self._pose.read()
        if pose is None or packet.goal_features is None:
            return None
        bearing = self._bearing(pose, packet.goal_features[0])
        return None if bearing is None or not math.isfinite(bearing) else bearing
