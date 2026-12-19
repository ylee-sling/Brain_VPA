# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Association tracts: cross-modal projectors and the latent support test (Eq. 9; G1).

``P_down`` and ``P_up`` are the only learned components that touch both representation
spaces. ``P_down(h^(m), z_snap)`` maps a cortical milestone code and the snapshot latent to a
goal latent ``z_g^(m)``; ``P_up(I_j)`` maps an interrupt to a cortical summary vector. A
proposed goal is admitted only if its k-nearest-neighbour distance to the latents in the
episodic store is below a calibrated quantile; otherwise the system falls back to retrieval.

The cortex is a black box. With a text-only planner, ``P_up`` is complemented by a plain-text
rendering of the interrupt (see ``cortex.planner``).

The milestone code ``P_down`` reads is waypoint-aware (Milestone 13): the instruction code
``c_text`` and the milestone's goal feature at the snapshot, the offset of its waypoint in the
body frame of the snapshot pose (on the quadrotor ``(dx, dy, dz, dyaw)``, the slots of
``S_t``). A hash of the milestone's description says which milestone it is, not where; the
goal feature says where, relative to the view ``z_snap`` shows. ``P_down`` is trained offline
on ``(c_text, goal feature at frame s, z_s) -> z`` of the frame where the milestone was
reached (G1; ``brain-vpa-train-pdown``) and travels in the checkpoint of the models.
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
    "goal_projector_from_payload",
    "goal_projector_payload",
    "interrupt_feature_dim",
    "interrupt_features",
    "on_the_bus",
]


def on_the_bus(z: Tensor, spec: InterfaceSpec) -> Tensor:
    """``z`` rounded to the buses' latent dtype (FP16) and back to its own: the snapshot
    latent ``P_down`` receives in a plan request and the goal latent the selector receives in a
    packet. Training and calibration round where the runtime does (Milestone 13)."""
    wire = torch.from_numpy(np.zeros(0, dtype=spec.latent_dtype)).dtype
    return z.to(wire).to(z.dtype)


class GoalProjector(nn.Module):
    """``P_down``: ``(h in R^{d_h}, z_snap in R^d, g in R^{d_g}) -> z_g^(m) in R^d``, as a
    residual on the snapshot latent so that an untrained projector proposes "stay where you
    are". ``h`` is the instruction code and ``g`` the milestone's goal feature at the snapshot
    (module docstring); ``d_goal = 0`` reads ``h`` and ``z_snap`` only."""

    def __init__(self, d_cortex: int, d_latent: int, hidden: int = 512, d_goal: int = 0) -> None:
        super().__init__()
        if min(d_cortex, d_latent, hidden) < 1 or d_goal < 0:
            raise ValueError("need d_cortex, d_latent, hidden >= 1 and d_goal >= 0")
        self.d_cortex, self.d_latent, self.hidden, self.d_goal = d_cortex, d_latent, hidden, d_goal
        self.fc1 = nn.Linear(d_cortex + d_latent + d_goal, hidden)
        self.fc2 = nn.Linear(hidden, d_latent)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: Tensor, z_snap: Tensor, goal: Tensor | None = None) -> Tensor:
        """``h`` ``(B, d_h)``, ``z_snap`` ``(B, d)``, ``goal`` ``(B, d_g)`` (``None``: zeros);
        returns ``z_g`` ``(B, d)`` in the dtype of ``z_snap``."""
        parts = [h.to(z_snap.dtype), z_snap]
        if self.d_goal:
            g = goal if goal is not None else z_snap.new_zeros((*z_snap.shape[:-1], self.d_goal))
            parts.append(g.to(z_snap.dtype))
        hidden: Tensor = F.gelu(self.fc1(torch.cat(parts, dim=-1)))
        delta: Tensor = self.fc2(hidden)
        return z_snap + delta


def goal_projector_payload(projector: GoalProjector) -> dict[str, Any]:
    """``P_down`` as a checkpoint entry (``p_down``): its sizes and CPU weights."""
    return {
        "d_cortex": projector.d_cortex,
        "d_latent": projector.d_latent,
        "hidden": projector.hidden,
        "d_goal": projector.d_goal,
        "state": {k: v.detach().cpu().clone() for k, v in projector.state_dict().items()},
    }


def goal_projector_from_payload(payload: dict[str, Any]) -> GoalProjector:
    """The ``P_down`` of a checkpoint entry written by :func:`goal_projector_payload`."""
    projector = GoalProjector(
        int(payload["d_cortex"]),
        int(payload["d_latent"]),
        int(payload["hidden"]),
        int(payload["d_goal"]),
    )
    projector.load_state_dict(payload["state"])
    return projector.eval()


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
