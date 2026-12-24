# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Goal composition (Eq. 9): planner output -> a typed goal packet for the D-bus.

``P_down`` maps each milestone's waypoint-aware code (the instruction code and the goal feature
of its waypoint at the snapshot pose) and the snapshot latent to a goal latent. A goal that
falls outside the latent support is replaced by the nearest stored latent (retrieval fallback,
G1), so that the packet the composer hands to the D-bus is admissible by construction; the
D-bus still checks it. A rule draft is completed with the composed latents.

In simulation a goal oracle can stand in for ``P_down`` (Milestone 13, a diagnostic arm): it
encodes the view at the milestone's waypoint pose, the "retrieved or generated goal image" of
Eq. (9) made exact, so the latent gate is measured without the projection's error.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ..contracts.packets import GoalPacket, InterfaceSpec, SymbolicPrecondition
from ..contracts.rules import MilestoneSpec, PlanRequest, PlanResponse, RecoveryRule, RuleStep
from ..contracts.world import Pose
from .projectors import GoalProjector, LatentSupport

__all__ = ["ComposedPlan", "GoalComposer", "GoalFeature", "GoalOracle"]

#: The embodiment's goal feature of a waypoint seen from a pose (body frame).
GoalFeature = Callable[[Pose, npt.NDArray[Any] | None], npt.NDArray[np.float32]]
#: A goal latent ``(d,)`` for one milestone of a request (simulation only).
GoalOracle = Callable[[PlanRequest, MilestoneSpec], npt.NDArray[np.float64]]


@dataclass(frozen=True, slots=True, eq=False)
class ComposedPlan:
    """A goal packet with the rule candidate that came with it.

    Attributes:
        packet: the goal packet ``G_k``.
        rule: the planner's rule draft with composed latents, or ``None``.
        retrieved: indices of milestones whose latent was replaced by retrieval (G1).
    """

    packet: GoalPacket
    rule: RecoveryRule | None
    retrieved: tuple[int, ...]


class GoalComposer:
    """Builds ``G_k`` from a plan.

    Args:
        spec: interface specification.
        projector: ``P_down``.
        support: latent support test; ``None`` skips the test and the fallback.
        goal_feature: the embodiment's goal feature, for the waypoint-aware code; without it
            (or without a pose in the request, or a waypoint) the goal feature is zero.
        oracle: goal latents from the simulator instead of ``P_down`` (no support test).
    """

    def __init__(
        self,
        spec: InterfaceSpec,
        projector: GoalProjector,
        support: LatentSupport | None = None,
        *,
        goal_feature: GoalFeature | None = None,
        oracle: GoalOracle | None = None,
    ) -> None:
        self._spec = spec
        self._projector = projector.eval()
        self._support = support
        self._goal_feature = goal_feature
        self._oracle = oracle

    def goal_features(
        self, response: PlanResponse, request: PlanRequest
    ) -> npt.NDArray[np.float32]:
        """Goal feature of each milestone's waypoint at the snapshot pose, ``(M, d_g)``."""
        d_goal = self._projector.d_goal
        out = np.zeros((len(response.milestones), d_goal), dtype=np.float32)
        if not d_goal or self._goal_feature is None or request.pose is None:
            return out
        for index, ms in enumerate(response.milestones):
            if ms.waypoint is not None:
                feature = np.asarray(
                    self._goal_feature(request.pose, np.asarray(ms.waypoint, dtype=np.float64)),
                    dtype=np.float32,
                ).reshape(-1)
                out[index, : min(d_goal, feature.shape[0])] = feature[:d_goal]
        return out

    def compose(
        self,
        response: PlanResponse,
        request: PlanRequest,
        *,
        k: int,
        h_milestones: npt.NDArray[np.float32],
        c_text: npt.NDArray[np.float32],
    ) -> ComposedPlan:
        """Compose packet ``k``.

        Args:
            response: planner output with ``M`` milestones.
            request: the request it answers (snapshot latent, epoch, time).
            h_milestones: cortical milestone codes ``h^(1:M)``, shape ``(M, d_c)`` float32
                (checked; ``P_down`` reads the waypoint-aware code, ``c_text`` and the goal
                feature of each milestone's waypoint at the snapshot pose).
            c_text: instruction code, shape ``(d_c,)`` float32.
        """
        spec = self._spec
        m = len(response.milestones)
        codes = np.asarray(h_milestones, dtype=np.float32)
        if codes.shape != (m, spec.d_text) or c_text.shape != (spec.d_text,):
            raise ValueError(
                f"expected codes of shape ({m}, {spec.d_text}) and ({spec.d_text},), got "
                f"{codes.shape} and {c_text.shape}"
            )
        retrieved = []
        if self._oracle is not None:
            z_goals = np.stack(
                [
                    np.asarray(self._oracle(request, ms), dtype=np.float64)
                    for ms in response.milestones
                ]
            )
        else:
            # P_down runs where its weights are (the CPU unless moved); the result is read back
            # through .cpu() (Milestone 14, E0).
            weight = next(self._projector.parameters())
            device, dtype = weight.device, weight.dtype
            z_snap = torch.from_numpy(request.z_snap.astype(np.float32)).to(device, dtype)
            instruction = torch.from_numpy(np.asarray(c_text, dtype=np.float32)).to(device, dtype)
            goal = torch.from_numpy(self.goal_features(response, request)).to(device, dtype)
            with torch.no_grad():
                projected = self._projector(
                    instruction[None].expand(m, -1), z_snap[None].expand(m, -1), goal
                )
            z_goals = projected.float().cpu().numpy().astype(np.float64)
        if self._support is not None and self._oracle is None:
            for index in range(m):
                if self._support.score(z_goals[index]) > 1.0:
                    z_goals[index] = self._support.retrieve(z_goals[index])
                    retrieved.append(index)
        z_goals16 = z_goals.astype(spec.latent_dtype)
        mask = np.zeros(spec.n_primitives, dtype=np.bool_)
        if response.enabled_primitives is None:
            mask[:] = True
        else:
            mask[list(response.enabled_primitives)] = True
        always = SymbolicPrecondition.always(spec.d_state)
        preconditions = tuple(ms.precondition or always for ms in response.milestones)
        goal_features = None
        if spec.d_goal_feature:
            waypoints = [ms.waypoint for ms in response.milestones]
            if any(w is None for w in waypoints):
                raise ValueError("every milestone needs a waypoint on this embodiment")
            goal_features = np.array(waypoints, dtype=np.float32)
        packet = GoalPacket(
            k=k,
            ack=request.epoch,
            t_snap_us=request.t_us,
            z_snap=request.z_snap.astype(spec.latent_dtype),
            c_text=c_text.astype(spec.latent_dtype),
            z_goals=z_goals16,
            preconditions=preconditions,
            mask=mask,
            dwell_timeouts_us=np.array(
                [ms.dwell_timeout_us for ms in response.milestones], dtype=np.int64
            ),
            shield_param_index=response.shield_param_index,
            envelope=response.envelope,
            ttl_us=response.ttl_us,
            goal_features=goal_features,
        )
        rule = None
        if response.rule is not None:
            draft = response.rule
            if any(index >= m for _, index in draft.steps):
                raise ValueError("a rule step points outside the plan's milestones")
            rule = RecoveryRule(
                rule_id=draft.rule_id,
                cause=draft.cause,
                guard=draft.guard,
                steps=tuple(
                    RuleStep(
                        u=u,
                        z_goal=z_goals16[index],
                        precondition=preconditions[index],
                        dwell_timeout_us=response.milestones[index].dwell_timeout_us,
                    )
                    for u, index in draft.steps
                ),
                shield_param_index=draft.shield_param_index,
                priority=draft.priority,
                max_reentry=draft.max_reentry,
            )
        return ComposedPlan(packet=packet, rule=rule, retrieved=tuple(retrieved))
