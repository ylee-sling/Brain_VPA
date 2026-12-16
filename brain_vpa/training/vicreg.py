# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Variance and covariance regularisers for the first training stage (Section 3.3.2).

``variance_hinge`` and ``covariance_penalty`` are VPA's ``v(Z)`` and ``c(Z)``. When the batch
is not larger than the latent dimension the two cannot vanish together (Proposition 6), and
``c(Z)`` then mostly measures sampling noise. The three remedies are implemented here:

(V-a) ``split_covariance_penalty``: the unbiased split-batch estimator ``c_hat_x`` of
      Proposition 7 (the default whenever ``B <= d``);
(V-b) ``LatentQueue``: a FIFO queue of target-encoder latents, MoCo style, so that the
      covariance is formed over ``Q B`` samples with gradients through the current batch;
(V-c) ``grouped_covariance_penalty``: within-group decorrelation with a partition that is
      redrawn at every step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

__all__ = [
    "LatentQueue",
    "VicRegConfig",
    "batch_covariance",
    "covariance_floor",
    "covariance_penalty",
    "effective_rank",
    "grouped_covariance_penalty",
    "regulariser",
    "split_covariance_penalty",
    "variance_hinge",
]


def batch_covariance(z: Tensor) -> Tensor:
    """``C(Z) = (Z - mean)^T (Z - mean) / (B - 1)`` for ``Z`` of shape ``(B, d)``."""
    if z.ndim != 2 or z.shape[0] < 2:
        raise ValueError(f"need a batch of shape (B >= 2, d), got {tuple(z.shape)}")
    centred = z - z.mean(dim=0, keepdim=True)
    return centred.t() @ centred / (z.shape[0] - 1)


def _off_diagonal_sum(product: Tensor) -> Tensor:
    return product.sum() - torch.diagonal(product).sum()


def variance_hinge(z: Tensor, *, gamma: float = 1.0, eps: float = 1e-4) -> Tensor:
    """``v(Z) = mean_j max(0, gamma - sqrt(C_jj + eps))``."""
    variance = torch.diagonal(batch_covariance(z))
    return torch.relu(gamma - torch.sqrt(variance + eps)).mean()


def covariance_penalty(z: Tensor) -> Tensor:
    """``c(Z) = (1 / d) sum_{i != j} C_ij^2`` on the batch covariance."""
    c = batch_covariance(z)
    return _off_diagonal_sum(c * c) / z.shape[1]


def split_covariance_penalty(z: Tensor) -> Tensor:
    """``c_hat_x(Z) = (1 / d) sum_{i != j} C(Z^a)_ij C(Z^b)_ij`` over two disjoint halves.

    Unbiased for the population penalty for every ``B >= 4`` and every ``d`` (Proposition 7).
    A negative value on a single batch is expected and harmless.
    """
    if z.shape[0] < 4:
        raise ValueError("the split-batch estimator needs at least four samples")
    half = z.shape[0] // 2
    product = batch_covariance(z[:half]) * batch_covariance(z[half:])
    return _off_diagonal_sum(product) / z.shape[1]


def grouped_covariance_penalty(z: Tensor, *, group_size: int, generator: torch.Generator) -> Tensor:
    """Remedy (V-c): off-diagonal penalty inside random groups of at most ``group_size``
    dimensions; the partition is redrawn on every call so that all pairs are covered in
    expectation. ``group_size <= B - 1`` lets a batch satisfy every group exactly."""
    d = z.shape[1]
    if not 1 <= group_size <= d:
        raise ValueError("group_size must lie in [1, d]")
    order = torch.randperm(d, generator=generator, device="cpu").to(z.device)
    c = batch_covariance(z[:, order])
    total = z.new_zeros(())
    for start in range(0, d, group_size):
        block = c[start : start + group_size, start : start + group_size]
        total = total + _off_diagonal_sum(block * block)
    return total / d


def covariance_floor(batch: int, d: int, *, gamma: float = 1.0, eps: float = 1e-4) -> float:
    """Eq. (32): with ``B <= d`` and ``v(Z) = 0``, ``c(Z) >= (gamma^2 - eps)^2 (d - B + 1) /
    (B - 1)``. Zero when ``B > d``."""
    if batch > d:
        return 0.0
    return (gamma * gamma - eps) ** 2 * (d - batch + 1) / (batch - 1)


def effective_rank(z: Tensor) -> float:
    """Exponential of the entropy of the normalised singular values of the centred latents;
    a health metric for held-out latents (use at least ``10 d`` of them)."""
    centred = (z - z.mean(dim=0, keepdim=True)).double()
    singular = torch.linalg.svdvals(centred)
    p = singular / singular.sum().clamp_min(1e-30)
    entropy = -(p * torch.log(p.clamp_min(1e-30))).sum()
    return float(torch.exp(entropy).item())


class LatentQueue:
    """Remedy (V-b): FIFO queue of the latents of ``q_batches`` past batches.

    The queue holds detached latents of the momentum target encoder. The covariance is formed
    over the queue and the current batch; gradients flow through the current batch only. Full
    rank needs ``Q >= ceil((d + 1) / B)``, which is 5 at ``B = 64``, ``d = 256``.

    The buffer lives on ``device`` (the training device), so pushing and reading it never
    copies between the GPU and the host.
    """

    def __init__(
        self, q_batches: int, batch: int, d: int, *, device: torch.device | str | None = None
    ) -> None:
        if q_batches < 1 or batch < 2:
            raise ValueError("need q_batches >= 1 and batch >= 2")
        self.capacity = q_batches * batch
        self._data = torch.zeros(self.capacity, d, device=device)
        self._size = 0
        self._head = 0

    def state_dict(self) -> dict[str, Any]:
        """Contents and ring position, for an exact resume."""
        return {"data": self._data.cpu(), "size": self._size, "head": self._head}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        data = state["data"]
        if tuple(data.shape) != tuple(self._data.shape):
            raise ValueError(f"queue shape {tuple(data.shape)} != {tuple(self._data.shape)}")
        self._data.copy_(data)
        self._size, self._head = int(state["size"]), int(state["head"])

    @staticmethod
    def min_batches(batch: int, d: int) -> int:
        """Smallest ``Q`` for which ``Q B - 1 >= d``."""
        return math.ceil((d + 1) / batch)

    def __len__(self) -> int:
        return self._size

    def contents(self) -> Tensor:
        return self._data[: self._size]

    @torch.no_grad()
    def push(self, target_latents: Tensor) -> None:
        """Append target-encoder latents ``(B, d)``, dropping the oldest when full."""
        rows = target_latents.detach().to(self._data)
        for start in range(0, rows.shape[0], self.capacity):
            block = rows[start : start + self.capacity]
            n = block.shape[0]
            end = self._head + n
            if end <= self.capacity:
                self._data[self._head : end] = block
            else:
                split = self.capacity - self._head
                self._data[self._head :] = block[:split]
                self._data[: n - split] = block[split:]
            self._head = end % self.capacity
            self._size = min(self.capacity, self._size + n)

    def penalty(self, z: Tensor) -> Tensor:
        """``c`` over the queue plus the current batch ``z`` (gradients through ``z`` only)."""
        if self._size == 0:
            return covariance_penalty(z)
        return covariance_penalty(torch.cat([z, self.contents().to(z)], dim=0))


@dataclass(frozen=True, slots=True, kw_only=True)
class VicRegConfig:
    """Regulariser of the first stage.

    Attributes:
        mode: ``"split"`` (V-a), ``"queue"`` (V-b), ``"grouped"`` (V-c) or ``"plain"`` (VPA's
            original ``c(Z)``, kept as the ablation arm).
        gamma, eps: variance target and stabiliser of ``v(Z)``.
        lambda_v, lambda_c: weights of the two terms (VPA uses 25 and 1).
        queue_batches: ``Q`` of the latent queue.
        group_size: group size of (V-c); ``0`` picks ``min(d, B - 1, 32)``.
    """

    mode: str = "split"
    gamma: float = 1.0
    eps: float = 1e-4
    lambda_v: float = 25.0
    lambda_c: float = 1.0
    queue_batches: int = 5
    group_size: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("split", "queue", "grouped", "plain"):
            raise ValueError(f"unknown VICReg mode {self.mode!r}")


def regulariser(
    z: Tensor,
    cfg: VicRegConfig,
    *,
    queue: LatentQueue | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Return ``(v(Z), covariance term)`` for the configured remedy."""
    variance = variance_hinge(z, gamma=cfg.gamma, eps=cfg.eps)
    if cfg.mode == "split":
        return variance, split_covariance_penalty(z)
    if cfg.mode == "plain":
        return variance, covariance_penalty(z)
    if cfg.mode == "queue":
        if queue is None:
            raise ValueError("mode 'queue' needs a LatentQueue")
        return variance, queue.penalty(z)
    if generator is None:
        raise ValueError("mode 'grouped' needs a generator")
    size = cfg.group_size or min(z.shape[1], z.shape[0] - 1, 32)
    return variance, grouped_covariance_penalty(z, group_size=size, generator=generator)
