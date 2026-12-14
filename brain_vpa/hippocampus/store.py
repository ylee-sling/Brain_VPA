# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Episodic store ``M``: latents, never frames (Section 2.3).

Each admitted decision is one fixed-size record ``(z_t, S_t, u_t, a_exe_t, sigma_bar_t,
flags_t)`` plus the bookkeeping needed to replay it (time, pointer, epoch, plan number). The
latent is ``2 d`` bytes in FP16: 512 bytes per step for ``d = 256``, which is 92.16 MB per hour
if every decision at 50 Hz were stored. The thalamic routing gate stores far fewer.

On disk the store is a directory of append-only shards of raw little-endian records, a
manifest, and one small ``.npz`` per goal packet with what replay needs from the plan
(``c_text``, milestone latents, goal features). Shards are read back through ``numpy.memmap``;
a record cut short by a power loss is ignored on reopening.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import numpy.typing as npt

from ..contracts.packets import GoalPacket, InterfaceSpec
from ..contracts.world import SALIENT_FLAGS, StepFlags, StepRecord

__all__ = [
    "EpisodicStore",
    "PlanContext",
    "latent_bytes_per_hour",
    "record_bytes_per_hour",
    "record_dtype",
]

Records = npt.NDArray[np.void]


def record_dtype(spec: InterfaceSpec) -> np.dtype[np.void]:
    """Packed little-endian record layout for ``spec``."""
    return np.dtype(
        [
            ("t_us", "<i8"),
            ("z", "<f2", (spec.d_latent,)),
            ("state", "<f2", (spec.d_state,)),
            ("a_exe", "<f2", (spec.d_action,)),
            ("sigma_bar", "<f4"),
            ("flags", "<u2"),
            ("u", "<i2"),
            ("m", "<i2"),
            ("epoch", "<i4"),
            ("k", "<i4"),
            ("free_range_m", "<f2", (spec.n_sectors,)),
            ("retrace", "u1"),
        ]
    )


def latent_bytes_per_hour(spec: InterfaceSpec, decision_rate_hz: float) -> float:
    """``2 d`` bytes per step in FP16, every decision stored [bytes/h]."""
    return 2.0 * spec.d_latent * decision_rate_hz * 3_600.0


def record_bytes_per_hour(spec: InterfaceSpec, decision_rate_hz: float) -> float:
    """Whole records, every decision stored [bytes/h]."""
    return float(record_dtype(spec).itemsize) * decision_rate_hz * 3_600.0


@dataclass(frozen=True, slots=True, eq=False)
class PlanContext:
    """What replay needs from goal packet ``k``.

    Attributes:
        k: packet sequence number.
        c_text: text code, ``(d_c,)`` float32.
        z_goals: milestone latents, ``(M, d)`` float32.
        goal_features: ``(M, d_g)`` float32, or ``None``.
    """

    k: int
    c_text: npt.NDArray[np.float32]
    z_goals: npt.NDArray[np.float32]
    goal_features: npt.NDArray[np.float32] | None


class EpisodicStore:
    """Append-only store of step records.

    One writer (the hippocampus writer thread or the offline engine); any number of readers
    of flushed data.

    Args:
        root: directory of the store (created if missing).
        spec: interface specification; must match the manifest of an existing store.
        shard_records: records per shard file.
        buffer_records: records buffered in memory between flushes.
    """

    def __init__(
        self,
        root: str | Path,
        spec: InterfaceSpec,
        *,
        shard_records: int = 180_000,
        buffer_records: int = 256,
    ) -> None:
        if shard_records < 1 or buffer_records < 1:
            raise ValueError("shard_records and buffer_records must be >= 1")
        self.root = Path(root)
        self.spec = spec
        self.dtype = record_dtype(spec)
        self._shard_records = shard_records
        self._buffer = np.zeros(buffer_records, dtype=self.dtype)
        self._buffered = 0
        self._file: BinaryIO | None = None
        self._file_index = -1
        (self.root / "plans").mkdir(parents=True, exist_ok=True)
        manifest = self.root / "manifest.json"
        layout = {
            "spec": spec.name,
            "d_latent": spec.d_latent,
            "d_state": spec.d_state,
            "d_action": spec.d_action,
            "n_sectors": spec.n_sectors,
            "record_bytes": self.dtype.itemsize,
            "shard_records": shard_records,
        }
        if manifest.exists():
            found = json.loads(manifest.read_text(encoding="utf-8"))
            if found != layout:
                raise ValueError(f"{manifest} does not match this specification: {found}")
        else:
            manifest.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
        self._count = self._count_on_disk()

    # -- layout --------------------------------------------------------------------
    def _shard(self, index: int) -> Path:
        return self.root / f"records-{index:06d}.bin"

    def _count_on_disk(self) -> int:
        total, index = 0, 0
        while self._shard(index).exists():
            total += self._shard(index).stat().st_size // self.dtype.itemsize
            index += 1
        return total

    def __len__(self) -> int:
        """Records appended so far, including those still in the write buffer."""
        return self._count

    @property
    def flushed(self) -> int:
        return self._count - self._buffered

    # -- writing ---------------------------------------------------------------------
    def append(self, record: StepRecord) -> int:
        """Append one record and return its index."""
        row = self._buffer[self._buffered]
        row["t_us"] = record.t_us
        row["z"] = record.z
        row["state"] = record.state
        row["a_exe"] = record.a_exe
        row["sigma_bar"] = record.sigma_bar
        row["flags"] = int(record.flags)
        row["u"] = record.u
        row["m"] = record.m
        row["epoch"] = record.epoch
        row["k"] = record.k
        row["free_range_m"] = 0.0 if record.free_range_m is None else record.free_range_m
        row["retrace"] = int(record.retrace)
        self._buffered += 1
        self._count += 1
        if self._buffered == self._buffer.shape[0]:
            self.flush()
        return self._count - 1

    def extend(self, records: Iterable[StepRecord]) -> None:
        for record in records:
            self.append(record)

    def extend_array(self, rows: Records) -> None:
        """Append records that are already in the store layout."""
        self.flush()
        self._write(np.ascontiguousarray(rows, dtype=self.dtype))
        self._count += int(rows.shape[0])

    def _write(self, rows: Records) -> None:
        position = self.flushed
        offset = 0
        while offset < rows.shape[0]:
            index, used = divmod(position + offset, self._shard_records)
            if index != self._file_index:
                if self._file is not None:
                    self._file.close()
                path = self._shard(index)
                # Drop a record cut short by an earlier crash before appending.
                size = path.stat().st_size if path.exists() else 0
                self._file = path.open("r+b" if path.exists() else "w+b")
                self._file.truncate(size - size % self.dtype.itemsize)
                self._file.seek(0, 2)
                self._file_index = index
            take = min(rows.shape[0] - offset, self._shard_records - used)
            assert self._file is not None
            self._file.write(rows[offset : offset + take].tobytes())
            offset += take
        if self._file is not None:
            self._file.flush()

    def flush(self) -> None:
        """Write buffered records to disk."""
        if self._buffered:
            pending = self._buffer[: self._buffered].copy()
            self._buffered = 0
            self._count -= pending.shape[0]
            self._write(pending)
            self._count += pending.shape[0]

    def close(self) -> None:
        self.flush()
        if self._file is not None:
            self._file.close()
            self._file, self._file_index = None, -1

    # -- reading ---------------------------------------------------------------------
    def read(self, start: int = 0, stop: int | None = None) -> Records:
        """Records ``[start, stop)`` as one structured array (a copy)."""
        self.flush()
        end = self._count if stop is None else min(stop, self._count)
        begin = max(start, 0)
        if end <= begin:
            return np.zeros(0, dtype=self.dtype)
        parts = []
        first, last = begin // self._shard_records, (end - 1) // self._shard_records
        for index in range(first, last + 1):
            path = self._shard(index)
            available = path.stat().st_size // self.dtype.itemsize
            shard = np.memmap(path, dtype=self.dtype, mode="r", shape=(available,))
            lo = max(begin - index * self._shard_records, 0)
            hi = min(end - index * self._shard_records, available)
            parts.append(np.array(shard[lo:hi]))
            del shard
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    # -- keyframes ---------------------------------------------------------------------
    def keyframe_indices(self, records: Records | None = None) -> npt.NDArray[np.int64]:
        """Indices of salient records (interrupts, shield activity, milestone transitions)."""
        data = self.read() if records is None else records
        mask = (data["flags"] & np.uint16(int(SALIENT_FLAGS & ~StepFlags.EPISODE))) != 0
        return np.flatnonzero(mask).astype(np.int64)

    def support_bank(self, max_points: int, rng: np.random.Generator) -> npt.NDArray[np.float32]:
        """A sample of stored latents, ``(N, d)`` float32, for the support test of G1."""
        data = self.read()
        if data.shape[0] == 0:
            raise ValueError("the store is empty")
        size = min(max_points, data.shape[0])
        picks = np.sort(rng.choice(data.shape[0], size=size, replace=False))
        return np.asarray(data["z"][picks], dtype=np.float32)

    # -- plans -------------------------------------------------------------------------
    def _plan_path(self, k: int) -> Path:
        return self.root / "plans" / f"plan-{k:08d}.npz"

    def has_plan(self, k: int) -> bool:
        return self._plan_path(k).exists()

    def save_plan(self, packet: GoalPacket) -> None:
        """Keep what replay needs from a goal packet (idempotent)."""
        path = self._plan_path(packet.k)
        if path.exists():
            return
        arrays: dict[str, Any] = {
            "c_text": packet.c_text.astype(np.float32),
            "z_goals": packet.z_goals.astype(np.float32),
        }
        if packet.goal_features is not None:
            arrays["goal_features"] = packet.goal_features.astype(np.float32)
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, **arrays)
        temporary.replace(path)

    def plan(self, k: int) -> PlanContext | None:
        path = self._plan_path(k)
        if not path.exists():
            return None
        with np.load(path) as data:
            features = data["goal_features"] if "goal_features" in data.files else None
            return PlanContext(k, data["c_text"], data["z_goals"], features)
