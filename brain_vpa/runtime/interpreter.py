# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""The interpreter of a process that flies in real time (Milestone 14, phase D).

A real-time flight runs its threads in one CPython process under one interpreter lock: the
reflex, fast and slow tiers, the MAVLink and camera I/O threads, the hold writer between
missions and the mission's monitor. On the NCP L4 (phase C, block C) the link saw two kinds of
gaps between new commands: many of 20-25 ms (a reflex tick that waited for the lock) and a few
of 66-166 ms during which the fast thread missed decisions too (the whole process stopped). This
module holds the process-level settings that phase D measures, one factor at a time:

* **the cyclic garbage collector** (``gc``). ``"default"`` leaves CPython's generational
  collector as it is: a full collection examines every tracked object (about 216,000 in a
  flying process with torch loaded) and stops every thread meanwhile (130 to 285 ms on the
  workspace's CPU). ``"freeze"`` collects once after the first warm-up and moves everything then
  alive into the permanent generation (:func:`gc.freeze`), so that later collections examine
  the missions' own objects only. ``"flight"`` does the same, and also turns automatic
  collection off while a stack flies and collects once after the hold writer has taken the
  commands back (:meth:`ProcessTuning.flight`, :meth:`ProcessTuning.collect`). Objects frozen
  that later become cyclic garbage are never freed: only the start-up state is frozen, once.
* **the switch interval** (:func:`sys.setswitchinterval`): how long a thread may hold the lock
  while another one waits for it (5 ms by default).
* **CPU affinity** (``affinity_reserve = R``): the last ``R`` CPUs of the process's set are
  reserved for the threads that write the vehicle's commands (:data:`WRITER_ROLES`: the reflex
  thread, the hold writer and the MAVLink I/O thread); every other thread of the process, and
  every process it starts (the cortex worker, the simulators of ``sitl_sim.sh``), runs on the
  rest. A process flying simulator instance ``I`` puts its writers on reserved CPU ``I mod R``,
  so one reserved CPU can serve several simulators.
* **the depth shadow's rate** (``shadow_every``), which the session applies to its camera
  receiver (0 turns the shadow off).

Threads that a library starts on its own (CUDA's, Milestone 14 E0) are moved to the shared
CPUs with every other thread when the settings are applied, or inherit them from the thread
that starts them later; :meth:`ProcessTuning.strays` lists any that ended up on a reserved CPU.

:class:`GcMonitor` records every collection's pause (:data:`gc.callbacks`), so that a flight's
record can set its command gaps beside them. The settings apply to the whole process:
:func:`acquire` applies them (or joins the same settings already applied), :func:`release`
restores the process when its last user is done.
"""

from __future__ import annotations

import contextlib
import gc
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "GC_MODES",
    "WRITER_ROLES",
    "CpuLayout",
    "GcMonitor",
    "ProcessTuning",
    "RealtimeSettings",
    "acquire",
    "current",
    "gc_overlap_us",
    "release",
]

#: The garbage collector's modes (see the module docstring).
GC_MODES = ("default", "freeze", "flight")
#: The threads that write the vehicle's commands; they run on a reserved CPU.
WRITER_ROLES = frozenset({"reflex", "io", "hold"})


@dataclass(frozen=True, slots=True, kw_only=True)
class RealtimeSettings:
    """How a process that flies in real time runs its interpreter (see the module docstring).

    Attributes:
        gc: ``"default"``, ``"freeze"`` or ``"flight"``.
        switch_interval_us: the interpreter's switch interval [us]; None keeps the
            interpreter's (5,000 us).
        affinity_reserve: CPUs reserved for the command writers (0: no affinity).
        shadow_every: the depth shadow takes every n-th camera frame; 0 turns it off.
    """

    gc: str = "default"
    switch_interval_us: int | None = None
    affinity_reserve: int = 0
    shadow_every: int = 1

    def __post_init__(self) -> None:
        if self.gc not in GC_MODES:
            raise ValueError(f"gc must be one of {', '.join(GC_MODES)}, not {self.gc!r}")
        interval = self.switch_interval_us
        if interval is not None:
            if not isinstance(interval, int) or isinstance(interval, bool) or interval < 50:
                raise ValueError("switch_interval_us must be an integer of at least 50 us")
            if interval > 100_000:
                raise ValueError("switch_interval_us above 100 ms is not a real-time setting")
        if self.affinity_reserve < 0:
            raise ValueError("affinity_reserve must be non-negative")
        if self.shadow_every < 0:
            raise ValueError("shadow_every must be non-negative (0 turns the shadow off)")

    def describe(self) -> dict[str, Any]:
        return {
            "gc": self.gc,
            "switch_interval_us": self.switch_interval_us,
            "affinity_reserve": self.affinity_reserve,
            "shadow_every": self.shadow_every,
        }


def _cpu_ranges(cpus: Iterable[int]) -> str:
    """``0-5,7``: a CPU list as ``taskset -c`` takes it."""
    ordered = sorted(set(cpus))
    parts: list[str] = []
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[j] + 1:
            j += 1
        parts.append(str(ordered[i]) if i == j else f"{ordered[i]}-{ordered[j]}")
        i = j + 1
    return ",".join(parts)


@dataclass(frozen=True, slots=True)
class CpuLayout:
    """Where the threads of a flying process run: ``reserved`` CPUs for the command writers,
    ``shared`` CPUs for everything else."""

    reserved: tuple[int, ...]
    shared: tuple[int, ...]

    @classmethod
    def plan(cls, cpus: Iterable[int], reserve: int) -> CpuLayout | None:
        """The last ``reserve`` CPUs of ``cpus`` reserved, the others shared; None for 0."""
        ordered = sorted(set(cpus))
        if reserve == 0:
            return None
        if not 0 < reserve < len(ordered):
            raise ValueError(
                f"reserving {reserve} of {len(ordered)} CPUs leaves none for the other threads"
            )
        return cls(tuple(ordered[-reserve:]), tuple(ordered[:-reserve]))

    def writer_cpu(self, slot: int) -> int:
        """The reserved CPU of simulator slot ``slot`` (its instance number)."""
        return self.reserved[slot % len(self.reserved)]

    @property
    def shared_list(self) -> str:
        """The shared CPUs as ``taskset -c`` takes them (``SIM_CPUS`` of ``sitl_sim.sh``)."""
        return _cpu_ranges(self.shared)

    def describe(self) -> dict[str, Any]:
        return {"reserved": list(self.reserved), "shared": list(self.shared)}


def gc_overlap_us(start_us: int, end_us: int, pauses: Iterable[tuple[int, int, int]]) -> int:
    """How much of ``[start_us, end_us]`` the collector's ``pauses`` ``(start, end,
    generation)`` cover [us] (pauses do not overlap one another)."""
    covered = 0
    for p_start, p_end, _ in pauses:
        covered += max(0, min(end_us, p_end) - max(start_us, p_start))
    return covered


class GcMonitor:
    """The pauses of the cyclic garbage collector (:data:`gc.callbacks`).

    A collection holds the interpreter lock from its start to its end, and collections never
    overlap (CPython runs one at a time), so the two callbacks of one collection are this
    object's only writers at that moment. Pauses are kept as ``(start_ns, end_ns, generation)``
    on ``time.monotonic_ns`` (the newest ``capacity``); readers copy them in one step.
    """

    def __init__(self, capacity: int = 16_384) -> None:
        self.pauses: deque[tuple[int, int, int]] = deque(maxlen=capacity)
        self.counts = [0, 0, 0]
        self._start_ns = 0
        self._installed = False

    @property
    def installed(self) -> bool:
        return self._installed

    def install(self) -> None:
        if not self._installed:
            gc.callbacks.append(self._callback)
            self._installed = True

    def uninstall(self) -> None:
        if self._installed:
            with contextlib.suppress(ValueError):
                gc.callbacks.remove(self._callback)
            self._installed = False

    def _callback(self, phase: str, info: dict[str, int]) -> None:
        now = time.monotonic_ns()
        if phase == "start":
            self._start_ns = now
            return
        generation = int(info.get("generation", 2))
        self.pauses.append((self._start_ns, now, generation))
        if 0 <= generation < 3:
            self.counts[generation] += 1

    def between(self, start_ns: int, end_ns: int) -> list[tuple[int, int, int]]:
        """The pauses that overlap ``[start_ns, end_ns]``."""
        return [p for p in tuple(self.pauses) if p[1] >= start_ns and p[0] <= end_ns]


def _tasks() -> list[int]:
    """The thread ids of this process (Linux)."""
    try:
        return sorted(int(name) for name in os.listdir("/proc/self/task"))
    except OSError:
        return []


def _task_name(tid: int) -> str:
    """A thread's name as the kernel has it (``/proc/self/task/TID/comm``)."""
    try:
        return Path(f"/proc/self/task/{tid}/comm").read_text(encoding="utf-8").strip()
    except OSError:
        return "?"


class ProcessTuning:
    """The settings applied to this process (one at a time; :func:`acquire`).

    Attributes:
        settings: what was asked for.
        layout: where the threads run (None without affinity).
        monitor: the collector's pauses.
        frozen: objects moved to the permanent generation (0 until :meth:`after_warm_up`).
        affinity: per thread role (``"reflex"``, ``"fast"``, ``"slow"``, ``"io"``, ``"camera"``,
            ``"hold"``), the CPUs it ran on when it last started.
    """

    def __init__(self, settings: RealtimeSettings, layout: CpuLayout | None) -> None:
        self.settings = settings
        self.layout = layout
        self.monitor = GcMonitor()
        self.frozen = 0
        self.affinity: dict[str, list[int]] = {}
        self._writer_tids: set[int] = set()
        self._users = 0
        self._previous_switch_s: float | None = None
        self._original_cpus: tuple[int, ...] | None = None
        self._disabled_gc = False

    # -- applying and restoring ------------------------------------------------------------
    def _apply(self) -> None:
        settings = self.settings
        if settings.switch_interval_us is not None:
            self._previous_switch_s = sys.getswitchinterval()
            sys.setswitchinterval(settings.switch_interval_us / 1e6)
        if self.layout is not None:
            self._original_cpus = tuple(sorted(os.sched_getaffinity(0)))
            self._place_all(self.layout.shared)
        self.monitor.install()

    def _place_all(self, cpus: Iterable[int]) -> None:
        """Every thread of the process on ``cpus``; threads started later inherit their
        starter's set, children their starting thread's."""
        mask = set(cpus)
        for tid in _tasks():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.sched_setaffinity(tid, mask)

    def _restore(self) -> None:
        self.monitor.uninstall()
        if self._disabled_gc:
            gc.enable()
            self._disabled_gc = False
        if self.frozen:
            gc.unfreeze()
            self.frozen = 0
        if self._original_cpus is not None:
            self._place_all(self._original_cpus)
            self._original_cpus = None
        if self._previous_switch_s is not None:
            sys.setswitchinterval(self._previous_switch_s)
            self._previous_switch_s = None

    # -- threads -------------------------------------------------------------------------------
    def thread_started(self, role: str, slot: int = 0) -> None:
        """Called by a thread as it starts: a command writer (:data:`WRITER_ROLES`) moves to
        its reserved CPU; every role records where it runs."""
        if self.layout is not None and role in WRITER_ROLES:
            self._writer_tids.add(threading.get_native_id())  # before it moves: no false stray
            os.sched_setaffinity(0, {self.layout.writer_cpu(slot)})
        with contextlib.suppress(OSError, AttributeError):
            self.affinity[role] = sorted(os.sched_getaffinity(0))

    def strays(self) -> list[dict[str, Any]]:
        """The process's threads other than the live command writers whose CPU set includes a
        reserved CPU, as ``{"tid", "name", "cpus"}`` (empty without affinity). Threads a library
        starts by itself, such as CUDA's, belong on the shared CPUs."""
        if self.layout is None:
            return []
        reserved = set(self.layout.reserved)
        live = set(_tasks())
        self._writer_tids &= live
        out: list[dict[str, Any]] = []
        for tid in sorted(live - self._writer_tids):
            try:
                cpus = os.sched_getaffinity(tid)
            except (ProcessLookupError, PermissionError, OSError):
                continue
            if cpus & reserved:
                out.append({"tid": tid, "name": _task_name(tid), "cpus": sorted(cpus)})
        return out

    # -- the garbage collector -----------------------------------------------------------------
    def after_warm_up(self) -> bool:
        """``freeze`` and ``flight``: collect, then freeze what is alive, once (a process's first
        warm-up: imports, models and the session's objects). Returns whether it froze."""
        if self.settings.gc == "default" or self.frozen:
            return False
        gc.collect()
        gc.freeze()
        self.frozen = max(1, gc.get_freeze_count())
        return True

    @contextlib.contextmanager
    def flight(self) -> Iterator[None]:
        """``flight``: no automatic collection inside the block (a stack flying)."""
        if self.settings.gc != "flight":
            yield
            return
        was_enabled = gc.isenabled()
        gc.disable()
        self._disabled_gc = was_enabled
        try:
            yield
        finally:
            if was_enabled:
                gc.enable()
            self._disabled_gc = False

    def collect(self) -> int | None:
        """``flight``: one collection after a flight, timed [us]; None in the other modes."""
        if self.settings.gc != "flight":
            return None
        started = time.monotonic_ns()
        gc.collect()
        return (time.monotonic_ns() - started) // 1_000

    # -- reports ---------------------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        """What the process runs with (JSON-ready)."""
        out = self.settings.describe()
        out.update(
            switch_interval_in_effect_us=round(sys.getswitchinterval() * 1e6),
            gc_frozen=self.frozen,
            cpus=None if self.layout is None else self.layout.describe(),
            affinity={role: list(cpus) for role, cpus in sorted(self.affinity.items())},
        )
        return out


class _Process:
    """The settings this process flies with (one object per process)."""

    lock = threading.Lock()
    tuning: ProcessTuning | None = None


def _process_cpus() -> tuple[int, ...]:
    try:
        return tuple(sorted(os.sched_getaffinity(0)))
    except AttributeError:  # pragma: no cover - not Linux
        return tuple(range(os.cpu_count() or 1))


def acquire(settings: RealtimeSettings, *, cpus: Iterable[int] | None = None) -> ProcessTuning:
    """Apply ``settings`` to this process, or join them if the same settings are applied
    already; a different set while one is in use is refused. ``cpus`` overrides the CPUs the
    layout divides (default: the calling thread's set)."""
    with _Process.lock:
        tuning = _Process.tuning
        if tuning is None:
            available = tuple(cpus) if cpus is not None else _process_cpus()
            if settings.affinity_reserve and not Path("/proc/self/task").is_dir():
                raise RuntimeError("CPU affinity needs Linux (/proc/self/task)")
            tuning = ProcessTuning(settings, CpuLayout.plan(available, settings.affinity_reserve))
            tuning._apply()
            _Process.tuning = tuning
        elif tuning.settings != settings:
            raise RuntimeError(
                f"this process flies with {tuning.settings.describe()} already, not "
                f"{settings.describe()}"
            )
        tuning._users += 1
        return tuning


def release(tuning: ProcessTuning) -> None:
    """One user of ``tuning`` is done; the last one restores the process."""
    with _Process.lock:
        if tuning._users <= 0:
            return
        tuning._users -= 1
        if tuning._users == 0:
            tuning._restore()
            if _Process.tuning is tuning:
                _Process.tuning = None


def current() -> ProcessTuning | None:
    """The settings this process flies with, or None."""
    return _Process.tuning
