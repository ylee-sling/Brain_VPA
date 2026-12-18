# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Thread pools of the run time: NumPy's BLAS pool and torch's intra-op pool.

The fast loop runs torch (OpenMP) and NumPy in one process. NumPy's OpenBLAS keeps its own
pool, as wide as the machine, and uses it for a matrix-vector product above a size threshold
(OpenBLAS 0.3.31: between 1,024 and 1,536 rows of 384 columns). Its threads then compete with
torch's, which keep spinning between parallel regions: the k-NN query of the 2,048-frame
NOVEL bank (Milestone 11) made a decision about ten times slower on an 8-core host
(Milestone 12, ``docs/DECISIONS.md``).

* :func:`single_thread_blas` runs a block with the BLAS pool at one thread and then restores
  it; the k-NN queries of the run time use it. A product of a row-major bank with one query is
  split by output rows, so its value does not depend on the thread count.
* :func:`available_cpus` counts the CPUs this process may use (affinity mask and cgroup quota).
* :func:`plan_parallelism` divides them between worker processes and torch threads so that
  ``workers x threads`` never exceeds them.
* :func:`configure_process` sets the pools of a worker process once; :func:`torch_threads` sets
  torch's pool for a block and restores it.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from threadpoolctl import ThreadpoolController, threadpool_limits

__all__ = [
    "Parallelism",
    "available_cpus",
    "blas_threads",
    "configure_process",
    "execution_info",
    "plan_parallelism",
    "single_thread_blas",
    "torch_threads",
]


@functools.cache
def _blas_libraries() -> tuple[Any, ...]:
    """Controllers of the BLAS libraries loaded in this process (NumPy's, at least). Looked up
    once: the scan walks the loaded shared objects."""
    controller = ThreadpoolController().select(user_api="blas")
    return tuple(controller.lib_controllers)


def blas_threads() -> int:
    """Threads of the BLAS pool (the widest, if several libraries are loaded); 1 without one."""
    return max((int(lib.num_threads) for lib in _blas_libraries()), default=1)


@contextlib.contextmanager
def single_thread_blas() -> Iterator[None]:
    """Run the block with every BLAS pool at one thread, then restore the previous counts.

    Costs two library calls per pool that is wider than one thread (tens of microseconds), and
    one cheap read when every pool is already at one thread (worker processes, collection).
    """
    wide = [lib for lib in _blas_libraries() if int(lib.num_threads) != 1]
    if not wide:
        yield
        return
    previous = [int(lib.num_threads) for lib in wide]
    for lib in wide:
        lib.set_num_threads(1)
    try:
        yield
    finally:
        for lib, count in zip(wide, previous, strict=True):
            lib.set_num_threads(count)


def _cgroup_cpu_quota() -> float | None:
    """CPU quota of this process's cgroup in CPUs (v2 ``cpu.max``, v1 CFS), or ``None``."""
    try:
        v2 = Path("/sys/fs/cgroup/cpu.max")
        if v2.is_file():
            quota, period = v2.read_text(encoding="ascii").split()[:2]
            return None if quota == "max" else int(quota) / int(period)
        v1 = Path("/sys/fs/cgroup/cpu")
        quota_us = int((v1 / "cpu.cfs_quota_us").read_text(encoding="ascii"))
        period_us = int((v1 / "cpu.cfs_period_us").read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None
    return None if quota_us <= 0 or period_us <= 0 else quota_us / period_us


def available_cpus() -> int:
    """CPUs this process may run on: its affinity mask, bounded by a cgroup CPU quota."""
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - not Linux
        count = os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    if quota is not None:
        count = min(count, max(1, math.floor(quota)))
    return max(1, count)


@dataclass(frozen=True, slots=True)
class Parallelism:
    """How many worker processes, and how many torch threads in each.

    Attributes:
        workers: worker processes (1: the calling process does the work).
        threads: torch intra-op threads per worker.
        cpus: CPUs available to the calling process.
        notes: requests that were reduced, and why.
    """

    workers: int
    threads: int
    cpus: int
    notes: tuple[str, ...] = ()


def plan_parallelism(
    workers: int,
    threads: int | None = None,
    *,
    tasks: int | None = None,
    cpus: int | None = None,
) -> Parallelism:
    """Share the CPUs between ``workers`` processes of ``threads`` torch threads each.

    No more workers than tasks or CPUs, and ``workers x threads <= cpus``: an explicit thread
    count above a worker's share is reduced (with a note). Without one, a single worker keeps
    torch's current count (``OMP_NUM_THREADS`` is honoured) up to the CPUs, and several workers
    get ``cpus // workers`` each.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if threads is not None and threads < 1:
        raise ValueError("threads must be >= 1")
    total = available_cpus() if cpus is None else int(cpus)
    if total < 1:
        raise ValueError("cpus must be >= 1")
    notes: list[str] = []
    count = workers
    if tasks is not None and count > max(tasks, 1):
        count = max(tasks, 1)
    if count > total:
        notes.append(f"{count} workers on {total} CPUs: reduced to {total}")
        count = total
    share = max(1, total // count)
    if threads is None:
        per = share if count > 1 else max(1, min(torch.get_num_threads(), total))
    elif threads > share:
        notes.append(
            f"{threads} torch threads x {count} workers exceed {total} CPUs: reduced to {share}"
        )
        per = share
    else:
        per = threads
    return Parallelism(count, per, total, tuple(notes))


@contextlib.contextmanager
def torch_threads(threads: int) -> Iterator[None]:
    """Run the block with torch's intra-op pool at ``threads``, then restore the count."""
    if threads < 1:
        raise ValueError("threads must be >= 1")
    previous = torch.get_num_threads()
    if threads != previous:
        torch.set_num_threads(threads)
    try:
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


def configure_process(threads: int) -> None:
    """Set the pools of a worker process for its lifetime: ``threads`` torch threads and one
    BLAS thread (the run time's NumPy products are single queries)."""
    torch.set_num_threads(threads)
    threadpool_limits(limits=1, user_api="blas")


def execution_info(plan: Parallelism, *, start_method: str) -> dict[str, Any]:
    """What a report records about how it was computed (it does not change the results)."""
    return {
        "workers": plan.workers,
        "torch_threads": plan.threads,
        "cpus": plan.cpus,
        "start_method": start_method,
        "blas_threads_in_queries": 1,
        "blas": [
            {
                "library": str(lib.internal_api),
                "version": None if lib.version is None else str(lib.version),
                "threads": int(lib.num_threads),
            }
            for lib in _blas_libraries()
        ],
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "notes": list(plan.notes),
    }
