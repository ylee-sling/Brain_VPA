# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Memory-mapped cache of an episode directory, for data sets larger than host RAM.

``load_episodes`` decompresses every shard into RAM, about 80 KB per frame: one million
frames would need about 80 GB. :class:`ShardCache` writes every array of every shard once,
uncompressed, into one flat file per array, and opens the files as read-only memory maps.
An opened episode is a set of views into those maps, so frames are read on demand: the
resident memory of a training process is the usable-step index (16 bytes per step) plus
the file pages the sampler touched, which the kernel can drop under pressure.

Layout of a cache directory::

    manifest.json    arrays (dtype, row shape, rows written) and episodes (source name,
                     size, mtime, length, first row in each array)
    <array>.bin      one raw row-major file per array of ``data.DTYPES``
    .lock            serialises concurrent synchronisations

:meth:`ShardCache.sync` is incremental. Shards added since the last sync are appended
(DAgger adds shards between iterations), and a shard that changed or disappeared rebuilds
the cache. Readers stay valid while another process syncs: appends only add rows past the
ones a reader mapped, and a rebuild writes new files instead of truncating mapped ones.
The cache takes about as much disk as the uncompressed frames, so put it on local NVMe.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts.packets import InterfaceSpec
from .data import DTYPES, OPTIONAL, REQUIRED, Episode

__all__ = ["CACHE_DIR_NAME", "CachedEpisode", "ShardCache", "cached_episodes", "default_cache_dir"]

FORMAT = "brain_vpa.shard_cache"
# 2 (Milestone 13): the run-time goal route fields (snapshot, pose, waypoint), which a cache
# of version 1 dropped for its episodes; an older cache is rebuilt once.
# 3 (Milestone 16, D15): milestone_active, which a cache of version 2 does not hold (it keeps
# no x_hold to derive it from); an older cache is rebuilt once.
VERSION = 3
MANIFEST = "manifest.json"
CACHE_DIR_NAME = ".brain_vpa_cache"
PER_EPISODE = frozenset({"c_text"})  # one row per episode instead of one per decision
FLUSH_EVERY = 64  # appended episodes between manifest writes during a long sync


def default_cache_dir(data: str | Path) -> Path:
    """Where the cache of ``data`` lives unless told otherwise: a hidden subdirectory, which
    ``load_episodes`` ignores (it reads ``*.npz`` at the top level only)."""
    return Path(data) / CACHE_DIR_NAME


@dataclass(frozen=True, slots=True)
class CachedEpisode:
    """One shard in the cache.

    Attributes:
        name: file name of the source shard (``*.npz``).
        size, mtime_ns: identity of the source when it was cached.
        length: decisions ``T``.
        rows: first row of the episode in each array file it has (``c_text``: its row).
    """

    name: str
    size: int
    mtime_ns: int
    length: int
    rows: dict[str, int]

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "length": self.length,
            "rows": dict(self.rows),
        }

    @staticmethod
    def from_json(data: dict[str, Any]) -> CachedEpisode:
        return CachedEpisode(
            name=str(data["name"]),
            size=int(data["size"]),
            mtime_ns=int(data["mtime_ns"]),
            length=int(data["length"]),
            rows={str(k): int(v) for k, v in data["rows"].items()},
        )

    def matches(self, path: Path | None) -> bool:
        """The source still exists with the size and mtime it had when it was cached."""
        if path is None or not path.exists():
            return False
        stat = path.stat()
        return stat.st_size == self.size and stat.st_mtime_ns == self.mtime_ns


@contextlib.contextmanager
def _locked(directory: Path) -> Iterator[None]:
    """Exclusive advisory lock on ``directory/.lock`` (POSIX); released on exit."""
    handle = (directory / ".lock").open("a+")
    try:
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        handle.close()


class ShardCache:
    """The memory-mapped cache of one directory of ``.npz`` episodes (see the module text).

    The object pickles without its memory maps (they reopen lazily in the receiving process),
    so it can travel to data-loader workers started with ``spawn`` or ``forkserver``.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._rows: dict[str, int] = {}
        self._episodes: list[CachedEpisode] = []
        self._maps: dict[str, np.memmap[Any, np.dtype[Any]]] | None = None
        self._read()

    # -- pickling ----------------------------------------------------------------
    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_maps"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    # -- what is cached ----------------------------------------------------------
    @property
    def names(self) -> tuple[str, ...]:
        """Source names of the cached episodes, sorted (the order of ``load_episodes``)."""
        return tuple(sorted(e.name for e in self._episodes))

    @property
    def frames(self) -> int:
        return sum(e.length for e in self._episodes)

    @property
    def nbytes(self) -> int:
        """Bytes of the array files covered by the manifest."""
        return sum(self._rows[name] * self._row_bytes(name) for name in self._rows)

    def _path(self, name: str) -> Path:
        return self.root / f"{name}.bin"

    def _row_bytes(self, name: str) -> int:
        return DTYPES[name].itemsize * math.prod(self._shapes[name])

    # -- manifest ----------------------------------------------------------------
    def _clear(self) -> None:
        self._shapes, self._rows, self._episodes, self._maps = {}, {}, [], None

    def _read(self) -> bool:
        """Load the manifest; ``False`` (and an empty cache) if it is missing or foreign."""
        path = self.root / MANIFEST
        self._clear()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if data.get("format") != FORMAT or data.get("version") != VERSION:
            return False
        arrays: dict[str, Any] = data.get("arrays", {})
        if any(
            name not in DTYPES or spec["dtype"] != DTYPES[name].str for name, spec in arrays.items()
        ):
            return False
        self._shapes = {name: tuple(int(n) for n in spec["shape"]) for name, spec in arrays.items()}
        self._rows = {name: int(spec["rows"]) for name, spec in arrays.items()}
        self._episodes = [CachedEpisode.from_json(e) for e in data.get("episodes", [])]
        return True

    def _write(self) -> None:
        payload = {
            "format": FORMAT,
            "version": VERSION,
            "arrays": {
                name: {
                    "dtype": DTYPES[name].str,
                    "shape": list(self._shapes[name]),
                    "rows": self._rows[name],
                }
                for name in sorted(self._rows)
            },
            "episodes": [e.to_json() for e in self._episodes],
        }
        temporary = self.root / (MANIFEST + ".tmp")
        temporary.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        temporary.replace(self.root / MANIFEST)

    def _files_consistent(self) -> bool:
        """Every array file holds at least the rows the manifest promises."""
        for name, rows in self._rows.items():
            path = self._path(name)
            needed = rows * self._row_bytes(name)
            if needed and (not path.exists() or path.stat().st_size < needed):
                return False
        return True

    def _reset(self) -> None:
        """Start over. Files are unlinked, not truncated: a process that still maps them
        keeps its (now private) copy instead of faulting on pages past a new end of file."""
        (self.root / MANIFEST).unlink(missing_ok=True)
        for name in DTYPES:
            self._path(name).unlink(missing_ok=True)
        self._clear()

    def _trim(self) -> None:
        """Drop bytes past the rows of the manifest (left by an interrupted append). Readers
        map at most the manifest's rows, so they never see the trimmed bytes."""
        for name in DTYPES:
            path = self._path(name)
            if not path.exists():
                continue
            keep = self._rows.get(name, 0) * (self._row_bytes(name) if name in self._shapes else 0)
            if path.stat().st_size > keep:
                os.truncate(path, keep)

    # -- synchronisation -----------------------------------------------------------
    def sync(
        self,
        source: str | Path,
        spec: InterfaceSpec,
        *,
        progress: Callable[[str], None] | None = None,
    ) -> ShardCache:
        """Bring the cache up to date with the ``*.npz`` shards in ``source``."""
        paths = sorted(Path(source).glob("*.npz"))
        if not paths:
            raise FileNotFoundError(f"no .npz episodes under {source}")
        self.root.mkdir(parents=True, exist_ok=True)
        by_name = {p.name: p for p in paths}
        with _locked(self.root):
            valid = self._read() and self._files_consistent()
            if valid and not all(e.matches(by_name.get(e.name)) for e in self._episodes):
                valid = False
                if progress is not None:
                    progress(
                        f"cache {self.root}: a cached shard changed or disappeared, rebuilding"
                    )
            if not valid:
                self._reset()
            self._trim()
            cached = {e.name for e in self._episodes}
            fresh = [p for p in paths if p.name not in cached]
            for count, path in enumerate(fresh, start=1):
                self._append(path, spec)
                if count % FLUSH_EVERY == 0:
                    self._write()
                    if progress is not None:
                        progress(f"cache {self.root}: {count}/{len(fresh)} shards appended")
            self._write()
        self._maps = None
        return self

    def _append(self, path: Path, spec: InterfaceSpec) -> None:
        stat = path.stat()
        episode = Episode.load(path)
        episode.check(spec)
        rows: dict[str, int] = {}
        for name in (*REQUIRED, *OPTIONAL):
            value = getattr(episode, name)
            if value is None:
                continue
            array = np.ascontiguousarray(value, dtype=DTYPES[name])
            if name in PER_EPISODE:
                array = array[None]
            shape = tuple(int(n) for n in array.shape[1:])
            known = self._shapes.setdefault(name, shape)
            if known != shape:
                raise ValueError(
                    f"{path.name}: rows of {name} have shape {shape}, the cache holds {known}"
                )
            rows[name] = self._rows.get(name, 0)
            with self._path(name).open("ab") as handle:
                handle.write(array.tobytes())
            self._rows[name] = rows[name] + int(array.shape[0])
        self._episodes.append(
            CachedEpisode(path.name, stat.st_size, stat.st_mtime_ns, len(episode), rows)
        )

    # -- reading -----------------------------------------------------------------
    def _open(self) -> dict[str, np.memmap[Any, np.dtype[Any]]]:
        if self._maps is None:
            self._maps = {
                name: np.memmap(
                    self._path(name),
                    dtype=DTYPES[name],
                    mode="r",
                    shape=(rows, *self._shapes[name]),
                )
                for name, rows in self._rows.items()
                if rows > 0
            }
        return self._maps

    def episodes(self, names: Iterable[str] | None = None) -> list[Episode]:
        """The cached episodes (all, or those named), sorted by source name, as views into
        the memory maps. Nothing is copied until a sampler indexes the arrays."""
        if not self._episodes:
            raise FileNotFoundError(f"the cache {self.root} holds no episodes (sync it first)")
        maps = self._open()
        wanted = None if names is None else set(names)
        out = []
        for entry in sorted(self._episodes, key=lambda e: e.name):
            if wanted is not None and entry.name not in wanted:
                continue
            arrays: dict[str, Any] = {}
            for name, first in entry.rows.items():
                mapped = maps[name]
                arrays[name] = (
                    mapped[first] if name in PER_EPISODE else mapped[first : first + entry.length]
                )
            out.append(Episode(**arrays))
        if wanted is not None and len(out) != len(wanted):
            missing = sorted(wanted - {e.name for e in self._episodes})
            raise KeyError(f"episodes not in the cache: {missing[:5]}")
        return out


def cached_episodes(
    directory: str | Path,
    spec: InterfaceSpec,
    *,
    cache_dir: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[Episode]:
    """The episodes of ``directory`` through its synchronised cache: the bounded-memory
    replacement of ``load_episodes`` (same episodes, same order)."""
    root = default_cache_dir(directory) if cache_dir is None else Path(cache_dir)
    return ShardCache(root).sync(directory, spec, progress=progress).episodes()
