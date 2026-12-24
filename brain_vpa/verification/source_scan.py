# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Static checks on the source tree.

* :func:`blocking_constructs` finds locks, waits and sleeps. The reflex and fast paths must
  contain none, which is how "the reflex and subcortical loops never block on the cortex or
  the governor" is enforced at the level of the code.
* :func:`cross_region_imports` finds imports from one brain region into another. Regions
  exchange contract payloads and are wired together only by composition modules.
* :func:`host_reads_without_cpu` finds ``.numpy()`` calls on chains that never pass through
  ``.cpu()``; on a CUDA tensor such a call raises. Training runs on CUDA, and since Milestone
  14 (E0) the flying stack can too, so the whole package is scanned.
"""

from __future__ import annotations

import ast
from pathlib import Path

__all__ = [
    "DEVICE_PATH",
    "FAST_PATH",
    "REGIONS",
    "blocking_constructs",
    "cross_region_imports",
    "fast_path_files",
    "host_reads_without_cpu",
    "package_root",
    "scan_device_path",
    "scan_fast_path",
]

#: Packages whose tensors may live on a GPU: the whole package since Milestone 14 (E0), when
#: the fast loop, the goal oracles, the support banks and calibration learned to follow their
#: models' device (``"."`` is the package root).
DEVICE_PATH: tuple[str, ...] = (".",)

_BANNED_MODULES = frozenset(
    {
        "asyncio",
        "concurrent",
        "multiprocessing",
        "queue",
        "select",
        "selectors",
        "socket",
        "subprocess",
    }
)
_BANNED_NAMES = frozenset(
    {
        "Barrier",
        "BoundedSemaphore",
        "Condition",
        "Event",
        "Lock",
        "RLock",
        "Semaphore",
        "acquire",
        "sleep",
        "wait",
    }
)

#: The eight parts of Table 2 as top-level packages.
REGIONS: tuple[str, ...] = (
    "cortex",
    "basal_ganglia",
    "association",
    "hippocampus",
    "amygdala",
    "cerebellum",
    "diencephalon",
    "brainstem",
)

#: Everything that runs inside the reflex tick (f_b) or the decision step (f_d). The two
#: ``eval`` modules are the collection probe and the privileged expert, which an attached
#: probe runs inside the brainstem tick; the rest of ``eval`` runs off the hot paths.
FAST_PATH: tuple[str, ...] = (
    "contracts",
    "numerics.py",
    "threads.py",
    "models.py",
    "analysis.py",
    "embodiments",
    "brainstem",
    "amygdala",
    "cerebellum",
    "basal_ganglia",
    "diencephalon/thalamus",
    "association",
    "runtime/fast_loop.py",
    "runtime/reflex_loop.py",
    "eval/probe.py",
    "eval/expert.py",
)


def package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def blocking_constructs(source: str) -> list[str]:
    """Names in ``source`` that could make a caller wait."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] in _BANNED_MODULES]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _BANNED_MODULES:
                found.append(node.module or "")
            found += [a.name for a in node.names if a.name in _BANNED_NAMES]
        elif isinstance(node, ast.Attribute):
            if node.attr in _BANNED_NAMES:
                found.append(node.attr)
            if (
                isinstance(node.value, ast.Name)
                and node.value.id == "threading"
                and node.attr != "get_ident"
            ):
                found.append(f"threading.{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _BANNED_NAMES:
            found.append(node.id)
    return found


def fast_path_files(root: Path | None = None) -> list[Path]:
    """Python files of the reflex and fast paths that exist under ``root``."""
    base = root if root is not None else package_root()
    files: list[Path] = []
    for entry in FAST_PATH:
        path = base / entry
        if path.is_dir():
            files += sorted(path.rglob("*.py"))
        elif path.is_file():
            files.append(path)
    return files


def scan_fast_path(root: Path | None = None) -> dict[str, list[str]]:
    """Blocking constructs per fast-path file; an empty dict means the path is clean."""
    base = root if root is not None else package_root()
    report: dict[str, list[str]] = {}
    for path in fast_path_files(base):
        found = blocking_constructs(path.read_text(encoding="utf-8"))
        if found:
            report[str(path.relative_to(base))] = found
    return report


def _imported_regions(tree: ast.AST, own_depth: int) -> set[str]:
    """Regions named by relative or absolute ``brain_vpa`` imports in a module that sits
    ``own_depth`` packages below ``brain_vpa``."""
    regions: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = node.module or ""
        if node.level == 0:
            parts = module.split(".")
            if parts[0] != "brain_vpa":
                continue
            target = parts[1:]
        elif node.level == own_depth + 1:
            target = module.split(".") if module else [a.name for a in node.names][:1]
        else:
            continue
        if target and target[0] in REGIONS:
            regions.add(target[0])
    return regions


def cross_region_imports(root: Path | None = None) -> dict[str, list[str]]:
    """Imports from one region into another. ``hippocampus/swr`` is exempt: it is the offline
    consolidation engine, which by design trains cerebellar adapters and writes rules."""
    base = root if root is not None else package_root()
    report: dict[str, list[str]] = {}
    for region in REGIONS:
        for path in sorted((base / region).rglob("*.py")):
            relative = path.relative_to(base)
            if relative.parts[:2] == ("hippocampus", "swr"):
                continue
            depth = len(relative.parts) - 1
            others = _imported_regions(ast.parse(path.read_text(encoding="utf-8")), depth) - {
                region
            }
            if others:
                report[str(relative)] = sorted(others)
    return report


def host_reads_without_cpu(source: str) -> list[int]:
    """Lines of ``source`` where ``.numpy()`` is called on a chain without ``.cpu()``: on a
    CUDA tensor that call raises, so device code must read results as ``.detach().cpu()``."""
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "numpy"
        ):
            continue
        chain: ast.AST = node.func.value
        moved = False
        while isinstance(chain, (ast.Call, ast.Attribute, ast.Subscript)):
            if (
                isinstance(chain, ast.Call)
                and isinstance(chain.func, ast.Attribute)
                and chain.func.attr == "cpu"
            ):
                moved = True
                break
            chain = chain.func if isinstance(chain, ast.Call) else chain.value
        if not moved:
            lines.append(node.lineno)
    return lines


def scan_device_path(root: Path | None = None) -> dict[str, list[int]]:
    """:func:`host_reads_without_cpu` per file of :data:`DEVICE_PATH`; empty means clean."""
    base = root if root is not None else package_root()
    report: dict[str, list[int]] = {}
    for entry in DEVICE_PATH:
        for path in sorted((base / entry).rglob("*.py")):
            found = host_reads_without_cpu(path.read_text(encoding="utf-8"))
            if found:
                report[str(path.relative_to(base))] = found
    return report
