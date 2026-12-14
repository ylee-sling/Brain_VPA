# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Versioned registry of primitives and rules, with rollback (Section 3.1; G3).

Layout::

    <root>/v0000/models.pt      fast-loop checkpoint (base weights and all adapters)
    <root>/v0000/rules.json     admitted recovery rules
    <root>/v0000/manifest.json  parent version, vocabulary, descriptions, reports
    <root>/CURRENT              name of the active version

A version directory is written under a temporary name and renamed into place, and ``CURRENT``
is replaced atomically, so a crash leaves either the old or the new version active. Versions
are never edited; rolling back only moves ``CURRENT``.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ...contracts.rules import RecoveryRule, rule_from_json, rule_to_json
from ...models import SubcorticalModels

__all__ = ["Registry", "RegistryVersion"]


@dataclass(frozen=True, slots=True)
class RegistryVersion:
    """Manifest of one version.

    Attributes:
        version: running number.
        parent: version it was derived from, or ``None`` for the first.
        n_primitives, n_base: vocabulary size and its factory part.
        skills: text description of each consolidated primitive, keyed by token.
        rule_ids: admitted rules.
        notes: free-form record of the cycle (reports of installation and promotion).
    """

    version: int
    parent: int | None
    n_primitives: int
    n_base: int
    skills: dict[int, str]
    rule_ids: tuple[str, ...]
    notes: dict[str, Any]


class Registry:
    """Directory-backed registry.

    Args:
        root: registry directory (created if missing).
        max_new_primitives: cap on vocabulary growth per committed cycle (G3).
    """

    def __init__(self, root: str | Path, *, max_new_primitives: int = 1) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_new_primitives = max_new_primitives

    @staticmethod
    def _name(version: int) -> str:
        return f"v{version:04d}"

    def versions(self) -> list[int]:
        found = []
        for path in self.root.iterdir():
            complete = (path / "manifest.json").exists()
            if path.is_dir() and path.name[:1] == "v" and path.name[1:].isdigit() and complete:
                found.append(int(path.name[1:]))
        return sorted(found)

    @property
    def current(self) -> int | None:
        pointer = self.root / "CURRENT"
        if not pointer.exists():
            return None
        return int(pointer.read_text(encoding="ascii").strip()[1:])

    def _set_current(self, version: int) -> None:
        temporary = self.root / "CURRENT.tmp"
        temporary.write_text(self._name(version) + "\n", encoding="ascii")
        os.replace(temporary, self.root / "CURRENT")

    def manifest(self, version: int | None = None) -> RegistryVersion:
        number = self.current if version is None else version
        if number is None:
            raise FileNotFoundError(f"{self.root} has no committed version")
        data = json.loads((self.root / self._name(number) / "manifest.json").read_text("utf-8"))
        return RegistryVersion(
            version=int(data["version"]),
            parent=data["parent"],
            n_primitives=int(data["n_primitives"]),
            n_base=int(data["n_base"]),
            skills={int(k): str(v) for k, v in data["skills"].items()},
            rule_ids=tuple(data["rule_ids"]),
            notes=dict(data.get("notes", {})),
        )

    def commit(
        self,
        models: SubcorticalModels,
        rules: Sequence[RecoveryRule],
        *,
        skills: dict[int, str] | None = None,
        notes: dict[str, Any] | None = None,
    ) -> int:
        """Write a new version derived from the current one and make it current."""
        parent = self.current
        described = dict(skills or {})
        if parent is not None:
            previous = self.manifest(parent)
            grown = models.n_primitives - previous.n_primitives
            if grown < 0:
                raise ValueError("a new version cannot have a smaller vocabulary than its parent")
            if grown > self.max_new_primitives:
                raise ValueError(
                    f"{grown} new primitives in one cycle; the cap is {self.max_new_primitives}"
                )
            described = {**previous.skills, **described}
        if len({rule.rule_id for rule in rules}) != len(rules):
            raise ValueError("rule ids must be unique")
        version = (max(self.versions()) + 1) if self.versions() else 0
        final = self.root / self._name(version)
        staging = self.root / (self._name(version) + ".staging")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        torch.save(models.checkpoint(), staging / "models.pt")
        (staging / "rules.json").write_text(
            json.dumps([rule_to_json(rule) for rule in rules]) + "\n", encoding="utf-8"
        )
        manifest = {
            "version": version,
            "parent": parent,
            "n_primitives": models.n_primitives,
            "n_base": models.n_base,
            "skills": {str(k): v for k, v in sorted(described.items())},
            "rule_ids": [rule.rule_id for rule in rules],
            "notes": notes or {},
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
        os.replace(staging, final)
        self._set_current(version)
        return version

    def load_into(self, models: SubcorticalModels, version: int | None = None) -> RegistryVersion:
        """Restore the weights of a version into ``models`` (the vocabulary grows as needed)."""
        info = self.manifest(version)
        payload: dict[str, Any] = torch.load(
            self.root / self._name(info.version) / "models.pt",
            map_location="cpu",
            weights_only=True,
        )
        models.load_checkpoint(payload)
        return info

    def rules(self, version: int | None = None) -> list[RecoveryRule]:
        info = self.manifest(version)
        text = (self.root / self._name(info.version) / "rules.json").read_text("utf-8")
        return [rule_from_json(item) for item in json.loads(text)]

    def rollback(self, version: int | None = None) -> int:
        """Make ``version`` (default: the parent of the current one) current again."""
        target = self.manifest().parent if version is None else version
        if target is None or target not in self.versions():
            raise ValueError(f"cannot roll back to version {target}")
        self._set_current(target)
        return target
