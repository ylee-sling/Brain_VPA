# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Frozen text encoders that produce ``c_text`` and the cortical milestone codes ``h^(m)``.

``HashTextEncoder`` is deterministic, has no weights to download and runs anywhere; it is the
default for offline runs and continuous integration. ``ClipTextEncoder`` wraps a local
OpenCLIP text tower (ViT-B/32 gives the 512-wide code of the reference configuration) and
needs the optional ``clip`` extra plus locally stored weights.
"""

from __future__ import annotations

import hashlib
import itertools
import re
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

__all__ = ["ClipTextEncoder", "HashTextEncoder", "TextEncoder", "TextEncoderUnavailable"]

F32 = npt.NDArray[np.float32]
_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


class TextEncoderUnavailable(RuntimeError):
    """The optional dependency or the local weights of a text encoder are missing."""


class TextEncoder(Protocol):
    """Maps text to a unit-norm code, shape ``(d_text,)`` float32."""

    @property
    def dim(self) -> int: ...

    def encode(self, text: str) -> F32: ...


class HashTextEncoder:
    """Signed feature hashing of word unigrams and bigrams, L2-normalised.

    Texts that share words get correlated codes; the map is fixed by ``seed`` and identical on
    every machine and Python build (it uses BLAKE2, not ``hash()``).
    """

    def __init__(self, dim: int = 512, *, seed: int = 0) -> None:
        if dim < 8:
            raise ValueError("dim must be at least 8")
        self._dim = dim
        self._salt = seed.to_bytes(8, "little", signed=False)

    @property
    def dim(self) -> int:
        return self._dim

    def _slot(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8, salt=self._salt).digest()
        value = int.from_bytes(digest, "little")
        return (value >> 1) % self._dim, 1.0 if value & 1 else -1.0

    def encode(self, text: str) -> F32:
        words = _WORD.findall(text.lower())
        out = np.zeros(self._dim, dtype=np.float64)
        for feature in [*words, *(f"{a} {b}" for a, b in itertools.pairwise(words))]:
            index, sign = self._slot(feature)
            out[index] += sign
        norm = float(np.linalg.norm(out))
        if norm == 0.0:
            out[0], norm = 1.0, 1.0
        return (out / norm).astype(np.float32)


class ClipTextEncoder:
    """Frozen OpenCLIP text tower loaded from a local checkpoint (no network access).

    Args:
        checkpoint: local path of the weights.
        model_name: OpenCLIP architecture name.
    """

    def __init__(self, checkpoint: str | Path, *, model_name: str = "ViT-B-32") -> None:
        path = Path(checkpoint)
        if not path.is_file():
            raise TextEncoderUnavailable(f"CLIP weights not found at {path}")
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise TextEncoderUnavailable(
                "install the 'clip' extra to use ClipTextEncoder (pip install brain-vpa[clip])"
            ) from exc
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=str(path))
        self._torch: Any = torch
        self._model: Any = model.eval()
        self._tokenizer: Any = open_clip.get_tokenizer(model_name)
        with torch.no_grad():
            self._dim = int(self._model.encode_text(self._tokenizer(["probe"])).shape[-1])

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, text: str) -> F32:
        with self._torch.no_grad():
            code = self._model.encode_text(self._tokenizer([text]))[0].float()
            code = code / code.norm().clamp_min(1e-12)
        out: F32 = code.cpu().numpy().astype(np.float32)
        return out
