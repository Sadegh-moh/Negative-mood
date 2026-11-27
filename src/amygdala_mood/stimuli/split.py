"""Deterministic disjoint splits of a dataset (``split: {part: 0, of: 2, by: actor|item, seed: 0}``).

An item belongs to part ``hash(seed:key) mod of``. Faces split by actor, words
by word and scenes by image name, so the localizer half and the held-out half
of the same dataset never share an identity, a word or an image, independent
of file order.
"""

from __future__ import annotations

import hashlib
from typing import Any


def normalize_split(split: dict[str, Any] | None) -> tuple[int, int, str, str] | None:
    if not split:
        return None
    part, of = int(split.get("part", 0)), int(split.get("of", 2))
    if of < 2 or not 0 <= part < of:
        raise ValueError(f"split needs of >= 2 and 0 <= part < of (got part={part}, of={of})")
    return part, of, str(split.get("by", "item")), str(split.get("seed", 0))


def in_part(key: str, split: dict[str, Any] | None) -> bool:
    """True when ``key`` falls into the configured part (always True without a split)."""

    normalized = normalize_split(split)
    if normalized is None:
        return True
    part, of, _by, salt = normalized
    digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % of == part
