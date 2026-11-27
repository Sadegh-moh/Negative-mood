"""Shared helpers for normed stimulus sets (scenes and words): CSV reading, valence binning, matching."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")

# Default valence bins per rating scale (negative_max, neutral_min, neutral_max, positive_min).
SCALE_BINS: dict[str, dict[str, float]] = {
    "oasis": {"negative_max": 2.75, "neutral_min": 3.6, "neutral_max": 4.4, "positive_min": 5.5},  # 1-7
    "naps": {"negative_max": 3.5, "neutral_min": 4.5, "neutral_max": 5.5, "positive_min": 6.5},  # 1-9
    "iaps": {"negative_max": 3.5, "neutral_min": 4.5, "neutral_max": 5.5, "positive_min": 6.5},  # 1-9
    "warriner": {"negative_max": 3.0, "neutral_min": 4.5, "neutral_max": 5.5, "positive_min": 7.0},  # 1-9
}
SCALE_COLUMNS: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "oasis": (("Theme", "theme", "name"), ("Valence_mean", "valence_mean", "valence"), ("Arousal_mean", "arousal_mean", "arousal")),
    "naps": (("ID", "id", "name"), ("valence_M", "Valence_M", "valence"), ("arousal_M", "Arousal_M", "arousal")),
    "iaps": (("IAPS", "id", "name"), ("valmn", "valence"), ("aromn", "arousal")),
    "custom": (("name", "id", "path", "image"), ("valence", "valence_mean"), ("arousal", "arousal_mean")),
}


def read_table(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        rows = payload.get("items", payload) if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise ValueError(f"{source} must contain a list of rows")
        return [dict(row) for row in rows]
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def find_column(header: Iterable[str], candidates: Sequence[str]) -> str | None:
    lowered = {name.strip().lower(): name for name in header}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def bins_for(entry: dict[str, Any], scale: str) -> dict[str, float]:
    bins = dict(SCALE_BINS.get(scale, SCALE_BINS["oasis"]))
    for key in bins:
        if key in entry:
            bins[key] = float(entry[key])
    if not bins["negative_max"] < bins["neutral_min"] <= bins["neutral_max"] < bins["positive_min"]:
        raise ValueError("valence bins must satisfy negative_max < neutral_min <= neutral_max < positive_min")
    return bins


def valence_condition(valence: float, bins: dict[str, float]) -> str | None:
    if valence <= bins["negative_max"]:
        return "negative"
    if bins["neutral_min"] <= valence <= bins["neutral_max"]:
        return "neutral"
    if valence >= bins["positive_min"]:
        return "positive"
    return None


def greedy_match(
    reference: list[T],
    pool: list[T],
    *,
    distance: Callable[[T, T], float],
    key: Callable[[T], str],
    tolerance: float | None = None,
) -> list[tuple[T, T]]:
    """Deterministic greedy nearest-neighbour matching without replacement.

    Candidate pairs are sorted by distance (ties broken by the items' keys) and
    accepted while both members are unused and the distance is within tolerance.
    """

    candidates = sorted(
        ((distance(first, second), key(first), key(second), first, second) for first in reference for second in pool),
        key=lambda row: (row[0], row[1], row[2]),
    )
    used_reference: set[str] = set()
    used_pool: set[str] = set()
    pairs: list[tuple[T, T]] = []
    for value, first_key, second_key, first, second in candidates:
        if tolerance is not None and value > tolerance:
            break
        if first_key in used_reference or second_key in used_pool:
            continue
        used_reference.add(first_key)
        used_pool.add(second_key)
        pairs.append((first, second))
    return pairs
