from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from amygdala_mood.io import read_json, write_json

MASK_SCHEMA_VERSION = 1


def load_mask(path: str | Path) -> dict[str, Any]:
    payload = read_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("units"), list):
        raise ValueError(f"Mask {path} must contain an object with a units list")
    for position, unit in enumerate(payload["units"]):
        if not isinstance(unit, dict) or "layer" not in unit or "unit" not in unit:
            raise ValueError(f"Mask unit {position} lacks layer/unit")
    return payload


def write_mask(path: str | Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)


def units_by_layer(mask: dict[str, Any]) -> dict[int, list[int]]:
    grouped: defaultdict[int, set[int]] = defaultdict(set)
    for unit in mask["units"]:
        grouped[int(unit["layer"])].add(int(unit["unit"]))
    return {layer: sorted(indices) for layer, indices in sorted(grouped.items())}


def flat_indices(mask: dict[str, Any], num_units: int) -> np.ndarray:
    return np.array([int(unit["layer"]) * num_units + int(unit["unit"]) for unit in mask["units"]], dtype=np.int64)


def per_layer_counts(mask: dict[str, Any], num_layers: int) -> list[int]:
    counts = [0] * int(num_layers)
    for unit in mask["units"]:
        counts[int(unit["layer"])] += 1
    return counts


def mask_payload(
    *,
    name: str,
    kind: str,
    units: list[dict[str, Any]],
    num_layers: int,
    num_units: int,
    site: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "schema_version": MASK_SCHEMA_VERSION,
        "name": name,
        "kind": kind,  # localized | random_control
        "site": site,
        "num_layers": int(num_layers),
        "num_units": int(num_units),
        "num_selected": len(units),
        "per_layer": [0] * int(num_layers),
        "metadata": metadata,
        "units": units,
    }
    for unit in units:
        payload["per_layer"][int(unit["layer"])] += 1
    return payload
