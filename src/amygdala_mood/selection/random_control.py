"""Size- and layer-matched random unit sets (the control used in both source papers)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .mask_io import load_mask, mask_payload, per_layer_counts, write_mask


def build_random_mask(
    reference: dict[str, Any],
    *,
    random_seed: int,
    alive: np.ndarray | None = None,
    match_layers: bool = True,
    exclude_reference: bool = True,
) -> dict[str, Any]:
    """Draw as many units as the reference mask, per layer when ``match_layers``.

    Units are drawn without replacement from the alive (non-constant) units,
    excluding the reference units themselves by default so the two sets are
    disjoint.
    """

    num_layers, num_units = int(reference["num_layers"]), int(reference["num_units"])
    counts = per_layer_counts(reference, num_layers)
    rng = np.random.default_rng(int(random_seed))
    eligible = np.ones((num_layers, num_units), dtype=bool) if alive is None else np.asarray(alive, dtype=bool).copy()
    reference_keys = {(int(unit["layer"]), int(unit["unit"])) for unit in reference["units"]}
    if exclude_reference:
        for layer, unit in reference_keys:
            eligible[layer, unit] = False
    units: list[dict[str, Any]] = []
    if match_layers:
        for layer, count in enumerate(counts):
            if not count:
                continue
            pool = np.flatnonzero(eligible[layer])
            if pool.size < count:
                raise ValueError(f"Layer {layer} has only {pool.size} eligible units for {count} random units")
            for unit in np.sort(rng.choice(pool, count, replace=False)):
                units.append({"layer": int(layer), "unit": int(unit)})
    else:
        total = sum(counts)
        pool = np.flatnonzero(eligible.ravel())
        if pool.size < total:
            raise ValueError(f"Only {pool.size} eligible units for {total} random units")
        for flat in np.sort(rng.choice(pool, total, replace=False)):
            units.append({"layer": int(flat // num_units), "unit": int(flat % num_units)})
    for rank, unit in enumerate(units, 1):
        unit["rank"] = rank
    ordering = hashlib.sha256(json.dumps([[u["layer"], u["unit"]] for u in units]).encode("utf-8")).hexdigest()
    metadata = {
        "design": "random_control",
        "reference_mask": reference.get("name"),
        "random_seed": int(random_seed),
        "match_layers": bool(match_layers),
        "exclude_reference": bool(exclude_reference),
        "sampling": "uniform without replacement over alive units",
        "overlap_with_reference": len(reference_keys & {(u["layer"], u["unit"]) for u in units}),
        "ordering_sha256": ordering,
    }
    return mask_payload(
        name=f"{reference.get('name', 'mask')}_random{random_seed}",
        kind="random_control",
        units=units,
        num_layers=num_layers,
        num_units=num_units,
        site=str(reference.get("site", "neuron")),
        metadata=metadata,
    )


def prepare_random_masks(
    selection_dir: str | Path,
    *,
    count: int,
    match_layers: bool,
    seed_offset: int,
    alive: np.ndarray | None,
    overwrite: bool = False,
) -> list[Path]:
    """Write ``random_<k>.json`` masks next to a selection's mask.json (deterministic, validated on resume)."""

    directory = Path(selection_dir)
    reference = load_mask(directory / "mask.json")
    paths: list[Path] = []
    for index in range(int(count)):
        random_seed = int(seed_offset) + index
        expected = build_random_mask(reference, random_seed=random_seed, alive=alive, match_layers=match_layers)
        path = directory / f"random_{index}.json"
        if path.is_file() and not overwrite:
            existing = load_mask(path)
            if existing != expected:
                raise FileExistsError(f"Existing random mask differs from the deterministic draw: {path}. Use a new experiment.id or set experiment.overwrite: true.")
        else:
            write_mask(path, expected)
        paths.append(path)
    return paths
