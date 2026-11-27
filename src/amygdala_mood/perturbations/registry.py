from __future__ import annotations

from typing import Any

import numpy as np

from amygdala_mood.selection.mask_io import units_by_layer

from .unit_perturbation import MODES, POSITIONS, NoPerturbation, UnitPerturbation


def _means_for(units: dict[int, list[int]], array: np.ndarray | None) -> dict[int, np.ndarray] | None:
    if array is None:
        return None
    return {layer: np.asarray(array[layer], dtype=np.float32) for layer in units}


def create_perturbation(
    mode: str,
    *,
    mask: dict[str, Any],
    condition_means: dict[str, np.ndarray] | None = None,
    lam: float | None = None,
    positions: str = "all",
    site: str | None = None,
) -> UnitPerturbation:
    """Build a perturbation for a mask from the selection's stored condition means.

    ``condition_means`` holds full ``[L, U]`` arrays (``negative``, ``neutral``,
    ``positive`` and the contrasted labels ``a__<cond>`` / ``b__<cond>``), so a
    random-control mask receives its own units' means, not the localized ones.
    """

    if mode not in MODES:
        raise ValueError(f"Unknown perturbation mode {mode!r}; choose {MODES}")
    if positions not in POSITIONS:
        raise ValueError(f"Unknown positions {positions!r}; choose {POSITIONS}")
    units = units_by_layer(mask)
    means = condition_means or {}
    neutral = means.get("neutral")
    negative = means.get("negative")
    positive = means.get("positive")
    # Prefer the exact contrasted labels when the selection used subconditions (e.g. sad vs neutral).
    for key, value in means.items():
        if key.startswith("b__"):
            neutral = value
        if key.startswith("a__"):
            negative = value
    return UnitPerturbation(
        units,
        mode=mode,
        lam=lam,
        positions=positions,
        site=str(site or mask.get("site", "neuron")),
        neutral_means=_means_for(units, neutral),
        negative_means=_means_for(units, negative),
        positive_means=_means_for(units, positive),
        mask_name=str(mask.get("name")),
    )


def intact() -> NoPerturbation:
    return NoPerturbation()
