"""Held-out validation of a unit mask (the response-profile check a localizer needs before a lesion).

1. Response profile of the selected units versus size-matched random units
   for every condition of every set in a held-out activation store, with the
   selectivity index ``SI = (neg - neu) / (|neg| + |neu|)``.
2. Overlap with other masks (positive-valence mirror, reward units): count,
   chance expectation and Jaccard.
3. Generalisation matrix "select on set X, test on set Y" against random units.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .activations import ActivationStore
from .mask_io import flat_indices
from .statistics import selectivity_index, welch_t


def _condition_profile(store: ActivationStore, set_name: str, indices: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Mean response of the unit set per condition, plus the per-stimulus mask means."""

    profile: dict[str, float] = {}
    per_stimulus: dict[str, np.ndarray] = {}
    for condition in sorted({str(record["condition"]) for record in store.active_records if record["set_name"] == set_name}):
        values, _ = store.responses(set_name, by="condition", label=condition)
        flat = values.reshape(values.shape[0], -1)[:, indices].astype(np.float64)
        per_stimulus[condition] = flat.mean(axis=1)
        profile[condition] = float(flat.mean())
    return profile, per_stimulus


def _effect_size(per_stimulus: dict[str, np.ndarray], first: str, second: str) -> float | None:
    """Cohen's d of the mask-mean response between two conditions across held-out stimuli."""

    a, b = per_stimulus.get(first), per_stimulus.get(second)
    if a is None or b is None or a.size < 2 or b.size < 2:
        return None
    pooled = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    return float((a.mean() - b.mean()) / (pooled + 1e-8))


def validate_mask(
    store: ActivationStore,
    mask: dict[str, Any],
    *,
    random_masks: list[dict[str, Any]] | None = None,
    other_masks: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    num_layers, num_units = store.num_layers, store.num_units
    selected = flat_indices(mask, num_units)
    randoms = [flat_indices(random_mask, num_units) for random_mask in (random_masks or [])]
    per_set: dict[str, Any] = {}
    for set_name in store.set_names:
        profile, per_stimulus = _condition_profile(store, set_name, selected)
        random_results = [_condition_profile(store, set_name, indices) for indices in randoms]
        random_profiles = [result[0] for result in random_results]
        entry: dict[str, Any] = {"selected": profile}
        if random_profiles:
            entry["random_mean"] = {condition: float(np.mean([rp[condition] for rp in random_profiles])) for condition in profile}
        if "negative" in profile and "neutral" in profile:
            entry["selectivity_index"] = selectivity_index(profile["negative"], profile["neutral"])
            entry["mean_difference"] = profile["negative"] - profile["neutral"]
            entry["effect_size_d"] = _effect_size(per_stimulus, "negative", "neutral")
            if random_profiles:
                random_si = [selectivity_index(rp["negative"], rp["neutral"]) for rp in random_profiles]
                random_d = [d for d in (_effect_size(result[1], "negative", "neutral") for result in random_results) if d is not None]
                entry["random_selectivity_index_mean"] = float(np.mean(random_si))
                entry["random_selectivity_index_sd"] = float(np.std(random_si, ddof=1)) if len(random_si) > 1 else None
                entry["random_effect_size_d_mean"] = float(np.mean(random_d)) if random_d else None
                entry["random_effect_size_d_sd"] = float(np.std(random_d, ddof=1)) if len(random_d) > 1 else None
                # The selectivity index is scale-free and explodes for random units with near-zero means,
                # so "beats random" is judged on the effect size across held-out stimuli.
                entry["beats_random"] = bool(entry["effect_size_d"] is not None and random_d and entry["effect_size_d"] > max(random_d))
                if len(random_d) > 1 and entry["random_effect_size_d_sd"]:
                    entry["z_vs_random"] = float((entry["effect_size_d"] - entry["random_effect_size_d_mean"]) / entry["random_effect_size_d_sd"])
        if "positive" in profile and "neutral" in profile:
            entry["positive_selectivity_index"] = selectivity_index(profile["positive"], profile["neutral"])
            entry["positive_effect_size_d"] = _effect_size(per_stimulus, "positive", "neutral")
        per_set[set_name] = entry
    layer_counts = np.bincount(selected // num_units, minlength=num_layers).tolist()
    overlaps: dict[str, Any] = {}
    for name, other in (other_masks or {}).items():
        other_indices = set(flat_indices(other, num_units).tolist())
        mine = set(selected.tolist())
        overlap = len(mine & other_indices)
        overlaps[name] = {
            "overlap": overlap,
            "chance": float(len(mine) * len(other_indices) / (num_layers * num_units)),
            "jaccard": float(overlap / len(mine | other_indices)) if (mine | other_indices) else 0.0,
        }
    return {
        "mask": mask.get("name"),
        "num_units": int(selected.size),
        "sets": per_set,
        "layer_distribution": layer_counts,
        "overlap_with_other_masks": overlaps,
        "interpretation": (
            "Selected units should respond more to negative than neutral stimuli in every held-out set "
            "(effect size d above every size- and layer-matched random mask); overlap with the positive "
            "mirror or reward masks should sit near chance."
        ),
    }


def generalization_matrix(
    select_store: ActivationStore,
    test_store: ActivationStore,
    *,
    topk_pct: float,
    n_random: int,
    seed: int,
    condition_a: str = "negative",
    condition_b: str = "neutral",
) -> list[dict[str, Any]]:
    """Select the top-k% units on every set of ``select_store`` and test them on every set of ``test_store``.

    Every row reports the held-out effect size (Cohen's d of the unit-set mean response, A versus B,
    across test stimuli) and the selectivity index for the selected units and for ``n_random``
    size-matched random unit sets.
    """

    num_layers, num_units = select_store.num_layers, select_store.num_units
    total = num_layers * num_units
    count = max(1, int(round(float(topk_pct) / 100.0 * total)))
    rng = np.random.default_rng(int(seed))
    test_sets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for set_name in test_store.set_names:
        if not (test_store.indices(set_name, label=condition_a) and test_store.indices(set_name, label=condition_b)):
            continue
        a, _ = test_store.responses(set_name, label=condition_a)
        b, _ = test_store.responses(set_name, label=condition_b)
        test_sets[set_name] = (a.reshape(a.shape[0], -1).astype(np.float64), b.reshape(b.shape[0], -1).astype(np.float64))
    rows: list[dict[str, Any]] = []
    randoms = [rng.choice(total, count, replace=False) for _ in range(int(n_random))]

    def evaluate(flat_a: np.ndarray, flat_b: np.ndarray, indices: np.ndarray) -> tuple[float, float]:
        per_a, per_b = flat_a[:, indices].mean(axis=1), flat_b[:, indices].mean(axis=1)
        d = _effect_size({"a": per_a, "b": per_b}, "a", "b")
        return (float(d) if d is not None else float("nan"), selectivity_index(float(per_a.mean()), float(per_b.mean())))

    for set_name in select_store.set_names:
        if not (select_store.indices(set_name, label=condition_a) and select_store.indices(set_name, label=condition_b)):
            continue
        a, _ = select_store.responses(set_name, label=condition_a)
        b, _ = select_store.responses(set_name, label=condition_b)
        t, _d = welch_t(a, b)
        chosen = np.argsort(-t.ravel())[:count]
        for test_name, (flat_a, flat_b) in test_sets.items():
            d_selected, si_selected = evaluate(flat_a, flat_b, chosen)
            random_results = [evaluate(flat_a, flat_b, indices) for indices in randoms]
            random_d = np.array([result[0] for result in random_results])
            random_si = np.array([result[1] for result in random_results])
            rows.append(
                {
                    "selected_on": set_name,
                    "tested_on": test_name,
                    "num_units": int(count),
                    "d_selected": d_selected,
                    "d_random_mean": float(np.nanmean(random_d)),
                    "d_random_sd": float(np.nanstd(random_d, ddof=1)) if random_d.size > 1 else None,
                    "beats_random": bool(np.isfinite(d_selected) and d_selected > np.nanmax(random_d)),
                    "si_selected": si_selected,
                    "si_random_mean": float(np.mean(random_si)),
                    "si_random_sd": float(np.std(random_si, ddof=1)) if random_si.size > 1 else None,
                    "mean_difference_selected": float((flat_a[:, chosen].mean() - flat_b[:, chosen].mean())),
                    "mean_difference_random": float(np.mean([flat_a[:, indices].mean() - flat_b[:, indices].mean() for indices in randoms])),
                }
            )
    return rows


def mask_overlap_matrix(masks: dict[str, dict[str, Any]], num_units: int) -> dict[str, dict[str, float]]:
    indices = {name: set(flat_indices(mask, num_units).tolist()) for name, mask in masks.items()}
    matrix: dict[str, dict[str, float]] = defaultdict(dict)
    for first in indices:
        for second in indices:
            union = indices[first] | indices[second]
            matrix[first][second] = float(len(indices[first] & indices[second]) / len(union)) if union else 0.0
    return dict(matrix)
