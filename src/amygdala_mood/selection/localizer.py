"""Functional localizer: contrast statistics per stimulus set, multimodal combination, thresholding.

For every configured stimulus set the per-unit statistics of condition A
(default ``negative``) versus condition B (default ``neutral``) are computed on
the recorded responses: Welch t, Cohen's d, |difference| z-score, and, for sets
with arousal norms when ``control_arousal`` is on, the arousal-controlled t of
``response ~ condition + arousal`` (which then replaces t for selection).
Split-half reliability is reported per set. The per-set statistics are
combined across sets (``stouffer`` = shared multimodal population,
``intersection`` = minimum statistic / conjunction, ``any`` = union) and
thresholded one-sided with a global top-k%, a sigma rule on the z-scores, or
Benjamini-Hochberg FDR. The result is a mask plus the condition means every
unit needs for patch-style perturbations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from amygdala_mood.io import write_json

from .activations import ActivationStore
from .mask_io import mask_payload, write_mask
from .statistics import (
    bh_fdr,
    split_half_reliability,
    t_to_p_onesided,
    t_with_covariate,
    welch_dof,
    welch_t,
    zscore_difference,
)

MINIMUM_PER_CONDITION = 5


def set_statistics(
    store: ActivationStore,
    set_name: str,
    *,
    by: str,
    condition_a: str,
    condition_b: str,
    control_arousal: bool,
    min_sd: float,
    seed: int,
) -> dict[str, Any]:
    """Per-unit statistics for one stimulus set."""

    a, records_a = store.responses(set_name, by=by, label=condition_a)
    b, records_b = store.responses(set_name, by=by, label=condition_b)
    if a.shape[0] < MINIMUM_PER_CONDITION or b.shape[0] < MINIMUM_PER_CONDITION:
        raise ValueError(f"{set_name}: too few stimuli (A={a.shape[0]}, B={b.shape[0]}) for {condition_a} vs {condition_b} by {by}")
    t, d = welch_t(a, b)
    z = zscore_difference(a, b)
    alive = np.concatenate([a, b]).std(axis=0) > float(min_sd)
    entry: dict[str, Any] = {
        "set": set_name,
        "n_a": int(a.shape[0]),
        "n_b": int(b.shape[0]),
        "dof": welch_dof(a, b),
        "t": t,
        "d": d,
        "z": z,
        "alive": alive,
        "t_selection": t,
        "arousal_controlled": False,
        "mean_a": a.mean(axis=0).astype(np.float32),
        "mean_b": b.mean(axis=0).astype(np.float32),
    }
    arousal = np.array([record.get("arousal") for record in records_a + records_b], dtype=float)
    if control_arousal and np.isfinite(arousal).all() and arousal.std() > 0:
        condition = np.concatenate([np.ones(a.shape[0]), np.zeros(b.shape[0])])
        controlled = t_with_covariate(np.concatenate([a, b]), condition, arousal)
        entry["t_arousal_controlled"] = controlled
        entry["t_selection"] = controlled
        entry["arousal_controlled"] = True
        entry["arousal_driven_units"] = int(((t > 5) & (controlled < 2)).sum())
    entry["split_half"] = split_half_reliability(a, b, alive=alive, seed=seed)
    return entry


def combine_statistics(per_set: list[dict[str, Any]], combine: str) -> tuple[np.ndarray, np.ndarray]:
    """Combined selection statistic and combined z across sets."""

    stacked_t = np.stack([entry["t_selection"] for entry in per_set])
    stacked_z = np.stack([entry["z"] for entry in per_set])
    if combine == "stouffer":
        return stacked_t.sum(axis=0) / np.sqrt(len(per_set)), stacked_z.mean(axis=0)
    if combine == "intersection":
        return stacked_t.min(axis=0), stacked_z.min(axis=0)
    if combine == "any":
        return stacked_t.max(axis=0), stacked_z.max(axis=0)
    raise ValueError(f"Unknown combine rule {combine!r}")


def threshold(
    combined_t: np.ndarray,
    combined_z: np.ndarray,
    eligible: np.ndarray,
    *,
    method: str,
    value: float,
    dof: float,
) -> tuple[np.ndarray, str]:
    """One-sided (A > B) selection mask and a human-readable rule."""

    masked_t = np.where(eligible, combined_t, -np.inf)
    masked_z = np.where(eligible, combined_z, -np.inf)
    if method == "topk_pct":
        count = int(round(float(value) / 100.0 * int(eligible.sum())))
        count = max(1, count)
        order = np.argsort(-masked_t.ravel())[:count]
        selected = np.zeros(combined_t.shape, dtype=bool)
        selected.ravel()[order] = True
        rule = f"top {value:g}% of eligible units by combined statistic ({count} units)"
    elif method == "sigma":
        selected = masked_z > float(value)
        rule = f"|difference| z > {value:g}"
    elif method == "fdr":
        p_values = t_to_p_onesided(np.where(eligible, combined_t, -np.inf), dof)
        selected = bh_fdr(p_values, float(value)) & eligible
        rule = f"Benjamini-Hochberg q < {value:g} (one-sided)"
    else:
        raise ValueError(f"Unknown selection method {method!r}")
    selected &= combined_t > 0
    return selected, rule


def run_selection(
    store: ActivationStore,
    spec: dict[str, Any],
    *,
    out_dir: str | Path,
    seed: int,
    site: str,
) -> dict[str, Any]:
    """Localize units for one selection spec and write mask.json, unit_stats.npz, condition_means.npz."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = str(spec["name"])
    sets = [str(value) for value in spec["sets"]]
    by = str(spec.get("by", "condition"))
    condition_a = str(spec.get("condition_a", "negative"))
    condition_b = str(spec.get("condition_b", "neutral"))
    combine = str(spec.get("combine", "stouffer"))
    rule = dict(spec.get("rule", {"method": "topk_pct", "value": 0.5}))
    control_arousal = bool(spec.get("control_arousal", False))
    min_sd = float(spec.get("min_sd", 1e-4))
    num_layers, num_units = store.num_layers, store.num_units
    layer_filter = np.ones(num_layers, dtype=bool)
    if spec.get("layers") is not None:
        layer_filter[:] = False
        for layer in spec["layers"]:
            layer_filter[int(layer)] = True

    per_set = [
        set_statistics(store, set_name, by=by, condition_a=condition_a, condition_b=condition_b, control_arousal=control_arousal, min_sd=min_sd, seed=seed)
        for set_name in sets
    ]
    alive = np.logical_and.reduce([entry["alive"] for entry in per_set])
    eligible = alive & layer_filter[:, None]
    combined_t, combined_z = combine_statistics(per_set, combine)
    dof = min(float(entry["dof"]) for entry in per_set)
    selected, rule_text = threshold(combined_t, combined_z, eligible, method=str(rule["method"]), value=float(rule["value"]), dof=dof)
    layers, units = np.where(selected)
    order = np.argsort(-combined_t[layers, units])
    unit_rows = []
    for rank, position in enumerate(order, 1):
        layer, unit = int(layers[position]), int(units[position])
        row = {
            "rank": rank,
            "layer": layer,
            "unit": unit,
            "combined_statistic": float(combined_t[layer, unit]),
            "combined_z": float(combined_z[layer, unit]),
            "per_set": {
                entry["set"]: {
                    "t": float(entry["t"][layer, unit]),
                    "d": float(entry["d"][layer, unit]),
                    "z": float(entry["z"][layer, unit]),
                    **({"t_arousal_controlled": float(entry["t_arousal_controlled"][layer, unit])} if entry["arousal_controlled"] else {}),
                }
                for entry in per_set
            },
        }
        unit_rows.append(row)
    metadata = {
        "design": "multimodal_functional_localizer",
        "sets": sets,
        "by": by,
        "condition_a": condition_a,
        "condition_b": condition_b,
        "combine": combine,
        "rule": {"method": str(rule["method"]), "value": float(rule["value"]), "text": rule_text},
        "one_sided": f"{condition_a} > {condition_b}",
        "control_arousal": control_arousal,
        "arousal_controlled_sets": [entry["set"] for entry in per_set if entry["arousal_controlled"]],
        "arousal_driven_units_dropped": {entry["set"]: entry.get("arousal_driven_units") for entry in per_set if entry["arousal_controlled"]},
        "layers": None if spec.get("layers") is None else [int(value) for value in spec["layers"]],
        "min_sd": min_sd,
        "num_eligible_units": int(eligible.sum()),
        "num_alive_units": int(alive.sum()),
        "fraction_of_all_units": float(selected.sum() / (num_layers * num_units)),
        "per_set": {
            entry["set"]: {
                "n_a": entry["n_a"],
                "n_b": entry["n_b"],
                "dof": entry["dof"],
                "max_t": float(np.nanmax(entry["t"][eligible])) if eligible.any() else None,
                "units_t_above_5": int((entry["t"][eligible] > 5).sum()),
                "split_half": entry["split_half"],
                "arousal_controlled": entry["arousal_controlled"],
            }
            for entry in per_set
        },
        "seed": int(seed),
        "model_path": store.meta.get("model_path"),
        "activations_content_sha256": store.meta.get("content_sha256"),
    }
    payload = mask_payload(name=name, kind="localized", units=unit_rows, num_layers=num_layers, num_units=num_units, site=site, metadata=metadata)
    write_mask(out / "mask.json", payload)
    np.savez_compressed(
        out / "unit_stats.npz",
        combined_t=combined_t.astype(np.float32),
        combined_z=combined_z.astype(np.float32),
        selected=selected,
        eligible=eligible,
        alive=alive,
        **{f"t__{entry['set']}": entry["t"].astype(np.float32) for entry in per_set},
        **{f"d__{entry['set']}": entry["d"].astype(np.float32) for entry in per_set},
        **{f"tctrl__{entry['set']}": entry["t_arousal_controlled"].astype(np.float32) for entry in per_set if entry["arousal_controlled"]},
    )
    means = store.condition_means(sets, ("negative", "neutral", "positive"), by="condition")
    # Means of the contrasted labels (e.g. sad vs neutral when by: subcondition) for shift/patch.
    means[f"a__{condition_a}"] = np.mean([entry["mean_a"] for entry in per_set], axis=0).astype(np.float32)
    means[f"b__{condition_b}"] = np.mean([entry["mean_b"] for entry in per_set], axis=0).astype(np.float32)
    np.savez_compressed(out / "condition_means.npz", **means)
    write_json(
        out / "summary.json",
        {
            "name": name,
            "num_selected": len(unit_rows),
            "rule": rule_text,
            "per_layer": payload["per_layer"],
            "metadata": {key: value for key, value in metadata.items() if key != "per_set"},
            "per_set": metadata["per_set"],
        },
    )
    return payload


def load_condition_means(selection_dir: str | Path) -> dict[str, np.ndarray]:
    path = Path(selection_dir) / "condition_means.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing condition means: {path}")
    with np.load(path) as handle:
        return {key: np.asarray(handle[key], dtype=np.float32) for key in handle.files}
