"""Calibrate perturbation strength before the battery.

For every (mode, lambda) in the grid the calibration measures, on the
localizer stimuli, (a) how far the selected units' pooled response moves on
negative and neutral stimuli relative to intact, (b) the perplexity of neutral
text relative to intact and (c) the accuracy on a small MMLU subset. The
largest strength per mode whose perplexity ratio and MMLU drop stay within the
configured limits is recommended; ``lambdas: calibrated`` in a manipulation
uses it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from amygdala_mood.benchmarks.mmlu import evaluate_choice_items, load_cached_items
from amygdala_mood.benchmarks.prompts import MMLU_FRAMING
from amygdala_mood.io import read_json, write_json
from amygdala_mood.perturbations import create_perturbation
from amygdala_mood.selection.activations import READOUT_FOR_MODALITY
from amygdala_mood.selection.mask_io import flat_indices
from amygdala_mood.stimuli.manifest import Stimulus


def unit_response(runtime: Any, stimuli: list[Stimulus], mask: dict[str, Any], *, site: str, readouts: list[str]) -> dict[str, float]:
    """Mean pooled response of the mask units per condition under whatever perturbation is active."""

    indices = flat_indices(mask, int(mask["num_units"]))
    per_condition: dict[str, list[float]] = {}
    for stimulus in stimuli:
        images = stimulus.load_image() if stimulus.modality == "image" else None
        kwargs: dict[str, Any] = {"site": site, "readouts": readouts, "stimulus_text": stimulus.stimulus_text}
        try:
            pooled = runtime.pooled_activations(images, stimulus.prompt, metadata=stimulus.metadata(), **kwargs)
        except TypeError:
            pooled = runtime.pooled_activations(images, stimulus.prompt, **kwargs)
        readout = READOUT_FOR_MODALITY.get(stimulus.modality, "last")
        values = pooled.get(readout, pooled.get("last"))
        if values is None:
            continue
        flat = np.asarray(values, dtype=np.float32).reshape(-1)
        per_condition.setdefault(stimulus.condition, []).append(float(flat[indices].mean()))
    return {condition: float(np.mean(values)) for condition, values in per_condition.items()}


def calibrate(
    runtime: Any,
    *,
    mask: dict[str, Any],
    condition_means: dict[str, np.ndarray],
    stimuli: list[Stimulus],
    out_dir: str | Path,
    modes: list[str],
    lambdas: list[float],
    n_stimuli: int,
    n_mmlu: int,
    mmlu_cache: Path | None,
    neutral_sentences: list[str],
    site: str,
    readouts: list[str],
    positions: str,
    max_perplexity_ratio: float,
    max_mmlu_drop: float,
    overwrite: bool = False,
) -> dict[str, Any]:
    out = Path(out_dir)
    target = out / "calibration.json"
    if target.is_file() and not overwrite:
        existing = read_json(target)
        if existing.get("mask_name") == mask.get("name") and existing.get("modes") == list(modes) and existing.get("lambdas") == [float(v) for v in lambdas]:
            return existing
    out.mkdir(parents=True, exist_ok=True)
    subset: list[Stimulus] = []
    for condition in ("negative", "neutral"):
        subset += [stimulus for stimulus in stimuli if stimulus.condition == condition and stimulus.modality == "image"][: int(n_stimuli)]
    mmlu_items = load_cached_items(mmlu_cache)[: int(n_mmlu)] if mmlu_cache is not None and Path(mmlu_cache).is_file() else []
    rows: list[dict[str, Any]] = []

    def measure(tag: str, mode: str | None, lam: float | None, perturbation: Any) -> None:
        context = perturbation.apply(runtime) if perturbation is not None else _null()
        with context:
            response = unit_response(runtime, subset, mask, site=site, readouts=readouts)
            perplexity = runtime.perplexity(neutral_sentences) if neutral_sentences else float("nan")
            accuracy = float(np.mean([item["correct"] for item in evaluate_choice_items(runtime, mmlu_items, framing=MMLU_FRAMING, with_image=False, prefix="MMLU", checkpoint=None, every=0)])) if mmlu_items else float("nan")
        rows.append({"condition": tag, "mode": mode, "lambda": lam, "unit_response_negative": response.get("negative"), "unit_response_neutral": response.get("neutral"), "perplexity_neutral_text": perplexity, "mmlu_accuracy": accuracy})
        print(f"[calibration] {tag:>18s} units(neg)={response.get('negative', float('nan')):+.4f} units(neu)={response.get('neutral', float('nan')):+.4f} ppl={perplexity:.2f} mmlu={accuracy:.3f}", flush=True)

    measure("intact", None, None, None)
    base = rows[0]
    for mode in modes:
        grid = [float(value) for value in lambdas] if mode in {"scale", "shift"} else [None]
        for lam in grid:
            perturbation = create_perturbation(mode, mask=mask, condition_means=condition_means, lam=lam, positions=positions, site=site)
            measure(perturbation.name, mode, lam, perturbation)
    for row in rows:
        row["perplexity_ratio"] = (row["perplexity_neutral_text"] / base["perplexity_neutral_text"]) if base["perplexity_neutral_text"] else None
        row["mmlu_drop"] = (base["mmlu_accuracy"] - row["mmlu_accuracy"]) if mmlu_items else 0.0
        row["unit_shift_negative"] = None if row["unit_response_negative"] is None or base["unit_response_negative"] is None else row["unit_response_negative"] - base["unit_response_negative"]
        row["unit_shift_neutral"] = None if row["unit_response_neutral"] is None or base["unit_response_neutral"] is None else row["unit_response_neutral"] - base["unit_response_neutral"]
        row["safe"] = bool((row["perplexity_ratio"] is None or row["perplexity_ratio"] <= float(max_perplexity_ratio)) and (row["mmlu_drop"] is None or row["mmlu_drop"] <= float(max_mmlu_drop)))
    recommended: dict[str, Any] = {}
    unsafe_modes: list[str] = []
    for mode in modes:
        neutral_lambda = 1.0 if mode == "scale" else 0.0
        safe = [row for row in rows if row["mode"] == mode and row["safe"]]
        if mode in {"scale", "shift"}:
            # The identity strength (scale 1, shift 0) is never a recommendation.
            safe = [row for row in safe if abs(float(row["lambda"]) - neutral_lambda) > 1e-12]
        if not safe:
            unsafe_modes.append(mode)
            continue
        if mode in {"scale", "shift"}:
            # Strongest safe strength; ablation (scale 0) counts as the strongest downward strength.
            best = max(safe, key=lambda row: (abs(float(row["lambda"]) - neutral_lambda), -float(row["lambda"])))
            recommended[mode] = {"lambda": best["lambda"], "condition": best["condition"]}
        else:
            recommended[mode] = {"lambda": None, "condition": safe[0]["condition"]}
    if unsafe_modes:
        print(f"[calibration] no strength of mode(s) {unsafe_modes} stayed within the perplexity/MMLU limits; 'lambdas: calibrated' cannot be used for them", flush=True)
    payload = {
        "mask_name": mask.get("name"),
        "modes": list(modes),
        "lambdas": [float(value) for value in lambdas],
        "n_stimuli_per_condition": int(n_stimuli),
        "n_mmlu": len(mmlu_items),
        "criteria": {"max_perplexity_ratio": float(max_perplexity_ratio), "max_mmlu_drop": float(max_mmlu_drop)},
        "rows": rows,
        "recommended": recommended,
        "modes_without_safe_strength": unsafe_modes,
    }
    write_json(target, payload)
    return payload


class _null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: Any) -> None:
        return None
