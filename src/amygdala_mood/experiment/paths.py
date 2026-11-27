"""Result layout.

results/<experiment.id>/
    manifest.json                      job status
    stimuli/<manifest>.jsonl           full stimulus manifests (+ summary.json)
    runs/run_XX/stimuli/localizer.jsonl   (seeded subsample when resampling)
    runs/run_XX/activations/<manifest>/   pooled responses
    runs/run_XX/selection/<name>/      mask.json, random_K.json, unit_stats.npz, condition_means.npz, validation.json
    runs/run_XX/selection/generalization_matrix.json
    runs/run_XX/calibration/calibration.json
    morphs/                            FERT and happy-sad morph images (shared)
    cache/                             rendered control composites, PRT faces (shared)
    conditions/intact/<benchmark>.json baseline (evaluated once)
    runs/run_XX/conditions/<condition>/<benchmark>.json
    analysis/
"""

from __future__ import annotations

from pathlib import Path


def numeric_tag(value: float) -> str:
    return format(float(value), "g").replace("-", "m").replace(".", "p")


def experiment_root(results_root: Path, experiment_id: str) -> Path:
    return results_root / experiment_id


def stimuli_manifest_path(root: Path, manifest: str) -> Path:
    return root / "stimuli" / f"{manifest}.jsonl"


def run_root(root: Path, run_index: int) -> Path:
    return root / "runs" / f"run_{int(run_index):02d}"


def run_stimuli_path(root: Path, run_index: int, manifest: str) -> Path:
    return run_root(root, run_index) / "stimuli" / f"{manifest}.jsonl"


def activations_dir(root: Path, run_index: int, manifest: str) -> Path:
    return run_root(root, run_index) / "activations" / manifest


def selection_dir(root: Path, run_index: int, name: str) -> Path:
    return run_root(root, run_index) / "selection" / name


def calibration_dir(root: Path, run_index: int) -> Path:
    return run_root(root, run_index) / "calibration"


def morphs_dir(root: Path) -> Path:
    return root / "morphs"


def cache_dir(root: Path) -> Path:
    return root / "cache"


def baseline_path(root: Path, benchmark: str) -> Path:
    return root / "conditions" / "intact" / f"{benchmark}.json"


def condition_name(mask_name: str, mode: str, lam: float | None, positions: str) -> str:
    name = f"{mask_name}__{mode}" + ("" if lam is None else numeric_tag(lam))
    if positions != "all":
        name += f"__{positions}"
    return name


def condition_path(root: Path, run_index: int, condition: str, benchmark: str) -> Path:
    return run_root(root, run_index) / "conditions" / condition / f"{benchmark}.json"


def analysis_dir(root: Path, baseline_root: Path | None = None) -> Path:
    """``analysis/`` (perturbed versus the experiment's own intact model) or ``analysis_vs_<baseline>/``
    when the intact reference comes from another results directory (for example a baseline-only run
    under a different system prompt)."""

    if baseline_root is None or Path(baseline_root).resolve() == root.resolve():
        return root / "analysis"
    return root / f"analysis_vs_{Path(baseline_root).name}"
