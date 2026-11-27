"""Turn the perturbation section of the configuration into concrete conditions for one run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from amygdala_mood.io import sha256_file
from amygdala_mood.perturbations import UnitPerturbation, create_perturbation
from amygdala_mood.selection.localizer import load_condition_means
from amygdala_mood.selection.mask_io import load_mask

from .paths import condition_name


@dataclass
class Condition:
    name: str
    selection_name: str
    mask_name: str
    kind: str  # localized | random_control
    mask_path: Path
    mask_sha256: str
    num_units: int
    reference_mask_sha256: str
    random_seed: int | None
    perturbation: UnitPerturbation

    def context_fields(self) -> dict[str, Any]:
        meta = self.perturbation.metadata()
        return {
            "selection_name": self.selection_name,
            "selection_kind": self.kind,
            "mask_path": str(self.mask_path),
            "mask_sha256": self.mask_sha256,
            "num_units": self.num_units,
            "reference_mask_sha256": self.reference_mask_sha256,
            "random_seed": self.random_seed,
            "perturbation_mode": str(meta["mode"]),
            "perturbation_lambda": meta["lambda"],
            "perturbation_positions": str(meta["positions"]),
            "perturbation_site": str(meta["site"]),
            "perturbation_parameters": {"formula": meta["formula"], "mask_name": self.mask_name},
        }


def _lambda_grid(manipulation: dict[str, Any], calibration: dict[str, Any] | None) -> list[float | None]:
    mode = str(manipulation["mode"])
    if mode not in {"scale", "shift"}:
        return [None]
    lambdas = manipulation.get("lambdas")
    if lambdas == "calibrated":
        if not calibration or mode not in calibration.get("recommended", {}):
            raise RuntimeError(f"No calibrated strength available for mode {mode!r}; run calibration or set lambdas explicitly")
        return [float(calibration["recommended"][mode]["lambda"])]
    return [float(value) for value in lambdas]


def build_conditions(
    *,
    perturbation_config: dict[str, Any],
    selection_dirs: dict[str, Path],
    random_mask_paths: dict[str, list[Path]],
    site: str,
    calibration: dict[str, Any] | None = None,
) -> list[Condition]:
    """One Condition per (mask, mode, lambda); random controls follow their selection when requested."""

    default_positions = str(perturbation_config.get("positions", "all"))
    conditions: list[Condition] = []
    seen: set[str] = set()
    masks_cache: dict[Path, tuple[dict[str, Any], str]] = {}
    means_cache: dict[str, dict[str, np.ndarray]] = {}

    def mask_at(path: Path) -> tuple[dict[str, Any], str]:
        if path not in masks_cache:
            masks_cache[path] = (load_mask(path), sha256_file(path))
        return masks_cache[path]

    for manipulation in perturbation_config.get("manipulations", []):
        mode = str(manipulation["mode"])
        positions = str(manipulation.get("positions", default_positions))
        for selection_name in manipulation.get("apply_to", list(selection_dirs)):
            selection_name = str(selection_name)
            directory = selection_dirs[selection_name]
            if selection_name not in means_cache:
                means_cache[selection_name] = load_condition_means(directory)
            targets: list[tuple[Path, str, int | None]] = [(directory / "mask.json", "localized", None)]
            if bool(manipulation.get("include_random_controls", True)):
                for index, path in enumerate(random_mask_paths.get(selection_name, [])):
                    targets.append((path, "random_control", index))
            reference_sha = mask_at(directory / "mask.json")[1]
            for path, kind, random_index in targets:
                mask, sha = mask_at(path)
                for lam in _lambda_grid(manipulation, calibration):
                    name = condition_name(str(mask["name"]), mode, lam, positions)
                    if name in seen:
                        continue
                    seen.add(name)
                    perturbation = create_perturbation(mode, mask=mask, condition_means=means_cache[selection_name], lam=lam, positions=positions, site=site)
                    conditions.append(
                        Condition(
                            name=name,
                            selection_name=selection_name,
                            mask_name=str(mask["name"]),
                            kind=kind,
                            mask_path=path,
                            mask_sha256=sha,
                            num_units=int(mask["num_selected"]),
                            reference_mask_sha256=reference_sha,
                            random_seed=None if random_index is None else int(mask["metadata"].get("random_seed", random_index)),
                            perturbation=perturbation,
                        )
                    )
    return conditions
