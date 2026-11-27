"""Neural recordings to align with: one folder per dataset.

    <dir>/stimuli.csv          stimulus_id, image [, condition] [, group] [, any other column]
    <dir>/responses.npy        float array [n_stimuli, n_units]: mean response of every recorded unit
                               (neuron, voxel, channel) to every stimulus, rows in stimuli.csv order;
                               NaN where a unit was not recorded for a stimulus
    <dir>/units.csv            unit_id, region [, subject] [, session] [, reliability]
    <dir>/responses_half1.npy  optional split-half responses (same shape) -> noise ceiling
    <dir>/responses_half2.npy
    <dir>/meta.json            optional: source, citation, response window, license

``image`` is a path relative to the folder (or absolute). ``group`` keeps stimuli together in the
cross-validation folds (e.g. the identity of a face, so a fold never holds other photographs of a
test identity). ``scripts/prepare_neural_dataset.py`` writes this layout from trial tables.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from amygdala_mood.io import read_json
from amygdala_mood.stimuli.manifest import Stimulus

from .metrics import spearman_brown_reliability


@dataclass
class NeuralDataset:
    name: str
    directory: Path
    stimuli: list[Stimulus]
    responses: np.ndarray  # [n_stimuli, n_units] float32
    unit_ids: list[str]
    regions: list[str]
    groups: list[str] | None = None
    reliability: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def region_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for region in self.regions:
            counts[region] = counts.get(region, 0) + 1
        return dict(sorted(counts.items()))


def _read_table(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Neural dataset file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_neural_dataset(directory: str | Path, *, name: str | None = None, image_prompt: str = "Look at this image.") -> NeuralDataset:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Neural dataset folder not found: {root} (expected stimuli.csv, responses.npy, units.csv; see scripts/prepare_neural_dataset.py)")
    dataset_name = str(name or root.name)
    stimulus_rows = _read_table(root / "stimuli.csv")
    unit_rows = _read_table(root / "units.csv")
    if not stimulus_rows or "stimulus_id" not in stimulus_rows[0] or "image" not in stimulus_rows[0]:
        raise ValueError(f"{root / 'stimuli.csv'} needs the columns stimulus_id and image")
    if not unit_rows or "unit_id" not in unit_rows[0] or "region" not in unit_rows[0]:
        raise ValueError(f"{root / 'units.csv'} needs the columns unit_id and region")
    responses = np.asarray(np.load(root / "responses.npy"), dtype=np.float32)
    if responses.ndim != 2 or responses.shape != (len(stimulus_rows), len(unit_rows)):
        raise ValueError(f"{root / 'responses.npy'} has shape {responses.shape}; expected [n_stimuli, n_units] = ({len(stimulus_rows)}, {len(unit_rows)})")
    identifiers = [str(row["stimulus_id"]) for row in stimulus_rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{root / 'stimuli.csv'}: stimulus_id values must be unique")
    stimuli: list[Stimulus] = []
    for row in stimulus_rows:
        path = Path(str(row["image"]))
        path = path if path.is_absolute() else root / path
        if not path.is_file():
            raise FileNotFoundError(f"Stimulus image of neural dataset {dataset_name!r} not found: {path}")
        group = str(row["group"]) if row.get("group") not in (None, "") else None
        stimuli.append(
            Stimulus(
                stimulus_id=f"{dataset_name}_{row['stimulus_id']}",
                set_name=dataset_name,
                modality="image",
                condition=str(row.get("condition") or "neural"),
                actor=group,
                path=str(path.resolve()),
                prompt=image_prompt,
            ).with_hash()
        )
    groups = [str(row["group"]) for row in stimulus_rows] if all(row.get("group") not in (None, "") for row in stimulus_rows) else None
    reliability: np.ndarray | None = None
    half1, half2 = root / "responses_half1.npy", root / "responses_half2.npy"
    if half1.is_file() and half2.is_file():
        first, second = np.load(half1), np.load(half2)
        if first.shape != responses.shape or second.shape != responses.shape:
            raise ValueError(f"Split-half arrays of {dataset_name!r} must have the shape of responses.npy {responses.shape}")
        reliability = spearman_brown_reliability(first, second)
    elif "reliability" in unit_rows[0]:
        reliability = np.asarray([float(row["reliability"]) if row.get("reliability") not in (None, "") else np.nan for row in unit_rows])
    meta = read_json(root / "meta.json") if (root / "meta.json").is_file() else {}
    return NeuralDataset(
        name=dataset_name,
        directory=root,
        stimuli=stimuli,
        responses=responses,
        unit_ids=[str(row["unit_id"]) for row in unit_rows],
        regions=[str(row["region"]) for row in unit_rows],
        groups=groups,
        reliability=reliability,
        meta=meta if isinstance(meta, dict) else {},
    )


def write_neural_dataset(directory: str | Path, *, stimuli: list[dict[str, Any]], responses: np.ndarray, units: list[dict[str, Any]], half1: np.ndarray | None = None, half2: np.ndarray | None = None, meta: dict[str, Any] | None = None) -> Path:
    """Write the folder layout above (used by the preparation script and the tests)."""

    from amygdala_mood.io import write_json

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    responses = np.asarray(responses, dtype=np.float32)
    if responses.shape != (len(stimuli), len(units)):
        raise ValueError(f"responses has shape {responses.shape}; expected ({len(stimuli)}, {len(units)})")
    for filename, rows, required in (("stimuli.csv", stimuli, ["stimulus_id", "image"]), ("units.csv", units, ["unit_id", "region"])):
        fields = required + [key for key in dict.fromkeys(key for row in rows for key in row) if key not in required]
        with (root / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    np.save(root / "responses.npy", responses)
    if half1 is not None and half2 is not None:
        np.save(root / "responses_half1.npy", np.asarray(half1, dtype=np.float32))
        np.save(root / "responses_half2.npy", np.asarray(half2, dtype=np.float32))
    if meta:
        write_json(root / "meta.json", meta)
    return root
