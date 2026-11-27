from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from amygdala_mood.io import sha256_file

CONDITIONS = ("negative", "neutral", "positive")
MANIFEST_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Stimulus:
    """One localizer stimulus: an image file or a text, with its condition labels and norms."""

    stimulus_id: str
    set_name: str
    modality: str  # image | text
    condition: str  # negative | neutral | positive | shapes | ambiguous
    prompt: str
    subcondition: str | None = None
    valence: float | None = None
    arousal: float | None = None
    actor: str | None = None
    path: str | None = None
    text: str | None = None
    stimulus_text: str | None = None
    sha256: str | None = None

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Stimulus":
        fields = {key: record.get(key) for key in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**fields)

    def load_image(self) -> Image.Image:
        if self.modality != "image" or not self.path:
            raise ValueError(f"Stimulus {self.stimulus_id} is not an image")
        image = Image.open(self.path).convert("RGB")
        image.filename = self.path  # type: ignore[attr-defined]
        return image

    def metadata(self) -> dict[str, Any]:
        return {
            "set": self.set_name,
            "modality": self.modality,
            "condition": self.condition,
            "subcondition": self.subcondition,
            "valence": self.valence,
            "arousal": self.arousal,
        }

    def with_hash(self) -> "Stimulus":
        if self.modality == "image" and self.path and self.sha256 is None:
            return Stimulus(**{**asdict(self), "sha256": sha256_file(self.path)})
        return self


def write_manifest(path: str | Path, stimuli: Iterable[Stimulus]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for stimulus in stimuli:
            handle.write(json.dumps(stimulus.to_record(), ensure_ascii=False) + "\n")


def read_manifest(path: str | Path) -> list[Stimulus]:
    stimuli: list[Stimulus] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                stimuli.append(Stimulus.from_record(json.loads(line)))
    return stimuli


def manifest_content_sha256(stimuli: Iterable[Stimulus]) -> str:
    """Order-independent digest of the stimulus identities and file contents."""

    digest = hashlib.sha256()
    for stimulus in sorted(stimuli, key=lambda item: item.stimulus_id):
        payload = stimulus.sha256 if stimulus.modality == "image" else (stimulus.text or "")
        digest.update(f"{stimulus.set_name}\0{stimulus.stimulus_id}\0{stimulus.condition}\0{payload}\n".encode("utf-8"))
    return digest.hexdigest()


def summarize_manifest(stimuli: list[Stimulus]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for stimulus in stimuli:
        counts[stimulus.set_name][stimulus.condition] += 1
    return {
        "num_stimuli": len(stimuli),
        "counts": {set_name: dict(sorted(values.items())) for set_name, values in sorted(counts.items())},
        "content_sha256": manifest_content_sha256(stimuli),
    }


def subsample(stimuli: list[Stimulus], *, seed: int, fraction: float | None) -> list[Stimulus]:
    """Deterministic stratified subsample (per set and condition) for seeded resampling runs."""

    if fraction is None or float(fraction) >= 1.0:
        return list(stimuli)
    if not 0 < float(fraction) < 1:
        raise ValueError("fraction must be in (0, 1]")
    rng = random.Random(int(seed))
    grouped: dict[tuple[str, str], list[Stimulus]] = defaultdict(list)
    for stimulus in stimuli:
        grouped[(stimulus.set_name, stimulus.condition)].append(stimulus)
    output: list[Stimulus] = []
    for key in sorted(grouped):
        pool = sorted(grouped[key], key=lambda item: item.stimulus_id)
        count = max(2, math.floor(len(pool) * float(fraction) + 1e-12)) if len(pool) >= 2 else len(pool)
        chosen = rng.sample(range(len(pool)), min(count, len(pool)))
        output.extend(pool[index] for index in sorted(chosen))
    return output


def stimuli_by_set(stimuli: list[Stimulus]) -> dict[str, list[Stimulus]]:
    grouped: dict[str, list[Stimulus]] = defaultdict(list)
    for stimulus in stimuli:
        grouped[stimulus.set_name].append(stimulus)
    return dict(grouped)
