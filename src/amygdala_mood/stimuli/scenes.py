"""Normed scene sets (OASIS 1-7; NAPS / IAPS 1-9; custom CSV) with arousal matching.

Negative scenes are arousal-matched to neutral scenes (greedy nearest
neighbour without replacement) so the negative-versus-neutral contrast is a
valence contrast rather than an arousal contrast; positive scenes are matched
to the same negatives when ``match_positive`` is set (mirror population).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .faces import IMAGE_EXTENSIONS
from .manifest import Stimulus
from .split import in_part
from .norms import SCALE_COLUMNS, bins_for, find_column, greedy_match, read_table, valence_condition


def _resolve_image(image_dir: Path, name: str) -> Path | None:
    for suffix in (".jpg", ".JPG", ".jpeg", ".png", ".bmp", ""):
        candidate = image_dir / f"{name}{suffix}"
        if candidate.is_file():
            return candidate
    wanted = name.strip().lower()
    for candidate in sorted(image_dir.rglob("*")):
        if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS and candidate.stem.strip().lower() == wanted:
            return candidate
    return None


def build_scenes(entry: dict[str, Any], *, image_prompt: str, resolve) -> list[Stimulus]:
    """entry keys: name, norms_csv, image_dir, scale (oasis|naps|iaps|custom), bins overrides,
    match_arousal (default true), match_positive (default true), arousal_tolerance, max_per_condition, prompt,
    split ({part, of}: images are split by name before matching, so both parts are arousal-matched)."""

    name = str(entry["name"])
    scale = str(entry.get("scale", "oasis")).lower()
    bins = bins_for(entry, scale)
    prompt = str(entry.get("prompt", image_prompt))
    table = read_table(resolve(entry["norms_csv"]))
    if not table:
        raise ValueError(f"scenes set {name!r}: empty norms table")
    header = table[0].keys()
    name_candidates, valence_candidates, arousal_candidates = SCALE_COLUMNS.get(scale, SCALE_COLUMNS["custom"])
    name_column = entry.get("name_column") or find_column(header, name_candidates)
    valence_column = entry.get("valence_column") or find_column(header, valence_candidates)
    arousal_column = entry.get("arousal_column") or find_column(header, arousal_candidates)
    if not (name_column and valence_column and arousal_column):
        raise ValueError(f"scenes set {name!r}: could not find name/valence/arousal columns in {sorted(header)}")
    image_dir = Path(resolve(entry["image_dir"]))
    if not image_dir.is_dir():
        raise FileNotFoundError(f"scenes set {name!r}: image directory not found: {image_dir}")
    split = entry.get("split")
    stimuli: list[Stimulus] = []
    missing = 0
    for row in table:
        try:
            valence = float(row[valence_column])
            arousal = float(row[arousal_column])
        except (TypeError, ValueError, KeyError):
            continue
        condition = valence_condition(valence, bins)
        if condition is None:
            continue
        theme = str(row[name_column]).strip()
        path = _resolve_image(image_dir, theme)
        if path is None:
            missing += 1
            continue
        if not in_part(path.stem, split):
            continue
        stimuli.append(
            Stimulus(
                stimulus_id=f"{name}_{path.stem}",
                set_name=name,
                modality="image",
                condition=condition,
                valence=valence,
                arousal=arousal,
                path=str(path.resolve()),
                prompt=prompt,
            )
        )
    if missing:
        print(f"[stimuli] scenes set {name!r}: {missing} normed items have no image file and were skipped")
    negatives = [stimulus for stimulus in stimuli if stimulus.condition == "negative"]
    neutrals = [stimulus for stimulus in stimuli if stimulus.condition == "neutral"]
    positives = [stimulus for stimulus in stimuli if stimulus.condition == "positive"]
    if len(negatives) < 5 or len(neutrals) < 5:
        raise ValueError(f"scenes set {name!r}: too few negative ({len(negatives)}) or neutral ({len(neutrals)}) scenes for the configured bins")
    limit = entry.get("max_per_condition")
    if limit:
        negatives = sorted(negatives, key=lambda item: item.valence or 0.0)[: int(limit)]
    tolerance = entry.get("arousal_tolerance")
    if bool(entry.get("match_arousal", True)):
        pairs = greedy_match(
            negatives,
            neutrals,
            distance=lambda first, second: abs((first.arousal or 0.0) - (second.arousal or 0.0)),
            key=lambda item: item.stimulus_id,
            tolerance=None if tolerance is None else float(tolerance),
        )
        if len(pairs) < 5:
            raise ValueError(f"scenes set {name!r}: arousal matching left only {len(pairs)} negative/neutral pairs")
        negatives = [first for first, _ in pairs]
        neutrals = [second for _, second in pairs]
    if positives and bool(entry.get("match_positive", True)):
        positive_pairs = greedy_match(
            negatives,
            positives,
            distance=lambda first, second: abs((first.arousal or 0.0) - (second.arousal or 0.0)),
            key=lambda item: item.stimulus_id,
            tolerance=None,
        )
        positives = [second for _, second in positive_pairs]
    elif limit and positives:
        positives = sorted(positives, key=lambda item: -(item.valence or 0.0))[: int(limit)]
    return negatives + neutrals + positives
