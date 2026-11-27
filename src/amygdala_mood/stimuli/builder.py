"""Build localizer / held-out stimulus manifests from the configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from amygdala_mood.config import ExperimentConfig

from .faces import build_faces
from .manifest import Stimulus, manifest_content_sha256, read_manifest, summarize_manifest, write_manifest
from .scenes import build_scenes
from .shapes import build_shapes
from .split import in_part, normalize_split
from .words import build_sentences, build_words


def _split_key(stimulus: Stimulus, by: str) -> str:
    if by == "actor" and stimulus.actor:
        return str(stimulus.actor)
    if stimulus.modality == "text":
        return str(stimulus.text or stimulus.stimulus_id)
    return Path(stimulus.path).stem if stimulus.path else stimulus.stimulus_id


def apply_split(stimuli: list[Stimulus], split: dict[str, Any] | None, *, default_by: str) -> list[Stimulus]:
    """Keep the configured part of an already built set (faces by actor, otherwise by item)."""

    normalized = normalize_split(split)
    if normalized is None:
        return stimuli
    _part, _of, by, _salt = normalized
    by = by if "by" in (split or {}) else default_by
    kept = [stimulus for stimulus in stimuli if in_part(_split_key(stimulus, by), split)]
    if not kept:
        raise ValueError("split left no stimuli; use fewer parts")
    return kept


def build_set(entry: dict[str, Any], config: ExperimentConfig) -> list[Stimulus]:
    stimuli = config.section("stimuli")
    kind = str(entry["kind"]).lower()
    resolve = config.path
    if kind == "faces":
        built = build_faces(entry, image_prompt=str(stimuli["image_prompt"]), resolve=resolve)
    elif kind == "scenes":
        built = build_scenes(entry, image_prompt=str(stimuli["image_prompt"]), resolve=resolve)
    elif kind == "words":
        built = build_words(entry, word_prompt=str(stimuli["word_prompt"]), resolve=resolve, seed=int(config.section("experiment")["seed"]))
    elif kind == "sentences":
        built = build_sentences(entry, sentence_prompt=str(stimuli["sentence_prompt"]), resolve=resolve)
    elif kind == "shapes":
        built = build_shapes(entry, image_prompt=str(stimuli["image_prompt"]), resolve=resolve, image_side=int(config.section("model").get("image_side", 448)))
    else:
        raise ValueError(f"Unknown stimulus kind {kind!r}")
    if kind in {"faces", "shapes", "sentences"}:  # words and scenes split their candidate pools themselves
        built = apply_split(built, entry.get("split"), default_by="actor" if kind == "faces" else "item")
    return [stimulus.with_hash() for stimulus in built]


def build_manifest(config: ExperimentConfig, manifest: str) -> list[Stimulus]:
    """Build every configured set of ``manifest`` (``localizer`` or ``heldout``)."""

    stimuli: list[Stimulus] = []
    for entry in config.stimulus_sets(manifest):
        stimuli.extend(build_set(entry, config))
    identifiers = [stimulus.stimulus_id for stimulus in stimuli]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"Duplicate stimulus ids in manifest {manifest!r}")
    return stimuli


def prepare_manifest(config: ExperimentConfig, manifest: str, path: str | Path, *, overwrite: bool = False) -> tuple[list[Stimulus], dict[str, Any]]:
    """Build (or reload and verify) a manifest file; returns the stimuli and a summary with the content hash."""

    destination = Path(path)
    built = build_manifest(config, manifest)
    if destination.is_file() and not overwrite:
        existing = read_manifest(destination)
        if manifest_content_sha256(existing) != manifest_content_sha256(built):
            raise FileExistsError(
                f"Existing stimulus manifest {destination} differs from the current configuration/data. "
                "Use a new experiment.id or set experiment.overwrite: true."
            )
        return existing, summarize_manifest(existing)
    write_manifest(destination, built)
    return built, summarize_manifest(built)
