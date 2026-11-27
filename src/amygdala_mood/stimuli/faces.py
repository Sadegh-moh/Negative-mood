"""Face stimulus sets: KDEF, NimStim, Chicago Face Database, or emotion folders.

Every face receives an emotion ``subcondition`` and a valence ``condition``:
sad / fear / anger (and optionally disgust) are *negative*, neutral is
*neutral*, happy is *positive*; surprise is *ambiguous* and excluded by
default. The localizer contrasts conditions, so the negative pool mirrors the
human amygdala localizers (negative > neutral faces), and the positive pool is
the mirror population.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .manifest import Stimulus

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
EMOTIONS = ("sad", "fear", "anger", "disgust", "happy", "neutral", "surprise", "calm")
DEFAULT_NEGATIVE = ("sad", "fear", "anger")

KDEF_EMOTIONS = {"AF": "fear", "AN": "anger", "DI": "disgust", "HA": "happy", "NE": "neutral", "SA": "sad", "SU": "surprise"}
NIMSTIM_EMOTIONS = {"AN": "anger", "CA": "calm", "DI": "disgust", "FE": "fear", "HA": "happy", "NE": "neutral", "SA": "sad", "SP": "surprise"}
CFD_EMOTIONS = {"N": "neutral", "HC": "happy", "HO": "happy", "A": "anger", "F": "fear"}

KDEF_PATTERN = re.compile(r"^([AB])([FM])(\d{2})([A-Z]{2})([A-Z]{1,2})$")
NIMSTIM_PATTERN = re.compile(r"^(\d{2})([FM])_([A-Z]{2})_([OCX])$")
CFD_PATTERN = re.compile(r"^CFD-([A-Z]{2})-(\d{3})-(\d{3})-([A-Z]{1,2})$")


FOLDER_ACTOR_PATTERN = re.compile(r"^(.+?)_[A-Z]{2}_[OCX]$", re.IGNORECASE)  # e.g. 101F_SA_C (organizer output)
FOLDER_EMOTION_SUFFIX = re.compile(r"^(.+?)[_-](" + "|".join(EMOTIONS) + r")$", re.IGNORECASE)  # e.g. actor07_sad


def folder_actor(stem: str) -> str:
    """Actor identity of a file in an emotion-folder layout.

    Files written by the previous codebase's ``organize_kdef_required_emotions.py``
    (``<identity>_<CODE>_C``) and ``<actor>_<emotion>`` names map to one identity
    across emotion folders, so morphs and actor splits can pair them; any other
    stem is its own identity.
    """

    match = FOLDER_ACTOR_PATTERN.match(stem) or FOLDER_EMOTION_SUFFIX.match(stem)
    return match.group(1) if match else stem


def condition_of(emotion: str, negative_emotions: tuple[str, ...] | list[str]) -> str | None:
    if emotion in negative_emotions:
        return "negative"
    if emotion in {"neutral", "calm"}:
        return "neutral"
    if emotion == "happy":
        return "positive"
    if emotion in {"surprise", "disgust"}:
        return "ambiguous"
    return None


def parse_face(path: Path, layout: str, *, sessions: tuple[str, ...] = ("A",), angles: tuple[str, ...] = ("S",)) -> tuple[str, str, bool] | None:
    """Return (emotion, actor, keep) for one file or None when the name is not part of the layout."""

    stem = path.stem.upper()
    if layout == "kdef":
        match = KDEF_PATTERN.match(stem)
        if not match:
            return None
        session, sex, number, code, angle = match.groups()
        emotion = KDEF_EMOTIONS.get(code)
        keep = session in sessions and angle in angles
        return (emotion or "", f"{session}{sex}{number}", keep)
    if layout == "nimstim":
        match = NIMSTIM_PATTERN.match(stem)
        if not match:
            return None
        number, sex, code, mouth = match.groups()
        emotion = NIMSTIM_EMOTIONS.get(code)
        return (emotion or "", f"{number}{sex}", mouth in ("C", "O"))
    if layout == "cfd":
        match = CFD_PATTERN.match(stem)
        if not match:
            return None
        group, number, _photo, code = match.groups()
        emotion = CFD_EMOTIONS.get(code)
        return (emotion or "", f"{group}{number}", True)
    raise ValueError(f"Unknown face layout {layout!r}")


def index_faces(directory: str | Path, layout: str, *, sessions: tuple[str, ...] = ("A",), angles: tuple[str, ...] = ("S",)) -> dict[str, dict[str, Path]]:
    """{actor: {emotion: path}} with one image per actor and emotion (closed mouth preferred for NimStim)."""

    index: dict[str, dict[str, Path]] = {}
    root = Path(directory)
    if layout == "folders":
        for emotion_dir in sorted(child for child in root.iterdir() if child.is_dir()):
            emotion = emotion_dir.name.lower()
            if emotion not in EMOTIONS:
                continue
            for file in sorted(emotion_dir.iterdir()):
                if file.suffix.lower() in IMAGE_EXTENSIONS:
                    index.setdefault(folder_actor(file.stem), {})[emotion] = file
        return index
    for file in sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS):
        parsed = parse_face(file, layout, sessions=sessions, angles=angles)
        if parsed is None:
            continue
        emotion, actor, keep = parsed
        if not emotion or not keep:
            continue
        slot = index.setdefault(actor, {})
        if layout == "nimstim":
            mouth = file.stem.upper()[-1]
            previous = slot.get(emotion)
            if previous is None or (mouth == "C" and previous.stem.upper()[-1] != "C"):
                slot[emotion] = file
        else:
            slot.setdefault(emotion, file)
    return index


def build_faces(entry: dict[str, Any], *, image_prompt: str, resolve) -> list[Stimulus]:
    """Build the face stimuli of one configured set.

    entry keys: name, dir, layout (kdef|nimstim|cfd|folders), sessions (KDEF, default [A]),
    angles (KDEF, default [S]), negative_emotions (default sad/fear/anger), include_ambiguous (default false),
    prompt (default stimuli.image_prompt), max_actors (optional).
    """

    layout = str(entry.get("layout", "kdef")).lower()
    sessions = tuple(str(value).upper() for value in entry.get("sessions", ["A"]))
    angles = tuple(str(value).upper() for value in entry.get("angles", ["S"]))
    negative = tuple(str(value).lower() for value in entry.get("negative_emotions", DEFAULT_NEGATIVE))
    include_ambiguous = bool(entry.get("include_ambiguous", False))
    prompt = str(entry.get("prompt", image_prompt))
    name = str(entry["name"])
    directory = Path(resolve(entry["dir"]))
    if not directory.is_dir():
        raise FileNotFoundError(f"faces set {name!r}: directory not found: {directory}")
    index = index_faces(directory, layout, sessions=sessions, angles=angles)
    actors = sorted(index)
    max_actors = entry.get("max_actors")
    if max_actors:
        actors = actors[: int(max_actors)]
    stimuli: list[Stimulus] = []
    for actor in actors:
        for emotion, path in sorted(index[actor].items()):
            condition = condition_of(emotion, negative)
            if condition is None or (condition == "ambiguous" and not include_ambiguous):
                continue
            stimuli.append(
                Stimulus(
                    stimulus_id=f"{name}_{path.stem}",
                    set_name=name,
                    modality="image",
                    condition=condition,
                    subcondition=emotion,
                    actor=actor,
                    path=str(path.resolve()),
                    prompt=prompt,
                )
            )
    if not stimuli:
        raise ValueError(f"faces set {name!r}: no parsable {layout} images below {directory}")
    return stimuli
