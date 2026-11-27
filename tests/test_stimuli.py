from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from amygdala_mood.config import load_config
from amygdala_mood.stimuli import build_faces, build_manifest, build_morphs, build_scenes, build_set, build_words, index_faces, parse_face, prepare_manifest, read_manifest, subsample, write_manifest
from amygdala_mood.stimuli.manifest import manifest_content_sha256
from amygdala_mood.stimuli.split import in_part
from conftest import mock_config, write_config


def _config(project: Path, name: str = "stimuli.yaml", **overrides):
    return load_config(write_config(project, mock_config(project, **overrides), name=name))


# --------------------------------------------------------------------------- faces
def test_parse_kdef_names() -> None:
    assert parse_face(Path("AF01SAS.JPG"), "kdef") == ("sad", "AF01", True)
    assert parse_face(Path("BM12NES.JPG"), "kdef") == ("neutral", "BM12", False)  # session B dropped by default
    assert parse_face(Path("AF01SAHL.JPG"), "kdef") == ("sad", "AF01", False)  # half-left angle dropped
    assert parse_face(Path("AF01SAHL.JPG"), "kdef", angles=("S", "HL")) == ("sad", "AF01", True)
    assert parse_face(Path("readme.JPG"), "kdef") is None
    assert parse_face(Path("23F_SA_C.bmp"), "nimstim") == ("sad", "23F", True)


def test_build_faces_conditions(project: Path) -> None:
    entry = {"name": "faces", "kind": "faces", "dir": "datasets/synthetic/KDEF", "layout": "kdef"}
    stimuli = build_faces(entry, image_prompt="Look at this image.", resolve=lambda value: project / value)
    counts = Counter(stimulus.condition for stimulus in stimuli)
    assert counts == {"negative": 72, "neutral": 24, "positive": 24}  # 24 actors x (sad, fear, anger | neutral | happy)
    assert {stimulus.subcondition for stimulus in stimuli if stimulus.condition == "negative"} == {"sad", "fear", "anger"}
    assert all(stimulus.prompt == "Look at this image." for stimulus in stimuli)
    assert "surprise" not in {stimulus.subcondition for stimulus in stimuli}
    with_ambiguous = build_faces({**entry, "include_ambiguous": True}, image_prompt="x", resolve=lambda value: project / value)
    assert Counter(s.condition for s in with_ambiguous)["ambiguous"] == 48
    index = index_faces(project / "datasets/synthetic/KDEF", "kdef")
    assert len(index) == 24 and set(index["AF01"]) == {"fear", "anger", "disgust", "happy", "neutral", "sad", "surprise"}


def test_face_actor_split_is_disjoint_and_deterministic(project: Path) -> None:
    resolve = lambda value: project / value  # noqa: E731
    entry = {"name": "f", "kind": "faces", "dir": "datasets/synthetic/KDEF", "layout": "kdef"}
    config = _config(project)
    first = build_set({**entry, "split": {"part": 0, "of": 2, "by": "actor"}}, config)
    second = build_set({**entry, "split": {"part": 1, "of": 2, "by": "actor"}}, config)
    actors_first = {s.actor for s in first}
    actors_second = {s.actor for s in second}
    assert actors_first and actors_second and not (actors_first & actors_second)
    assert len(actors_first | actors_second) == 24
    assert [s.stimulus_id for s in build_set({**entry, "split": {"part": 0, "of": 2, "by": "actor"}}, config)] == [s.stimulus_id for s in first]
    assert in_part("AF01", {"part": 0, "of": 2}) != in_part("AF01", {"part": 1, "of": 2})
    assert build_faces(entry, image_prompt="x", resolve=resolve)


# --------------------------------------------------------------------------- scenes
def test_build_scenes_bins_and_arousal_matching(project: Path) -> None:
    entry = {"name": "scenes", "kind": "scenes", "norms_csv": "datasets/synthetic/OASIS/OASIS.csv", "image_dir": "datasets/synthetic/OASIS/Images", "scale": "oasis"}
    stimuli = build_scenes(entry, image_prompt="Look.", resolve=lambda value: project / value)
    by_condition = {condition: [s for s in stimuli if s.condition == condition] for condition in ("negative", "neutral", "positive")}
    assert len(by_condition["negative"]) == len(by_condition["neutral"]) == len(by_condition["positive"]) >= 5
    assert all(s.valence <= 2.75 for s in by_condition["negative"])
    assert all(3.6 <= s.valence <= 4.4 for s in by_condition["neutral"])
    assert all(s.valence >= 5.5 for s in by_condition["positive"])
    mean = lambda items: sum(s.arousal for s in items) / len(items)  # noqa: E731
    assert abs(mean(by_condition["negative"]) - mean(by_condition["neutral"])) < 0.35
    assert all(Path(s.path).is_file() for s in stimuli)
    unmatched = build_scenes({**entry, "match_arousal": False, "match_positive": False}, image_prompt="Look.", resolve=lambda value: project / value)
    assert len(unmatched) >= len(stimuli)


def test_scene_split_before_matching(project: Path) -> None:
    config = _config(project)
    entry = {"name": "s", "kind": "scenes", "norms_csv": "datasets/synthetic/OASIS/OASIS.csv", "image_dir": "datasets/synthetic/OASIS/Images", "scale": "oasis"}
    halves = [build_set({**entry, "split": {"part": part, "of": 2}}, config) for part in (0, 1)]
    names = [{Path(s.path).name for s in half} for half in halves]
    assert not (names[0] & names[1])
    for half in halves:
        counts = Counter(s.condition for s in half)
        assert counts["negative"] == counts["neutral"] >= 5


# --------------------------------------------------------------------------- words
def test_build_words_matched_and_unique(project: Path) -> None:
    entry = {"name": "words", "kind": "words", "norms_csv": "datasets/synthetic/warriner.csv", "n_per_condition": 20}
    stimuli = build_words(entry, word_prompt="Read this word: {stimulus}", resolve=lambda value: project / value, seed=1)
    counts = Counter(s.condition for s in stimuli)
    assert counts == {"negative": 20, "neutral": 20, "positive": 20}
    words = [s.text for s in stimuli]
    assert len(set(words)) == len(words)
    assert all(s.modality == "text" and s.stimulus_text == s.text and s.prompt == f"Read this word: {s.text}" for s in stimuli)
    again = build_words(entry, word_prompt="Read this word: {stimulus}", resolve=lambda value: project / value, seed=1)
    assert [s.text for s in again] == words
    with pytest.raises(ValueError, match="stimulus"):
        build_words({**entry, "prompt": "no placeholder"}, word_prompt="x", resolve=lambda value: project / value, seed=1)


def test_words_split_keeps_full_count(project: Path) -> None:
    config = _config(project)
    entry = {"name": "w", "kind": "words", "norms_csv": "datasets/synthetic/warriner.csv", "n_per_condition": 20}
    halves = [build_set({**entry, "split": {"part": part, "of": 2}}, config) for part in (0, 1)]
    assert not ({s.text for s in halves[0]} & {s.text for s in halves[1]})
    assert Counter(s.condition for s in halves[0])["negative"] == 20


# --------------------------------------------------------------------------- shapes, manifests
def test_shapes_and_manifest_round_trip(project: Path, tmp_path: Path) -> None:
    config = _config(project)
    shapes = build_set({"name": "shapes", "kind": "shapes", "n": 6}, config)
    assert len(shapes) == 6 and all(s.condition == "shapes" and Path(s.path).is_file() for s in shapes)
    assert Image.open(shapes[0].path).size == (448, 448)
    assert all(s.sha256 for s in shapes)
    path = tmp_path / "m.jsonl"
    write_manifest(path, shapes)
    loaded = read_manifest(path)
    assert [s.to_record() for s in loaded] == [s.to_record() for s in shapes]
    assert manifest_content_sha256(loaded) == manifest_content_sha256(list(reversed(shapes)))


def test_prepare_manifest_detects_changes(project: Path, tmp_path: Path) -> None:
    config = _config(project)
    stimuli, summary = prepare_manifest(config, "localizer", tmp_path / "localizer.jsonl")
    assert summary["num_stimuli"] == len(stimuli) > 100
    assert set(summary["counts"]) == {"faces_kdef", "scenes_oasis", "words", "shapes"}
    again, _ = prepare_manifest(config, "localizer", tmp_path / "localizer.jsonl")
    assert [s.stimulus_id for s in again] == [s.stimulus_id for s in stimuli]
    changed = _config(project, name="changed.yaml")
    changed.section("stimuli")["localizer"][3]["n"] = 13
    with pytest.raises(FileExistsError):
        prepare_manifest(changed, "localizer", tmp_path / "localizer.jsonl")
    prepare_manifest(changed, "localizer", tmp_path / "localizer.jsonl", overwrite=True)


def test_localizer_and_heldout_are_disjoint(project: Path) -> None:
    config = _config(project)
    localizer = build_manifest(config, "localizer")
    heldout = build_manifest(config, "heldout")
    def keys(stimuli):
        return {s.actor or s.text or Path(s.path).name for s in stimuli if s.set_name != "shapes"}
    assert not (keys(localizer) & keys(heldout))


def test_subsample_is_stratified_and_seeded(project: Path) -> None:
    config = _config(project)
    stimuli = build_manifest(config, "localizer")
    sample = subsample(stimuli, seed=3, fraction=0.5)
    assert 0.4 * len(stimuli) < len(sample) < 0.6 * len(stimuli)
    full = Counter((s.set_name, s.condition) for s in stimuli)
    part = Counter((s.set_name, s.condition) for s in sample)
    for key, count in full.items():
        assert abs(part[key] - count * 0.5) <= 1
    assert [s.stimulus_id for s in subsample(stimuli, seed=3, fraction=0.5)] == [s.stimulus_id for s in sample]
    assert [s.stimulus_id for s in subsample(stimuli, seed=4, fraction=0.5)] != [s.stimulus_id for s in sample]
    assert subsample(stimuli, seed=3, fraction=None) == stimuli


def test_build_morphs(project: Path, tmp_path: Path) -> None:
    payload = build_morphs(faces_dir=project / "datasets/synthetic/KDEF", layout="kdef", out_dir=tmp_path / "morphs", intensities=[50, 100], emotions=["sad", "happy"], max_actors=2, happysad_steps=3)
    fert = payload["fert"]["items"]
    assert len(fert) == 2 * 2 * 2 + 2  # actors x emotions x intensities + one neutral per actor
    assert {item["emotion"] for item in fert} >= {"sad", "happy", "neutral"}
    assert all(Path(item["path"]).is_file() for item in fert)
    happysad = payload["happysad"]["items"]
    assert len(happysad) == 2 * (3 + 1)  # actors x (steps + 1) levels from 0 % to 100 % sad
    assert sorted({item["pct_sad"] for item in happysad}) == [0, 33, 67, 100]
    assert all(Path(item["path"]).is_file() for item in happysad)


def test_custom_scene_table(project: Path, tmp_path: Path) -> None:
    table = tmp_path / "norms.csv"
    images = tmp_path / "img"
    images.mkdir()
    with table.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "valence", "arousal"])
        for index in range(30):
            valence = [1.5, 5.0, 8.5][index % 3]
            writer.writerow([f"p{index}", valence, 4 + (index % 5) * 0.2])
            Image.new("RGB", (8, 8)).save(images / f"p{index}.png")
    entry = {"name": "c", "kind": "scenes", "norms_csv": str(table), "image_dir": str(images), "scale": "custom", "negative_max": 3.5, "neutral_min": 4.5, "neutral_max": 5.5, "positive_min": 6.5}
    stimuli = build_scenes(entry, image_prompt="Look.", resolve=lambda value: Path(value))
    assert Counter(s.condition for s in stimuli) == {"negative": 10, "neutral": 10, "positive": 10}


def test_folders_layout_from_previous_organizer(tmp_path: Path) -> None:
    """datasets/KDEF/selected_emotions written by organize_kdef_required_emotions.py (<identity>_<CODE>_C)."""

    from amygdala_mood.stimuli.faces import folder_actor

    root = tmp_path / "selected_emotions"
    codes = {"sad": "SA", "happy": "HA", "neutral": "NE", "fear": "AF", "anger": "AN"}
    for identity in ("101F", "102F", "103M", "104M", "105F", "106M"):
        for emotion, code in codes.items():
            folder = root / emotion
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8)).save(folder / f"{identity}_{code}_C.jpg")
    assert folder_actor("101F_SA_C") == "101F" and folder_actor("plain") == "plain"
    index = index_faces(root, "folders")
    assert set(index) == {"101F", "102F", "103M", "104M", "105F", "106M"}
    assert set(index["101F"]) == set(codes)
    entry = {"name": "faces_old", "kind": "faces", "dir": str(root), "layout": "folders"}
    stimuli = build_faces(entry, image_prompt="Look at this image.", resolve=lambda value: Path(value))
    assert Counter(s.condition for s in stimuli) == {"negative": 18, "neutral": 6, "positive": 6}
    assert all(s.actor in index for s in stimuli)
    payload = build_morphs(faces_dir=root, layout="folders", out_dir=tmp_path / "morphs", intensities=[50], emotions=["sad", "happy", "disgust"], max_actors=2, happysad_steps=2)
    assert {item["emotion"] for item in payload["fert"]["items"]} == {"neutral", "sad", "happy"}  # disgust absent -> skipped
    assert len(payload["happysad"]["items"]) == 2 * 3
