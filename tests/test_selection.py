from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amygdala_mood.modeling.mock import PLANTED, MockRuntime
from amygdala_mood.selection import ActivationStore, extract_activations, generalization_matrix, load_mask, prepare_random_masks, run_selection, validate_mask
from amygdala_mood.selection.localizer import load_condition_means
from amygdala_mood.selection.mask_io import flat_indices, units_by_layer
from amygdala_mood.stimuli.manifest import Stimulus


def _text_stimuli(set_name: str, *, n: int = 12, confounded: bool, seed: int = 0) -> list[Stimulus]:
    """Word stimuli whose arousal either differs between conditions (confounded) or is matched."""

    rng = np.random.default_rng(seed)
    stimuli: list[Stimulus] = []
    for condition in ("negative", "neutral", "positive"):
        for index in range(n):
            if confounded:  # partially confounded, as in unmatched scene norms
                arousal = {"negative": 5.6, "neutral": 4.0, "positive": 4.8}[condition] + rng.normal(0, 0.9)
            else:
                arousal = 4.5 + rng.normal(0, 0.3)
            word = f"{set_name}_{condition}_{index}"
            stimuli.append(Stimulus(stimulus_id=word, set_name=set_name, modality="text", condition=condition, prompt=f"Read this word: {word}", text=word, stimulus_text=word, valence={"negative": 2.0, "neutral": 5.0, "positive": 8.0}[condition], arousal=float(arousal)))
    return stimuli


def _store(tmp_path: Path, stimuli: list[Stimulus], *, seed: int = 0) -> ActivationStore:
    runtime = MockRuntime(seed=seed)
    return extract_activations(runtime, stimuli, tmp_path / "activations", site="neuron", readouts=["img", "last", "stim"], log_every=1000)


def _units(mask: dict) -> set[tuple[int, int]]:
    return {(int(unit["layer"]), int(unit["unit"])) for unit in mask["units"]}


def test_extraction_store_round_trip(tmp_path: Path) -> None:
    stimuli = _text_stimuli("words", confounded=False)
    store = _store(tmp_path, stimuli)
    assert store.num_layers == 4 and store.num_units == 32
    assert store.set_names == ["words"]
    assert len(store.indices("words", label="negative")) == 12
    values, records = store.responses("words", label="neutral")
    assert values.shape == (12, 4, 32) and all(record["condition"] == "neutral" for record in records)
    # reopening without recomputation
    runtime = MockRuntime(seed=0)
    again = extract_activations(runtime, stimuli, tmp_path / "activations", site="neuron", readouts=["img", "last", "stim"])
    assert runtime.forward_calls == 0 and again.complete
    # a different stimulus list is rejected unless overwritten
    with pytest.raises(FileExistsError):
        extract_activations(MockRuntime(seed=0), stimuli[:-1], tmp_path / "activations", site="neuron", readouts=["img", "last", "stim"])
    sub = store.restricted_to({s.stimulus_id for s in stimuli[:20]})
    assert len(sub.active_records) == 20 and sub.set_names == ["words"]


def test_localizer_recovers_planted_units_and_arousal_control(tmp_path: Path) -> None:
    stimuli = _text_stimuli("words", confounded=True)
    store = _store(tmp_path, stimuli)
    base = {"name": "amygdala", "sets": ["words"], "condition_a": "negative", "condition_b": "neutral", "combine": "stouffer", "rule": {"method": "topk_pct", "value": 3.0}}
    uncontrolled = run_selection(store, {**base, "control_arousal": False}, out_dir=tmp_path / "uncontrolled", seed=0, site="neuron")
    controlled = run_selection(store, {**base, "control_arousal": True}, out_dir=tmp_path / "controlled", seed=0, site="neuron")
    arousal_unit = PLANTED["arousal"]
    assert arousal_unit in _units(uncontrolled)  # the confound is selected without the covariate
    assert arousal_unit not in _units(controlled)  # ... and dropped with it
    assert {PLANTED["negative_scene_word"], PLANTED["negative_multimodal"]} <= _units(controlled)
    assert PLANTED["positive"] not in _units(controlled)
    assert controlled["metadata"]["arousal_controlled_sets"] == ["words"]
    assert (tmp_path / "controlled" / "mask.json").is_file() and (tmp_path / "controlled" / "unit_stats.npz").is_file()
    means = load_condition_means(tmp_path / "controlled")
    assert set(means) >= {"negative", "neutral", "positive", "a__negative", "b__neutral"}
    assert means["negative"].shape == (4, 32)
    assert means["negative"][PLANTED["negative_scene_word"]] > means["neutral"][PLANTED["negative_scene_word"]] + 1.0


def test_positive_mirror_and_combine_rules(tmp_path: Path) -> None:
    stimuli = _text_stimuli("words", confounded=False) + _text_stimuli("other", confounded=False, seed=5)
    store = _store(tmp_path, stimuli)
    mirror = run_selection(store, {"name": "positive_mirror", "sets": ["words", "other"], "condition_a": "positive", "condition_b": "neutral", "combine": "stouffer", "rule": {"method": "topk_pct", "value": 1.0}}, out_dir=tmp_path / "mirror", seed=0, site="neuron")
    assert _units(mirror) == {PLANTED["positive"]}
    intersection = run_selection(store, {"name": "multimodal", "sets": ["words", "other"], "condition_a": "negative", "condition_b": "neutral", "combine": "intersection", "rule": {"method": "topk_pct", "value": 2.0}}, out_dir=tmp_path / "intersection", seed=0, site="neuron")
    top_two = {(unit["layer"], unit["unit"]) for unit in intersection["units"] if unit["rank"] <= 2}
    assert top_two == {PLANTED["negative_scene_word"], PLANTED["negative_multimodal"]}
    sigma = run_selection(store, {"name": "sigma", "sets": ["words"], "combine": "stouffer", "rule": {"method": "sigma", "value": 3.0}}, out_dir=tmp_path / "sigma", seed=0, site="neuron")
    assert {PLANTED["negative_scene_word"], PLANTED["negative_multimodal"]} <= _units(sigma)
    fdr = run_selection(store, {"name": "fdr", "sets": ["words"], "combine": "stouffer", "rule": {"method": "fdr", "value": 0.01}}, out_dir=tmp_path / "fdr", seed=0, site="neuron")
    assert {PLANTED["negative_scene_word"], PLANTED["negative_multimodal"]} <= _units(fdr)
    assert PLANTED["positive"] not in _units(fdr)
    restricted = run_selection(store, {"name": "layer1", "sets": ["words"], "layers": [1], "rule": {"method": "topk_pct", "value": 5.0}}, out_dir=tmp_path / "layer1", seed=0, site="neuron")
    assert {unit["layer"] for unit in restricted["units"]} == {1}


def test_random_masks_are_matched_and_disjoint(tmp_path: Path) -> None:
    stimuli = _text_stimuli("words", confounded=False)
    store = _store(tmp_path, stimuli)
    mask = run_selection(store, {"name": "amygdala", "sets": ["words"], "rule": {"method": "topk_pct", "value": 3.0}}, out_dir=tmp_path / "sel", seed=0, site="neuron")
    alive = np.load(tmp_path / "sel" / "unit_stats.npz")["alive"]
    paths = prepare_random_masks(tmp_path / "sel", count=3, match_layers=True, seed_offset=100, alive=alive)
    assert len(paths) == 3
    reference_layers = sorted(unit["layer"] for unit in mask["units"])
    for path in paths:
        random_mask = load_mask(path)
        assert random_mask["kind"] == "random_control"
        assert sorted(unit["layer"] for unit in random_mask["units"]) == reference_layers  # layer-matched
        assert not (_units(random_mask) & _units(mask))  # disjoint from the reference
        assert random_mask["metadata"]["reference_mask"] == "amygdala"
    assert len({tuple(sorted(_units(load_mask(p)))) for p in paths}) == 3  # different draws
    assert prepare_random_masks(tmp_path / "sel", count=3, match_layers=True, seed_offset=100, alive=alive) == paths  # resumable
    by_layer = units_by_layer(mask)
    assert sum(len(units) for units in by_layer.values()) == mask["num_selected"]
    assert flat_indices(mask, store.num_units).size == mask["num_selected"]


def test_validation_and_generalisation(tmp_path: Path) -> None:
    localizer = _text_stimuli("words", confounded=False)
    heldout = _text_stimuli("words_heldout", confounded=False, seed=9)
    store = _store(tmp_path / "loc", localizer)
    heldout_store = _store(tmp_path / "held", heldout)
    mask = run_selection(store, {"name": "amygdala", "sets": ["words"], "rule": {"method": "topk_pct", "value": 2.0}}, out_dir=tmp_path / "sel", seed=0, site="neuron")
    mirror = run_selection(store, {"name": "positive_mirror", "sets": ["words"], "condition_a": "positive", "rule": {"method": "topk_pct", "value": 1.0}}, out_dir=tmp_path / "mirror", seed=0, site="neuron")
    alive = np.load(tmp_path / "sel" / "unit_stats.npz")["alive"]
    randoms = [load_mask(p) for p in prepare_random_masks(tmp_path / "sel", count=4, match_layers=True, seed_offset=7, alive=alive)]
    report = validate_mask(heldout_store, mask, random_masks=randoms, other_masks={"positive_mirror": mirror})
    entry = report["sets"]["words_heldout"]
    assert entry["selectivity_index"] > 0.8
    assert entry["beats_random"] is True
    assert entry["selected"]["negative"] > entry["selected"]["neutral"]
    assert report["overlap_with_other_masks"]["positive_mirror"]["overlap"] == 0
    assert sum(report["layer_distribution"]) == mask["num_selected"]
    rows = generalization_matrix(store, heldout_store, topk_pct=2.0, n_random=5, seed=0)
    assert len(rows) == 1
    assert rows[0]["selected_on"] == "words" and rows[0]["tested_on"] == "words_heldout"
    assert rows[0]["d_selected"] > rows[0]["d_random_mean"] and rows[0]["beats_random"]
