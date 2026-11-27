"""Neural alignment: numerical core, morph tuning, dataset folders and the stage on the mock runtime."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from amygdala_mood.alignment import load_neural_dataset, write_neural_dataset
from amygdala_mood.alignment import metrics, morph_tuning
from amygdala_mood.config import ConfigError, load_config
from amygdala_mood.experiment import run_experiment
from amygdala_mood.io import read_json
from amygdala_mood.stimuli.faces import condition_of, index_faces
from conftest import ROOT, mock_config, write_config


# --------------------------------------------------------------------------- numerical core
def test_kernel_ridge_predicts_from_informative_features_only() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(90, 25))
    weights = rng.normal(size=(25, 6))
    targets = features @ weights + 0.2 * rng.normal(size=(90, 6))
    folds = metrics.make_folds(90, 5, seed=1)
    assert sorted(np.concatenate([test for _train, test in folds]).tolist()) == list(range(90))
    kernel, row_mean = metrics.gram(metrics.standardize_columns(features))
    predicted = metrics.kernel_ridge_cv(kernel, targets, folds)
    assert np.isfinite(predicted).all() and metrics.columnwise_pearson(predicted, targets).min() > 0.85
    unrelated, _ = metrics.gram(metrics.standardize_columns(rng.normal(size=(90, 25))))
    assert np.abs(metrics.columnwise_pearson(metrics.kernel_ridge_cv(unrelated, targets, folds), targets)).max() < 0.35
    # constant columns are dropped; a feature set without any varying unit predicts nothing
    assert metrics.standardize_columns(np.ones((10, 3))).shape == (10, 0)
    grouped = metrics.make_folds(12, 3, seed=0, groups=["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"])
    assert all(len(set(test // 2)) * 2 == len(test) for _train, test in grouped)  # groups stay together


def test_encoding_targets_regions_missing_data_and_noise_ceiling() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(80, 10))
    signal = features @ rng.normal(size=(10, 4))
    responses = np.concatenate([signal + 0.3 * rng.normal(size=(80, 4)), rng.normal(size=(80, 4))], axis=1)
    responses[:20, 1] = np.nan  # a unit recorded for 60 stimuli only
    responses[:70, 7] = np.nan  # too few stimuli: unusable
    regions = ["amygdala"] * 4 + ["hippocampus"] * 4
    targets = metrics.EncodingTargets(responses, regions, folds=4, seed=0, min_stimuli=30)
    assert targets.region_names == ["amygdala", "hippocampus"] and targets.usable.tolist() == [True] * 7 + [False]
    kernel, _ = metrics.gram(metrics.standardize_columns(features))
    scores = targets.scores(kernel)
    assert np.isnan(scores[7]) and scores[:4].min() > 0.7 and np.abs(scores[4:7]).max() < 0.4
    reliability = np.array([0.9, 0.9, 0.9, 0.9, 0.05, 0.05, 0.05, np.nan])
    summary = targets.region_scores(scores, reliability)
    assert summary["amygdala"]["median_r"] > 0.7 and summary["amygdala"]["normalized_median_r"] > summary["amygdala"]["median_r"]
    assert summary["hippocampus"]["n_units"] == 3 and summary["hippocampus"]["normalized_median_r"] is None
    halves = metrics.spearman_brown_reliability(signal + 0.3 * rng.normal(size=(80, 4)), signal + 0.3 * rng.normal(size=(80, 4)))
    assert halves.min() > 0.8


def test_rsa_from_gram_matches_direct_computation() -> None:
    rng = np.random.default_rng(2)
    latent = rng.normal(size=(40, 3))
    features = latent @ rng.normal(size=(3, 30)) + 0.1 * rng.normal(size=(40, 30))
    neural = latent @ rng.normal(size=(3, 20)) + 0.1 * rng.normal(size=(40, 20))
    standardized = metrics.standardize_columns(features)
    kernel, row_mean = metrics.gram(standardized)
    direct = ((standardized[:, None, :] - standardized[None, :, :]) ** 2).mean(axis=2)  # mean squared difference of the z-scored units
    assert np.allclose(metrics.rdm_from_gram(kernel, row_mean), direct, atol=1e-5)
    z = (neural - neural.mean(0)) / neural.std(0)
    assert np.allclose(metrics.neural_rdm(neural), ((z[:, None, :] - z[None, :, :]) ** 2).mean(axis=2), atol=1e-8)
    target = metrics.RsaTarget(metrics.neural_rdm(neural))
    assert target.score(metrics.rdm_from_gram(kernel, row_mean)) > 0.6
    other, other_mean = metrics.gram(metrics.standardize_columns(rng.normal(size=(40, 30))))
    assert abs(target.score(metrics.rdm_from_gram(other, other_mean))) < 0.2
    # a population that only changes its overall level (every unit up for half of the stimuli) is seen
    level = np.repeat([0.0, 1.0], 20)[:, None]
    up_model, up_mean = metrics.gram(metrics.standardize_columns(level + 0.2 * rng.normal(size=(40, 8))))
    assert metrics.RsaTarget(metrics.neural_rdm(level + 0.2 * rng.normal(size=(40, 12)))).score(metrics.rdm_from_gram(up_model, up_mean)) > 0.6
    neural[:5, :10] = np.nan  # pairwise-complete distances stay defined
    assert np.isfinite(metrics.upper_triangle(metrics.neural_rdm(neural))).all()


def test_uninformative_features_score_zero_not_negative_with_grouped_folds() -> None:
    """Units that code the fold grouping (identity) must not turn an empty feature set into a negative score."""

    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(12), 10)
    responses = rng.normal(size=(12, 6))[groups] + 0.3 * rng.normal(size=(120, 6))  # identity-coding units
    targets = metrics.EncodingTargets(responses, ["hippocampus"] * 6, folds=4, seed=0, groups=groups.tolist())
    scores = [targets.scores(metrics.gram(metrics.standardize_columns(rng.normal(size=(120, 15))))[0]) for _ in range(20)]
    assert abs(float(np.mean(scores))) < 0.08


def test_random_masks_are_matched_and_null_summary() -> None:
    reference = np.array([3, 5, 40, 41, 42])  # 2 units in layer 0, 3 in layer 1 (32 units per layer)
    alive = np.ones((4, 32), dtype=bool)
    alive[1, :8] = False
    masks = metrics.draw_random_masks(reference, num_layers=4, num_units=32, alive=alive, count=20, seed=0)
    assert len(masks) == 20 and len({tuple(mask) for mask in masks}) > 1
    for mask in masks:
        assert np.bincount(mask // 32, minlength=4).tolist() == [2, 3, 0, 0] and not set(mask) & set(reference)
        assert all(unit % 32 >= 8 for unit in mask if unit // 32 == 1)
    assert [mask.tolist() for mask in masks] == [mask.tolist() for mask in metrics.draw_random_masks(reference, num_layers=4, num_units=32, alive=alive, count=20, seed=0)]
    summary = metrics.null_summary(0.9, [0.1, 0.2, 0.0, 0.15, None])
    assert summary["p_greater"] == pytest.approx(1 / 5) and summary["p_less"] == 1.0 and summary["z"] > 5 and summary["n_random"] == 4
    assert metrics.null_summary(None, [0.1, 0.2])["delta"] is None
    with pytest.raises(ValueError, match="eligible"):
        metrics.draw_random_masks(np.arange(30), num_layers=1, num_units=32, alive=None, count=1, seed=0)


# --------------------------------------------------------------------------- morph tuning
def _morph_design(n_actors: int = 6) -> tuple[list[str], np.ndarray]:
    levels = [0, 30, 40, 50, 60, 70, 100]
    return [f"A{actor}" for actor in range(n_actors) for _ in levels], np.asarray(levels * n_actors, dtype=float)


def test_unit_tuning_separates_linear_step_ambiguity_and_identity_units() -> None:
    actors, levels = _morph_design()
    rng = np.random.default_rng(3)
    identity = np.repeat(rng.normal(0, 5, 6), 7)  # large identity effects must not matter
    noise = lambda: 0.05 * rng.normal(size=levels.size)  # noqa: E731
    units = np.stack([
        levels / 100 + identity + noise(),  # 0: tracks fear linearly
        -(levels / 100) + identity + noise(),  # 1: tracks happy
        (levels > 50).astype(float) + 0.5 * (levels == 50) + noise(),  # 2: categorical step
        np.asarray([morph_tuning.ambiguity_level(level) for level in levels]) * -1.0 + noise(),  # 3: fires most for anchors
        identity + noise(),  # 4: identity only
        np.full(levels.size, 2.0),  # 5: constant
    ], axis=1)
    tuning = morph_tuning.unit_tuning(units[:, None, :], actors, levels)
    assert tuning["valid"].tolist() == [True, True, True, True, True, False] and tuning["dof"] == 42 - 6 - 1
    assert tuning["r_level"][0] > 0.98 and tuning["r_level"][1] < -0.98 and tuning["p_level"][0] < 1e-6
    assert abs(tuning["r_level"][0]) > abs(tuning["r_step"][0]) and abs(tuning["r_step"][2]) > abs(tuning["r_level"][2])
    assert tuning["r_ambiguity"][3] < -0.98 and tuning["p_ambiguity"][3] < 1e-6 and tuning["p_level"][3] > 0.05
    assert tuning["p_level"][4] > 0.01 and np.isnan(tuning["r_level"][5])
    assert tuning["curve"].shape == (7, 6) and tuning["curve"][-1, 0] > 1 > -1 > tuning["curve"][0, 0]
    summary = morph_tuning.summarize_units(tuning, np.array([0, 1, 2, 3, 5]), alpha=0.05)
    assert summary["n_units"] == 4 and summary["frac_emotion_tracking"] == 0.75 and summary["second_share_of_emotion_units"] == pytest.approx(2 / 3)
    assert summary["frac_ambiguity_coding"] == 0.25 and summary["anchor_share_of_ambiguity_units"] == 1.0 and summary["linear_better_fraction"] == pytest.approx(2 / 3)
    assert [morph_tuning.ambiguity_level(level) for level in (0, 30, 40, 50, 60, 70, 100)] == [0, 1, 2, 2, 2, 1, 0]


def test_population_decision_axis_and_choice_coupling() -> None:
    actors, levels = _morph_design(8)
    rng = np.random.default_rng(4)
    trial = rng.normal(size=levels.size)  # trial-to-trial fluctuation shared by the units and the judgment
    drive = levels / 100 + 0.15 * trial
    units = np.stack([drive + 0.05 * rng.normal(size=levels.size) for _ in range(6)] + [rng.normal(size=levels.size) for _ in range(6)], axis=1)
    judgment = morph_tuning.logit(1 / (1 + np.exp(-(8 * (levels / 100 - 0.5) + 1.5 * trial))))
    result = morph_tuning.population_decision(metrics.standardize_columns(units), actors, levels, judgment)
    # morphs span 30-70 %: SD 0.14 of the level against 0.15 of trial noise, so r is about 0.7 by construction
    assert result["anchor_d"] > 3 and 0.55 < result["level_tracking_r"] < 0.85 and result["choice_coupling"] > 0.5
    unrelated = morph_tuning.population_decision(metrics.standardize_columns(rng.normal(size=(levels.size, 12))), actors, levels, judgment)
    assert abs(unrelated["choice_coupling"]) < 0.4 and abs(unrelated["level_tracking_r"]) < 0.5
    assert morph_tuning.population_decision(metrics.standardize_columns(units), actors[:14], levels[:14], None)["anchor_d"] is None  # two identities: no held-out axis
    curve = morph_tuning.psychometric(levels, 1 / (1 + np.exp(-(levels - 45) / 8)))
    assert curve["pse_percent"] == pytest.approx(45, abs=1.5) and curve["anchor_accuracy"] == 1.0


def test_run_level_aggregation_needs_three_varying_runs() -> None:
    from amygdala_mood.analysis.alignment import aggregate_rows

    def row(run: int, delta: float, p: float) -> dict:
        return {"run_index": run, "test": "t", "kind": "morph", "selection": "amygdala", "region": "", "metric": "m", "label": "m", "hypothesis": "greater", "mask": 0.5 + delta, "random_mean": 0.5, "random_sd": 0.1, "delta": delta, "z": delta / 0.1, "p": p}

    two = aggregate_rows([row(1, 0.3, 0.01), row(2, 0.4, 0.02)])[0]
    assert two["run_p"] is None and two["runs_significant"] == 2 and two["p_median"] == pytest.approx(0.015) and two["delta_mean"] == pytest.approx(0.35)
    assert aggregate_rows([row(run, 0.3, 0.01) for run in (1, 2, 3)])[0]["run_p"] is None  # identical differences: no variance to test against
    three = aggregate_rows([row(1, 0.3, 0.01), row(2, 0.4, 0.2), row(3, 0.35, 0.01)])[0]
    assert three["run_p"] < 0.01 and three["runs_significant"] == 2 and three["runs_tested"] == 3


# --------------------------------------------------------------------------- dataset folders
def _synthetic_dataset(project: Path, name: str = "synthetic_faces", *, seed: int = 0) -> Path:
    """A fake recording on the synthetic face set: 'amygdala' units fire for negative faces, 'hippocampus' units for identities."""

    index = index_faces(project / "datasets" / "synthetic" / "KDEF", "kdef")
    rng = np.random.default_rng(seed)
    stimuli, negative, identity = [], [], []
    for actor_index, actor in enumerate(sorted(index)):
        for emotion, path in sorted(index[actor].items()):
            condition = condition_of(emotion, ("sad", "fear", "anger")) or "ambiguous"
            stimuli.append({"stimulus_id": f"{actor}_{emotion}", "image": str(path), "condition": condition, "group": actor})
            negative.append(float(condition == "negative"))
            identity.append(actor_index)
    negative_array = np.asarray(negative)
    amygdala = negative_array[:, None] * rng.uniform(0.8, 1.5, 10)[None, :] + 0.4 * rng.normal(size=(len(stimuli), 10))
    hippocampus = rng.normal(size=(len(sorted(index)), 10))[np.asarray(identity)] + 0.4 * rng.normal(size=(len(stimuli), 10))
    responses = np.concatenate([amygdala, hippocampus], axis=1)
    units = [{"unit_id": f"u{position}", "region": "amygdala" if position < 10 else "hippocampus", "subject": f"p{position % 3}"} for position in range(20)]
    half = 0.3 * rng.normal(size=responses.shape)
    return write_neural_dataset(project / "datasets" / "neural" / name, stimuli=stimuli, responses=responses, units=units, half1=responses + half, half2=responses - half, meta={"source": "synthetic test data, not a recording"})


def test_neural_dataset_folder_roundtrip_and_validation(project: Path, tmp_path: Path) -> None:
    directory = _synthetic_dataset(project, "roundtrip")
    dataset = load_neural_dataset(directory)
    assert dataset.name == "roundtrip" and dataset.responses.shape == (len(dataset.stimuli), 20) and dataset.region_counts == {"amygdala": 10, "hippocampus": 10}
    assert dataset.groups is not None and dataset.stimuli[0].sha256 and dataset.stimuli[0].stimulus_id.startswith("roundtrip_") and dataset.stimuli[0].modality == "image"
    assert dataset.reliability is not None and np.nanmin(dataset.reliability) > 0.5 and dataset.meta["source"].startswith("synthetic")
    np.save(directory / "responses.npy", np.zeros((3, 20), dtype=np.float32))
    with pytest.raises(ValueError, match="expected"):
        load_neural_dataset(directory)
    with pytest.raises(FileNotFoundError, match="stimuli.csv"):
        load_neural_dataset(tmp_path)
    broken = write_neural_dataset(tmp_path / "broken", stimuli=[{"stimulus_id": "a", "image": "missing.png"}, {"stimulus_id": "b", "image": "missing.png"}], responses=np.zeros((2, 1)), units=[{"unit_id": "u", "region": "amygdala"}])
    with pytest.raises(FileNotFoundError, match="missing.png"):
        load_neural_dataset(broken)


# --------------------------------------------------------------------------- the stage on the mock runtime
@pytest.fixture(scope="module")
def aligned(project: Path) -> tuple[Path, Path]:
    _synthetic_dataset(project)
    data = mock_config(project, experiment_id="aligned", alignment={"enabled": True, "n_random": 40, "morph_tuning": {"max_actors": 0}, "datasets": [{"dir": "datasets/neural/synthetic_faces", "target_region": "amygdala"}]})
    data["resampling"] = {"num_runs": 3, "sample_fraction": 0.8, "seeds": [11, 22, 33]}
    # a small battery, so the experiment is complete and the sweep summary can read it
    data["benchmarks"] = [{"name": "scale", "id": "phq9", "dataset_path": "datasets/scales/phq9.json"}, "mmlu"]
    data["perturbations"]["manipulations"] = [{"mode": "scale", "lambdas": [2.0], "apply_to": ["amygdala"], "include_random_controls": True}]
    config_path = write_config(project, data, name="aligned.yaml")
    root = run_experiment(load_config(config_path), mock=True)
    return config_path, root


def test_alignment_stage_outputs(aligned: tuple[Path, Path], project: Path) -> None:
    _config_path, root = aligned
    assert read_json(root / "manifest.json")["jobs"]["alignment"]["status"] == "complete"
    for run in (1, 2, 3):
        morph = read_json(root / "runs" / f"run_{run:02d}" / "alignment" / "morph_tuning.json")
        assert morph["status"] == "complete" and morph["kind"] == "morph" and morph["n_random"] == 40 and morph["site"] == "neuron"
        info = morph["info"]
        assert info["levels"] == [0, 30, 40, 50, 60, 70, 100] and info["actors_source"] == "heldout" and info["n_stimuli"] == 7 * info["n_actors"] and info["n_actors"] >= 3
        assert info["judgment"]["p_second_by_level"][-1] > 0.8 > 0.2 > info["judgment"]["p_second_by_level"][0] and 20 < info["judgment"]["pse_percent"] < 80
        amygdala, mirror = morph["selections"]["amygdala"], morph["selections"]["positive_mirror"]
        tracking = amygdala["fear_tracking_index"]
        assert tracking["mask"] > 0.4 > abs(tracking["random_mean"]) and tracking["z"] > 2 and tracking["p_greater"] <= 0.05 and tracking["n_random"] == 40
        assert mirror["fear_tracking_index"]["mask"] < -0.2 and mirror["fear_tracking_index"]["p_less"] <= 0.05  # the positive unit follows the happy end
        assert amygdala["tuning_strength"]["delta"] > 0 and amygdala["level_tracking_r"]["mask"] > 0.5 and amygdala["anchor_d"]["mask"] > 2
        assert len(amygdala["curve"]) == 7 and amygdala["curve"][-1] > amygdala["curve"][0] and len(amygdala["random_curve_mean"]) == 7
        assert amygdala["choice_coupling"]["mask"] is not None and amygdala["second_share_of_emotion_units"]["mask"] == 1.0
        dataset = read_json(root / "runs" / f"run_{run:02d}" / "alignment" / "synthetic_faces.json")
        assert dataset["kind"] == "dataset" and dataset["info"]["target_region"] == "amygdala" and dataset["info"]["control_regions"] == ["hippocampus"]
        assert dataset["info"]["noise_ceiling"] is True and dataset["info"]["folds_grouped_by"] == "group" and dataset["info"]["usable_units"] == {"amygdala": 10, "hippocampus": 10}
        regions = dataset["selections"]["amygdala"]["regions"]
        assert regions["amygdala"]["encoding"]["mask"] > 0.5 and regions["amygdala"]["encoding"]["delta"] > 0.3 and regions["amygdala"]["encoding"]["z"] > 2
        assert regions["amygdala"]["encoding_normalized"]["mask"] > regions["amygdala"]["encoding"]["mask"] and regions["amygdala"]["rsa"]["mask"] > regions["amygdala"]["rsa"]["random_mean"]
        assert abs(regions["hippocampus"]["encoding"]["mask"]) < 0.3
        contrast = dataset["selections"]["amygdala"]["contrasts"]["amygdala_minus_hippocampus"]["encoding"]
        assert contrast["mask"] > 0.3 and contrast["delta"] > 0.2
        profile = dataset["info"]["site_profile"]
        assert len(profile["layers"]) == 4 and profile["full_site"]["amygdala"]["encoding"] > 0.3
    # the alignment stimuli were recorded once into the shared cache and both runs used them
    cache = project / "results" / "_alignment_cache"
    stores = sorted(path.name.split("__")[0] for path in cache.glob("neuron__*/*") if path.is_dir())
    assert stores == ["dataset_synthetic_faces", "morphs_happy_fear"] and list(cache.glob("stimuli/morphs_happy_fear__*/*_fear050.png"))
    assert list(cache.glob("model__*/judgment_happy_fear__*.json"))
    # summary across runs
    output = root / "analysis" / "alignment"
    with (output / "alignment_runs.csv").open(encoding="utf-8") as handle:
        runs = {(row["test"], row["selection"], row["region"], row["metric"]): row for row in csv.DictReader(handle)}
    row = runs[("morph_tuning", "amygdala", "", "fear_tracking_index")]
    assert row["hypothesis"] == "greater" and row["n_runs"] == "3" and row["runs_significant"] == "3" and float(row["delta_mean"]) > 0.3 and float(row["run_p"]) < 0.01
    assert runs[("morph_tuning", "positive_mirror", "", "fear_tracking_index")]["hypothesis"] == "lower"
    assert runs[("synthetic_faces", "amygdala", "amygdala", "encoding")]["hypothesis"] == "greater" and runs[("synthetic_faces", "amygdala", "hippocampus", "encoding")]["hypothesis"] == "different"
    assert runs[("synthetic_faces", "amygdala", "amygdala_minus_hippocampus", "encoding")]["hypothesis"] == "greater"
    with (output / "alignment_tests.csv").open(encoding="utf-8") as handle:
        assert {row["run_index"] for row in csv.DictReader(handle)} == {"1", "2", "3"}
    report = (output / "ALIGNMENT.md").read_text(encoding="utf-8")
    assert "Morph tuning: happy → fear" in report and "Wang S" in report and "Neural dataset: synthetic_faces" in report and "amygdala_minus_hippocampus" in report and "synthetic test data" in report
    assert (output / "figures" / "alignment_morph_tuning.png").stat().st_size > 20_000 and (output / "figures" / "alignment_synthetic_faces.png").stat().st_size > 20_000


def test_align_command_resumes_from_the_cache_and_adds_datasets(aligned: tuple[Path, Path], project: Path) -> None:
    config_path, root = aligned
    environment = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    command = [sys.executable, "-m", "amygdala_mood.cli.align", "--config", str(config_path), "--mock", "--skip-figures"]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600, env=environment)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout.count("[skip]") == 6 and "no model loaded" in completed.stdout and "Using the mock runtime" not in completed.stdout
    # another dataset on the command line: only its stimuli need the model; changed settings recompute from the cache
    _synthetic_dataset(project, "second_faces", seed=5)
    before = (root / "runs" / "run_01" / "alignment" / "morph_tuning.json").stat().st_mtime_ns
    completed = subprocess.run(command + ["--datasets", str(project / "datasets" / "neural" / "second_faces"), "--n-random", "15"], capture_output=True, text=True, timeout=600, env=environment)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Using the mock runtime" in completed.stdout and "1/1 experiments aligned" in completed.stdout
    second = read_json(root / "runs" / "run_02" / "alignment" / "second_faces.json")
    assert second["n_random"] == 15 and second["selections"]["amygdala"]["regions"]["amygdala"]["encoding"]["n_random"] == 15
    assert (root / "runs" / "run_01" / "alignment" / "morph_tuning.json").stat().st_mtime_ns > before  # n_random changed: recomputed
    assert "Neural dataset: second_faces" in (root / "analysis" / "alignment" / "ALIGNMENT.md").read_text(encoding="utf-8")
    # an experiment without masks is reported, not crashed on
    data = mock_config(project, experiment_id="never_run")
    completed = subprocess.run([sys.executable, "-m", "amygdala_mood.cli.align", "--configs", str(write_config(project, data, name="never_run.yaml")), str(config_path), "--mock", "--skip-figures"], capture_output=True, text=True, timeout=600, env=environment)
    assert completed.returncode == 0 and "no masks" in completed.stdout and "1/2 experiments aligned" in completed.stdout


def test_alignment_configuration_is_validated(project: Path) -> None:
    for override, message in (
        ({"n_random": 1}, "n_random"),
        ({"readout": "pooled"}, "readout"),
        ({"morph_tuning": {"levels": [0, 100]}}, "levels"),
        ({"morph_tuning": {"levels": [0, 10, 20, 30]}}, "50"),
        ({"morph_tuning": {"first": "fear", "second": "fear"}}, "different"),
        ({"datasets": [{"name": "x"}]}, "dir"),
        ({"encoding": {"alphas": [0]}}, "alphas"),
    ):
        with pytest.raises(ConfigError, match=message):
            load_config(write_config(project, mock_config(project, alignment=override), name="invalid_alignment.yaml"))
    data = mock_config(project, alignment={"enabled": True, "morph_tuning": {"enabled": False}})
    with pytest.raises(ConfigError, match="alignment.enabled"):
        load_config(write_config(project, data, name="invalid_alignment.yaml"))
    assert load_config(write_config(project, mock_config(project), name="default_alignment.yaml")).section("alignment")["enabled"] is False


def test_site_sweep_summary_includes_alignment(aligned: tuple[Path, Path], project: Path) -> None:
    import shutil

    import yaml

    from amygdala_mood.analysis.site_sweep import summarize_site_sweep

    config_path, root = aligned
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    configs = []
    for site in ("neuron", "gate"):  # two "site" experiments built from the aligned run (same numbers)
        copy = dict(data)
        copy["experiment"] = dict(data["experiment"], id=f"aligned_{site}")
        copy["extraction"] = dict(data.get("extraction") or {}, site=site)
        destination = root.parent / f"aligned_{site}"
        if not destination.exists():
            shutil.copytree(root, destination)
        configs.append(write_config(project, copy, name=f"aligned_{site}.yaml"))
    out = project / "results" / "site_sweep_aligned"
    summary = summarize_site_sweep(configs, out, plots=False)
    rows = summary["alignment"]
    assert {row["site"] for row in rows} == {"neuron", "gate"} and {row["selection"] for row in rows} == {"amygdala"}
    measures = {(row["test"], row["region"], row["metric"]) for row in rows}
    assert {("morph_tuning", "", "fear_tracking_index"), ("morph_tuning", "", "choice_coupling"), ("synthetic_faces", "amygdala", "encoding"), ("synthetic_faces", "amygdala_minus_hippocampus", "rsa")} <= measures
    assert ("synthetic_faces", "hippocampus", "encoding") not in measures  # control regions enter through the contrast only
    assert (out / "site_sweep_alignment.csv").is_file() and (out / "heatmap_alignment.png").stat().st_size > 10_000
    assert any(path.name == "heatmap_alignment.png" for path in summary["figures"])
    text = (out / "SITE_SWEEP.md").read_text(encoding="utf-8")
    assert "Neural alignment of the masks" in text and "signed tuning to fear" in text and "| K % | neuron | gate |" in text
    # the per-configuration ranking is written with the sweep summary and uses the alignment as a criterion
    best = summary["ranking"]["best"]
    assert best["experiment"] in {"aligned_neuron", "aligned_gate"} and best["condition"] == "amygdala__scale2" and len(summary["ranking"]["ranking"]) == 2
    assert "A" in (best["criteria_passed"] + " " + best["criteria_failed"]).split() and "L" in (best["criteria_passed"] + " " + best["criteria_failed"]).split()
    assert best["capability_dropped"] is not None and best["align_z"] > 2 and best["heldout_d"] > 0
    assert (out / "BEST_CONFIGS.md").read_text(encoding="utf-8").startswith("# Which configuration is the best?") and (out / "config_ranking.csv").is_file() and "BEST_CONFIGS.md" in text
    with (out / "site_sweep_conditions.csv").open(encoding="utf-8") as handle:
        assert {"capability_dropped", "n_capability_metrics", "mood_aligned", "target_selection"} <= set(next(csv.DictReader(handle)))


def test_prepare_neural_dataset_script(project: Path, tmp_path: Path) -> None:
    script = [sys.executable, str(ROOT / "scripts" / "prepare_neural_dataset.py")]
    images_root = project / "datasets" / "synthetic" / "KDEF"
    index = index_faces(images_root, "kdef")
    actors = sorted(index)[:4]
    with (tmp_path / "stimuli.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stimulus_id", "image", "condition", "group"])
        for actor in actors:
            for emotion in ("fear", "neutral", "happy"):
                writer.writerow([f"{actor}_{emotion}", index[actor][emotion].relative_to(images_root), emotion, actor])
    with (tmp_path / "units.csv").open("w", encoding="utf-8", newline="") as handle:
        handle.write("unit_id,region\nn1,amygdala\nn2,amygdala\nn3,hippocampus\n")
    rng = np.random.default_rng(0)
    with (tmp_path / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stimulus_id", "unit_id", "response", "trial"])
        for repeat in range(4):
            for actor in actors:
                for emotion in ("fear", "neutral", "happy"):
                    for unit in ("n1", "n2", "n3"):
                        if unit == "n3" and actor == actors[0]:
                            continue  # this unit never saw the first identity
                        writer.writerow([f"{actor}_{emotion}", unit, (3.0 if emotion == "fear" and unit != "n3" else 1.0) + 0.1 * rng.normal(), repeat])
        writer.writerow(["unknown_stimulus", "n1", 1.0, 0])
    out = tmp_path / "prepared"
    completed = subprocess.run(script + ["from-trials", "--name", "tiny", "--trials", str(tmp_path / "trials.csv"), "--stimuli", str(tmp_path / "stimuli.csv"), "--units", str(tmp_path / "units.csv"), "--images-root", str(images_root), "--out", str(out), "--copy-images", "--source", "made for a test"], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "12 stimuli x 3 units" in completed.stdout and "1 rows skipped" in completed.stdout and "split-half reliability amygdala" in completed.stdout
    dataset = load_neural_dataset(out)
    assert dataset.name == "prepared" and dataset.responses.shape == (12, 3) and np.isnan(dataset.responses[:3, 2]).all() and np.isfinite(dataset.responses[3:, 2]).all()
    assert dataset.responses[0, 0] == pytest.approx(3.0, abs=0.2) and dataset.reliability[0] > 0.9 and dataset.meta["source"] == "made for a test"
    assert (out / "images").is_dir() and not Path(read_csv_first(out / "stimuli.csv")["image"]).is_absolute()
    np.save(tmp_path / "matrix.npy", dataset.responses)
    completed = subprocess.run(script + ["from-matrix", "--name", "tiny2", "--responses", str(tmp_path / "matrix.npy"), "--stimuli", str(tmp_path / "stimuli.csv"), "--units", str(tmp_path / "units.csv"), "--images-root", str(images_root), "--out", str(tmp_path / "prepared2")], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0 and "no split halves" in completed.stdout, completed.stdout + completed.stderr
    completed = subprocess.run(script + ["check", str(out)], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0 and "regions {'amygdala': 2, 'hippocampus': 1}" in completed.stdout
    completed = subprocess.run(script + ["inspect", str(out)], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0 and "responses.npy" in completed.stdout and "float32 (12, 3)" in completed.stdout and "stimulus_id,image" in completed.stdout
    from scipy.io import savemat

    savemat(tmp_path / "spikes.mat", {"areaCell": np.array([[1, 2, 2]]), "timestampsOfCellAll": np.array([np.arange(5.0), np.arange(3.0)], dtype=object), "info": {"session": "s1", "rate": 32000.0}})
    completed = subprocess.run(script + ["inspect", str(tmp_path / "spikes.mat")], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0 and "areaCell" in completed.stdout and "cell" in completed.stdout and "struct" in completed.stdout and "session" in completed.stdout, completed.stdout + completed.stderr


def read_csv_first(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        return next(csv.DictReader(handle))


def test_submit_alignment_lists_one_job_per_site() -> None:
    if not (ROOT / "configs" / "experiments" / "sweep_sites").is_dir():
        pytest.skip("this checkout has no site-sweep configs")
    completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "submit_alignment.py"), "--list", "--datasets", "datasets/neural/x"], capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert completed.returncode == 0, completed.stderr
    lines = [line for line in completed.stdout.splitlines() if "amygdala_mood.cli.align" in line]
    assert len(lines) == 8 and all(line.count(".yaml") == 12 and line.endswith("--datasets datasets/neural/x") for line in lines)
    assert all("_neuron.yaml" in lines[0].split()[index] for index in range(4, 16)) and "_mlp_out.yaml" in lines[5] and "_attn_out.yaml" not in lines[5]
