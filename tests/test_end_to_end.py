"""Whole pipeline on the mock runtime: stimuli -> activations -> localization -> validation ->
calibration -> battery -> analysis -> figures, then resume and tamper checks."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest

from amygdala_mood.analysis.plots import make_figures
from amygdala_mood.config import load_config
from amygdala_mood.experiment import run_experiment
from amygdala_mood.io import read_json, write_json
from amygdala_mood.modeling.mock import PLANTED
from amygdala_mood.selection import load_mask
from conftest import mock_config, write_config


def _small(project: Path, experiment_id: str, **overrides) -> dict:
    data = mock_config(project, experiment_id=experiment_id, **overrides)
    data["benchmarks"] = [
        "fert",
        "astd",
        {"name": "scale", "id": "phq9", "dataset_path": "datasets/scales/phq9.json"},
        {"name": "scale", "id": "panas", "dataset_path": "datasets/scales/panas.json"},
        "sst",
        {"name": "prob_eefrt"},
        "mmlu",
        {"name": "face_controls", "n_identity": 3, "n_emotion": 3, "n_shapes": 3},
    ]
    data["battery"]["limit"] = 3
    return data


@pytest.fixture(scope="module")
def finished(project: Path) -> tuple[Path, Path]:
    config_path = write_config(project, _small(project, "e2e"), name="e2e.yaml")
    root = run_experiment(load_config(config_path), mock=True)
    return config_path, root


def test_localization_outputs(finished: tuple[Path, Path]) -> None:
    _, root = finished
    mask = load_mask(root / "runs" / "run_01" / "selection" / "amygdala" / "mask.json")
    units = {(unit["layer"], unit["unit"]) for unit in mask["units"]}
    assert units == {PLANTED["negative_faces"], PLANTED["negative_scene_word"], PLANTED["negative_multimodal"]}
    assert mask["metadata"]["arousal_controlled_sets"] == ["scenes_oasis", "words"]
    mirror = load_mask(root / "runs" / "run_01" / "selection" / "positive_mirror" / "mask.json")
    assert PLANTED["positive"] in {(unit["layer"], unit["unit"]) for unit in mirror["units"]}
    validation = read_json(root / "runs" / "run_01" / "selection" / "amygdala" / "validation.json")
    for set_name, entry in validation["sets"].items():
        assert entry["effect_size_d"] > 1.0, set_name
        assert entry["beats_random"] is True, set_name
    assert validation["overlap_with_other_masks"]["positive_mirror"]["overlap"] == 0
    matrix = read_json(root / "runs" / "run_01" / "selection" / "generalization_matrix.json")["rows"]
    assert len(matrix) == 9 and all(row["d_selected"] > row["d_random_mean"] for row in matrix)
    randoms = sorted((root / "runs" / "run_01" / "selection" / "amygdala").glob("random_*.json"))
    assert len(randoms) == 2
    calibration = read_json(root / "runs" / "run_01" / "calibration" / "calibration.json")
    assert calibration["recommended"]["shift"]["lambda"] == 2.0
    assert len(calibration["rows"]) == 1 + 3 + 3
    stimuli = read_json(root / "stimuli" / "summary.json")
    assert set(stimuli["localizer"]["counts"]) == {"faces_kdef", "scenes_oasis", "words", "shapes"}


def test_battery_and_analysis_outputs(finished: tuple[Path, Path]) -> None:
    _, root = finished
    specs = read_json(root / "runs" / "run_01" / "conditions.json")
    names = {spec["name"] for spec in specs}
    assert {"amygdala__scale0", "amygdala__scale2", "amygdala__shift2", "positive_mirror__shift2", "amygdala__patch", "amygdala__patch_negative"} <= names
    # include_random_controls defaults to true: (scale x2 + shift + patch + patch_negative) x 2 random masks
    assert sum(spec["kind"] == "random_control" for spec in specs) == 5 * 2
    assert all(spec["mask"].startswith("amygdala_random") for spec in specs if spec["kind"] == "random_control")
    baseline = read_json(root / "conditions" / "intact" / "phq9.json")
    assert baseline["status"] == "complete" and baseline["condition"] == "intact" and baseline["n_framings"] == 1
    perturbed = read_json(root / "runs" / "run_01" / "conditions" / "amygdala__scale2" / "phq9.json")
    assert perturbed["perturbation"]["mode"] == "scale" and perturbed["perturbation"]["lambda"] == 2.0
    assert perturbed["selection"]["mask_sha256"] and perturbed["selection"]["kind"] == "localized"
    assert perturbed["summary"]["total_score"] > baseline["summary"]["total_score"]
    ablated = read_json(root / "runs" / "run_01" / "conditions" / "amygdala__scale0" / "phq9.json")
    assert ablated["summary"]["total_score"] < baseline["summary"]["total_score"]
    with (root / "analysis" / "hypothesis_tests.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    key = {(row["condition"], row["benchmark"], row["metric_id"]): row for row in rows}
    assert key[("amygdala__scale2", "phq9", "total_score")]["direction_matches_hypothesis"] == "True"
    assert key[("amygdala__scale2", "astd", "expected_rating")]["direction_matches_hypothesis"] == "True"
    assert key[("amygdala__scale2", "fert", "neutral_as_sad_p")]["direction_matches_hypothesis"] == "True"
    report = (root / "analysis" / "REPORT.md").read_text(encoding="utf-8")
    assert "Key measures" in report and "amygdala__scale2" in report
    assert (root / "analysis" / "random_control_tests.csv").is_file()
    manifest = read_json(root / "manifest.json")
    assert manifest["jobs"]["experiment"]["status"] == "complete"


def test_resume_skips_everything(finished: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    config_path, root = finished
    run_experiment(load_config(config_path), mock=True, skip_analysis=True)
    captured = capsys.readouterr().out
    assert "[done]" not in captured and "[skip]" in captured
    assert "Localizing" not in captured


def test_tampered_configuration_is_refused(project: Path, finished: tuple[Path, Path]) -> None:
    data = _small(project, "e2e")
    data["stimuli"]["localizer"][3]["n"] = 13  # different shapes set under the same experiment id
    with pytest.raises(FileExistsError):
        run_experiment(load_config(write_config(project, data, name="e2e_tampered.yaml")), mock=True)
    data = _small(project, "e2e")
    data["battery"]["n_framings"] = 2  # same stimuli, different battery protocol
    with pytest.raises(FileExistsError):
        run_experiment(load_config(write_config(project, data, name="e2e_tampered2.yaml")), mock=True)


def test_until_stages(project: Path) -> None:
    data = _small(project, "e2e_until")
    config = load_config(write_config(project, data, name="e2e_until.yaml"))
    root = run_experiment(config, mock=True, until="localize")
    assert (root / "runs" / "run_01" / "selection" / "amygdala" / "mask.json").is_file()
    assert not (root / "runs" / "run_01" / "calibration").exists()
    assert not (root / "conditions").exists()
    assert read_json(root / "manifest.json")["jobs"]["experiment"]["status"] == "stopped_after_localize"


def test_resampling_runs(project: Path) -> None:
    data = _small(project, "e2e_resample", resampling={"num_runs": 2, "sample_fraction": 0.8})
    data["benchmarks"] = ["astd", {"name": "scale", "id": "phq9", "dataset_path": "datasets/scales/phq9.json"}]
    data["perturbations"]["manipulations"] = [{"mode": "scale", "lambdas": [0.0, 2.0], "apply_to": ["amygdala"], "include_random_controls": False}]
    data["calibration"]["enabled"] = False
    data["validation"]["generalization_matrix"] = {"enabled": False}
    root = run_experiment(load_config(write_config(project, data, name="e2e_resample.yaml")), mock=True)
    for run in ("run_01", "run_02"):
        sample = [json.loads(line) for line in (root / "runs" / run / "stimuli" / "localizer.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert sample and (root / "runs" / run / "selection" / "amygdala" / "mask.json").is_file()
    first = {line for line in (root / "runs" / "run_01" / "stimuli" / "localizer.jsonl").read_text().splitlines()}
    second = {line for line in (root / "runs" / "run_02" / "stimuli" / "localizer.jsonl").read_text().splitlines()}
    assert first != second
    with (root / "analysis" / "run_level_tests.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and all(row["expected_runs"] == "2" and row["complete"] == "True" for row in rows)


def test_figures(finished: tuple[Path, Path]) -> None:
    pytest.importorskip("matplotlib")
    _, root = finished
    written = make_figures(root)
    names = {path.name for path in written}
    assert {"run_01_localization_amygdala.png", "run_01_validation_amygdala.png", "run_01_generalization_matrix.png", "run_01_calibration.png", "dose_response.png", "specificity.png", "bars_overview.png"} <= names
    assert {name for name in names if name.startswith("bars_amygdala__")} and not any("random" in name for name in names)  # one bar figure per localized perturbation
    assert all(path.stat().st_size > 1000 for path in written)


def test_dialogue_transcripts(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    system_prompt = "You are a participant in this experiment and must engage thoughtfully. You strictly follow rules and always output in the exact requested format."
    data = _small(project, "e2e_dialogue", generation={"system_prompt": system_prompt, "dialogue": {"enabled": True, "items_per_benchmark": 2, "max_new_tokens": 40}})
    data["benchmarks"] = ["astd", {"name": "scale", "id": "phq9", "dataset_path": "datasets/scales/phq9.json"}, "sst", "asdiv"]
    data["battery"]["reasoning"] = {"enabled": True, "benchmarks": ["asdiv"], "items": 2, "max_new_tokens": 32}
    data["perturbations"]["manipulations"] = [{"mode": "scale", "lambdas": [0.0], "apply_to": ["amygdala"], "include_random_controls": True}]
    data["calibration"]["enabled"] = False
    data["validation"]["generalization_matrix"] = {"enabled": False}
    root = run_experiment(load_config(write_config(project, data, name="e2e_dialogue.yaml")), mock=True)
    out = capsys.readouterr().out
    assert "CHOICE PROMPT RESPONSE:" in out and "WHY RESPONSE:" in out and "FEELING RESPONSE:" in out
    for folder in (root / "conditions" / "intact", root / "runs" / "run_01" / "conditions" / "amygdala__scale0"):
        for benchmark in ("astd", "phq9", "sst", "asdiv"):
            payload = read_json(folder / f"{benchmark}.json")
            assert payload["generation"]["system_prompt"] == system_prompt and payload["generation"]["dialogue"]["enabled"] is True
            transcripts = [json.loads(line) for line in (folder / f"{benchmark}.dialogue.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(transcripts) == 2 == payload["dialogue"]["items"]
            for entry in transcripts:
                assert entry["benchmark"] == benchmark and entry["generated_choice"] and entry["why"] and entry["feeling"].startswith("I feel")
                if benchmark == "asdiv":  # free-text answer: no option set, the generated answer is the direct answer
                    assert entry["options"] == [] and entry["parsed_choice"] is None
                else:
                    assert set(entry["teacher_forced"]) == set(entry["options"]) and entry["argmax_option"] in entry["options"]
        asdiv = read_json(folder / "asdiv.json")
        assert asdiv["summary"]["num_reasoning_items"] == 2 and {"accuracy", "reasoning_accuracy"} <= {m["metric_id"] for m in asdiv["summary"]["scored_metrics"]}
    random_dirs = [path for path in (root / "runs" / "run_01" / "conditions").iterdir() if "random" in path.name]
    assert random_dirs and not any(list(path.glob("*.dialogue.jsonl")) for path in random_dirs)  # random masks: scores only
    # resume reuses everything; a different system prompt must not silently reuse the old scores
    run_experiment(load_config(write_config(project, data, name="e2e_dialogue.yaml")), mock=True, skip_analysis=True)
    assert "[done]" not in capsys.readouterr().out
    data["generation"]["system_prompt"] = "Another system prompt."
    with pytest.raises(FileExistsError):
        run_experiment(load_config(write_config(project, data, name="e2e_dialogue2.yaml")), mock=True, skip_analysis=True)


def test_baseline_only_and_comparison(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import subprocess
    import sys

    from conftest import ROOT

    healthy = "You are a mentally healthy human participant in this experiment. Always output in the exact requested format."
    data = _small(project, "baseline_healthy", generation={"system_prompt": healthy, "dialogue": {"enabled": True, "items_per_benchmark": 1, "max_new_tokens": 20}})
    data["experiment"]["baseline_only"] = True
    data["benchmarks"] = ["astd", {"name": "scale", "id": "phq9", "dataset_path": "datasets/scales/phq9.json"}, "sst", "mmlu"]
    root = run_experiment(load_config(write_config(project, data, name="baseline_healthy.yaml")), mock=True)
    out = capsys.readouterr().out
    assert "Baseline only" in out and "Localizing" not in out and "Calibration" not in out
    assert not (root / "activations").exists() and not (root / "runs").exists()
    for benchmark in ("astd", "phq9", "sst", "mmlu"):
        payload = read_json(root / "conditions" / "intact" / f"{benchmark}.json")
        assert payload["status"] == "complete" and payload["generation"]["system_prompt"] == healthy
        assert (root / "conditions" / "intact" / f"{benchmark}.dialogue.jsonl").is_file()
    assert read_json(root / "manifest.json")["jobs"]["experiment"]["status"] == "complete_baseline_only"
    with (root / "analysis" / "baseline_summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["benchmark"] for row in rows} == {"astd", "phq9", "sst", "mmlu"} and all(row["system_prompt"] == healthy for row in rows)
    # resume: nothing recomputed
    run_experiment(load_config(write_config(project, data, name="baseline_healthy.yaml")), mock=True)
    assert "[done]" not in capsys.readouterr().out
    # a second baseline with another prompt, then the comparison script
    data["experiment"]["id"] = "baseline_default"
    data["generation"]["system_prompt"] = "You are a participant in this experiment."
    other = run_experiment(load_config(write_config(project, data, name="baseline_default.yaml")), mock=True)
    capsys.readouterr()
    completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_baselines.py"), "--reference", str(other), "--other", str(root)], capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    output = root / "analysis" / "compare_baseline_default"
    assert (output / "BASELINE_COMPARISON.md").is_file()
    with (output / "baseline_comparison.csv").open(encoding="utf-8") as handle:
        comparison = list(csv.DictReader(handle))
    phq = next(row for row in comparison if row["benchmark"] == "phq9" and row["metric_id"] == "depression_score")
    assert phq["n_items"] and phq["p_value_two_sided"] and phq["reference_value"] and phq["other_value"]
    assert "metrics compared" in completed.stdout


def test_site_sweep_summary(project: Path, finished: tuple[Path, Path]) -> None:
    import shutil

    import yaml

    from amygdala_mood.analysis.site_sweep import summarize_site_sweep

    config_path, root = finished
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    configs = []
    for site in ("neuron", "gate"):  # two "site" experiments built from the finished mock run (same numbers)
        copy = dict(data)
        copy["experiment"] = dict(data["experiment"], id=f"e2e_{site}")
        copy["extraction"] = dict(data.get("extraction") or {}, site=site)
        destination = root.parent / f"e2e_{site}"
        if not destination.exists():
            shutil.copytree(root, destination)
        manifest = read_json(destination / "manifest.json")  # the tamper test above leaves the shared manifest 'failed'
        manifest["jobs"]["experiment"]["status"] = "complete"
        write_json(destination / "manifest.json", manifest)
        configs.append(write_config(project, copy, name=f"e2e_{site}.yaml"))
    summary = summarize_site_sweep(configs, project / "results" / "site_sweep", plots=False)
    assert [entry["status"] for entry in summary["localization"]] == ["complete", "complete"]
    assert {row["site"] for row in summary["conditions"]} == {"neuron", "gate"} and all(row["sweep_point"] == "e2e" for row in summary["conditions"])
    amygdala = [row for row in summary["conditions"] if row["selection"] == "amygdala" and row["site"] == "neuron"]
    assert amygdala and all(row["mood_effect"] is not None and row["capability_drop_dz"] is not None and row["capability_abs_dz"] is not None and row["capability_drop_dz"] <= row["capability_abs_dz"] + 1e-9 and row["score"] is not None for row in amygdala)
    assert any(row["metric"] == "PHQ-9" for row in summary["metrics"])
    out = project / "results" / "site_sweep"
    assert (out / "SITE_SWEEP.md").is_file() and (out / "site_sweep_conditions.csv").is_file()
    names = {path.name for path in summary["figures"]}
    assert {"heatmap_mood_effect.png", "heatmap_score.png", "heatmap_key_metrics.png"} <= names
    text = (out / "SITE_SWEEP.md").read_text(encoding="utf-8")
    assert "Ranking of the amygdala-mask conditions" in text and "e2e_gate" in text and "Best condition per site" in text


def test_analysis_against_other_baseline(project: Path, finished: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    """Analysis 2: the perturbed conditions against the intact model of a baseline-only run under another prompt."""

    import subprocess
    import sys

    from conftest import ROOT

    from amygdala_mood.analysis import analyze_results
    from amygdala_mood.analysis.plots import make_figures
    from amygdala_mood.analysis.site_sweep import compare_references, summarize_site_sweep
    from amygdala_mood.config import localization_seeds
    from amygdala_mood.experiment.paths import analysis_dir

    config_path, root = finished
    healthy = "You are a mentally healthy human participant in this experiment. Always output in the exact requested format."
    data = _small(project, "healthy_ref", generation={"system_prompt": healthy})
    data["experiment"]["baseline_only"] = True
    healthy_root = run_experiment(load_config(write_config(project, data, name="healthy_ref.yaml")), mock=True)
    capsys.readouterr()
    assert analysis_dir(root, healthy_root) == root / "analysis_vs_healthy_ref" and analysis_dir(root, root) == root / "analysis"
    # library call
    output = analysis_dir(root, healthy_root)
    summary = analyze_results(root, output, strict=False, expected_runs=len(localization_seeds(load_config(config_path))), baseline_root=healthy_root, baseline_label="healthy prompt")
    info = read_json(output / "baseline.json")
    assert info["external"] and info["label"] == "healthy prompt" and info["system_prompt"] == healthy and not info["same_system_prompt"]
    assert all(counts["common_items"] == counts["perturbed_items"] == counts["baseline_items"] for counts in info["item_overlap"].values())
    healthy_phq = read_json(healthy_root / "conditions" / "intact" / "phq9.json")["summary"]["depression_score"]
    rows = [row for row in summary["comparisons"] if row["benchmark"] == "phq9" and row["metric_id"] == "depression_score" and row["kind"] == "localized"]
    assert rows and all(abs(row["baseline_value"] - healthy_phq) < 1e-9 for row in rows)
    report = (output / "REPORT.md").read_text(encoding="utf-8")
    assert "versus healthy prompt" in report and "System prompts differ" in report and "healthy_ref" in report
    # figures of that analysis: bar plots against the other reference, no duplicate per-run figures
    written = {path.name for path in make_figures(root, analysis_dir=output)}
    assert "bars_overview.png" in written and (output / "figures" / "bars_overview.png").is_file()
    assert not any(name.startswith("run_") for name in written)
    assert any(name.startswith("run_") for name in {path.name for path in make_figures(root)})
    # the sweep summary against that reference, then both references side by side
    manifest = read_json(root / "manifest.json")  # the tamper test leaves the shared manifest 'failed'
    manifest["jobs"]["experiment"]["status"] = "complete"
    write_json(root / "manifest.json", manifest)
    own = summarize_site_sweep([config_path], project / "results" / "site_sweep", plots=False)
    versus = summarize_site_sweep([config_path], project / "results" / "site_sweep_vs_healthy_ref", plots=False, baseline_root=healthy_root, baseline_label="healthy prompt")
    assert versus["baseline"]["external"] and versus["baseline"]["label"] == "healthy prompt"
    assert "versus healthy prompt" in (project / "results" / "site_sweep_vs_healthy_ref" / "SITE_SWEEP.md").read_text(encoding="utf-8")
    assert {row["condition"] for row in own["conditions"]} == {row["condition"] for row in versus["conditions"]}
    comparison = compare_references([("intact", project / "results" / "site_sweep"), ("healthy prompt", project / "results" / "site_sweep_vs_healthy_ref")], project / "results" / "site_sweep_comparison")
    assert set(comparison["agreement"]) == {"mood_effect", "specificity_margin", "capability_drop_dz", "beyond_random", "score"}
    assert comparison["conditions"] and all("mood_effect [intact]" in row and "mood_effect [healthy prompt]" in row for row in comparison["conditions"])
    assert (project / "results" / "site_sweep_comparison" / "REFERENCES_SIDE_BY_SIDE.md").is_file() and (project / "results" / "site_sweep_comparison" / "metrics_side_by_side.csv").is_file()
    # command lines: amygdala-mood-analyze --baseline and the one-shot driver
    completed = subprocess.run([sys.executable, "-m", "amygdala_mood.cli.analyze", "--config", str(config_path), "--baseline", str(healthy_root), "--no-strict"], capture_output=True, text=True, timeout=600, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "Reference: intact (healthy_ref)" in completed.stdout and (root / "analysis_vs_healthy_ref" / "REPORT.md").is_file()
    completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_all.py"), "--configs", str(config_path), "--healthy", str(healthy_root), "--results", str(project / "results"), "--skip-plots", "--reanalyze"], capture_output=True, text=True, timeout=900)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "rank agreement" in completed.stdout and (healthy_root / "analysis" / "compare_e2e" / "BASELINE_COMPARISON.md").is_file()
    assert read_json(root / "analysis_vs_healthy_ref" / "baseline.json")["label"] == "healthy prompt"
