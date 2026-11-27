from __future__ import annotations

from pathlib import Path

import pytest

from amygdala_mood.config import ConfigError, load_config, localization_seeds
from conftest import ROOT, mock_config, write_config


@pytest.mark.parametrize("name", ["mock_smoke", "qwen2_vl_amygdala_smoke", "qwen2_vl_amygdala_full"])
def test_shipped_configs_validate(name: str) -> None:
    config = load_config(ROOT / "configs" / "experiments" / f"{name}.yaml")
    assert config.benchmarks()
    assert config.selections()
    seeds = localization_seeds(config)
    assert len(seeds) == int(config.section("resampling").get("num_runs", 1)) == len(set(seeds))  # one seed per resampling run
    if len(seeds) == 1:
        assert seeds == [int(config.section("experiment")["seed"])]


def test_project_root_defaults_to_repository_root() -> None:
    config = load_config(ROOT / "configs" / "experiments" / "mock_smoke.yaml")
    assert config.project_root == ROOT.resolve()
    assert config.path("datasets/scales/phq9.json").is_file()


def test_env_override_of_project_root(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AMYGDALA_MOOD_PROJECT_ROOT", str(project))
    config = load_config(ROOT / "configs" / "experiments" / "mock_smoke.yaml")
    assert config.project_root == project.resolve()


def _expect_error(project: Path, data: dict, fragment: str) -> None:
    path = write_config(project, data, name="bad.yaml")
    with pytest.raises(ConfigError, match=fragment):
        load_config(path)


def test_validation_errors(project: Path) -> None:
    base = mock_config(project)

    data = mock_config(project)
    data["model"] = {}
    _expect_error(project, data, "model.path")

    data = mock_config(project)
    data["benchmarks"].append("not_a_benchmark")
    _expect_error(project, data, "benchmarks")

    data = mock_config(project)
    data["benchmarks"].append({"name": "scale", "id": "phq9", "dataset_path": "datasets/scales/phq9.json"})
    _expect_error(project, data, "listed twice")

    data = mock_config(project)
    data["calibration"]["enabled"] = False
    _expect_error(project, data, "calibrated")

    data = mock_config(project)
    data["stimuli"]["localizer"][0]["split"] = {"part": 2, "of": 2}
    _expect_error(project, data, "split")

    data = mock_config(project)
    data["selections"][0]["contrast"] = ["negative", "neutral"]
    _expect_error(project, data, "condition_a")

    data = mock_config(project)
    data["selections"][0]["condition_a"] = "sad"
    _expect_error(project, data, "condition_a/condition_b")

    data = mock_config(project)
    data["stimuli"]["heldout"] = []
    _expect_error(project, data, "heldout")

    data = mock_config(project)
    data["perturbations"]["manipulations"][0]["apply_to"] = ["nope"]
    _expect_error(project, data, "unknown selections")

    data = mock_config(project)
    data["resampling"] = {"num_runs": 3}
    _expect_error(project, data, "sample_fraction")

    data = mock_config(project)
    data["model"]["image_side"] = 450
    _expect_error(project, data, "multiple of 28")

    assert load_config(write_config(project, base, name="good.yaml")).section("experiment")["id"] == "test"


def test_resampling_seeds(project: Path) -> None:
    data = mock_config(project, resampling={"num_runs": 3, "sample_fraction": 0.8, "seed_start": 100, "seed_stride": 10})
    config = load_config(write_config(project, data, name="seeds.yaml"))
    assert localization_seeds(config) == [100, 110, 120]
    data = mock_config(project, resampling={"num_runs": 2, "sample_fraction": 0.8, "seeds": [5, 5]})
    with pytest.raises(ConfigError, match="distinct"):
        load_config(write_config(project, data, name="seeds_bad.yaml"))


def test_benchmark_entries_normalised(project: Path) -> None:
    data = mock_config(project)
    data["benchmarks"] = ["fert", {"name": "mmlu", "enabled": False}, {"name": "scale", "id": "phq9", "dataset_path": "datasets/scales/phq9.json"}]
    config = load_config(write_config(project, data, name="bench.yaml"))
    names = [entry["name"] for entry in config.benchmarks()]
    assert names == ["fert", "scale"]
