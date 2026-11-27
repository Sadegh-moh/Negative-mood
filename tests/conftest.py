from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from make_synthetic_data import build as build_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A throw-away project root: packaged datasets + synthetic KDEF / OASIS / Warriner."""

    root = tmp_path_factory.mktemp("project")
    shutil.copytree(ROOT / "datasets", root / "datasets", ignore=shutil.ignore_patterns("synthetic", "generated", "MMLU_cache", "MMMU_cache"))
    build_synthetic(root / "datasets" / "synthetic", models=12, scenes=400, words=400)
    return root


def mock_config(project: Path, *, experiment_id: str = "test", **overrides) -> dict:
    """The mock smoke configuration rebased on ``project`` (scales are optional overrides)."""

    data = yaml.safe_load((ROOT / "configs" / "experiments" / "mock_smoke.yaml").read_text(encoding="utf-8"))
    data["project_root"] = str(project)
    data["experiment"]["id"] = experiment_id
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key].update(value)
        else:
            data[key] = value
    return data


def write_config(project: Path, data: dict, name: str = "config.yaml") -> Path:
    path = project / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _no_project_root_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AMYGDALA_MOOD_PROJECT_ROOT", raising=False)
    os.environ.pop("AMYGDALA_MOOD_PROJECT_ROOT", None)
