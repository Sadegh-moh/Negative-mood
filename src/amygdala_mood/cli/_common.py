from __future__ import annotations

import argparse
import os
from pathlib import Path

from amygdala_mood.config import ExperimentConfig, load_config
from amygdala_mood.experiment.paths import experiment_root


def add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, required=True, help="Experiment YAML (configs/experiments/*.yaml)")
    parser.add_argument("--project-root", type=Path, default=None, help="Override project_root (also AMYGDALA_MOOD_PROJECT_ROOT)")
    parser.add_argument("--overwrite", action="store_true", help="Recompute every stage instead of resuming")


def load(args: argparse.Namespace) -> ExperimentConfig:
    if getattr(args, "project_root", None):
        os.environ["AMYGDALA_MOOD_PROJECT_ROOT"] = str(Path(args.project_root).expanduser().resolve())
    config = load_config(args.config)
    if getattr(args, "overwrite", False):
        config.section("experiment")["overwrite"] = True
    return config


def results_root_for(config: ExperimentConfig) -> Path:
    return experiment_root(config.path(config.data.get("results_root", "results")), str(config.section("experiment")["id"]))
