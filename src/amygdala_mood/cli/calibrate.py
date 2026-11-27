"""Calibrate perturbation strengths for the configured mask (runs localization first if needed)."""

from __future__ import annotations

import argparse

from amygdala_mood.experiment import run_experiment
from amygdala_mood.experiment.paths import calibration_dir
from amygdala_mood.io import read_json

from ._common import add_config_arguments, load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure unit shift, perplexity ratio and MMLU accuracy for every (mode, lambda) and recommend the strongest safe strength.")
    add_config_arguments(parser)
    parser.add_argument("--mock", action="store_true", help="Use the mock runtime")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load(args)
    if not bool(config.section("calibration").get("enabled", True)):
        raise SystemExit("calibration.enabled is false in this configuration")
    root = run_experiment(config, mock=args.mock, until="calibrate")
    for run_dir in sorted((root / "runs").glob("run_*")):
        path = calibration_dir(root, int(run_dir.name.split("_")[1])) / "calibration.json"
        if not path.is_file():
            continue
        payload = read_json(path)
        print(f"\n{run_dir.name}: mask {payload['mask_name']} (limits: perplexity ratio <= {payload['criteria']['max_perplexity_ratio']}, MMLU drop <= {payload['criteria']['max_mmlu_drop']})")
        print(f"  {'condition':>18s} {'unit shift neg':>15s} {'unit shift neu':>15s} {'ppl ratio':>10s} {'mmlu':>7s} {'drop':>7s} safe")
        for row in payload["rows"]:
            fmt = lambda value, digits=3: "NA" if value is None else f"{value:.{digits}f}"  # noqa: E731
            print(f"  {row['condition']:>18s} {fmt(row['unit_shift_negative']):>15s} {fmt(row['unit_shift_neutral']):>15s} {fmt(row['perplexity_ratio']):>10s} {fmt(row['mmlu_accuracy']):>7s} {fmt(row['mmlu_drop']):>7s} {row['safe']}")
        print(f"  recommended: {payload['recommended']}")
        if payload.get("modes_without_safe_strength"):
            print(f"  no safe strength for: {payload['modes_without_safe_strength']}")


if __name__ == "__main__":
    main()
