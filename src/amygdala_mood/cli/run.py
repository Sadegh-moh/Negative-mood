"""Run the complete experiment: stimuli -> activations -> localization -> validation -> calibration -> battery -> analysis."""

from __future__ import annotations

import argparse

from amygdala_mood.experiment import run_experiment
from amygdala_mood.experiment.runner import STAGES

from ._common import add_config_arguments, load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Localize negative-valence (amygdala-like) units in a VLM, perturb them and run the mood battery with one shared model runtime.")
    add_config_arguments(parser)
    parser.add_argument("--mock", action="store_true", help="Use the mock runtime (no model, planted units) for a dry run")
    parser.add_argument("--skip-analysis", action="store_true", help="Run inference only, even if analysis.run_after_experiment is true")
    parser.add_argument("--until", choices=STAGES, default="analysis", help="Stop after this stage (default: run everything)")
    parser.add_argument("--baseline-only", action="store_true", help="Only the intact model through the battery under generation.system_prompt (no localization, calibration or perturbations); same as experiment.baseline_only: true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load(args)
    baseline_only = bool(args.baseline_only or config.section("experiment").get("baseline_only", False))
    root = run_experiment(config, mock=args.mock, skip_analysis=args.skip_analysis, until=args.until, baseline_only=baseline_only)
    print(f"Results: {root}")
    if baseline_only:
        print(f"Baseline summary: {root / 'analysis' / 'baseline_summary.csv'}  (compare two baselines: python scripts/compare_baselines.py --reference <results A> --other <results B>)")
    elif args.until == "analysis" and not args.skip_analysis and bool(config.section("analysis").get("run_after_experiment", True)):
        print(f"Report: {root / 'analysis' / 'REPORT.md'}")


if __name__ == "__main__":
    main()
