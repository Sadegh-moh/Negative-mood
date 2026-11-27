"""Render the figures (localization, validation, generalisation, calibration, dose-response, specificity, bar plots)."""

from __future__ import annotations

import argparse
from pathlib import Path

from amygdala_mood.analysis.plots import make_figures
from amygdala_mood.experiment.paths import analysis_dir

from ._common import add_config_arguments, load, results_root_for


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write PNG figures for an experiment's results directory.")
    add_config_arguments(parser)
    parser.add_argument("--results", type=Path, default=None, help="Experiment results directory (default: <results_root>/<experiment.id>)")
    parser.add_argument("--output", type=Path, default=None, help="Figure directory (default: <analysis>/figures)")
    parser.add_argument("--baseline", type=Path, default=None, help="Draw from the analysis against this reference run (<results>/analysis_vs_<baseline name>, made by amygdala-mood-analyze --baseline)")
    parser.add_argument("--analysis", type=Path, default=None, help="Analysis folder to draw from (default: <results>/analysis, or the --baseline folder)")
    parser.add_argument("--run-figures", action="store_true", help="Also draw the per-run localization / validation / calibration figures when drawing from a non-default analysis folder")
    parser.add_argument("--norms", type=Path, default=None, help="Human reference values for the bar plots (default: analysis.norms_path or datasets/human_norms.json)")
    parser.add_argument("--error-bars", choices=["ci95", "sem", "sd"], default="ci95", help="Error bars of the bar plots, over the seeded runs (default: ci95 = 95%% t confidence interval)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load(args)
    results = args.results or results_root_for(config)
    analysis = args.analysis or analysis_dir(results, args.baseline)
    norms = args.norms or config.path(str(config.section("analysis").get("norms_path", "datasets/human_norms.json")))
    written = make_figures(results, args.output, norms_path=norms if norms.is_file() else None, error_bars=args.error_bars, analysis_dir=analysis, run_figures=True if args.run_figures else None)
    for path in written:
        print(path)
    if not written:
        print("No figure inputs found (run the experiment or the analysis first)")
    elif not norms.is_file():
        print(f"Note: no human reference file at {norms}; the bar plots were drawn without human values")


if __name__ == "__main__":
    main()
