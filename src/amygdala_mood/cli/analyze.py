"""Re-run the statistical analysis on finished results (no model needed)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from amygdala_mood.analysis import analyze_results
from amygdala_mood.analysis.report import MARGIN_ENVIRONMENT_VARIABLE, AnalysisOptions
from amygdala_mood.config import localization_seeds
from amygdala_mood.experiment.paths import analysis_dir

from ._common import add_config_arguments, load, results_root_for


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Item-paired and run-level tests, random-control comparisons, specificity table and REPORT.md.")
    add_config_arguments(parser)
    parser.add_argument("--results", type=Path, default=None, help="Experiment results directory (default: <results_root>/<experiment.id>)")
    parser.add_argument("--output", type=Path, default=None, help="Analysis output directory (default: <results>/analysis, or <results>/analysis_vs_<baseline name> with --baseline)")
    parser.add_argument("--baseline", type=Path, default=None, help="Results directory whose intact (unperturbed) results are the reference instead of <results>/conditions/intact, e.g. results/baseline_healthy_prompt (a baseline-only run under another system prompt)")
    parser.add_argument("--baseline-label", default=None, help="Name of that reference in REPORT.md and the bar plots (default: 'intact (<baseline name>)')")
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--margin", default=None, help="margin of the non-inferiority / equivalence tests for capability and reward-control metrics measured as a proportion or probability (default: analysis.equivalence_margin of the config, 0.05; 'none' switches the margin tests off). Fix it before looking at the results")
    parser.add_argument("--no-strict", action="store_true", help="Do not fail when some condition/benchmark results are missing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.margin is not None:
        os.environ[MARGIN_ENVIRONMENT_VARIABLE] = str(args.margin)
    config = load(args)
    settings = config.section("analysis")
    results = args.results or results_root_for(config)
    output = args.output or analysis_dir(results, args.baseline)
    anchors = config.path(str(settings.get("anchors_path", "datasets/human_anchors.json")))
    norms = config.path(str(settings.get("norms_path", "datasets/human_norms.json")))
    summary = analyze_results(
        results,
        output,
        alpha=float(args.alpha if args.alpha is not None else settings.get("alpha", 0.05)),
        strict=False if args.no_strict else bool(settings.get("strict", True)),
        anchors_path=anchors if anchors.is_file() else None,
        expected_runs=len(localization_seeds(config)),
        norms_path=norms if norms.is_file() else None,
        baseline_root=args.baseline,
        baseline_label=args.baseline_label,
        options=AnalysisOptions.from_settings(settings),
    )
    if summary.get("baseline", {}).get("external"):
        print(f"Reference: {summary['baseline']['label']} = intact results of {summary['baseline']['root']}" + ("" if summary["baseline"].get("same_system_prompt") else " (different system prompt)"))
    print(f"{len(summary['comparisons'])} metric comparisons, {len(summary['random_control'])} random-control rows, {len(summary['missing'])} missing results")
    print(f"Run-level tests: {len(summary['run_level'])} (vs intact), {len(summary['run_level_random'])} (vs matched random masks); human reference rows: {len(summary['human_norms'])}")
    print(f"Report: {output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
