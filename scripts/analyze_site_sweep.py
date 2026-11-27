"""Analyse every finished sweep experiment and compare them: which K x perturbation x site is amygdala-like?

    python scripts/analyze_site_sweep.py --configs configs/experiments/sweep_sites/*.yaml
    python scripts/analyze_site_sweep.py --configs configs/experiments/sweep_sites/*.yaml --output results/site_sweep --jobs 4
    python scripts/analyze_site_sweep.py --configs configs/experiments/sweep_sites/*.yaml --skip-plots      # tables and heat-maps only
    python scripts/analyze_site_sweep.py --configs configs/experiments/sweep_sites/*.yaml --reanalyze --replot
    python scripts/analyze_site_sweep.py --configs configs/experiments/sweep_sites/*.yaml \
        --baseline results/baseline_healthy_prompt --baseline-label "healthy prompt"   # perturbed vs the healthy-prompt run

Per experiment (when missing or forced): the statistical analysis (REPORT.md, CSV tables) and the
figures (bar plots with human reference values, dose-response, specificity). Across experiments:
results/site_sweep/SITE_SWEEP.md, site_sweep_conditions.csv, site_sweep_metrics.csv,
site_sweep_localization.csv and the heat-maps heatmap_*.png. No model is loaded.

--baseline <results dir> compares every perturbed condition with the intact (unperturbed) results of
that directory instead of the experiment's own intact run: per experiment the analysis goes to
results/<experiment>/analysis_vs_<baseline name>/ and the summary to results/site_sweep_vs_<baseline name>/.
scripts/analyze_all.py runs both analyses (own intact; healthy prompt) and puts them side by side.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amygdala_mood.analysis.site_sweep import prepare_experiments, summarize_site_sweep  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", type=Path, nargs="+", required=True, help="the sweep configs (one finished experiment each)")
    parser.add_argument("--output", type=Path, default=None, help="cross-experiment summary folder (default results/site_sweep, or results/site_sweep_vs_<baseline name> with --baseline)")
    parser.add_argument("--baseline", type=Path, default=None, help="results directory whose intact results are the reference for every experiment (e.g. results/baseline_healthy_prompt) instead of each experiment's own intact run")
    parser.add_argument("--baseline-label", default=None, help="name of that reference in the reports and figures (default: 'intact (<baseline name>)')")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=1, help="experiments analysed / plotted in parallel (CPU only)")
    parser.add_argument("--reanalyze", action="store_true", help="recompute every experiment's statistical analysis")
    parser.add_argument("--replot", action="store_true", help="re-render every experiment's figures")
    parser.add_argument("--skip-plots", action="store_true", help="do not render per-experiment figures")
    parser.add_argument("--error-bars", choices=["ci95", "sem", "sd"], default="ci95")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--margin", default=None, help="margin of the non-inferiority / equivalence tests for capability and reward-control metrics measured as a proportion or probability (default: analysis.equivalence_margin of the config, 0.05; 'none' switches the margin tests off). Fix it before looking at the results; needs --reanalyze to take effect on existing analyses")
    args = parser.parse_args()
    if args.margin is not None:
        os.environ["AMYGDALA_MOOD_EQUIVALENCE_MARGIN"] = str(args.margin)
    if args.project_root:
        os.environ["AMYGDALA_MOOD_PROJECT_ROOT"] = str(args.project_root.expanduser().resolve())
    configs = [str(path) for path in args.configs if path.suffix in {".yaml", ".yml"}]
    baseline = args.baseline.expanduser().resolve() if args.baseline else None
    if baseline is not None and not (baseline / "conditions" / "intact").is_dir():
        parser.error(f"--baseline {args.baseline}: no conditions/intact folder (expected a finished experiment or baseline-only run)")
    output = args.output or (Path("results/site_sweep") if baseline is None else Path(f"results/site_sweep_vs_{baseline.name}"))
    if args.jobs > 1:  # per-experiment work in parallel, then the (cheap) cross-experiment pass
        prepare_experiments(configs, jobs=args.jobs, reanalyze=args.reanalyze, plots=not args.skip_plots, replot=args.replot, error_bars=args.error_bars, baseline_root=baseline, baseline_label=args.baseline_label)
        summary = summarize_site_sweep(configs, output, reanalyze=False, plots=not args.skip_plots, replot=False, error_bars=args.error_bars, alpha=args.alpha, baseline_root=baseline, baseline_label=args.baseline_label)
    else:
        summary = summarize_site_sweep(configs, output, reanalyze=args.reanalyze, plots=not args.skip_plots, replot=args.replot, error_bars=args.error_bars, alpha=args.alpha, baseline_root=baseline, baseline_label=args.baseline_label)
    complete = sum(1 for entry in summary["localization"] if entry["status"] == "complete")
    if summary.get("baseline", {}).get("external"):
        print(f"Reference: {summary['baseline']['label']} = intact results of {summary['baseline']['root']}")
    print(f"{complete}/{len(configs)} experiments complete, {len(summary['conditions'])} localized conditions compared -> {output / 'SITE_SWEEP.md'}")
    best = (summary.get("ranking") or {}).get("best")
    if best:
        print(f"Best configuration: {best['experiment']} / {best['condition']} (passes [{best['criteria_passed']}], fails [{best['criteria_failed'] or '-'}]) -> {output / 'BEST_CONFIGS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
