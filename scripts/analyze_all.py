"""Both analyses of a finished sweep in one go: perturbed versus the intact model, and perturbed versus the healthy-prompt model.

    python scripts/analyze_all.py --configs configs/experiments/sweep_sites/*.yaml --healthy results/baseline_healthy_prompt
    python scripts/analyze_all.py --configs configs/experiments/sweep_sites/*.yaml --healthy results/baseline_healthy_prompt --jobs 8
    python scripts/analyze_all.py --configs configs/experiments/qwen2_vl_amygdala_k0p5_scale.yaml --healthy results/baseline_healthy_prompt

1. Analysis 1 - intact model + perturbed model
   per experiment  results/<experiment>/analysis/            REPORT.md, CSV tables, figures/bars_*.png ...
   across the sweep results/site_sweep/                       SITE_SWEEP.md, heat-maps
   The reference is each experiment's own intact run (same system prompt as the perturbed conditions),
   so every effect is the perturbation alone.

2. Analysis 2 - model with the healthy system prompt + perturbed model
   per experiment  results/<experiment>/analysis_vs_<healthy run>/   the same tables and figures, first bar = healthy prompt
   across the sweep results/site_sweep_vs_<healthy run>/
   The reference is the intact model of the baseline-only run under the healthy prompt (--healthy),
   so every effect is the prompt change plus the perturbation.

3. The prompt change alone: results/<healthy run>/analysis/compare_<first experiment>/BASELINE_COMPARISON.md
   (+ baseline_comparison_bars.png), the two intact runs against each other (scripts/compare_baselines.py).

4. Side by side: results/site_sweep_comparison/REFERENCES_SIDE_BY_SIDE.md, conditions_side_by_side.csv,
   metrics_side_by_side.csv, references_side_by_side.png - every condition's profile numbers under both
   references and whether the two rankings agree.

5. The answer to "which configuration is the best": results/site_sweep/BEST_CONFIGS.md, config_ranking.csv,
   config_ranking.png - one row per experiment with explicit pass / fail criteria (scripts/rank_configs.py
   re-ranks with other thresholds).

When the neural-alignment stage has been run (python -m amygdala_mood.cli.align --configs ...), the sweep
summaries also get site_sweep_alignment.csv, heatmap_alignment.png and an alignment section in SITE_SWEEP.md.

No model is loaded; existing analyses are reused unless --reanalyze / --replot.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amygdala_mood.analysis.ranking import rank_configs  # noqa: E402
from amygdala_mood.analysis.site_sweep import compare_references, prepare_experiments, summarize_site_sweep  # noqa: E402


def _sweep(configs: list[str], output: Path, args: argparse.Namespace, *, baseline: Path | None, label: str | None) -> dict:
    if args.jobs > 1:
        prepare_experiments(configs, jobs=args.jobs, reanalyze=args.reanalyze, plots=not args.skip_plots, replot=args.replot, error_bars=args.error_bars, baseline_root=baseline, baseline_label=label)
        return summarize_site_sweep(configs, output, reanalyze=False, plots=not args.skip_plots, replot=False, error_bars=args.error_bars, alpha=args.alpha, baseline_root=baseline, baseline_label=label)
    return summarize_site_sweep(configs, output, reanalyze=args.reanalyze, plots=not args.skip_plots, replot=args.replot, error_bars=args.error_bars, alpha=args.alpha, baseline_root=baseline, baseline_label=label)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", type=Path, nargs="+", required=True, help="the finished experiments' configs")
    parser.add_argument("--healthy", type=Path, required=True, help="results directory of the baseline-only run under the healthy system prompt (e.g. results/baseline_healthy_prompt)")
    parser.add_argument("--healthy-label", default="healthy prompt", help="name of that reference in reports and figures (default 'healthy prompt')")
    parser.add_argument("--results", type=Path, default=Path("results"), help="where the cross-experiment folders go (default results/)")
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=1, help="experiments analysed / plotted in parallel (CPU only)")
    parser.add_argument("--reanalyze", action="store_true", help="recompute every experiment's statistical analysis (both references)")
    parser.add_argument("--replot", action="store_true", help="re-render every experiment's figures (both references)")
    parser.add_argument("--skip-plots", action="store_true", help="do not render per-experiment figures")
    parser.add_argument("--skip-prompt-comparison", action="store_true", help="do not run scripts/compare_baselines.py (intact versus healthy-prompt intact)")
    parser.add_argument("--error-bars", choices=["ci95", "sem", "sd"], default="ci95")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--margin", default=None, help="margin of the non-inferiority / equivalence tests for capability and reward-control metrics measured as a proportion or probability, for every experiment (default: analysis.equivalence_margin of each config, 0.05; 'none' switches the margin tests off). Fix it before looking at the results; needs --reanalyze to take effect on existing analyses")
    args = parser.parse_args()
    if args.margin is not None:
        os.environ["AMYGDALA_MOOD_EQUIVALENCE_MARGIN"] = str(args.margin)
    if args.project_root:
        os.environ["AMYGDALA_MOOD_PROJECT_ROOT"] = str(args.project_root.expanduser().resolve())
    configs = [str(path) for path in args.configs if path.suffix in {".yaml", ".yml"}]
    healthy = args.healthy.expanduser().resolve()
    if not (healthy / "conditions" / "intact").is_dir():
        parser.error(f"--healthy {args.healthy}: no conditions/intact folder (run the baseline-only config first)")

    print("=== 1. perturbed versus the intact model (each experiment's own intact run)", flush=True)
    own = _sweep(configs, args.results / "site_sweep", args, baseline=None, label=None)
    print("=== 2. perturbed versus the healthy-prompt model", flush=True)
    versus = _sweep(configs, args.results / f"site_sweep_vs_{healthy.name}", args, baseline=healthy, label=args.healthy_label)

    complete = [entry for entry in own["localization"] if entry["status"] == "complete"]
    if not args.skip_prompt_comparison and complete:
        print("=== 3. the prompt change alone: intact versus healthy-prompt intact (scripts/compare_baselines.py)", flush=True)
        reference = Path(complete[0]["results_root"])
        command = [sys.executable, str(ROOT / "scripts" / "compare_baselines.py"), "--reference", str(reference), "--other", str(healthy), "--labels", "default prompt", args.healthy_label, "--conditions", str(reference)]
        subprocess.run(command, check=False)

    print("=== 4. side by side", flush=True)
    comparison = compare_references([("intact", args.results / "site_sweep"), (args.healthy_label, args.results / f"site_sweep_vs_{healthy.name}")], args.results / "site_sweep_comparison")
    print(f"{len(complete)}/{len(configs)} experiments complete; {len(own['conditions'])} conditions versus intact, {len(versus['conditions'])} versus {args.healthy_label}")
    for quantity, rho in comparison["agreement"].items():
        print(f"  rank agreement of the two references, {quantity}: {'NA' if rho is None else f'{rho:.2f}'}")
    print("=== 5. which configuration is the best", flush=True)
    ranking = rank_configs(own["conditions"], own["localization"], own.get("alignment", []), args.results / "site_sweep", alpha=args.alpha, versus_profiles=versus["conditions"], versus_label=args.healthy_label)
    best = ranking["best"]
    if best:
        passing = sum(1 for row in ranking["ranking"] if row["passes_all"])
        print(f"  {len(ranking['ranking'])} configurations ranked, {passing} pass every applicable criterion")
        print(f"  best: {best['experiment']} / {best['condition']} (passes [{best['criteria_passed']}], fails [{best['criteria_failed'] or '-'}]) -> {args.results / 'site_sweep' / 'BEST_CONFIGS.md'}")
    aligned = len({row["experiment"] for row in own.get("alignment", [])})
    print(f"Neural alignment: {aligned}/{len(complete)} complete experiments have alignment results" + ("" if aligned else " (run: python -m amygdala_mood.cli.align --configs <the same configs>)") + (f" -> {args.results / 'site_sweep' / 'heatmap_alignment.png'}" if aligned else ""))
    print(f"Summaries: {args.results / 'site_sweep' / 'SITE_SWEEP.md'}; {args.results / f'site_sweep_vs_{healthy.name}' / 'SITE_SWEEP.md'}; {args.results / 'site_sweep_comparison' / 'REFERENCES_SIDE_BY_SIDE.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
