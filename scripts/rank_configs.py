"""Which of the finished configurations is the best? Re-rank a sweep summary with your own thresholds.

    python scripts/rank_configs.py                                   # reads results/site_sweep, writes BEST_CONFIGS.md there
    python scripts/rank_configs.py --versus results/site_sweep_vs_baseline_healthy_prompt      # adds criterion H
    python scripts/rank_configs.py --min-beyond-random 0.4 --min-mood-effect 0.2 --output results/site_sweep/strict
    python scripts/rank_configs.py --by mood_effect --top 30         # order by one quantity instead of the composite

Needs the tables written by scripts/analyze_all.py (or analyze_site_sweep.py): site_sweep_conditions.csv,
site_sweep_localization.csv and, when the alignment stage was run, site_sweep_alignment.csv. No model, a few seconds.

One row per experiment, represented by its best amplification condition (scale lambda > 1, shift lambda > 0,
patch_negative) of the target selection. Criteria (a configuration passes when it meets every one that has data):
E effect, R beyond matched random masks, S specific to mood, C capability kept, L localization generalises,
A neural alignment, H also against the healthy-prompt reference. Outputs: BEST_CONFIGS.md (the answer first),
config_ranking.csv (every configuration, every number), config_ranking.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amygdala_mood.analysis.ranking import ORDER_KEYS, Criteria, rank_from_folder  # noqa: E402


def main() -> int:
    defaults = Criteria()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, default=Path("results/site_sweep"), help="sweep summary folder (default results/site_sweep)")
    parser.add_argument("--versus", type=Path, default=None, help="the sweep summary against the other reference (e.g. results/site_sweep_vs_baseline_healthy_prompt): adds criterion H")
    parser.add_argument("--output", type=Path, default=None, help="where to write (default: the --sweep folder)")
    parser.add_argument("--min-mood-effect", type=float, default=defaults.min_mood_effect, help=f"E: mean aligned dz (default {defaults.min_mood_effect})")
    parser.add_argument("--min-beyond-random", type=float, default=defaults.min_beyond_random, help=f"R: fraction of mood / bias metrics beyond the random masks (default {defaults.min_beyond_random})")
    parser.add_argument("--min-specificity-margin", type=float, default=defaults.min_specificity_margin, help=f"S: mood effect minus anxiety / anhedonia effect (default {defaults.min_specificity_margin})")
    parser.add_argument("--max-capability-dropped", type=int, default=defaults.max_capability_dropped, help=f"C: capability metrics allowed to drop (default {defaults.max_capability_dropped})")
    parser.add_argument("--min-heldout-beats-random", type=float, default=defaults.min_heldout_beats_random, help=f"L: fraction of runs / sets where the mask beats its random masks on held-out stimuli (default {defaults.min_heldout_beats_random})")
    parser.add_argument("--alpha", type=float, default=defaults.alpha, help=f"A: permutation p of the alignment test (default {defaults.alpha})")
    parser.add_argument("--by", choices=ORDER_KEYS, default="rank_score", help="what orders configurations with the same number of failed criteria (default: the composite rank score)")
    parser.add_argument("--selection", default=None, help="target selection (default: the first selection of each experiment)")
    parser.add_argument("--top", type=int, default=20, help="rows in the markdown table (the CSV has all)")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    criteria = Criteria(min_mood_effect=args.min_mood_effect, min_beyond_random=args.min_beyond_random, min_specificity_margin=args.min_specificity_margin, max_capability_dropped=args.max_capability_dropped,
                        min_heldout_beats_random=args.min_heldout_beats_random, alpha=args.alpha)
    result = rank_from_folder(args.sweep, versus_dir=args.versus, output_dir=args.output, criteria=criteria, selection=args.selection, top=args.top, figure=not args.no_figure, order_by=args.by)
    ranking = result["ranking"]
    passing = sum(1 for row in ranking if row["passes_all"])
    print(f"{len(ranking)} configurations ranked, {passing} pass every applicable criterion, {sum(1 for row in ranking if row['pareto'])} on the Pareto front")
    for row in ranking[: min(10, args.top)]:
        print(f"  #{row['rank']:<3d} {row['experiment']:<48s} {row['condition']:<26s} passes [{row['criteria_passed']}] fails [{row['criteria_failed'] or '-'}]  mood {row['mood_effect']:+.2f}  beyond random {row['beyond_random'] if row['beyond_random'] is not None else float('nan'):.2f}  rank score {row['rank_score']:.2f}")
    print(f"-> {result['markdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
