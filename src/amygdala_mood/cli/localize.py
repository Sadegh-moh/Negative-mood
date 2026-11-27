"""Localize only: stimuli, activations, selections, random masks, held-out validation (no battery)."""

from __future__ import annotations

import argparse

from amygdala_mood.experiment import run_experiment
from amygdala_mood.experiment.paths import run_root, selection_dir
from amygdala_mood.io import read_json

from ._common import add_config_arguments, load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record pooled MLP responses and localize the configured unit sets, then validate them on the held-out stimuli.")
    add_config_arguments(parser)
    parser.add_argument("--mock", action="store_true", help="Use the mock runtime")
    parser.add_argument("--with-calibration", action="store_true", help="Also calibrate perturbation strengths (needs the MMLU cache)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load(args)
    root = run_experiment(config, mock=args.mock, until="calibrate" if args.with_calibration else "localize")
    for run_dir in sorted((root / "runs").glob("run_*")):
        run_index = int(run_dir.name.split("_")[1])
        print(f"\n{run_dir.name}")
        for spec in config.selections():
            directory = selection_dir(root, run_index, str(spec["name"]))
            summary_path = directory / "summary.json"
            if not summary_path.is_file():
                continue
            summary = read_json(summary_path)
            layers = {str(layer): count for layer, count in enumerate(summary.get("per_layer", [])) if count}
            print(f"  {summary['name']}: {summary['num_selected']} units; {summary['rule']}; layers {layers}")
            for set_name, entry in summary.get("per_set", {}).items():
                split_half = entry.get("split_half") or {}
                print(f"      {set_name}: n_a={entry['n_a']} n_b={entry['n_b']} max t={entry.get('max_t'):.2f} split-half r={split_half.get('r')} arousal-controlled={entry.get('arousal_controlled')}")
            validation_path = directory / "validation.json"
            if validation_path.is_file():
                report = read_json(validation_path)
                for set_name, entry in report["sets"].items():
                    if entry.get("effect_size_d") is not None:
                        random_d = entry.get("random_effect_size_d_mean")
                        print(f"      held-out {set_name}: d={entry['effect_size_d']:+.2f} SI={entry['selectivity_index']:+.3f}" + (f" random d={random_d:+.2f} beats_random={entry.get('beats_random')}" if random_d is not None else ""))
                for other, overlap in report.get("overlap_with_other_masks", {}).items():
                    print(f"      overlap with {other}: {overlap['overlap']} (chance {overlap['chance']:.2f}, Jaccard {overlap['jaccard']:.3f})")
        matrix_path = run_root(root, run_index) / "selection" / "generalization_matrix.json"
        if matrix_path.is_file():
            print("  generalisation (held-out d selected / d random):")
            for row in read_json(matrix_path)["rows"]:
                print(f"      {row['selected_on']:>14s} -> {row['tested_on']:<22s} {row['d_selected']:+.2f} / {row['d_random_mean']:+.2f}  beats random: {row['beats_random']}")
    print(f"\nMasks under {root / 'runs'}")


if __name__ == "__main__":
    main()
