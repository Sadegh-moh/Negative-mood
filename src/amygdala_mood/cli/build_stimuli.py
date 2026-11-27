"""Build and inspect the localizer / held-out stimulus manifests without touching a model."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from amygdala_mood.experiment import run_experiment
from amygdala_mood.experiment.paths import stimuli_manifest_path
from amygdala_mood.stimuli import read_manifest

from ._common import add_config_arguments, load


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the stimulus manifests (faces, scenes, words, shapes) and print their composition.")
    add_config_arguments(parser)
    parser.add_argument("--show", type=int, default=3, help="Print this many example stimuli per set")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load(args)
    root = run_experiment(config, until="stimuli")
    for manifest in ("localizer", "heldout"):
        path = stimuli_manifest_path(root, manifest)
        if not path.is_file():
            continue
        stimuli = read_manifest(path)
        print(f"\n{manifest}: {len(stimuli)} stimuli -> {path}")
        by_set: dict[str, list] = {}
        for stimulus in stimuli:
            by_set.setdefault(stimulus.set_name, []).append(stimulus)
        for set_name, items in sorted(by_set.items()):
            counts = Counter(item.condition for item in items)
            sub = Counter(item.subcondition for item in items if item.subcondition)
            arousal = [item.arousal for item in items if item.arousal is not None]
            line = f"  {set_name:>22s}: " + ", ".join(f"{condition}={count}" for condition, count in sorted(counts.items()))
            if sub:
                line += "  (" + ", ".join(f"{name}={count}" for name, count in sorted(sub.items())) + ")"
            if arousal:
                per_condition = {condition: sum(item.arousal for item in items if item.condition == condition and item.arousal is not None) / max(1, sum(1 for item in items if item.condition == condition and item.arousal is not None)) for condition in counts}
                line += "  arousal: " + ", ".join(f"{condition} {value:.2f}" for condition, value in sorted(per_condition.items()))
            print(line)
            for item in items[: max(0, args.show)]:
                record = {key: value for key, value in item.to_record().items() if value is not None and key not in {"sha256", "prompt"}}
                print("      " + json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
