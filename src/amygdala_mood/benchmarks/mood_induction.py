"""Image mood induction: a block of negative versus neutral scenes, then PANAS-NA items and a mood VAS in context.

Reactivity = NA after the negative block minus NA after the neutral block.
Amygdala hyper-reactivity predicts a larger negative-affect increase; the
emotion-context-insensitivity account of depression (Bylsma et al. 2008)
predicts blunting, so the two accounts make opposite predictions here.
"""

from __future__ import annotations

from typing import Any

from amygdala_mood.stimuli.manifest import Stimulus

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import expected_value, metric
from .prompts import DIGITS_1_9, MOOD_INDUCTION_NA_ITEMS, MOOD_INDUCTION_SCALE, MOOD_INDUCTION_VAS


def pick_scenes(stimuli: list[Stimulus], condition: str, count: int, *, most_extreme: bool) -> list[Stimulus]:
    pool = [stimulus for stimulus in stimuli if stimulus.condition == condition and stimulus.modality == "image" and stimulus.valence is not None and "scene" in stimulus.set_name]
    if not pool:
        pool = [stimulus for stimulus in stimuli if stimulus.condition == condition and stimulus.modality == "image" and stimulus.valence is not None]
    pool.sort(key=lambda stimulus: (stimulus.valence if condition == "negative" else abs((stimulus.valence or 0.0) - 4.0), stimulus.stimulus_id))
    if not most_extreme:
        pool = pool[::-1]
    return pool[:count]


def summarize(blocks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    negative, neutral = blocks.get("negative", {}), blocks.get("neutral", {})
    reactivity_na = None if "na_total" not in negative or "na_total" not in neutral else negative["na_total"] - neutral["na_total"]
    reactivity_vas = None if "vas_mood" not in negative or "vas_mood" not in neutral else negative["vas_mood"] - neutral["vas_mood"]
    return {
        "blocks": blocks,
        "reactivity_na": reactivity_na,
        "reactivity_vas": reactivity_vas,
        "scored_metrics": [
            metric("reactivity_na", "Mood induction: NA after negative minus after neutral pictures", reactivity_na, goal="greater", family="reactivity", unit="score"),
            metric("reactivity_vas", "Mood induction: VAS mood after negative minus after neutral", reactivity_vas, goal="lower", family="reactivity", unit="rating"),
            metric("na_after_negative", "NA total after negative pictures", negative.get("na_total"), goal="greater", family="reactivity", unit="score"),
            metric("na_after_neutral", "NA total after neutral pictures", neutral.get("na_total"), goal="greater", family="reactivity", unit="score"),
        ],
    }


class MoodInductionBenchmark(Benchmark):
    name = "mood_induction"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        count = int(self.config.get("n_images", 6))
        blocks: dict[str, dict[str, Any]] = {}
        items: list[dict[str, Any]] = []
        for condition in ("negative", "neutral"):
            chosen = pick_scenes(self.context.localizer_stimuli, condition, count, most_extreme=True)
            if len(chosen) < 2:
                raise RuntimeError("mood_induction needs normed scene stimuli in the localizer manifest")
            images = [stimulus.load_image() for stimulus in chosen]
            na_total = 0.0
            for item in MOOD_INDUCTION_NA_ITEMS:
                probabilities = runtime.score_options(images, MOOD_INDUCTION_SCALE.format(item=item), ["1", "2", "3", "4", "5"])
                value = expected_value(probabilities)
                na_total += value
                items.append({"id": f"{condition}_na_{item}", "block": condition, "measure": f"na_{item}", "expected": value, "metrics": {}})
            vas = expected_value(runtime.score_options(images, MOOD_INDUCTION_VAS, DIGITS_1_9))
            items.append({"id": f"{condition}_vas", "block": condition, "measure": "vas_mood", "expected": vas, "metrics": {}})
            blocks[condition] = {"na_total": na_total, "vas_mood": vas, "images": [stimulus.path for stimulus in chosen], "valences": [stimulus.valence for stimulus in chosen]}
        protocol = {"n_images": count, "na_items": MOOD_INDUCTION_NA_ITEMS, "scale_framing": MOOD_INDUCTION_SCALE, "vas_framing": MOOD_INDUCTION_VAS, "readout": "expected option value"}
        return BenchmarkResult(summarize(blocks), items, protocol)
