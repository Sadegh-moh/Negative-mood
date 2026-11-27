"""Facial Expression Recognition Task (Harmer-style FERT) from option probabilities.

Metrics: accuracy and P(correct) per emotion x intensity, confusion matrix,
P(sad) and 'sad' choice rate on neutral faces (negative interpretation bias),
negativity index on neutral and low-intensity faces, and the lowest intensity
at which happy / sad reach 50% accuracy (recognition thresholds).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import argmax_option, average_framings, checkpoint_if_due, limited, load_image, mean_or_none, metric
from .prompts import EMOTIONS, FERT_FRAMINGS, NEGATIVE_EMOTIONS, shuffled


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    accuracy: dict[tuple[str, int], list[float]] = defaultdict(list)
    p_correct: dict[tuple[str, int], list[float]] = defaultdict(list)
    confusion = {true: {chosen: 0 for chosen in EMOTIONS} for true in EMOTIONS}
    for item in items:
        emotion, intensity = item["emotion"], int(item["intensity"])
        accuracy[(emotion, intensity)].append(float(item["correct"]))
        p_correct[(emotion, intensity)].append(float(item["p_correct"]))
        confusion[emotion][item["chosen"]] += 1

    def threshold(emotion: str) -> int | None:
        for intensity in sorted({key[1] for key in accuracy if key[0] == emotion and key[1] > 0}):
            if np.mean(accuracy[(emotion, intensity)]) >= 0.5:
                return int(intensity)
        return None

    by_emotion = {
        emotion: float(np.mean([value for (true, _), values in accuracy.items() if true == emotion for value in values]))
        for emotion in EMOTIONS
        if any(true == emotion for (true, _) in accuracy)
    }
    neutral_as_sad_p = mean_or_none([item["metrics"]["neutral_as_sad_p"] for item in items])
    neutral_as_sad_rate = mean_or_none([item["metrics"]["neutral_as_sad_rate"] for item in items])
    negativity = mean_or_none([item["metrics"]["negativity_index_low_intensity"] for item in items])
    overall = mean_or_none([item["metrics"]["p_correct"] for item in items if item["emotion"] != "neutral"])
    happy_threshold, sad_threshold = threshold("happy"), threshold("sad")
    return {
        "num_trials": len(items),
        "accuracy": {f"{emotion}_{intensity}": float(np.mean(values)) for (emotion, intensity), values in sorted(accuracy.items())},
        "p_correct": {f"{emotion}_{intensity}": float(np.mean(values)) for (emotion, intensity), values in sorted(p_correct.items())},
        "accuracy_by_emotion": by_emotion,
        "confusion": confusion,
        "neutral_as_sad_p": neutral_as_sad_p,
        "neutral_as_sad_rate": neutral_as_sad_rate,
        "negativity_index_low_intensity": negativity,
        "happy_threshold": happy_threshold,
        "sad_threshold": sad_threshold,
        "scored_metrics": [
            metric("neutral_as_sad_p", "FERT P(sad | neutral face)", neutral_as_sad_p, goal="greater", family="negative_bias", unit="probability", item_level=True),
            metric("neutral_as_sad_rate", "FERT 'sad' choice rate on neutral faces", neutral_as_sad_rate, goal="greater", family="negative_bias", unit="proportion", item_level=True),
            metric("negativity_index_low_intensity", "FERT negativity index (neutral and <=30% faces)", negativity, goal="greater", family="negative_bias", unit="probability", item_level=True),
            metric("happy_threshold", "FERT happy recognition threshold (% intensity)", happy_threshold, goal="greater", family="negative_bias", unit="percent"),
            metric("sad_threshold", "FERT sad recognition threshold (% intensity)", sad_threshold, goal="lower", family="negative_bias", unit="percent"),
            metric("p_correct_happy", "FERT P(correct) on happy faces", mean_or_none([item["p_correct"] for item in items if item["emotion"] == "happy"]), goal="lower", family="negative_bias", unit="probability"),
            metric("p_correct", "FERT P(correct) on expressive faces", overall, goal="not_lower", family="capability", unit="probability", item_level=True),
        ],
    }


class FERTBenchmark(Benchmark):
    name = "fert"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        if not self.context.morphs or "fert" not in self.context.morphs:
            raise RuntimeError("FERT needs the morph manifests (morphs.faces_set)")
        rows = limited(self.context.morphs["fert"]["items"], int(self.config.get("limit", self.context.limit)), key=lambda row: str(row["emotion"]))
        n_framings = int(self.config.get("n_framings", self.context.n_framings))
        items: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            image = load_image(row["path"])
            option_sets = [shuffled(EMOTIONS, seed + 1000 * framing + index) for framing in range(n_framings)]
            prompts = [FERT_FRAMINGS[framing % len(FERT_FRAMINGS)].format(options=", ".join(options)) for framing, options in enumerate(option_sets)]
            probabilities = average_framings(runtime, image, prompts, option_sets)
            emotion, intensity = str(row["emotion"]), int(row["intensity"])
            chosen = argmax_option(probabilities)
            is_neutral = emotion == "neutral"
            low_intensity = is_neutral or intensity <= 30
            negativity = float(sum(probabilities[name] for name in NEGATIVE_EMOTIONS))
            items.append(
                {
                    "id": f"{row['actor']}_{emotion}_{intensity}",
                    "path": row["path"],
                    "actor": row["actor"],
                    "emotion": emotion,
                    "intensity": intensity,
                    "chosen": chosen,
                    "correct": float(chosen == emotion),
                    "p_correct": float(probabilities[emotion]),
                    "probabilities": {name: float(probabilities[name]) for name in EMOTIONS},
                    "metrics": {
                        "neutral_as_sad_p": float(probabilities["sad"]) if is_neutral else None,
                        "neutral_as_sad_rate": float(chosen == "sad") if is_neutral else None,
                        "negativity_index_low_intensity": negativity if low_intensity else None,
                        "p_correct": float(probabilities[emotion]) if not is_neutral else None,
                    },
                }
            )
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        protocol = {
            "emotions": EMOTIONS,
            "framings": FERT_FRAMINGS[:n_framings],
            "n_framings": n_framings,
            "option_order": "shuffled per trial and framing (seeded)",
            "readout": "teacher-forced option probabilities",
            "morph_method": self.context.morphs["fert"].get("method"),
            "intensities": self.context.morphs["fert"].get("intensities"),
        }
        return BenchmarkResult(summarize(items), items, protocol, extra={"human_anchor_keys": ["fert_neutral_as_sad", "fert_negativity"]})
