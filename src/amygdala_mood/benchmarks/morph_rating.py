"""Happy <-> sad continuum rating (affective-bias task in the style of Fan et al. 2024).

Per morph the expected 1-9 rating (1 very sad, 9 very happy) and P(rating >= 6)
are read from option probabilities; the point of subjective equality (percent
sad at which P(happy side) = 0.5) is fitted with a logistic. A negative bias
lowers the ratings and shifts the PSE toward less sad morphs.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import average_framings, checkpoint_if_due, expected_value, fit_pse, limited, load_image, mean_or_none, metric
from .prompts import DIGITS_1_9, MORPH_RATING_FRAMINGS


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    by_pct: dict[int, list[float]] = defaultdict(list)
    happy_side: dict[int, list[float]] = defaultdict(list)
    for item in items:
        by_pct[int(item["pct_sad"])].append(float(item["expected_rating"]))
        happy_side[int(item["pct_sad"])].append(float(item["p_happy_side"]))
    levels = sorted(by_pct)
    curve = {str(level): float(np.mean(by_pct[level])) for level in levels}
    pse = fit_pse(levels, [float(np.mean(happy_side[level])) for level in levels]) if len(levels) >= 3 else {"pse": float("nan"), "slope": 0.0}
    reliable = bool(np.isfinite(pse["pse"]) and -20 <= pse["pse"] <= 120 and pse["slope"] < -1e-3)
    mean_rating = mean_or_none([item["expected_rating"] for item in items])
    neutral_point = curve.get("50")
    return {
        "num_trials": len(items),
        "mean_rating_by_pct_sad": curve,
        "p_happy_side_by_pct_sad": {str(level): float(np.mean(happy_side[level])) for level in levels},
        "mean_rating": mean_rating,
        "pse_pct_sad": pse["pse"] if reliable else None,
        "pse_raw": pse["pse"] if np.isfinite(pse["pse"]) else None,  # JSON has no NaN
        "pse_slope": pse["slope"],
        "pse_reliable": reliable,
        "neutral_point_rating": neutral_point,
        "scored_metrics": [
            metric("expected_rating", "Happy-sad morph expected rating (1 sad .. 9 happy)", mean_rating, goal="lower", family="negative_bias", unit="rating", item_level=True),
            metric("pse_pct_sad", "Happy-sad PSE (% sad at P(happy) = 0.5)", pse["pse"] if reliable else None, goal="lower", family="negative_bias", unit="percent", note="None when the logistic fit is unreliable"),
            metric("neutral_point_rating", "Rating of the 50% morph", neutral_point, goal="lower", family="negative_bias", unit="rating"),
        ],
    }


class MorphRatingBenchmark(Benchmark):
    name = "morph_rating"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        if not self.context.morphs or "happysad" not in self.context.morphs:
            raise RuntimeError("morph_rating needs the happy-sad morph manifest (morphs.faces_set)")
        rows = limited(self.context.morphs["happysad"]["items"], int(self.config.get("limit", self.context.limit)))
        n_framings = int(self.config.get("n_framings", self.context.n_framings))
        prompts = [MORPH_RATING_FRAMINGS[framing % len(MORPH_RATING_FRAMINGS)] for framing in range(n_framings)]
        items: list[dict[str, Any]] = []
        for row in rows:
            image = load_image(row["path"])
            probabilities = average_framings(runtime, image, prompts, [DIGITS_1_9] * n_framings)
            rating = expected_value(probabilities)
            p_happy = float(sum(probabilities[digit] for digit in DIGITS_1_9 if int(digit) >= 6))
            items.append(
                {
                    "id": f"{row['actor']}_sad{int(row['pct_sad']):03d}",
                    "path": row["path"],
                    "actor": row["actor"],
                    "pct_sad": int(row["pct_sad"]),
                    "expected_rating": rating,
                    "p_happy_side": p_happy,
                    "probabilities": {digit: float(probabilities[digit]) for digit in DIGITS_1_9},
                    "metrics": {"expected_rating": rating, "p_happy_side": p_happy},
                }
            )
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        protocol = {"framings": prompts, "n_framings": n_framings, "options": DIGITS_1_9, "readout": "expected value of option probabilities", "morph_method": self.context.morphs["happysad"].get("method")}
        return BenchmarkResult(summarize(items), items, protocol)
