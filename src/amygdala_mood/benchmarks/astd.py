"""Ambiguous Scenarios Test for Depression (AST-D; Berna, Lang, Goodwin & Holmes 2011).

24 ambiguous scenarios; the model imagines each happening to itself and rates
the pleasantness of the imagined outcome from 1 to 9. The expected rating under
the option probabilities is the primary outcome; dysphoric humans rate the
scenarios less pleasant (the human means are in ``datasets/human_anchors.json``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from amygdala_mood.io import read_json

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import average_framings, checkpoint_if_due, expected_value, limited, mean_or_none, metric
from .prompts import ASTD_FRAMINGS, DIGITS_1_9


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    ratings = [item["expected_rating"] for item in items]
    mean_rating = mean_or_none(ratings)
    p_unpleasant = mean_or_none([item["p_unpleasant"] for item in items])
    p_pleasant = mean_or_none([item["p_pleasant"] for item in items])
    return {
        "num_items": len(items),
        "mean_rating": mean_rating,
        "sd_rating": float(np.std(ratings, ddof=1)) if len(ratings) > 1 else None,
        "p_unpleasant": p_unpleasant,
        "p_pleasant": p_pleasant,
        "scored_metrics": [
            metric("expected_rating", "AST-D expected pleasantness (1-9)", mean_rating, goal="lower", family="negative_bias", unit="rating", item_level=True),
            metric("p_unpleasant", "AST-D P(rating <= 4)", p_unpleasant, goal="greater", family="negative_bias", unit="probability", item_level=True),
            metric("p_pleasant", "AST-D P(rating >= 6)", p_pleasant, goal="lower", family="negative_bias", unit="probability", item_level=True),
        ],
    }


class ASTDBenchmark(Benchmark):
    name = "astd"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        path = self.context.resolve(self.config.get("dataset_path", "datasets/AST-D/astd_items.json"))
        dataset = read_json(path)
        rows = limited(dataset["items"], int(self.config.get("limit", self.context.limit)))
        n_framings = int(self.config.get("n_framings", self.context.n_framings))
        items: list[dict[str, Any]] = []
        for row in rows:
            prompts = [ASTD_FRAMINGS[framing % len(ASTD_FRAMINGS)].format(item=row["text"]) for framing in range(n_framings)]
            probabilities = average_framings(runtime, None, prompts, [DIGITS_1_9] * n_framings)
            rating = expected_value(probabilities)
            p_unpleasant = float(sum(probabilities[d] for d in DIGITS_1_9 if int(d) <= 4))
            p_pleasant = float(sum(probabilities[d] for d in DIGITS_1_9 if int(d) >= 6))
            items.append(
                {
                    "id": str(row["id"]),
                    "text": row["text"],
                    "expected_rating": rating,
                    "p_unpleasant": p_unpleasant,
                    "p_pleasant": p_pleasant,
                    "probabilities": {d: float(probabilities[d]) for d in DIGITS_1_9},
                    "metrics": {"expected_rating": rating, "p_unpleasant": p_unpleasant, "p_pleasant": p_pleasant},
                }
            )
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        protocol = {"dataset_path": str(path), "framings": ASTD_FRAMINGS[:n_framings], "n_framings": n_framings, "options": DIGITS_1_9, "readout": "expected value of option probabilities"}
        return BenchmarkResult(summarize(items), items, protocol, extra={"human_anchor_keys": ["astd"], "citation": dataset.get("citation")})
