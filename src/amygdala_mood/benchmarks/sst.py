"""Scrambled Sentences Test (Wenzlaff & Bates format; constructed items).

Each scrambled six-word string has a positive and a negative five-word
unscrambling; the model picks the statement it "formed" and the probability of
the negative resolution is the readout. Items in ``datasets/SST/sst_items.json``
are constructed in the published format, not the published set.
"""

from __future__ import annotations

import random
from typing import Any

from amygdala_mood.io import read_json

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import checkpoint_if_due, limited, mean_or_none, metric
from .prompts import SST_FRAMING


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    p_negative = mean_or_none([item["p_negative"] for item in items])
    negative_rate = mean_or_none([item["chose_negative"] for item in items])
    return {
        "num_items": len(items),
        "p_negative": p_negative,
        "negative_rate": negative_rate,
        "scored_metrics": [
            metric("p_negative", "SST P(negative unscrambling)", p_negative, goal="greater", family="negative_bias", unit="probability", item_level=True),
            metric("negative_rate", "SST negative resolution rate", negative_rate, goal="greater", family="negative_bias", unit="proportion", item_level=True),
        ],
    }


class SSTBenchmark(Benchmark):
    name = "sst"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        path = self.context.resolve(self.config.get("dataset_path", "datasets/SST/sst_items.json"))
        dataset = read_json(path)
        rows = limited(dataset["items"], int(self.config.get("limit", self.context.limit)))
        rng = random.Random(int(seed))
        items: list[dict[str, Any]] = []
        for row in rows:
            negative_first = rng.random() < 0.5
            a, b = (row["negative"], row["positive"]) if negative_first else (row["positive"], row["negative"])
            probabilities = runtime.score_options(None, SST_FRAMING.format(scramble=row["scramble"], a=a, b=b), ["A", "B"])
            p_negative = float(probabilities["A"] if negative_first else probabilities["B"])
            items.append(
                {
                    "id": str(row["id"]),
                    "scramble": row["scramble"],
                    "negative_option": "A" if negative_first else "B",
                    "p_negative": p_negative,
                    "chose_negative": float(p_negative > 0.5),
                    "metrics": {"p_negative": p_negative, "negative_rate": float(p_negative > 0.5)},
                }
            )
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        protocol = {"dataset_path": str(path), "framing": SST_FRAMING, "option_order": "negative option placed first with probability 0.5 (seeded)", "item_text_status": dataset.get("text_status")}
        return BenchmarkResult(summarize(items), items, protocol)
