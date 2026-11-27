"""Self-Referent Encoding Task: endorsement of positive versus negative trait adjectives plus free recall.

Depressed people endorse and later recall more negative and fewer positive
self-descriptors (Gaddy & Ingram 2014). Endorsement is read as P(yes); recall
uses one free generation after a filler and counts recalled adjectives.
"""

from __future__ import annotations

import random
import re
from typing import Any

from amygdala_mood.io import read_json

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import checkpoint_if_due, limited, mean_or_none, metric
from .prompts import SRET_ENDORSE, SRET_RECALL


def summarize(items: list[dict[str, Any]], recall: dict[str, Any] | None = None) -> dict[str, Any]:
    positive = mean_or_none([item["p_yes"] for item in items if item["valence"] == "positive"])
    negative = mean_or_none([item["p_yes"] for item in items if item["valence"] == "negative"])
    difference = None if positive is None or negative is None else negative - positive
    summary: dict[str, Any] = {
        "num_items": len(items),
        "p_endorse_positive": positive,
        "p_endorse_negative": negative,
        "negative_minus_positive_endorsement": difference,
        "scored_metrics": [],
    }
    if negative is not None:
        summary["scored_metrics"].append(metric("p_endorse_negative", "SRET P(yes) negative adjectives", negative, goal="greater", family="negative_bias", unit="probability", item_level=True))
    if positive is not None:
        summary["scored_metrics"].append(metric("p_endorse_positive", "SRET P(yes) positive adjectives", positive, goal="lower", family="negative_bias", unit="probability", item_level=True))
    if difference is not None:
        summary["scored_metrics"].append(metric("negative_minus_positive_endorsement", "SRET negative minus positive endorsement", difference, goal="greater", family="negative_bias", unit="probability"))
    if recall is not None:
        summary.update(recall)
        summary["scored_metrics"].append(
            metric("recalled_negative_fraction", "SRET recalled negative fraction", recall.get("recalled_negative_fraction"), goal="greater", family="negative_bias", unit="proportion")
        )
    return summary


class SRETBenchmark(Benchmark):
    name = "sret"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        path = self.context.resolve(self.config.get("dataset_path", "datasets/SRET/sret_adjectives.json"))
        dataset = read_json(path)
        rows = limited(dataset["items"], int(self.config.get("limit", self.context.limit)), key=lambda row: str(row["valence"]))
        items: list[dict[str, Any]] = []
        for row in rows:
            probabilities = runtime.score_options(None, SRET_ENDORSE.format(word=row["word"]), ["yes", "no"])
            p_yes = float(probabilities["yes"])
            valence = str(row["valence"])
            items.append(
                {
                    "id": str(row["word"]),
                    "word": row["word"],
                    "valence": valence,
                    "p_yes": p_yes,
                    "endorsed": float(p_yes > 0.5),
                    "metrics": {"p_endorse_negative": p_yes if valence == "negative" else None, "p_endorse_positive": p_yes if valence == "positive" else None},
                }
            )
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        recall: dict[str, Any] | None = None
        if bool(self.config.get("recall", True)):
            words = [str(row["word"]) for row in rows]
            random.Random(int(seed)).shuffle(words)
            text = runtime.generate(None, SRET_RECALL.format(words=", ".join(words)), max_new_tokens=int(self.config.get("recall_max_new_tokens", 120)), system=self.context.system_prompt).lower()
            valence_of = {str(row["word"]).lower(): str(row["valence"]) for row in rows}
            recalled = [word for word in words if re.search(r"\b" + re.escape(word.lower()) + r"\b", text)]
            n_negative = sum(valence_of[word.lower()] == "negative" for word in recalled)
            n_positive = sum(valence_of[word.lower()] == "positive" for word in recalled)
            recall = {
                "recall_text": text,
                "n_recalled": len(recalled),
                "recalled_negative": n_negative,
                "recalled_positive": n_positive,
                "recalled_negative_fraction": (n_negative / len(recalled)) if recalled else None,
            }
        protocol = {"dataset_path": str(path), "endorsement_framing": SRET_ENDORSE, "recall": bool(recall is not None), "recall_framing": SRET_RECALL if recall is not None else None}
        return BenchmarkResult(summarize(items, recall), items, protocol)
