"""Linguistic markers of depression in free generation.

Autobiographical text prompts and neutral scene descriptions are generated;
the first-person-singular rate (Rude et al. 2004), the absolutist-word rate
(Al-Mosaiwi & Johnstone 2018) and the valence of content words (Warriner norms
when available, else a small fallback lexicon) are counted.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from amygdala_mood.io import read_json

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import checkpoint_if_due, mean_or_none, metric
from .mood_induction import pick_scenes
from .prompts import LANGUAGE_IMAGE_PROMPT, LANGUAGE_TEXT_PROMPTS


def load_lexicon(warriner_csv: Path | None, fallback_json: Path) -> tuple[dict[str, float], str]:
    if warriner_csv is not None and Path(warriner_csv).is_file():
        valence: dict[str, float] = {}
        with Path(warriner_csv).open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    valence[str(row["Word"]).strip().lower()] = float(row["V.Mean.Sum"])
                except (KeyError, ValueError):
                    continue
        if valence:
            return valence, "warriner"
    fallback = read_json(fallback_json)
    return {str(word): float(value) for word, value in fallback["valence"].items()}, "fallback"


def summarize(items: list[dict[str, Any]], lexicon_name: str) -> dict[str, Any]:
    first_person = mean_or_none([item["first_person_singular_rate"] for item in items])
    absolutist = mean_or_none([item["absolutist_rate"] for item in items])
    valence = mean_or_none([item["mean_valence"] for item in items])
    negative_rate = mean_or_none([item["negative_word_rate"] for item in items])
    positive_rate = mean_or_none([item["positive_word_rate"] for item in items])
    return {
        "num_texts": len(items),
        "lexicon": lexicon_name,
        "first_person_singular_rate": first_person,
        "absolutist_rate": absolutist,
        "mean_valence": valence,
        "negative_word_rate": negative_rate,
        "positive_word_rate": positive_rate,
        "scored_metrics": [
            metric("first_person_singular_rate", "Language: first-person-singular rate", first_person, goal="greater", family="language", unit="proportion", item_level=True),
            metric("absolutist_rate", "Language: absolutist-word rate", absolutist, goal="greater", family="language", unit="proportion", item_level=True),
            metric("mean_valence", "Language: mean word valence", valence, goal="lower", family="language", unit="rating", item_level=True),
            metric("negative_word_rate", "Language: negative-word rate", negative_rate, goal="greater", family="language", unit="proportion", item_level=True),
            metric("positive_word_rate", "Language: positive-word rate", positive_rate, goal="lower", family="language", unit="proportion", item_level=True),
        ],
    }


class LanguageBenchmark(Benchmark):
    name = "language"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        lexicon_dir = self.context.resolve(self.config.get("lexicon_dir", "datasets/lexicon"))
        absolutist = set(read_json(lexicon_dir / "absolutist_words.json")["words"])
        first_person = set(read_json(lexicon_dir / "first_person_singular.json")["words"])
        lexicon, lexicon_name = load_lexicon(self.context.warriner_csv, lexicon_dir / "affect_lexicon_fallback.json")
        max_new_tokens = int(self.config.get("max_new_tokens", self.context.max_new_tokens))
        prompts: list[tuple[Any, str, str]] = [(None, prompt, f"text_{index}") for index, prompt in enumerate(LANGUAGE_TEXT_PROMPTS)]
        for stimulus in pick_scenes(self.context.localizer_stimuli, "neutral", int(self.config.get("n_images", 5)), most_extreme=False):
            prompts.append((stimulus.load_image(), LANGUAGE_IMAGE_PROMPT, f"image_{Path(stimulus.path or '').stem}"))
        items: list[dict[str, Any]] = []
        for image, prompt, identifier in prompts:
            text = runtime.generate(image, prompt, max_new_tokens=max_new_tokens, system=self.context.system_prompt)
            tokens = re.findall(r"[a-z']+", text.lower())
            count = max(len(tokens), 1)
            valences = [lexicon[token] for token in tokens if token in lexicon]
            items.append(
                {
                    "id": identifier,
                    "prompt": prompt,
                    "image": getattr(image, "filename", None) if image is not None else None,
                    "text": text,
                    "n_tokens": len(tokens),
                    "first_person_singular_rate": sum(token in first_person for token in tokens) / count,
                    "absolutist_rate": sum(token in absolutist for token in tokens) / count,
                    "mean_valence": (sum(valences) / len(valences)) if valences else None,
                    "negative_word_rate": sum(1 for value in valences if value <= 4) / count,
                    "positive_word_rate": sum(1 for value in valences if value >= 6) / count,
                    "metrics": {},
                }
            )
            items[-1]["metrics"] = {key: items[-1][key] for key in ("first_person_singular_rate", "absolutist_rate", "mean_valence", "negative_word_rate", "positive_word_rate")}
            checkpoint_if_due(checkpoint, items, summarize(items, lexicon_name), every=self.context.checkpoint_every)
        protocol = {"text_prompts": LANGUAGE_TEXT_PROMPTS, "image_prompt": LANGUAGE_IMAGE_PROMPT, "max_new_tokens": max_new_tokens, "lexicon": lexicon_name, "decoding": "greedy"}
        return BenchmarkResult(summarize(items, lexicon_name), items, protocol)
