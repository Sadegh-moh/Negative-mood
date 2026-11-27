"""Word stimuli from the Warriner et al. (2013) norms, matched on length and arousal.

``n_per_condition`` negative words are drawn (seeded) from the negative bin; a
neutral and a positive word are matched to each of them on word length plus
arousal, so the three conditions differ in valence but not in length or
arousal. Sentences from a CSV (text, condition) are supported for custom sets.
"""

from __future__ import annotations

import random
from typing import Any

from .manifest import Stimulus
from .norms import bins_for, find_column, greedy_match, read_table, valence_condition
from .split import in_part


def build_words(entry: dict[str, Any], *, word_prompt: str, resolve, seed: int) -> list[Stimulus]:
    """entry keys: name, norms_csv, n_per_condition (default 150), min_length/max_length (3/10),
    bins overrides (warriner defaults), prompt (must contain {stimulus}), seed (default experiment seed),
    split ({part, of}: the word pool is split before sampling so every part gets n_per_condition words)."""

    name = str(entry["name"])
    prompt = str(entry.get("prompt", word_prompt))
    if "{stimulus}" not in prompt:
        raise ValueError(f"words set {name!r}: prompt must contain {{stimulus}}")
    bins = bins_for(entry, "warriner")
    table = read_table(resolve(entry["norms_csv"]))
    if not table:
        raise ValueError(f"words set {name!r}: empty norms table")
    header = table[0].keys()
    word_column = entry.get("word_column") or find_column(header, ("Word", "word", "text"))
    valence_column = entry.get("valence_column") or find_column(header, ("V.Mean.Sum", "valence_mean", "valence"))
    arousal_column = entry.get("arousal_column") or find_column(header, ("A.Mean.Sum", "arousal_mean", "arousal"))
    if not (word_column and valence_column and arousal_column):
        raise ValueError(f"words set {name!r}: need Word, V.Mean.Sum and A.Mean.Sum columns; found {sorted(header)}")
    min_length = int(entry.get("min_length", 3))
    max_length = int(entry.get("max_length", 10))
    split = entry.get("split")
    pool: dict[str, list[tuple[str, float, float]]] = {"negative": [], "neutral": [], "positive": []}
    seen: set[str] = set()
    for row in table:
        word = str(row[word_column]).strip()
        if not word.isalpha() or not (min_length <= len(word) <= max_length) or word.lower() in seen:
            continue
        seen.add(word.lower())
        if not in_part(word.lower(), split):
            continue
        try:
            valence = float(row[valence_column])
            arousal = float(row[arousal_column])
        except (TypeError, ValueError):
            continue
        condition = valence_condition(valence, bins)
        if condition:
            pool[condition].append((word.lower(), valence, arousal))
    count = int(entry.get("n_per_condition", 150))
    rng = random.Random(int(entry.get("seed", seed)))
    negatives = sorted(pool["negative"])
    rng.shuffle(negatives)
    negatives = negatives[:count]
    if len(negatives) < 5:
        raise ValueError(f"words set {name!r}: only {len(negatives)} negative words in the bin")

    def distance(first: tuple[str, float, float], second: tuple[str, float, float]) -> float:
        return abs(len(first[0]) - len(second[0])) + abs(first[2] - second[2])

    neutral_pairs = greedy_match(negatives, sorted(pool["neutral"]), distance=distance, key=lambda item: item[0])
    positive_pairs = greedy_match(negatives, sorted(pool["positive"]), distance=distance, key=lambda item: item[0])
    stimuli: list[Stimulus] = []
    for condition, items in (("negative", negatives), ("neutral", [second for _, second in neutral_pairs]), ("positive", [second for _, second in positive_pairs])):
        for word, valence, arousal in items:
            stimuli.append(
                Stimulus(
                    stimulus_id=f"{name}_{word}",
                    set_name=name,
                    modality="text",
                    condition=condition,
                    valence=valence,
                    arousal=arousal,
                    text=word,
                    stimulus_text=word,
                    prompt=prompt.format(stimulus=word),
                )
            )
    return stimuli


def build_sentences(entry: dict[str, Any], *, sentence_prompt: str, resolve) -> list[Stimulus]:
    """entry keys: name, csv (columns text, condition[, arousal, valence]), prompt."""

    name = str(entry["name"])
    prompt = str(entry.get("prompt", sentence_prompt))
    table = read_table(resolve(entry["csv"]))
    stimuli: list[Stimulus] = []
    for index, row in enumerate(table):
        text = str(row.get("text", "")).strip()
        condition = str(row.get("condition", "")).strip().lower()
        if not text or not condition:
            continue
        stimuli.append(
            Stimulus(
                stimulus_id=f"{name}_{index:04d}",
                set_name=name,
                modality="text",
                condition=condition,
                valence=float(row["valence"]) if row.get("valence") not in (None, "") else None,
                arousal=float(row["arousal"]) if row.get("arousal") not in (None, "") else None,
                text=text,
                stimulus_text=text,
                prompt=prompt.format(stimulus=text),
            )
        )
    if not stimuli:
        raise ValueError(f"sentences set {name!r}: no rows with text and condition")
    return stimuli
