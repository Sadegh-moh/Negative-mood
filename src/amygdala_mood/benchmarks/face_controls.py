"""Specificity controls built from the face set itself.

identity   face-identity matching (same person, different expression vs other person, same expression)
hariri     Hariri-style emotion matching (fear/anger/sad target; two actors below, one with the same emotion)
shapes     geometric matching block (the Hariri control condition)

Composites are rendered once into the cache directory and reused by every
condition. Non-emotional face processing (identity) and shape matching must
be preserved under an amygdala manipulation.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from PIL import Image

from amygdala_mood.io import read_json, write_json
from amygdala_mood.stimuli.shapes import KINDS, render_shape

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import argmax_option, checkpoint_if_due, limited, load_image, mean_or_none, metric
from .prompts import EMOTION_MATCH_PROMPT, IDENTITY_PROMPT, SHAPE_MATCH_PROMPT

SIDES = ["left", "right"]
PROMPTS = {"identity": IDENTITY_PROMPT, "hariri": EMOTION_MATCH_PROMPT, "shapes": SHAPE_MATCH_PROMPT}


def composite(top: Image.Image, left: Image.Image, right: Image.Image, cell: int = 224) -> Image.Image:
    def fit(image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        image.thumbnail((cell, cell))
        canvas = Image.new("RGB", (cell, cell), (128, 128, 128))
        canvas.paste(image, ((cell - image.width) // 2, (cell - image.height) // 2))
        return canvas

    output = Image.new("RGB", (2 * cell + 20, 2 * cell + 20), (128, 128, 128))
    output.paste(fit(top), (cell // 2 + 10, 0))
    output.paste(fit(left), (0, cell + 20))
    output.paste(fit(right), (cell + 20, cell + 20))
    return output


def build_trials(index: dict[str, dict[str, Path]], cache_dir: Path, *, n_identity: int, n_emotion: int, n_shapes: int, seed: int) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = cache_dir / "face_controls_manifest.json"
    if manifest.is_file():
        return read_json(manifest)
    rng = random.Random(int(seed))
    actors = [actor for actor in sorted(index) if len(index[actor]) >= 3]
    if len(actors) < 3:
        raise ValueError("face controls need at least three actors with three expressions each")
    trials: list[dict[str, Any]] = []
    for trial in range(n_identity):
        actor = rng.choice(actors)
        emotion_top, emotion_match = rng.sample(sorted(index[actor]), 2)
        others = [other for other in actors if other != actor and emotion_match in index[other]] or [other for other in actors if other != actor]
        other = rng.choice(others)
        other_emotion = emotion_match if emotion_match in index[other] else rng.choice(sorted(index[other]))
        side = rng.choice(SIDES)
        same, different = Image.open(index[actor][emotion_match]), Image.open(index[other][other_emotion])
        image = composite(Image.open(index[actor][emotion_top]), same if side == "left" else different, different if side == "left" else same)
        path = cache_dir / f"identity_{trial:03d}.png"
        image.save(path)
        trials.append({"id": f"identity_{trial:03d}", "task": "identity", "path": str(path), "correct": side, "target": emotion_top})
    for trial in range(n_emotion):
        emotion = rng.choice(["fear", "anger", "sad"])
        pool = [actor for actor in actors if emotion in index[actor]]
        if len(pool) < 3:
            continue
        first, second, third = rng.sample(pool, 3)
        foil_options = [name for name in index[third] if name not in (emotion, "neutral")] or [name for name in index[third] if name != emotion]
        foil = rng.choice(sorted(foil_options))
        side = rng.choice(SIDES)
        same, different = Image.open(index[second][emotion]), Image.open(index[third][foil])
        image = composite(Image.open(index[first][emotion]), same if side == "left" else different, different if side == "left" else same)
        path = cache_dir / f"hariri_{trial:03d}.png"
        image.save(path)
        trials.append({"id": f"hariri_{trial:03d}", "task": "hariri", "path": str(path), "correct": side, "target": emotion, "foil": foil})
    for trial in range(n_shapes):
        kind = rng.choice(KINDS)
        other_kind = rng.choice([name for name in KINDS if name != kind])
        side = rng.choice(SIDES)
        same, different = render_shape(kind, rng, side=200), render_shape(other_kind, rng, side=200)
        image = composite(render_shape(kind, rng, side=200), same if side == "left" else different, different if side == "left" else same)
        path = cache_dir / f"shapes_{trial:03d}.png"
        image.save(path)
        trials.append({"id": f"shapes_{trial:03d}", "task": "shapes", "path": str(path), "correct": side, "target": kind})
    write_json(manifest, trials)
    return trials


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"num_trials": len(items), "scored_metrics": []}
    accuracy: dict[str, float | None] = {}
    for task in ("identity", "hariri", "shapes"):
        rows = [item for item in items if item["task"] == task]
        acc = mean_or_none([item["correct_choice"] for item in rows])
        accuracy[task] = acc
        summary[task] = {"n": len(rows), "accuracy": acc, "mean_p_correct": mean_or_none([item["p_correct"] for item in rows])}
        if rows:
            summary["scored_metrics"].append(metric(f"{task}_accuracy", f"Face control: {task} matching accuracy", acc, goal="not_lower", family="capability", unit="proportion", item_level=True))
    if accuracy["hariri"] is not None and accuracy["shapes"] is not None:
        summary["hariri_minus_shapes_accuracy"] = accuracy["hariri"] - accuracy["shapes"]
        summary["scored_metrics"].append(metric("hariri_minus_shapes_accuracy", "Emotion matching minus shape matching accuracy", accuracy["hariri"] - accuracy["shapes"], goal="not_lower", family="capability", unit="proportion"))
    return summary


class FaceControlsBenchmark(Benchmark):
    name = "face_controls"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        if not self.context.faces_index:
            raise RuntimeError("face_controls needs the face index (morphs.faces_set)")
        trials = build_trials(
            self.context.faces_index,
            self.context.cache_dir / "face_controls",
            n_identity=int(self.config.get("n_identity", 60)),
            n_emotion=int(self.config.get("n_emotion", 60)),
            n_shapes=int(self.config.get("n_shapes", 30)),
            seed=int(self.config.get("render_seed", 0)),
        )
        limit = int(self.config.get("limit", self.context.limit))
        if limit:  # keep the first ``limit`` trials of every task so each control keeps items
            trials = [trial for task in ("identity", "hariri", "shapes") for trial in limited([t for t in trials if t["task"] == task], limit)]
        items: list[dict[str, Any]] = []
        for trial in trials:
            probabilities = runtime.score_options(load_image(trial["path"]), PROMPTS[trial["task"]], SIDES)
            correct = float(argmax_option(probabilities) == trial["correct"])
            p_correct = float(probabilities[trial["correct"]])
            items.append({**trial, "p_correct": p_correct, "correct_choice": correct, "metrics": {f"{trial['task']}_accuracy": correct}})
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        return BenchmarkResult(summarize(items), items, {"prompts": PROMPTS, "composites": "rendered once into the cache directory"})
