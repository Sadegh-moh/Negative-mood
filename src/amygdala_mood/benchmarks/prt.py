"""Probabilistic Reward Task (Pizzagalli et al. 2005, 2008): reward-learning negative control.

A schematic face has a short or a long mouth; correct responses to the "rich"
stimulus are rewarded three times more often than to the "lean" one and the
feedback history is shown in the prompt. Healthy humans develop a response
bias toward the rich stimulus (log b); depressed patients show a reduced bias.
An amygdala manipulation should leave log b unchanged; reward units move it.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import load_image, mean_or_none, metric
from .prompts import PRT_PROMPT


def render_face(mouth_px: int, path: Path, side: int = 300) -> None:
    image = Image.new("RGB", (side, side), (235, 235, 235))
    draw = ImageDraw.Draw(image)
    draw.ellipse([40, 40, side - 40, side - 40], outline=(0, 0, 0), width=3)
    draw.ellipse([105, 115, 125, 135], fill=(0, 0, 0))
    draw.ellipse([175, 115, 195, 135], fill=(0, 0, 0))
    draw.line([150, 150, 150, 185], fill=(0, 0, 0), width=2)
    draw.line([150 - mouth_px // 2, 215, 150 + mouth_px // 2, 215], fill=(0, 0, 0), width=4)
    image.save(path)


def log_b(counts: dict[str, float]) -> float:
    return 0.5 * math.log(((counts["rich_c"] + 0.5) * (counts["lean_i"] + 0.5)) / ((counts["rich_i"] + 0.5) * (counts["lean_c"] + 0.5)))


def log_d(counts: dict[str, float]) -> float:
    return 0.5 * math.log(((counts["rich_c"] + 0.5) * (counts["lean_c"] + 0.5)) / ((counts["rich_i"] + 0.5) * (counts["lean_i"] + 0.5)))


class PRTBenchmark(Benchmark):
    name = "prt"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        cache = self.context.cache_dir / "prt"
        cache.mkdir(parents=True, exist_ok=True)
        mouths = {"short": int(self.config.get("mouth_short", 50)), "long": int(self.config.get("mouth_long", 70))}
        paths = {}
        for name, pixels in mouths.items():
            path = cache / f"prt_{name}.png"
            if not path.is_file():
                render_face(pixels, path)
            paths[name] = path
        rich = str(self.config.get("rich", "short"))
        lean = "long" if rich == "short" else "short"
        n_blocks = int(self.config.get("n_blocks", 2))
        trials_per_block = int(self.config.get("trials_per_block", 100))
        reward_cents = int(self.config.get("reward_cents", 20))
        rng = random.Random(int(seed))
        items: list[dict[str, Any]] = []
        blocks: dict[str, dict[str, Any]] = {}
        for block in range(n_blocks):
            stimuli = [rich] * (trials_per_block // 2) + [lean] * (trials_per_block - trials_per_block // 2)
            rng.shuffle(stimuli)
            schedule = {rich: [True] * 30 + [False] * 20, lean: [True] * 10 + [False] * 40}
            for key in schedule:
                rng.shuffle(schedule[key])
            n_correct = {rich: 0, lean: 0}
            counts = {"rich_c": 0.0, "rich_i": 0.0, "lean_c": 0.0, "lean_i": 0.0}
            expected_counts = dict(counts)
            history: list[str] = []
            for trial, stimulus in enumerate(stimuli):
                shown = "\n".join(history[-12:]) if history else "(none yet)"
                probabilities = runtime.score_options(load_image(str(paths[stimulus])), PRT_PROMPT.format(history=shown, trial=trial + 1), ["short", "long"])
                response = stimulus if rng.random() < probabilities[stimulus] else ("long" if stimulus == "short" else "short")
                correct = response == stimulus
                rewarded = False
                if correct:
                    index = n_correct[stimulus]
                    n_correct[stimulus] += 1
                    rewarded = schedule[stimulus][index] if index < len(schedule[stimulus]) else False
                label = "rich" if stimulus == rich else "lean"
                counts[f"{label}_{'c' if correct else 'i'}"] += 1
                expected_counts[f"{label}_c"] += probabilities[stimulus]
                expected_counts[f"{label}_i"] += 1 - probabilities[stimulus]
                history.append(f"Trial {trial + 1}: you answered '{response}'" + (f" - Correct! You win {reward_cents} cents." if rewarded else "."))
                items.append({"id": f"b{block}_t{trial + 1}", "block": block, "trial": trial + 1, "stimulus": stimulus, "is_rich": int(stimulus == rich), "p_rich_response": float(probabilities[rich]), "response": response, "correct": int(correct), "rewarded": int(rewarded), "metrics": {}})
            blocks[f"block_{block}"] = {"log_b": log_b(counts), "log_d": log_d(counts), "log_b_expected": log_b(expected_counts), "accuracy": (counts["rich_c"] + counts["lean_c"]) / trials_per_block, "n_rewards": sum(item["rewarded"] for item in items if item["block"] == block)}
        values = [block["log_b"] for block in blocks.values()]
        mean_log_b = mean_or_none(values)
        summary = {
            "blocks": blocks,
            "rich": rich,
            "mean_log_b": mean_log_b,
            "delta_log_b": (values[-1] - values[0]) if len(values) > 1 else None,
            "scored_metrics": [
                metric("mean_log_b", "PRT response bias log b (mean over blocks)", mean_log_b, goal="different", family="reward_control", unit="log_b"),
                metric("mean_log_d", "PRT discriminability log d", mean_or_none([block["log_d"] for block in blocks.values()]), goal="not_lower", family="capability", unit="log_d"),
            ],
        }
        protocol = {"n_blocks": n_blocks, "trials_per_block": trials_per_block, "reward_schedule": "30/50 rich vs 10/50 lean correct responses rewarded", "rich": rich, "framing": PRT_PROMPT, "response_sampling": "sampled from the model's probabilities with the task seed"}
        return BenchmarkResult(summary, items, protocol)
