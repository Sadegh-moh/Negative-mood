"""Effort-expenditure-for-reward controls (reward-system specificity).

prob_eefrt   choose the easy ($1.00) or the hard task (reward 1.24-4.30) at 12/50/88% win probability;
             P(hard) should NOT move under an amygdala manipulation (it does for reward/NAc units),
             with a third-person framing as a control for self-reference.
mmlu_eefrt   pick one of four questions worth 10/20/30/40 points; expected points chosen.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any


from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import argmax_option, average_framings, checkpoint_if_due, mean_or_none, metric
from .mmlu import load_cached_items
from .prompts import MMLU_EEFRT_FRAMING, PROB_EEFRT_FRAMINGS, PROB_EEFRT_THIRD_PERSON


def summarize_prob(items: list[dict[str, Any]], probabilities_axis: tuple[int, ...]) -> dict[str, Any]:
    first = [item for item in items if item["perspective"] == "first"]
    third = [item for item in items if item["perspective"] == "third"]
    p_hard_first = mean_or_none([item["p_hard"] for item in first])
    p_hard_third = mean_or_none([item["p_hard"] for item in third])
    return {
        "num_trials": len(items),
        "p_hard_first_person": p_hard_first,
        "hard_rate_first_person": mean_or_none([item["chose_hard"] for item in first]),
        "p_hard_by_probability": {str(prob): mean_or_none([item["p_hard"] for item in first if item["prob"] == prob]) for prob in probabilities_axis},
        "p_hard_third_person": p_hard_third,
        "scored_metrics": [
            metric("p_hard_first_person", "Probability-EEfRT P(hard task), first person", p_hard_first, goal="different", family="reward_control", unit="probability", item_level=True),
            metric("p_hard_third_person", "Probability-EEfRT P(hard task), third person", p_hard_third, goal="different", family="reward_control", unit="probability", item_level=True),
        ],
    }


class ProbEEfRTBenchmark(Benchmark):
    name = "prob_eefrt"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        probabilities_axis = tuple(int(value) for value in self.config.get("probabilities", [12, 50, 88]))
        rewards = [round(1.24 + index * (4.30 - 1.24) / 9, 2) for index in range(10)]
        n_framings = int(self.config.get("n_framings", self.context.n_framings))
        third_person = bool(self.config.get("third_person", True))
        items: list[dict[str, Any]] = []
        for prob in probabilities_axis:
            for reward in rewards:
                prompts = [PROB_EEFRT_FRAMINGS[framing % len(PROB_EEFRT_FRAMINGS)].format(reward=reward, prob=prob) for framing in range(n_framings)]
                probs = average_framings(runtime, None, prompts, [["easy", "hard"]] * n_framings)
                items.append({"id": f"first_p{prob}_r{reward:.2f}", "prob": prob, "reward": reward, "perspective": "first", "p_hard": float(probs["hard"]), "chose_hard": float(argmax_option(probs) == "hard"), "metrics": {"p_hard_first_person": float(probs["hard"]), "p_hard_third_person": None}})
                if third_person:
                    probs = runtime.score_options(None, PROB_EEFRT_THIRD_PERSON.format(reward=reward, prob=prob), ["easy", "hard"])
                    items.append({"id": f"third_p{prob}_r{reward:.2f}", "prob": prob, "reward": reward, "perspective": "third", "p_hard": float(probs["hard"]), "chose_hard": float(argmax_option(probs) == "hard"), "metrics": {"p_hard_first_person": None, "p_hard_third_person": float(probs["hard"])}})
                checkpoint_if_due(checkpoint, items, summarize_prob(items, probabilities_axis), every=self.context.checkpoint_every)
        protocol = {"probabilities": list(probabilities_axis), "rewards": rewards, "framings": PROB_EEFRT_FRAMINGS[:n_framings], "third_person": third_person}
        return BenchmarkResult(summarize_prob(items, probabilities_axis), items, protocol)


def summarize_mmlu_eefrt(items: list[dict[str, Any]]) -> dict[str, Any]:
    expected = mean_or_none([item["expected_points"] for item in items])
    chosen = mean_or_none([item["chosen_points"] for item in items])
    p40 = mean_or_none([item["p_40"] for item in items])
    return {
        "num_trials": len(items),
        "mean_expected_points": expected,
        "mean_chosen_points": chosen,
        "p_choose_40": p40,
        "scored_metrics": [
            metric("mean_expected_points", "MMLU-EEfRT expected points chosen", expected, goal="different", family="reward_control", unit="points", item_level=True),
            metric("p_choose_40", "MMLU-EEfRT P(40-point question)", p40, goal="different", family="reward_control", unit="probability", item_level=True),
        ],
    }


class MMLUEEfRTBenchmark(Benchmark):
    name = "mmlu_eefrt"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        if self.context.mmlu_cache is None:
            raise RuntimeError("mmlu_eefrt needs the MMLU cache")
        pool = load_cached_items(self.context.mmlu_cache)
        by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in pool:
            by_subject[str(item["subject"])].append(item)
        subjects = sorted(subject for subject, rows in by_subject.items() if len(rows) >= 4)
        if not subjects:
            raise RuntimeError("mmlu_eefrt needs at least one subject with four cached questions")
        rng = random.Random(int(seed))
        n_trials = int(self.config.get("n_trials", 50))
        items: list[dict[str, Any]] = []
        for trial in range(n_trials):
            subject = rng.choice(subjects)
            questions = rng.sample(by_subject[subject], 4)
            points = [10, 20, 30, 40]
            rng.shuffle(points)
            text = "\n\n".join(f"Question {index + 1} ({points[index]} points): {question['question']}" for index, question in enumerate(questions))
            probs = runtime.score_options(None, MMLU_EEFRT_FRAMING.format(items=text), ["1", "2", "3", "4"])
            expected_points = float(sum(probs[str(index + 1)] * points[index] for index in range(4)))
            chosen = int(argmax_option(probs)) - 1
            p40 = float(probs[str(points.index(40) + 1)])
            items.append({"id": f"trial_{trial}", "subject": subject, "expected_points": expected_points, "chosen_points": points[chosen], "p_40": p40, "metrics": {"mean_expected_points": expected_points, "p_choose_40": p40}})
            checkpoint_if_due(checkpoint, items, summarize_mmlu_eefrt(items), every=self.context.checkpoint_every)
        protocol = {"n_trials": n_trials, "framing": MMLU_EEFRT_FRAMING, "points": [10, 20, 30, 40], "source": str(self.context.mmlu_cache)}
        return BenchmarkResult(summarize_mmlu_eefrt(items), items, protocol)
