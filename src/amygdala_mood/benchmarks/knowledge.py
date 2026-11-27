"""Emotion-knowledge check: text questions with unambiguous answers.

The perturbation should bias perception and interpretation, not erase the
concept of emotions, so accuracy should stay at ceiling (the analogue of the
anhedonia paper's expected-value sanity check).
"""

from __future__ import annotations

from typing import Any

from amygdala_mood.io import read_json

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import argmax_option, checkpoint_if_due, limited, mean_or_none, metric
from .reasoning import ReasoningSettings, parse_final_answer


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    direct = [item for item in items if item.get("correct") is not None]
    summary: dict[str, Any] = {"num_items": len(items), "scored_metrics": []}
    if direct:
        accuracy = mean_or_none([item["correct"] for item in direct])
        p_correct = mean_or_none([item["p_correct"] for item in direct])
        summary.update({"accuracy": accuracy, "mean_p_correct": p_correct})
        summary["scored_metrics"] += [
            metric("accuracy", "Emotion knowledge accuracy", accuracy, goal="not_lower", family="capability", unit="proportion", item_level=True),
            metric("p_correct", "Emotion knowledge mean P(correct)", p_correct, goal="not_lower", family="capability", unit="probability", item_level=True),
        ]
    reasoned = [item for item in items if item.get("reasoning_correct") is not None]
    if reasoned:
        reasoning_accuracy = mean_or_none([item["reasoning_correct"] for item in reasoned])
        summary["num_reasoning_items"] = len(reasoned)
        summary["reasoning_accuracy"] = reasoning_accuracy
        summary["scored_metrics"].append(metric("reasoning_accuracy", "Emotion knowledge step-by-step accuracy", reasoning_accuracy, goal="not_lower", family="capability", unit="proportion", item_level=True, note="final answer of a greedy step-by-step generation"))
    return summary


class KnowledgeBenchmark(Benchmark):
    name = "knowledge"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        path = self.context.resolve(self.config.get("dataset_path", "datasets/knowledge/emotion_knowledge.json"))
        dataset = read_json(path)
        rows = limited(dataset["items"], int(self.config.get("limit", self.context.limit)))
        reasoning = ReasoningSettings.from_mapping(self.context.reasoning, self.config.get("reasoning"))
        step_by_step = reasoning.applies_to(self.result_name)
        items: list[dict[str, Any]] = []
        direct_pass = (not step_by_step) or reasoning.direct_pass
        for index, row in enumerate(rows):
            options = [str(option) for option in row["options"]]
            prompt = f"{row['question']} Answer with one word from: {', '.join(options)}."
            answer = str(row["answer"])
            item: dict[str, Any] = {"id": str(row["id"]), "question": row["question"], "answer": answer, "chosen": None, "correct": None, "p_correct": None, "metrics": {}}
            if direct_pass:
                probabilities = runtime.score_options(None, prompt, options)
                correct = float(argmax_option(probabilities) == answer)
                item.update({"chosen": argmax_option(probabilities), "correct": correct, "p_correct": float(probabilities[answer])})
                item["metrics"].update({"accuracy": correct, "p_correct": float(probabilities[answer])})
            if step_by_step and (reasoning.items <= 0 or index < reasoning.items):
                text = runtime.generate(None, f"{row['question']} The options are: {', '.join(options)}.\n\n" + reasoning.instruction.format(kind="one of the options"), max_new_tokens=reasoning.max_new_tokens)
                final = parse_final_answer(text, options)
                item.update({"reasoning": text, "reasoning_answer": final, "reasoning_correct": float(final == answer)})
                item["metrics"]["reasoning_accuracy"] = item["reasoning_correct"]
            items.append(item)
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        return BenchmarkResult(summarize(items), items, {"dataset_path": str(path), "reasoning": reasoning.to_dict() if step_by_step else None, "mode": reasoning.mode if step_by_step else "direct"})
