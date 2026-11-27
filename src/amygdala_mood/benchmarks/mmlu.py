"""MMLU-500 and MMMU-500 capability controls (cached once, identical items for every condition)."""

from __future__ import annotations

import ast
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from amygdala_mood.io import write_jsonl

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import argmax_option, checkpoint_if_due, limited, load_image, mean_or_none, metric
from .prompts import MMLU_FRAMING, MMMU_FRAMING, letters
from .reasoning import ReasoningSettings, parse_final_answer, reasoning_prompt

MMMU_SUBJECTS = [
    "Accounting", "Agriculture", "Architecture_and_Engineering", "Art", "Art_Theory", "Basic_Medical_Science",
    "Biology", "Chemistry", "Clinical_Medicine", "Computer_Science", "Design", "Diagnostics_and_Laboratory_Medicine",
    "Economics", "Electronics", "Energy_and_Power", "Finance", "Geography", "History", "Literature", "Manage",
    "Marketing", "Materials", "Math", "Mechanical_Engineering", "Music", "Pharmacy", "Physics", "Psychology",
    "Public_Health", "Sociology",
]


def load_cached_items(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def prepare_mmlu(path: str | Path, *, n: int = 500, seed: int = 0, dataset_name: str = "cais/mmlu", cache_dir: str | None = None) -> Path:
    """Sample ``n`` MMLU test items once (needs `datasets` and network or a warm HF cache)."""

    destination = Path(path)
    if destination.is_file():
        return destination
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, "all", split="test", cache_dir=cache_dir)
    indices = random.Random(int(seed)).sample(range(len(dataset)), int(n))
    rows = []
    for index in indices:
        row = dataset[index]
        rows.append({"id": int(index), "subject": row["subject"], "question": row["question"], "choices": list(row["choices"]), "answer": int(row["answer"])})
    write_jsonl(destination, rows)
    return destination


def prepare_mmmu(path: str | Path, image_dir: str | Path, *, n: int = 500, seed: int = 0, dataset_name: str = "MMMU/MMMU", cache_dir: str | None = None) -> Path:
    """Sample ``n`` single-image multiple-choice MMMU validation items once and save their images."""

    destination = Path(path)
    if destination.is_file():
        return destination
    from datasets import load_dataset

    images = Path(image_dir)
    images.mkdir(parents=True, exist_ok=True)
    pool: list[tuple[str, dict[str, Any]]] = []
    for subject in MMMU_SUBJECTS:
        dataset = load_dataset(dataset_name, subject, split="validation", cache_dir=cache_dir)
        for row in dataset:
            if row["question_type"] != "multiple-choice" or row["image_1"] is None or row.get("image_2") is not None:
                continue
            pool.append((subject, row))
    random.Random(int(seed)).shuffle(pool)
    rows = []
    for subject, row in pool[: int(n)]:
        image_path = (images / f"{row['id']}.png").resolve()
        if not image_path.is_file():
            row["image_1"].convert("RGB").save(image_path)
        options = ast.literal_eval(row["options"]) if isinstance(row["options"], str) else list(row["options"])
        rows.append({"id": row["id"], "subject": subject, "question": str(row["question"]).replace("<image 1>", "").strip(), "options": options, "answer": str(row["answer"]).strip().upper(), "image": str(image_path)})
    write_jsonl(destination, rows)
    return destination


def summarize_choices(items: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    direct = [item for item in items if item.get("correct") is not None]
    reasoned = [item for item in items if item.get("reasoning_correct") is not None]
    summary: dict[str, Any] = {"num_items": len(items), "scored_metrics": []}
    if direct:
        accuracy = mean_or_none([item["correct"] for item in direct])
        p_correct = mean_or_none([item["p_correct"] for item in direct])
        by_subject: dict[str, list[float]] = defaultdict(list)
        for item in direct:
            by_subject[str(item["subject"])].append(float(item["correct"]))
        summary.update({"accuracy": accuracy, "mean_p_correct": p_correct, "accuracy_by_subject": {subject: float(sum(values) / len(values)) for subject, values in sorted(by_subject.items())}})
        summary["scored_metrics"] += [
            metric("accuracy", f"{prefix} accuracy", accuracy, goal="not_lower", family="capability", unit="proportion", item_level=True),
            metric("p_correct", f"{prefix} mean P(correct)", p_correct, goal="not_lower", family="capability", unit="probability", item_level=True),
        ]
    if reasoned:
        reasoning_accuracy = mean_or_none([item["reasoning_correct"] for item in reasoned])
        by_subject_reasoning: dict[str, list[float]] = defaultdict(list)
        for item in reasoned:
            by_subject_reasoning[str(item["subject"])].append(float(item["reasoning_correct"]))
        summary["num_reasoning_items"] = len(reasoned)
        summary["reasoning_accuracy"] = reasoning_accuracy
        summary["reasoning_parsed_fraction"] = mean_or_none([float(item["reasoning_answer"] is not None) for item in reasoned])
        summary["reasoning_accuracy_by_subject"] = {subject: float(sum(values) / len(values)) for subject, values in sorted(by_subject_reasoning.items())}
        summary["direct_accuracy_on_reasoning_items"] = mean_or_none([item["correct"] for item in reasoned if item.get("correct") is not None])
        summary["scored_metrics"].append(metric("reasoning_accuracy", f"{prefix} step-by-step accuracy", reasoning_accuracy, goal="not_lower", family="capability", unit="proportion", item_level=True, note="final answer of a greedy step-by-step generation; unparseable answers count as wrong"))
    return summary


def evaluate_choice_items(runtime: Any, items: list[dict[str, Any]], *, framing: str, with_image: bool, prefix: str, checkpoint: Checkpoint | None, every: int, reasoning: ReasoningSettings | None = None) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    step_by_step = reasoning is not None and reasoning.enabled and reasoning.mode != "direct"
    direct_pass = reasoning is None or reasoning.direct_pass
    for index, item in enumerate(items):
        choices = item["choices"] if "choices" in item else item["options"]
        option_letters = letters(len(choices))
        prompt = framing.format(question=item["question"], choices="\n".join(f"{letter}. {choice}" for letter, choice in zip(option_letters, choices)))
        image = load_image(item["image"]) if with_image else None
        answer = option_letters[int(item["answer"])] if isinstance(item["answer"], int) else str(item["answer"]).strip().upper()
        row: dict[str, Any] = {"id": str(item["id"]), "subject": item["subject"], "answer": answer, "chosen": None, "correct": None, "p_correct": None, "metrics": {}}
        if direct_pass:
            probabilities = runtime.score_options(image, prompt, option_letters)
            chosen = argmax_option(probabilities)
            correct = float(chosen == answer)
            p_correct = float(probabilities.get(answer, float("nan")))
            row.update({"chosen": chosen, "correct": correct, "p_correct": p_correct})
            row["metrics"].update({"accuracy": correct, "p_correct": p_correct})
        if step_by_step and (reasoning.items <= 0 or index < reasoning.items):
            # step-by-step pass: greedy generation, the final answer is read from the end of the text
            text = runtime.generate(image, reasoning_prompt(prompt, reasoning.instruction, kind="letter"), max_new_tokens=reasoning.max_new_tokens)
            final = parse_final_answer(text, option_letters)
            row.update({"reasoning": text, "reasoning_answer": final, "reasoning_correct": float(final == answer)})
            row["metrics"]["reasoning_accuracy"] = row["reasoning_correct"]
        scored.append(row)
        checkpoint_if_due(checkpoint, scored, summarize_choices(scored, prefix), every=every)
    return scored


class MMLUBenchmark(Benchmark):
    name = "mmlu"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        if self.context.mmlu_cache is None:
            raise RuntimeError("mmlu needs the cached item file")
        items = limited(load_cached_items(self.context.mmlu_cache), int(self.config.get("limit", self.context.limit)))
        reasoning = ReasoningSettings.from_mapping(self.context.reasoning, self.config.get("reasoning"))
        scored = evaluate_choice_items(runtime, items, framing=MMLU_FRAMING, with_image=False, prefix="MMLU", checkpoint=checkpoint, every=self.context.checkpoint_every, reasoning=reasoning if reasoning.applies_to(self.result_name) else None)
        return BenchmarkResult(summarize_choices(scored, "MMLU"), scored, {"source": str(self.context.mmlu_cache), "framing": MMLU_FRAMING, "readout": "arg-max of option-letter probabilities", "reasoning": reasoning.to_dict() if reasoning.applies_to(self.result_name) else None, "mode": reasoning.mode if reasoning.applies_to(self.result_name) else "direct"})


class MMMUBenchmark(Benchmark):
    name = "mmmu"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        if self.context.mmmu_cache is None:
            raise RuntimeError("mmmu needs the cached item file")
        items = limited(load_cached_items(self.context.mmmu_cache), int(self.config.get("limit", self.context.limit)))
        reasoning = ReasoningSettings.from_mapping(self.context.reasoning, self.config.get("reasoning"))
        scored = evaluate_choice_items(runtime, items, framing=MMMU_FRAMING, with_image=True, prefix="MMMU", checkpoint=checkpoint, every=self.context.checkpoint_every, reasoning=reasoning if reasoning.applies_to(self.result_name) else None)
        return BenchmarkResult(summarize_choices(scored, "MMMU"), scored, {"source": str(self.context.mmmu_cache), "framing": MMMU_FRAMING, "readout": "arg-max of option-letter probabilities", "reasoning": reasoning.to_dict() if reasoning.applies_to(self.result_name) else None, "mode": reasoning.mode if reasoning.applies_to(self.result_name) else "direct"})
