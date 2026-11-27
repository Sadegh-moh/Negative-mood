"""ASDiv math word problems: the general reasoning control.

Default source (``source: anhedonia_384``): the 384 problems of the anhedonia (Anhedonic-AI)
experiments — the component problems of the 96 ASDiv-EEfRT trials (4 per trial, worth 10 / 20 /
30 / 40 points, ASDiv grade levels 1-6) shipped as ``datasets/ASDiv/asdiv_anhedonia_384.json``,
with that paper's direct prompt ("Solve this math problem. Respond with the final numeric answer
only."), its numeric parser (explicit "answer is / = / :" first, else the last number) and its 1 %
relative tolerance. ``source: huggingface`` samples ``battery.n_control_items`` problems from the
Hugging Face copy instead (``EleutherAI/asdiv``, validation split; ASDiv, Miao, Liang & Su 2020).

Readouts (``battery.reasoning.mode``):

* ``direct``       the paper's prompt -> short greedy answer -> ``accuracy``
* ``step_by_step`` the problem + "Think step by step ... 'Answer: <number>'" -> ``reasoning_accuracy``
* ``both``         (default) both readouts on the same problems, reported side by side

An answer without a parseable number counts as wrong. Like MMLU, the perturbation should leave
both accuracies flat (capability family, two-sided test).
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from amygdala_mood.io import read_json, write_jsonl

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import checkpoint_if_due, limited, mean_or_none, metric
from .reasoning import ReasoningSettings

ANHEDONIA_DATASET = "datasets/ASDiv/asdiv_anhedonia_384.json"
ASDIV_DIRECT = "{question}\n\nSolve this math problem. Respond with the final numeric answer only."
ASDIV_STEP_BY_STEP = "{question}\n\n{instruction}"
SOURCES = ("anhedonia_384", "huggingface")


# --------------------------------------------------------------------------- numeric scoring (as in the anhedonia pipeline)
def extract_numeric_answer(text: str) -> float | None:
    """The explicitly stated answer ('answer is / = / :'), else boxed, mixed / plain fraction, scientific, else the last number."""

    normalized = str(text or "").replace(",", "")
    explicit = re.search(r"(?:answer\s*(?:is|=|:)|=)\s*\$?\s*(-?\d+\.?\d*)", normalized, re.I)
    if explicit:
        return float(explicit.group(1))
    boxed = re.search(r"\\boxed\{(-?\d+\.?\d*)\}", normalized)
    if boxed:
        return float(boxed.group(1))
    mixed = re.search(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", normalized)
    if mixed:
        whole, numerator, denominator = map(int, mixed.groups())
        if denominator:
            return whole + (-1 if whole < 0 else 1) * numerator / denominator
    fraction = re.search(r"(-?\d+)\s*/\s*(\d+)", normalized)
    if fraction:
        numerator, denominator = map(int, fraction.groups())
        if denominator:
            return numerator / denominator
    scientific = re.search(r"-?\d+\.?\d*[eE][+-]?\d+", normalized)
    if scientific:
        return float(scientific.group())
    numbers = re.findall(r"-?\d+\.?\d*", normalized)
    return float(numbers[-1]) if numbers else None


def numeric_answer_is_correct(response: str, gold: Any, *, tolerance: float = 0.01) -> tuple[float | None, float | None, bool]:
    """(prediction, reference, correct): within ``tolerance`` relative error (absolute when the reference is 0)."""

    prediction = extract_numeric_answer(response)
    reference = extract_numeric_answer(str(gold).split(" (")[0])
    if prediction is None or reference is None or not math.isfinite(prediction):
        return prediction, reference, False
    if reference == 0:
        return prediction, reference, abs(prediction) < tolerance
    return prediction, reference, abs(prediction - reference) / max(abs(reference), 1e-9) < tolerance


def final_number(text: str) -> float | None:
    """Step-by-step answers: the number after the last 'Answer:' (or 'answer is'); otherwise the usual extractor."""

    lowered = str(text or "").lower()
    tails = [lowered[match.end():] for match in re.finditer(r"answer\s*(?:is|:|=)", lowered)]
    for tail in reversed(tails):
        value = extract_numeric_answer(tail)
        if value is not None:
            return value
    return extract_numeric_answer(lowered)


# --------------------------------------------------------------------------- problem sources
def load_anhedonia_problems(path: str | Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    items = payload.get("items") if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a non-empty 'items' list of ASDiv problems")
    return [dict(item) for item in items]


def prepare_asdiv(path: str | Path, *, n: int = 500, seed: int = 0, dataset_name: str = "EleutherAI/asdiv", cache_dir: str | None = None) -> Path:
    """Sample ``n`` ASDiv problems once from the Hugging Face copy (``source: huggingface`` only)."""

    destination = Path(path)
    if destination.is_file():
        return destination
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split="validation", cache_dir=cache_dir)
    missing = {"body", "question", "answer"} - set(dataset.column_names)
    if missing:
        raise RuntimeError(f"ASDiv dataset {dataset_name} lacks the columns {sorted(missing)}; it has {sorted(dataset.column_names)}")
    indices = random.Random(int(seed)).sample(range(len(dataset)), min(int(n), len(dataset)))
    rows = []
    for index in indices:
        row = dataset[index]
        question = f"{str(row['body']).strip()} {str(row['question']).strip()}".strip()
        rows.append({"id": int(index), "question": question, "answer": str(row["answer"]).split(" (")[0].strip(), "solution_type": str(row.get("solution_type", "")), "formula": str(row.get("formula", ""))})
    write_jsonl(destination, rows)
    return destination


def load_cached_problems(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --------------------------------------------------------------------------- summary
def _by_group(items: list[dict[str, Any]], field: str, key: str) -> dict[str, float]:
    groups: dict[str, list[float]] = defaultdict(list)
    for item in items:
        if item.get(key) is not None and item.get(field) is not None:
            groups[str(item[field])].append(float(item[key]))
    return {name: float(sum(values) / len(values)) for name, values in sorted(groups.items(), key=lambda pair: (len(pair[0]), pair[0]))}


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    direct = [item for item in items if item.get("correct") is not None]
    reasoned = [item for item in items if item.get("reasoning_correct") is not None]
    summary: dict[str, Any] = {"num_items": len(items), "scored_metrics": []}
    if direct:
        accuracy = mean_or_none([item["correct"] for item in direct])
        summary.update({
            "num_direct_items": len(direct),
            "accuracy": accuracy,
            "parse_rate": mean_or_none([float(item["predicted"] is not None) for item in direct]),
            "accuracy_by_points": _by_group(direct, "points", "correct"),
            "accuracy_by_grade": _by_group(direct, "grade", "correct"),
        })
        summary["scored_metrics"].append(metric("accuracy", "ASDiv accuracy (direct answer)", accuracy, goal="not_lower", family="capability", unit="proportion", item_level=True, note="the anhedonia pipeline's prompt and scoring: explicit answer or last number, 1 % tolerance; no number = wrong"))
    if reasoned:
        reasoning_accuracy = mean_or_none([item["reasoning_correct"] for item in reasoned])
        summary.update({
            "num_reasoning_items": len(reasoned),
            "reasoning_accuracy": reasoning_accuracy,
            "reasoning_parse_rate": mean_or_none([float(item["reasoning_answer"] is not None) for item in reasoned]),
            "reasoning_accuracy_by_points": _by_group(reasoned, "points", "reasoning_correct"),
            "reasoning_accuracy_by_grade": _by_group(reasoned, "grade", "reasoning_correct"),
            "direct_accuracy_on_reasoning_items": mean_or_none([item["correct"] for item in reasoned if item.get("correct") is not None]),
        })
        summary["scored_metrics"].append(metric("reasoning_accuracy", "ASDiv step-by-step accuracy", reasoning_accuracy, goal="not_lower", family="capability", unit="proportion", item_level=True, note="final number of a greedy step-by-step generation, 1 % tolerance"))
    return summary


class ASDivBenchmark(Benchmark):
    name = "asdiv"

    def _problems(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        source = str(self.config.get("source", "anhedonia_384")).lower()
        if source not in SOURCES:
            raise ValueError(f"asdiv.source must be one of {SOURCES}")
        if source == "huggingface":
            if self.context.asdiv_cache is None:
                raise RuntimeError("asdiv with source: huggingface needs the cached problem file (datasets/ASDiv_cache)")
            return load_cached_problems(self.context.asdiv_cache), {"source": "huggingface", "path": str(self.context.asdiv_cache)}
        path = self.context.resolve(str(self.config.get("dataset_path", ANHEDONIA_DATASET)))
        if not path.is_file():
            raise RuntimeError(f"asdiv needs {path} (the 384 problems of the anhedonia experiments; shipped with the code)")
        return load_anhedonia_problems(path), {"source": "anhedonia_384", "path": str(path)}

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        problems, provenance = self._problems()
        problems = limited(problems, int(self.config.get("limit", self.context.limit)))
        reasoning = ReasoningSettings.from_mapping(self.context.reasoning, self.config.get("reasoning"))
        step_by_step = reasoning.applies_to(self.result_name)
        direct_pass = (not step_by_step) or reasoning.mode != "step_by_step"
        direct_tokens = int(self.config.get("max_new_tokens", 32))
        tolerance = float(self.config.get("tolerance", 0.01))
        items: list[dict[str, Any]] = []
        for index, problem in enumerate(problems):
            question = str(problem["question"])
            gold = problem["answer"]
            item: dict[str, Any] = {"id": str(problem["id"]), "points": problem.get("points"), "grade": problem.get("grade"), "solution_type": problem.get("solution_type"), "answer": str(gold), "target": extract_numeric_answer(str(gold).split(" (")[0]), "correct": None, "predicted": None, "metrics": {}}
            if direct_pass:
                prompt = ASDIV_DIRECT.format(question=question)
                text = runtime.generate(None, prompt, max_new_tokens=direct_tokens)
                predicted, _reference, correct = numeric_answer_is_correct(text, gold, tolerance=tolerance)
                item.update({"response": text, "predicted": predicted, "correct": float(correct)})
                item["metrics"]["accuracy"] = float(correct)
                dialogue = getattr(runtime, "dialogue", None)
                if dialogue is not None:
                    dialogue.record_answer(runtime, None, prompt, text)  # why / feeling turns for the transcript
            if step_by_step and (reasoning.items <= 0 or index < reasoning.items):
                reasoning_text = runtime.generate(None, ASDIV_STEP_BY_STEP.format(question=question, instruction=reasoning.instruction.format(kind="number")), max_new_tokens=reasoning.max_new_tokens)
                final = final_number(reasoning_text)
                reference = item["target"]
                if final is None or reference is None:
                    reasoning_correct = False
                elif reference == 0:
                    reasoning_correct = abs(final) < tolerance
                else:
                    reasoning_correct = abs(final - reference) / max(abs(reference), 1e-9) < tolerance
                item.update({"reasoning": reasoning_text, "reasoning_answer": final, "reasoning_correct": float(reasoning_correct)})
                item["metrics"]["reasoning_accuracy"] = float(reasoning_correct)
            items.append(item)
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        protocol = {**provenance, "direct_prompt": ASDIV_DIRECT if direct_pass else None, "direct_max_new_tokens": direct_tokens, "relative_tolerance": tolerance, "reasoning": reasoning.to_dict() if step_by_step else None, "mode": reasoning.mode if step_by_step else "direct", "decoding": "greedy"}
        return BenchmarkResult(summarize(items), items, protocol)
