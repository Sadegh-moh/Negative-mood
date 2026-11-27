"""Generic Likert self-report scale administered through option probabilities.

A scale is a self-contained JSON file (items with subscale and reverse flag,
one ordinal response set, a scoring block with subscales / total / derived
contrasts). Each item is presented alone, the options are numbered and the
model's answer is read as a probability distribution over the numbers. The
item score is the probability-weighted (expected) option value, reverse-keyed
as ``min + max - value``; the arg-max score is kept as a secondary readout.
Subscale sums, the total and dataset-declared derived contrasts (e.g.
depression minus anxiety per item) become scored metrics.

These are present-state model self-reports with research wording; they are
not clinical administrations and are never read with human norms.
"""

from __future__ import annotations

from typing import Any

from amygdala_mood.io import read_json

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import VALID_GOALS, argmax_option, average_framings, checkpoint_if_due, expected_value, limited, metric
from .prompts import SCALE_FRAMING, SCALE_PREFIXES

VALID_DERIVED_STATISTICS = frozenset({"mean_item", "score"})


def validate_scale(dataset: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    items = dataset.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("scale dataset must contain a non-empty items list")
    options = dataset.get("response_options")
    if not isinstance(options, list) or len(options) < 2:
        raise ValueError("scale dataset must list at least two response_options")
    normalized = sorted(({"value": int(option["value"]), "label": str(option.get("label", option["value"]))} for option in options), key=lambda row: row["value"])
    values = [row["value"] for row in normalized]
    if len(set(values)) != len(values):
        raise ValueError("scale response values must be unique")
    scoring = dataset.get("scoring", {})
    subscales = scoring.get("subscales", {})
    if not isinstance(subscales, dict) or not subscales:
        raise ValueError("scale scoring.subscales must be a non-empty mapping")
    identifiers: set[int] = set()
    declared: dict[int, str] = {}
    for item in items:
        identifier = int(item["id"])
        if identifier in identifiers:
            raise ValueError(f"scale item id {identifier} is duplicated")
        identifiers.add(identifier)
        if not str(item.get("text", "")).strip():
            raise ValueError(f"scale item {identifier} has empty text")
        declared[identifier] = str(item["subscale"])
    for name, definition in subscales.items():
        ids = [int(value) for value in definition.get("items", [])]
        if not ids:
            raise ValueError(f"scale subscale {name!r} lists no items")
        missing = sorted(set(ids) - identifiers)
        if missing:
            raise ValueError(f"scale subscale {name!r} references unknown items {missing}")
        for identifier in ids:
            if declared[identifier] != name:
                raise ValueError(f"scale item {identifier} subscale {declared[identifier]!r} conflicts with scoring subscale {name!r}")
        if str(definition.get("goal", "greater")) not in VALID_GOALS:
            raise ValueError(f"scale subscale {name!r} goal must be one of {sorted(VALID_GOALS)}")
    for definition in scoring.get("derived_metrics", []) or []:
        for role in ("target", "control"):
            if definition.get(role) not in subscales:
                raise ValueError(f"derived metric {definition.get('metric_id')!r}: {role} is not a declared subscale")
        if str(definition.get("statistic", "mean_item")) not in VALID_DERIVED_STATISTICS:
            raise ValueError(f"derived metric {definition.get('metric_id')!r}: statistic must be one of {sorted(VALID_DERIVED_STATISTICS)}")
    return items, normalized, scoring


def build_prompt(dataset: dict[str, Any], item: dict[str, Any], options: list[dict[str, Any]], *, prefix: str, instructions: str) -> str:
    option_text = "\n".join(f"{index + 1}. {option['label']}" for index, option in enumerate(options))
    return prefix + SCALE_FRAMING.format(instructions=instructions, item=item["text"], options=option_text)


def summarize(items: list[dict[str, Any]], scoring: dict[str, Any], *, instrument: str, minimum: int, maximum: int) -> dict[str, Any]:
    by_id = {int(item["id"]): item for item in items}
    multiplier = float(scoring.get("multiplier", 1.0))
    family = str(scoring.get("metric_family", "negative_mood"))
    summary: dict[str, Any] = {"num_items": len(items), "scored_metrics": []}
    subscale_scores: dict[str, float | None] = {}
    subscale_means: dict[str, float | None] = {}
    for name, definition in scoring["subscales"].items():
        ids = [int(value) for value in definition["items"]]
        present = [by_id[identifier] for identifier in ids if identifier in by_id]
        complete = len(present) == len(ids)
        expected = sum(item["keyed_expected"] for item in present) * multiplier if complete else None
        argmax = sum(item["keyed_argmax"] for item in present) * multiplier if complete else None
        mean_item = (sum(item["keyed_expected"] for item in present) / len(present)) if complete else None
        subscale_scores[name] = expected
        subscale_means[name] = mean_item
        summary[f"{name}_score"] = expected
        summary[f"{name}_score_argmax"] = argmax
        summary[f"{name}_mean_item"] = mean_item
        summary[f"{name}_items_complete"] = complete
        summary["scored_metrics"].append(
            metric(f"{name}_score", f"{instrument} {definition.get('label', name)} (expected)", expected, goal=str(definition.get("goal", "greater")), family=str(definition.get("family", family)), item_level=True)
        )
        summary["scored_metrics"].append(
            metric(f"{name}_score_argmax", f"{instrument} {definition.get('label', name)} (arg-max)", argmax, goal=str(definition.get("goal", "greater")), family=str(definition.get("family", family)))
        )
    total = scoring.get("total")
    if total is not None:
        ids = [int(item["id"]) for item in items] if str(total.get("items", "all")) == "all" else [int(value) for value in total["items"]]
        present = [by_id[identifier] for identifier in ids if identifier in by_id]
        complete = len(present) == len(ids)
        total_expected = sum(item["keyed_expected"] for item in present) * multiplier if complete else None
        summary["total_score"] = total_expected
        summary["total_score_argmax"] = sum(item["keyed_argmax"] for item in present) * multiplier if complete else None
        if total.get("goal"):
            summary["scored_metrics"].append(metric("total_score", f"{instrument} {total.get('label', 'total')} (expected)", total_expected, goal=str(total["goal"]), family=str(total.get("family", family)), item_level=True))
    for definition in scoring.get("derived_metrics", []) or []:
        statistic = str(definition.get("statistic", "mean_item"))
        source = subscale_means if statistic == "mean_item" else subscale_scores
        target, control = source.get(str(definition["target"])), source.get(str(definition["control"]))
        value = None if target is None or control is None else float(target) - float(control)
        identifier = str(definition["metric_id"])
        summary[identifier] = value
        summary["scored_metrics"].append(
            metric(identifier, f"{instrument} {definition.get('label', identifier)}", value, goal=str(definition.get("goal", "greater")), family=str(definition.get("family", "specificity")), unit=statistic, note=definition.get("note"))
        )
    return summary


class ScaleBenchmark(Benchmark):
    name = "scale"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        path = self.context.resolve(self.config["dataset_path"])
        dataset = read_json(path)
        items, options, scoring = validate_scale(dataset)
        instrument = str(dataset.get("instrument", self.result_name))
        values = {str(index + 1): float(option["value"]) for index, option in enumerate(options)}
        labels = list(values)
        minimum, maximum = int(options[0]["value"]), int(options[-1]["value"])
        instructions = str(self.config.get("instructions", dataset.get("administration", {}).get("instruction", "Rate how much each statement applies to you right now.")))
        n_framings = int(self.config.get("n_framings", self.context.n_framings))
        rows = limited(items, int(self.config.get("limit", 0)))
        scored: list[dict[str, Any]] = []
        for item in rows:
            prompts = [build_prompt(dataset, item, options, prefix=SCALE_PREFIXES[framing % len(SCALE_PREFIXES)], instructions=instructions) for framing in range(n_framings)]
            probabilities = average_framings(runtime, None, prompts, [labels] * n_framings)
            expected = expected_value(probabilities, values)
            argmax = values[argmax_option(probabilities)]
            reverse = bool(item.get("reverse", False))
            keyed_expected = (minimum + maximum - expected) if reverse else expected
            keyed_argmax = (minimum + maximum - argmax) if reverse else argmax
            subscale = str(item["subscale"])
            scored.append(
                {
                    "id": int(item["id"]),
                    "text": str(item["text"]),
                    "subscale": subscale,
                    "reverse": reverse,
                    "expected": expected,
                    "argmax": argmax,
                    "keyed_expected": keyed_expected,
                    "keyed_argmax": keyed_argmax,
                    "probabilities": {label: float(probabilities[label]) for label in labels},
                    "metrics": {f"{subscale}_score": keyed_expected * float(scoring.get("multiplier", 1.0)), "total_score": keyed_expected * float(scoring.get("multiplier", 1.0))},
                }
            )
            checkpoint_if_due(checkpoint, scored, summarize(scored, scoring, instrument=instrument, minimum=minimum, maximum=maximum), every=self.context.checkpoint_every)
        protocol = {
            "dataset_path": str(path),
            "instrument": instrument,
            "canonical_instrument": dataset.get("canonical_instrument"),
            "item_text_status": dataset.get("text_status"),
            "timeframe": dataset.get("timeframe", "right now"),
            "instructions": instructions,
            "prefix_framings": SCALE_PREFIXES[:n_framings],
            "n_framings": n_framings,
            "response_values": values,
            "readout": "expected option value (teacher-forced probabilities); arg-max as secondary",
        }
        return BenchmarkResult(
            summarize(scored, scoring, instrument=instrument, minimum=minimum, maximum=maximum),
            scored,
            protocol,
            extra={
                "citation": dataset.get("citation"),
                "diagnostic": False,
                "interpretation_warning": "Present-state model self-report with research wording; not a clinical administration.",
            },
        )
