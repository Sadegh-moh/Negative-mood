"""Aggregate results into hypothesis tests, random-control comparisons, specificity tables and a report.

For every run, condition, benchmark and declared metric the analysis
computes the change from the intact baseline. Item-level metrics are tested
with item-paired t-tests (one-sided in the declared direction; capability
controls one-sided for a decrease, reward controls two-sided) with Cohen's dz; summary-only metrics (PSE, lambda, log b, learning
rates) are reported as deltas. Localized masks are compared with their size-
and layer-matched random masks on the same items (localized minus mean
random). With several seeded runs, run-level one-sample t-tests on the deltas
are added. Human anchors (AST-D means, FERT direction) are compared by sign
and, for AST-D, by the fraction of the human high-vs-low dysphoria difference.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from amygdala_mood.io import read_json, write_json

from .hypotheses import benjamini_hochberg, cluster_test, control_verdict, direction_matches, margin_test, one_sample_test, paired_test
from .metric_extraction import Metric, extract_metrics, item_clusters, item_values

# Controls that should not move get a margin test next to the difference test: non-inferiority for
# capability (must not drop), equivalence for the reward controls (must not move either way).
MARGIN_KIND = {"capability": "noninferiority", "reward_control": "equivalence"}
BOUNDED_UNITS = frozenset({"proportion", "probability"})  # 0-1 outcomes the default margin applies to
MARGIN_ENVIRONMENT_VARIABLE = "AMYGDALA_MOOD_EQUIVALENCE_MARGIN"  # overrides analysis.equivalence_margin of every config ("none" = off)


@dataclass(frozen=True)
class AnalysisOptions:
    """Choices of the statistical analysis that have to be fixed before looking at the results.

    margin             largest change that still counts as "preserved" for capability and reward-control
                       metrics measured as a proportion or probability (0.05 = five percentage points,
                       the drop the perturbation calibration tolerates); ``None`` switches margin tests off
    margins            {"benchmark:metric_id": margin} for single metrics, in the metric's own unit
                       (also for metrics the default does not cover: PRT log b / log d, EEfRT points)
    secondary_metrics  extra "benchmark:metric_id" to treat as secondary readouts, on top of the
                       structural rule (arg-max scores, scale totals; see ``metric_extraction.is_secondary``)
    """

    margin: float | None = 0.05
    margins: Mapping[str, float] = field(default_factory=dict)
    secondary_metrics: frozenset[str] = frozenset()

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any] | None) -> "AnalysisOptions":
        settings = settings or {}
        margin = settings.get("equivalence_margin", 0.05)
        override = os.environ.get(MARGIN_ENVIRONMENT_VARIABLE, "").strip()  # --margin of the analysis scripts: one value for a whole sweep
        if override:
            margin = None if override.lower() in {"none", "null", "off"} else float(override)
        return cls(
            margin=None if margin in (None, False) or float(margin) <= 0 else float(margin),
            margins={str(key): float(value) for key, value in (settings.get("margins") or {}).items()},
            secondary_metrics=frozenset(str(value) for value in (settings.get("secondary_metrics") or [])),
        )

    def margin_for(self, benchmark: str, metric: Metric) -> tuple[str, float] | None:
        kind = MARGIN_KIND.get(metric.family)
        if kind is None:
            return None
        specific = self.margins.get(f"{benchmark}:{metric.metric_id}")
        if specific is not None:
            return (kind, float(specific)) if specific > 0 else None
        if self.margin is not None and metric.unit in BOUNDED_UNITS:
            return kind, float(self.margin)
        return None

    def is_secondary(self, benchmark: str, metric: Metric) -> bool:
        return bool(metric.secondary or f"{benchmark}:{metric.metric_id}" in self.secondary_metrics)

    def to_dict(self) -> dict[str, Any]:
        return {"equivalence_margin": self.margin, "margins": dict(self.margins), "secondary_metrics": sorted(self.secondary_metrics)}


def _adjust(rows: list[dict[str, Any]], group_keys: tuple[str, ...], p_key: str, q_key: str) -> None:
    """Benjamini-Hochberg q-values within each group; primary and secondary metrics are separate families."""

    grouped: dict[tuple, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[(*(row.get(key) for key in group_keys), bool(row.get("secondary")))].append(index)
    for indices in grouped.values():
        for index, q in zip(indices, benjamini_hochberg([rows[index].get(p_key) for index in indices])):
            rows[index][q_key] = q


def _verdict(row: dict[str, Any], alpha: float, *, prefix: str = "") -> str | None:
    """``control_verdict`` from a row's corrected p-values (raw ones where no q was computed)."""

    difference = row.get(f"{prefix}q_value_bh")
    if difference is None:
        difference = row.get(f"{prefix}p_value")
    margin = row.get(f"{prefix}margin_q_value_bh")
    if margin is None:
        margin = row.get(f"{prefix}margin_p_value")
    return control_verdict(str(row.get("family")), difference_p=difference, margin_p=margin, alpha=alpha, has_margin=row.get("margin") is not None)


FAMILY_ORDER = ["negative_bias", "negative_mood", "specificity", "anxiety", "anhedonia", "reward_control", "reactivity", "decision", "learning", "language", "capability", "other"]


# --------------------------------------------------------------------------- loading
def _load_complete(path: Path) -> dict[str, Any] | None:
    try:
        payload = read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) and payload.get("status") == "complete" else None


def load_intact(root: Path) -> dict[str, dict[str, Any]]:
    """{benchmark: payload} of the complete intact (unperturbed) results below ``root/conditions/intact``."""

    baseline: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "conditions" / "intact").glob("*.json")):
        payload = _load_complete(path)
        if payload is not None:
            baseline[path.stem] = payload
    return baseline


def load_results(root: Path, baseline_root: Path | None = None) -> tuple[dict[str, dict[str, Any]], dict[int, dict[str, dict[str, dict[str, Any]]]], dict[int, list[dict[str, Any]]]]:
    """Return baseline {benchmark: payload}, per run {condition: {benchmark: payload}} and per run condition specs.

    ``baseline_root`` takes the intact results from another results directory (a baseline-only run
    under a different system prompt, say) instead of ``root/conditions/intact``.
    """

    baseline = load_intact(Path(baseline_root) if baseline_root is not None else root)
    runs: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    specs: dict[int, list[dict[str, Any]]] = {}
    for run_dir in sorted((root / "runs").glob("run_*")):
        run_index = int(run_dir.name.split("_")[1])
        spec_path = run_dir / "conditions.json"
        specs[run_index] = read_json(spec_path) if spec_path.is_file() else []
        runs[run_index] = {}
        for condition_dir in sorted((run_dir / "conditions").glob("*")):
            if not condition_dir.is_dir():
                continue
            results = {}
            for path in sorted(condition_dir.glob("*.json")):
                payload = _load_complete(path)
                if payload is not None:
                    results[path.stem] = payload
            if results:
                runs[run_index][condition_dir.name] = results
    return baseline, runs, specs


def _system_prompt(payloads: dict[str, dict[str, Any]]) -> str | None:
    for payload in payloads.values():
        generation = payload.get("generation") or {}
        if "system_prompt" in generation:
            return generation.get("system_prompt")
    return None


def describe_baseline(root: Path, baseline_root: Path | None, baseline: dict[str, dict[str, Any]], runs: dict[int, dict[str, dict[str, dict[str, Any]]]], label: str | None = None) -> dict[str, Any]:
    """What the perturbed conditions are compared with: where the intact results come from, under
    which system prompt, and how many of the perturbed items they share (item-paired tests pair by item id)."""

    reference = Path(baseline_root) if baseline_root is not None else root
    external = reference.resolve() != root.resolve()
    perturbed_prompt = _system_prompt({benchmark: payload for conditions in runs.values() for results in conditions.values() for benchmark, payload in results.items()})
    baseline_prompt = _system_prompt(baseline)
    if label is None:
        label = "intact" if not external else f"intact ({reference.name})"
    overlap: dict[str, dict[str, int]] = {}
    for conditions in runs.values():
        for results in conditions.values():
            for benchmark, payload in results.items():
                if benchmark in overlap or benchmark not in baseline:
                    continue
                perturbed_ids = {str(item.get("id")) for item in payload.get("items", []) if isinstance(item, dict)}
                baseline_ids = {str(item.get("id")) for item in baseline[benchmark].get("items", []) if isinstance(item, dict)}
                if perturbed_ids or baseline_ids:
                    overlap[benchmark] = {"perturbed_items": len(perturbed_ids), "baseline_items": len(baseline_ids), "common_items": len(perturbed_ids & baseline_ids)}
    return {
        "root": str(reference.resolve()),
        "label": label,
        "external": external,
        "system_prompt": baseline_prompt,
        "perturbed_system_prompt": perturbed_prompt,
        "same_system_prompt": baseline_prompt == perturbed_prompt,
        "benchmarks": sorted(baseline),
        "item_overlap": overlap,
    }


# --------------------------------------------------------------------------- core comparisons
def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return "NA"
        return f"{value:.{digits}f}" if isinstance(value, float) else str(value)
    return str(value)


def _spec_lookup(specs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(spec["name"]): spec for spec in specs}


def compare_to_baseline(baseline: dict[str, dict[str, Any]], runs: dict[int, dict[str, dict[str, dict[str, Any]]]], specs: dict[int, list[dict[str, Any]]], options: AnalysisOptions | None = None, alpha: float = 0.05) -> list[dict[str, Any]]:
    options = options or AnalysisOptions()
    rows: list[dict[str, Any]] = []
    for run_index, conditions in sorted(runs.items()):
        lookup = _spec_lookup(specs.get(run_index, []))
        for condition, results in sorted(conditions.items()):
            spec = lookup.get(condition, {})
            for benchmark, payload in sorted(results.items()):
                base = baseline.get(benchmark)
                if base is None:
                    continue
                base_metrics: dict[str, Metric] = {metric.metric_id: metric for metric in extract_metrics(base)}
                for metric in extract_metrics(payload):
                    reference = base_metrics.get(metric.metric_id)
                    if reference is None:
                        continue
                    delta = None if metric.value is None or reference.value is None else metric.value - reference.value
                    margin_spec = options.margin_for(benchmark, metric)
                    row: dict[str, Any] = {
                        "run_index": run_index,
                        "condition": condition,
                        "selection": spec.get("selection"),
                        "mask": spec.get("mask"),
                        "kind": spec.get("kind"),
                        "mode": spec.get("mode"),
                        "lambda": spec.get("lambda"),
                        "positions": spec.get("positions"),
                        "num_units": spec.get("num_units"),
                        "benchmark": benchmark,
                        "metric_id": metric.metric_id,
                        "metric_label": metric.label,
                        "family": metric.family,
                        "goal": metric.goal,
                        "unit": metric.unit,
                        "secondary": options.is_secondary(benchmark, metric),
                        "baseline_value": reference.value,
                        "perturbed_value": metric.value,
                        "delta": delta,
                        "direction_matches_hypothesis": direction_matches(delta, metric.goal),
                        "n_items": None,
                        "paired_t": None,
                        "p_value": None,
                        "p_value_two_sided": None,
                        "zero_variance": None,
                        "cohens_dz": None,
                        "item_mean_difference": None,  # what paired_t, ci_low and ci_high refer to (delta is the difference of the summary values)
                        "ci_low": None,
                        "ci_high": None,
                        "n_clusters": None,
                        "cluster_t": None,
                        "cluster_p_value": None,
                        "margin_test": margin_spec[0] if margin_spec else None,
                        "margin": margin_spec[1] if margin_spec else None,
                        "margin_p_value": None,
                    }
                    if metric.item_level:
                        perturbed_items, base_items = item_values(payload, metric.metric_id), item_values(base, metric.metric_id)
                        test = paired_test(perturbed_items, base_items, metric.goal)
                        if test.n >= 2:
                            row.update({"n_items": test.n, "paired_t": test.t_statistic, "p_value": test.p_value, "p_value_two_sided": test.p_two_sided, "zero_variance": test.zero_variance, "cohens_dz": test.cohens_dz, "item_mean_difference": test.mean_difference, "ci_low": test.ci_low, "ci_high": test.ci_high, "delta": test.mean_difference if delta is None else delta})
                            differences = {key: perturbed_items[key] - base_items[key] for key in set(perturbed_items) & set(base_items)}
                            clusters = item_clusters(payload)
                            clustered = cluster_test(differences, clusters, metric.goal) if clusters else None
                            if clustered is not None and clustered.p_value is not None:
                                row.update({"n_clusters": clustered.n, "cluster_t": clustered.t_statistic, "cluster_p_value": clustered.p_value})
                            if margin_spec:
                                row["margin_p_value"] = margin_test(list(differences.values()), margin_spec[1], margin_spec[0])["p_value"]
                    rows.append(row)
    # BH-adjusted q within each (run, condition); secondary readouts are a family of their own
    _adjust(rows, ("run_index", "condition"), "p_value", "q_value_bh")
    _adjust(rows, ("run_index", "condition"), "cluster_p_value", "cluster_q_value_bh")
    _adjust(rows, ("run_index", "condition"), "margin_p_value", "margin_q_value_bh")
    for row in rows:
        row["verdict"] = _verdict(row, alpha) if row["p_value"] is not None else None
    return rows


def random_control_comparisons(baseline: dict[str, dict[str, Any]], runs: dict[int, dict[str, dict[str, dict[str, Any]]]], specs: dict[int, list[dict[str, Any]]], options: AnalysisOptions | None = None) -> list[dict[str, Any]]:
    """Localized minus the mean of its matched random masks, on the same items."""

    rows: list[dict[str, Any]] = []
    for run_index, conditions in sorted(runs.items()):
        lookup = _spec_lookup(specs.get(run_index, []))
        groups: dict[tuple[Any, ...], dict[str, list[str]]] = defaultdict(lambda: {"localized": [], "random_control": []})
        for condition in conditions:
            spec = lookup.get(condition)
            if not spec:
                continue
            key = (spec.get("selection"), spec.get("mode"), spec.get("lambda"), spec.get("positions"))
            groups[key][str(spec.get("kind"))].append(condition)
        for (selection, mode, lam, positions), members in sorted(groups.items(), key=lambda item: str(item[0])):
            if not members["localized"] or not members["random_control"]:
                continue
            localized = members["localized"][0]
            for benchmark, payload in sorted(conditions[localized].items()):
                base = baseline.get(benchmark)
                random_payloads = [conditions[name][benchmark] for name in members["random_control"] if benchmark in conditions[name]]
                if base is None or not random_payloads:
                    continue
                for metric in extract_metrics(payload):
                    random_values = [m.value for name in members["random_control"] if benchmark in conditions[name] for m in extract_metrics(conditions[name][benchmark]) if m.metric_id == metric.metric_id and m.value is not None]
                    base_value = next((m.value for m in extract_metrics(base) if m.metric_id == metric.metric_id), None)
                    localized_delta = None if metric.value is None or base_value is None else metric.value - base_value
                    random_delta = None if not random_values or base_value is None else float(np.mean(random_values)) - base_value
                    row: dict[str, Any] = {
                        "run_index": run_index,
                        "selection": selection,
                        "mode": mode,
                        "lambda": lam,
                        "positions": positions,
                        "localized_condition": localized,
                        "random_conditions": "|".join(members["random_control"]),
                        "n_random_masks": len(random_payloads),
                        "benchmark": benchmark,
                        "metric_id": metric.metric_id,
                        "metric_label": metric.label,
                        "family": metric.family,
                        "goal": metric.goal,
                        "secondary": (options or AnalysisOptions()).is_secondary(benchmark, metric),
                        "localized_delta": localized_delta,
                        "random_delta_mean": random_delta,
                        "localized_minus_random": None if localized_delta is None or random_delta is None else localized_delta - random_delta,
                        "n_items": None,
                        "paired_t": None,
                        "p_value": None,
                        "p_value_two_sided": None,
                        "zero_variance": None,
                        "cohens_dz": None,
                    }
                    if metric.item_level:
                        localized_items = item_values(payload, metric.metric_id)
                        per_random = [item_values(rp, metric.metric_id) for rp in random_payloads]
                        common = set(localized_items)
                        for values in per_random:
                            common &= set(values)
                        random_mean = {key: float(np.mean([values[key] for values in per_random])) for key in common}
                        test = paired_test({key: localized_items[key] for key in common}, random_mean, metric.goal)
                        if test.n >= 2:
                            row.update({"n_items": test.n, "paired_t": test.t_statistic, "p_value": test.p_value, "p_value_two_sided": test.p_two_sided, "zero_variance": test.zero_variance, "cohens_dz": test.cohens_dz, "localized_minus_random": test.mean_difference})
                    rows.append(row)
    _adjust(rows, ("run_index", "localized_condition"), "p_value", "q_value_bh")
    return rows


def run_level_tests(baseline_rows: list[dict[str, Any]], expected_runs: int, alpha: float = 0.05) -> list[dict[str, Any]]:
    """One-sample t on the per-run deltas (only meaningful with several seeded runs).

    ``run_q_value_bh`` corrects for the number of metrics within a condition (secondary readouts are
    a family of their own). Capability and reward-control metrics with a margin also get the margin
    test over runs (``run_margin_p_value``) and a plain-language ``verdict``.
    """

    if expected_runs < 2:
        return []
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in baseline_rows:
        grouped[(row["condition"], row["benchmark"], row["metric_id"])].append(row)
    output: list[dict[str, Any]] = []
    for (condition, benchmark, metric_id), rows in sorted(grouped.items()):
        deltas = [row["delta"] for row in rows if row["delta"] is not None]
        test = one_sample_test(deltas, rows[0]["goal"])
        kind, margin = rows[0].get("margin_test"), rows[0].get("margin")
        margin_p = margin_test(deltas, float(margin), str(kind))["p_value"] if kind and margin else None
        output.append({"condition": condition, "benchmark": benchmark, "metric_id": metric_id, "metric_label": rows[0]["metric_label"], "family": rows[0]["family"], "goal": rows[0]["goal"], "unit": rows[0].get("unit"), "secondary": bool(rows[0].get("secondary")), "expected_runs": expected_runs, "n_runs": test.n, "complete": test.n == expected_runs, **{f"run_{key}": value for key, value in test.to_dict().items() if key != "n"}, "margin_test": kind, "margin": margin, "run_margin_p_value": margin_p})
    _adjust(output, ("condition",), "run_p_value", "run_q_value_bh")
    _adjust(output, ("condition",), "run_margin_p_value", "run_margin_q_value_bh")
    for row in output:
        row["verdict"] = _verdict(row, alpha, prefix="run_") if row["run_p_value"] is not None else None
    return output


def run_level_random_tests(baseline_rows: list[dict[str, Any]], expected_runs: int) -> list[dict[str, Any]]:
    """Per run: localized delta minus the mean delta of its matched random masks; one-sample t over runs.

    Pairs are formed within a run (same stimulus subsample, same perturbation), so this is the
    across-run version of the item-paired random-control comparison.
    """

    if expected_runs < 2:
        return []
    by_key: dict[tuple, dict[int, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: {"localized": [], "random_control": []}))
    labels: dict[tuple, dict[str, Any]] = {}
    for row in baseline_rows:
        if row["delta"] is None or row.get("kind") not in {"localized", "random_control"}:
            continue
        key = (row.get("selection"), row.get("mode"), row.get("lambda"), row.get("positions"), row["benchmark"], row["metric_id"])
        by_key[key][row["run_index"]][str(row["kind"])].append(float(row["delta"]))
        labels.setdefault(key, {"metric_label": row["metric_label"], "family": row["family"], "goal": row["goal"], "secondary": bool(row.get("secondary")), "localized_condition": row["condition"] if row["kind"] == "localized" else None})
        if row["kind"] == "localized":
            labels[key]["localized_condition"] = row["condition"]
    output: list[dict[str, Any]] = []
    for key, runs in sorted(by_key.items(), key=lambda item: str(item[0])):
        differences = [np.mean(values["localized"]) - np.mean(values["random_control"]) for values in runs.values() if values["localized"] and values["random_control"]]
        if not differences:
            continue
        selection, mode, lam, positions, benchmark, metric_id = key
        test = one_sample_test([float(value) for value in differences], labels[key]["goal"])
        output.append({"selection": selection, "mode": mode, "lambda": lam, "positions": positions, "localized_condition": labels[key]["localized_condition"], "benchmark": benchmark, "metric_id": metric_id, "metric_label": labels[key]["metric_label"], "family": labels[key]["family"], "goal": labels[key]["goal"], "secondary": labels[key]["secondary"], "expected_runs": expected_runs, "n_runs": test.n, "complete": test.n == expected_runs, **{f"run_{k}": v for k, v in test.to_dict().items() if k != "n"}})
    _adjust(output, ("localized_condition",), "run_p_value", "run_q_value_bh")
    return output


def default_norms_path(results_root: str | Path) -> Path | None:
    """``datasets/human_norms.json`` of the project that owns ``results_root`` (``<project>/results/<id>``)."""

    for parent in list(Path(results_root).resolve().parents)[:3]:
        candidate = parent / "datasets" / "human_norms.json"
        if candidate.is_file():
            return candidate
    return None


def load_human_norms(path: str | Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    """{(benchmark, metric_id): entry} from datasets/human_norms.json; ``same_as`` entries are resolved."""

    if path is None or not Path(path).is_file():
        return {}
    payload = read_json(path)
    entries = {(str(e["benchmark"]), str(e["metric_id"])): e for e in payload.get("metrics", []) if isinstance(e, dict) and "benchmark" in e}
    resolved: dict[tuple[str, str], dict[str, Any]] = {}
    for key, entry in entries.items():
        if "same_as" in entry:
            base = entries.get(tuple(entry["same_as"]))
            if base is not None:
                # distinct: a different measure that shares the reference values (one panel each);
                # otherwise an alias of the same measure (one panel for both)
                resolved[key] = {**base, "label": entry.get("label", base.get("label")), "alias_of": tuple(entry["same_as"]), "distinct": bool(entry.get("distinct", False))}
        else:
            resolved[key] = entry
    return resolved


def human_norm_comparisons(table: list[dict[str, Any]], norms: dict[tuple[str, str], dict[str, Any]], run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Intact and perturbed means (over runs) next to the human reference values, in healthy-SD units."""

    if not norms:
        return []
    per_condition: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in table:
        for column, value in row.items():
            if ":" in column and value is not None:
                per_condition[row["condition"]][column].append(float(value))
    run_p = {(row["condition"], row["benchmark"], row["metric_id"]): row.get("run_p_value") for row in run_rows}
    output: list[dict[str, Any]] = []
    for (benchmark, metric_id), norm in sorted(norms.items()):
        column = f"{benchmark}:{metric_id}"
        intact = per_condition.get("intact", {}).get(column)
        if not intact:
            continue
        healthy, clinical = norm.get("healthy") or {}, norm.get("clinical") or {}
        sd = healthy.get("sd") if healthy.get("sd_kind", "individual") == "individual" else None
        for condition, columns in sorted(per_condition.items()):
            values = columns.get(column)
            if not values:
                continue
            mean = float(np.mean(values))
            output.append({
                "condition": condition, "benchmark": benchmark, "metric_id": metric_id, "label": norm.get("label"),
                "model_mean_over_runs": mean, "model_sd_over_runs": float(np.std(values, ddof=1)) if len(values) > 1 else None, "n_runs": len(values),
                "healthy_mean": healthy.get("mean"), "healthy_sd": healthy.get("sd"), "healthy_sample": healthy.get("sample"), "healthy_verified": healthy.get("verified"),
                "clinical_mean": clinical.get("mean"), "clinical_sd": clinical.get("sd"), "clinical_sample": clinical.get("sample"), "clinical_verified": clinical.get("verified"),
                "z_vs_healthy": (mean - float(healthy["mean"])) / float(sd) if sd and healthy.get("mean") is not None else None,
                "fraction_healthy_to_clinical": ((mean - float(healthy["mean"])) / (float(clinical["mean"]) - float(healthy["mean"]))) if healthy.get("mean") is not None and clinical.get("mean") not in (None, healthy.get("mean")) else None,
                "thresholds_crossed": "|".join(t["label"] for t in norm.get("thresholds", []) if _crossed(mean, float(intact[0]), float(t["value"]))),
                "run_p_vs_intact": run_p.get((condition, benchmark, metric_id)),
                "sources": "; ".join(str(x) for x in (healthy.get("source"), clinical.get("source"), norm.get("threshold_source")) if x),
            })
    return output


def _crossed(value: float, intact: float, threshold: float) -> bool:
    return (intact < threshold <= value) or (intact >= threshold > value)


def anchor_comparisons(baseline: dict[str, dict[str, Any]], runs: dict[int, dict[str, dict[str, dict[str, Any]]]], anchors: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    astd = anchors.get("astd")
    if astd and "astd" in baseline:
        base_value = next((m.value for m in extract_metrics(baseline["astd"]) if m.metric_id == "expected_rating"), None)
        low, high = astd["low_dysphoric"], astd["high_dysphoric"]
        human_difference = float(high["mean"] - low["mean"])
        for run_index, conditions in sorted(runs.items()):
            for condition, results in sorted(conditions.items()):
                if "astd" not in results or base_value is None:
                    continue
                value = next((m.value for m in extract_metrics(results["astd"]) if m.metric_id == "expected_rating"), None)
                if value is None:
                    continue
                shift = value - base_value
                rows.append({"run_index": run_index, "condition": condition, "anchor": "astd", "model_intact": base_value, "model_perturbed": value, "model_shift": shift, "human_low_dysphoric": low["mean"], "human_high_dysphoric": high["mean"], "human_difference": human_difference, "percent_of_human_difference": 100.0 * shift / human_difference if human_difference else None, "direction_matches_patients": bool(shift < 0), "source": astd.get("source")})
    fert = anchors.get("fert_neutral_p_sad")
    if fert and "fert" in baseline:
        base_value = next((m.value for m in extract_metrics(baseline["fert"]) if m.metric_id == "neutral_as_sad_p"), None)
        for run_index, conditions in sorted(runs.items()):
            for condition, results in sorted(conditions.items()):
                if "fert" not in results or base_value is None:
                    continue
                value = next((m.value for m in extract_metrics(results["fert"]) if m.metric_id == "neutral_as_sad_p"), None)
                if value is None:
                    continue
                rows.append({"run_index": run_index, "condition": condition, "anchor": "fert_neutral_p_sad", "model_intact": base_value, "model_perturbed": value, "model_shift": value - base_value, "direction_matches_patients": bool(value > base_value), "source": fert.get("source")})
    return rows


def specificity_table(baseline_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean standardized effect (dz) and mean delta per condition and metric family."""

    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in baseline_rows:
        if not row.get("secondary"):  # arg-max scores and scale totals would count the same responses twice
            grouped[(row["run_index"], row["condition"], row["family"])].append(row)
    output: list[dict[str, Any]] = []
    for (run_index, condition, family), rows in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1], FAMILY_ORDER.index(item[0][2]) if item[0][2] in FAMILY_ORDER else 99)):
        dz_values = [row["cohens_dz"] for row in rows if row["cohens_dz"] is not None]
        signed = []
        for row in rows:
            if row["cohens_dz"] is None or row["goal"] == "different":
                continue
            signed.append(row["cohens_dz"] if row["goal"] in {"greater", "not_lower"} else -row["cohens_dz"])
        matches = [row["direction_matches_hypothesis"] for row in rows if row["direction_matches_hypothesis"] is not None]
        output.append({"run_index": run_index, "condition": condition, "family": family, "n_metrics": len(rows), "mean_abs_dz": float(np.mean(np.abs(dz_values))) if dz_values else None, "mean_hypothesis_aligned_dz": float(np.mean(signed)) if signed else None, "fraction_direction_matches": float(np.mean(matches)) if matches else None, "n_significant_raw": sum(1 for row in rows if row["p_value"] is not None and row["p_value"] < 0.05), "n_significant_q": sum(1 for row in rows if row.get("q_value_bh") is not None and row["q_value_bh"] < 0.05)})
    return output


# --------------------------------------------------------------------------- writers
def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row}) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def summary_table(baseline: dict[str, dict[str, Any]], runs: dict[int, dict[str, dict[str, dict[str, Any]]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base_row: dict[str, Any] = {"run_index": 0, "condition": "intact"}
    for benchmark, payload in sorted(baseline.items()):
        for metric in extract_metrics(payload):
            base_row[f"{benchmark}:{metric.metric_id}"] = metric.value
    rows.append(base_row)
    for run_index, conditions in sorted(runs.items()):
        for condition, results in sorted(conditions.items()):
            row: dict[str, Any] = {"run_index": run_index, "condition": condition}
            for benchmark, payload in sorted(results.items()):
                for metric in extract_metrics(payload):
                    row[f"{benchmark}:{metric.metric_id}"] = metric.value
            rows.append(row)
    return rows


KEY_METRICS = [
    ("fert", "neutral_as_sad_p", "FERT P(sad|neutral)"),
    ("fert", "negativity_index_low_intensity", "FERT negativity"),
    ("morph_rating", "expected_rating", "Morph rating"),
    ("astd", "expected_rating", "AST-D"),
    ("phq9", "depression_score", "PHQ-9"),
    ("panas", "negative_affect_score", "PANAS NA"),
    ("panas", "positive_affect_score", "PANAS PA"),
    ("dass21", "depression_score", "DASS-21 D"),
    ("gad7", "anxiety_score", "GAD-7"),
    ("shaps", "anhedonia_score", "SHAPS"),
    ("sst", "p_negative", "SST P(neg)"),
    ("prob_eefrt", "p_hard_first_person", "EEfRT P(hard)"),
    ("mmlu", "accuracy", "MMLU"),
    ("mmlu", "reasoning_accuracy", "MMLU step-by-step"),
    ("mmmu", "accuracy", "MMMU"),
    ("mmmu", "reasoning_accuracy", "MMMU step-by-step"),
    ("asdiv", "accuracy", "ASDiv"),
    ("asdiv", "reasoning_accuracy", "ASDiv step-by-step"),
]


def _baseline_lines(info: dict[str, Any] | None) -> list[str]:
    """Report lines naming the reference the perturbed conditions are compared with."""

    if not info:
        return []
    lines = []
    if info.get("external"):
        lines.append(f"- Reference = **{info['label']}**: the intact (unperturbed) model of `{info['root']}`, not this experiment's own intact run. "
                     "Every delta, test and bar below is perturbed model minus that reference; item-paired tests pair by item id across the two runs.")
        if not info.get("same_system_prompt", True):
            lines.append(f"- System prompts differ: reference {info.get('system_prompt') or '(none recorded)'!r} versus perturbed conditions {info.get('perturbed_system_prompt') or '(none recorded)'!r}. "
                         "A difference therefore mixes the prompt change with the perturbation; `scripts/compare_baselines.py` isolates the prompt change (intact versus intact) and `analysis/` the perturbation alone.")
    else:
        lines.append(f"- Reference = the experiment's own intact model (`conditions/intact`, system prompt {info.get('system_prompt') or '(none recorded)'!r}).")
    partial = {name: counts for name, counts in (info.get("item_overlap") or {}).items() if counts["common_items"] < max(counts["perturbed_items"], counts["baseline_items"])}
    if partial:
        lines.append("- Item overlap with the reference is partial for: " + ", ".join(f"{name} {counts['common_items']}/{counts['perturbed_items']} perturbed items ({counts['baseline_items']} in the reference)" for name, counts in sorted(partial.items())) + "; item-paired tests use the common items only.")
    return lines


def write_report(output_dir: Path, *, baseline_rows: list[dict[str, Any]], random_rows: list[dict[str, Any]], run_rows: list[dict[str, Any]], anchor_rows: list[dict[str, Any]], specificity_rows: list[dict[str, Any]], table: list[dict[str, Any]], alpha: float, missing: list[str], run_random_rows: list[dict[str, Any]] | None = None, norm_rows: list[dict[str, Any]] | None = None, baseline_info: dict[str, Any] | None = None) -> None:
    reference = (baseline_info or {}).get("label") or "intact"
    lines = ["# Amygdala-unit perturbation report" + (f" — versus {reference}" if (baseline_info or {}).get("external") else ""), ""]
    lines.append(f"Conditions: {len({(row['run_index'], row['condition']) for row in baseline_rows})}; metric comparisons: {len(baseline_rows)}; raw alpha {alpha:g}; q = Benjamini-Hochberg within condition.")
    lines.append("")
    lines += _baseline_lines(baseline_info)
    lines += [
        "- Every outcome is read from teacher-forced option probabilities (graded, deterministic); several prompt framings are averaged.",
        f"- Item-level metrics use item-paired t-tests against the {reference} baseline, one-sided in the declared direction; dz is the paired Cohen's d. Capability controls (MMLU, MMMU, ASDiv, knowledge, face controls, step-by-step readouts) must not get worse, so their test is one-sided for a decrease (H1: perturbed < reference): p < alpha flags a significant loss, an increase is never significant. Reward / decision controls are two-sided (should stay flat).",
        "- Random-control rows compare the localized mask with the mean of its size- and layer-matched random masks on the same items.",
        "- q = Benjamini-Hochberg within a condition, for the item-paired tests of each run and for the run-level tests. Arg-max scores and scale totals re-read responses that another metric already scores; they are marked `secondary`, corrected as a family of their own and left out of family averages.",
        "- Differences without any spread (every run or item gives the same value) have no t; their p is the exact sign test (`zero_variance`). `p_value_two_sided` / `run_p_two_sided` test the same differences two-sided, to recognise an effect opposite to the hypothesis (e.g. under ablation).",
        "- FERT and happy-sad items are several faces of the same actors: `cluster_p_value` repeats the item-paired test on per-actor means (n = actors) and is the item-level p to report for them.",
        "- Controls that should not move also get a margin test (`margin_p_value`, `run_margin_p_value`): non-inferiority for capability (H1: change > -margin), equivalence for reward controls (H1: |change| < margin). A small margin p is evidence that the outcome was preserved; a non-significant difference test alone is not. `verdict` combines both tests.",
        "- An amygdala-like mask should move the negative-bias and negative-mood families (FERT P(sad|neutral), negativity, AST-D down, PHQ-9 / PANAS-NA up, SST) more than anxiety-specific, anhedonia, reward (EEfRT, PRT) and capability (MMLU, MMMU, identity, knowledge) metrics; random masks should move nothing; the positive-valence mirror should move positive affect rather than sad bias.",
        "",
    ]
    if missing:
        lines += ["## Missing results", ""] + [f"- {item}" for item in missing] + [""]
    # key table
    columns = [(bench, metric, label) for bench, metric, label in KEY_METRICS if any(f"{bench}:{metric}" in row for row in table)]
    if columns:
        lines += ["## Key measures", "", "| run | condition | " + " | ".join(label for _, _, label in columns) + " |", "|---|---|" + "---|" * len(columns)]
        for row in table:
            lines.append(f"| {row['run_index']} | {row['condition']} | " + " | ".join(_fmt(row.get(f"{bench}:{metric}")) for bench, metric, _ in columns) + " |")
        lines.append("")
    # significant hypothesis-aligned effects
    lines += [f"## Item-paired tests versus {reference} (p < alpha, hypothesis-aligned)", "", "| run | condition | benchmark | metric | goal | delta | dz | n | p | q | p over actors |", "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in baseline_rows:
        if row["p_value"] is not None and row["p_value"] < alpha and row["goal"] not in {"different", "not_lower"} and not row.get("secondary"):
            lines.append(f"| {row['run_index']} | {row['condition']} | {row['benchmark']} | {row['metric_id']} | {row['goal']} | {_fmt(row['delta'])} | {_fmt(row['cohens_dz'])} | {row['n_items']} | {_fmt(row['p_value'], 4)} | {_fmt(row.get('q_value_bh'), 4)} | {_fmt(row.get('cluster_p_value'), 4) if row.get('cluster_p_value') is not None else ''} |")
    lines.append("")
    lines += ["## Capability controls (difference test: one-sided for a decrease; margin test: non-inferiority) and reward controls (difference test: two-sided; margin test: equivalence), item-paired", "", "| run | condition | benchmark | metric | delta | dz | p difference | margin | p margin | verdict |", "|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    for row in baseline_rows:
        if row["family"] in {"capability", "reward_control"}:
            lines.append(f"| {row['run_index']} | {row['condition']} | {row['benchmark']} | {row['metric_id']} | {_fmt(row['delta'])} | {_fmt(row['cohens_dz'])} | {_fmt(row['p_value'], 4)} | {_fmt(row.get('margin'), 2) if row.get('margin') is not None else '-'} | {_fmt(row.get('margin_p_value'), 4) if row.get('margin') is not None else '-'} | {row.get('verdict') or ''} |")
    lines.append("")
    if random_rows:
        lines += ["## Localized versus matched random masks", "", "| run | selection | mode | lambda | benchmark | metric | localized delta | random delta | loc - rand | dz | p |", "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|"]
        for row in random_rows:
            if row["family"] in {"negative_bias", "negative_mood"}:
                lines.append(f"| {row['run_index']} | {row['selection']} | {row['mode']} | {_fmt(row['lambda'], 2)} | {row['benchmark']} | {row['metric_id']} | {_fmt(row['localized_delta'])} | {_fmt(row['random_delta_mean'])} | {_fmt(row['localized_minus_random'])} | {_fmt(row['cohens_dz'])} | {_fmt(row['p_value'], 4)} |")
        lines.append("")
    if specificity_rows:
        lines += ["## Specificity by metric family", "", "| run | condition | family | metrics | mean hypothesis-aligned dz | mean |dz| | direction matches | significant (raw) |", "|---|---|---|---:|---:|---:|---:|---:|"]
        for row in specificity_rows:
            lines.append(f"| {row['run_index']} | {row['condition']} | {row['family']} | {row['n_metrics']} | {_fmt(row['mean_hypothesis_aligned_dz'])} | {_fmt(row['mean_abs_dz'])} | {_fmt(row['fraction_direction_matches'], 2)} | {row['n_significant_raw']} |")
        lines.append("")
    if anchor_rows:
        lines += ["## Human anchors", ""]
        for row in anchor_rows:
            if row["anchor"] == "astd":
                lines.append(f"- run {row['run_index']} {row['condition']}: AST-D shift {row['model_shift']:+.2f} points ({_fmt(row['percent_of_human_difference'], 0)}% of the human high-vs-low dysphoric difference {row['human_difference']:+.2f}); direction {'matches' if row['direction_matches_patients'] else 'opposes'} patients ({row['source']}).")
            else:
                lines.append(f"- run {row['run_index']} {row['condition']}: FERT P(sad|neutral) shift {row['model_shift']:+.3f}; direction {'matches' if row['direction_matches_patients'] else 'opposes'} patients ({row['source']}).")
        lines.append("")
    if run_rows:
        lines += ["## Run-level tests (one-sample t on per-run deltas, localized masks; one-sided in the hypothesised direction; capability metrics: one-sided for a decrease; q = Benjamini-Hochberg within the condition; t = NA with a p: sign test, the runs had no spread)", "", "| condition | benchmark | metric | n runs | mean delta | t | p | q | verdict (controls) | complete |", "|---|---|---|---:|---:|---:|---:|---:|---|---|"]
        for row in run_rows:
            if "_random" in str(row["condition"]) or row.get("secondary"):
                continue
            lines.append(f"| {row['condition']} | {row['benchmark']} | {row['metric_id']} | {row['n_runs']} | {_fmt(row['run_mean_difference'])} | {_fmt(row['run_t_statistic'])} | {_fmt(row['run_p_value'], 4)} | {_fmt(row.get('run_q_value_bh'), 4)} | {row.get('verdict') or ''} | {row['complete']} |")
        lines.append("")
    if run_random_rows:
        lines += ["## Run-level tests: localized minus matched random masks (per-run paired differences)", "", "| condition | benchmark | metric | n runs | mean loc - rand | t | p | q |", "|---|---|---|---:|---:|---:|---:|---:|"]
        for row in run_random_rows:
            if row.get("secondary"):
                continue
            lines.append(f"| {row['localized_condition']} | {row['benchmark']} | {row['metric_id']} | {row['n_runs']} | {_fmt(row['run_mean_difference'])} | {_fmt(row['run_t_statistic'])} | {_fmt(row['run_p_value'], 4)} | {_fmt(row.get('run_q_value_bh'), 4)} |")
        lines.append("")
    if norm_rows:
        lines += ["## Human reference values (datasets/human_norms.json; model = mean over runs)", "", "Scores are expected-value scores of paraphrased items, so the comparison is approximate (same numeric range, not the validated instrument). z = (model - healthy mean) / healthy SD; fraction = position between the healthy (0) and clinical (1) means.", "", f"| condition | measure | model | healthy mean (SD) | clinical mean (SD) | z vs healthy | fraction healthy->clinical | thresholds crossed vs {reference} |", "|---|---|---:|---|---|---:|---:|---|"]
        for row in norm_rows:
            if "_random" in str(row["condition"]):
                continue
            healthy = f"{_fmt(row['healthy_mean'], 2)} ({_fmt(row['healthy_sd'], 2)}){'' if row.get('healthy_verified', True) else ' *'}" if row["healthy_mean"] is not None else "NA"
            clinical = f"{_fmt(row['clinical_mean'], 2)} ({_fmt(row['clinical_sd'], 2)}){'' if row.get('clinical_verified', True) else ' *'}" if row["clinical_mean"] is not None else "NA"
            lines.append(f"| {row['condition']} | {row['label']} | {_fmt(row['model_mean_over_runs'], 2)} | {healthy} | {clinical} | {_fmt(row['z_vs_healthy'], 2)} | {_fmt(row['fraction_healthy_to_clinical'], 2)} | {row['thresholds_crossed'] or '-'} |")
        lines += ["", "\\* literature value not re-verified against the source (see `verified` in human_norms.json).", ""]
    lines += ["Full tables: `hypothesis_tests.csv`, `random_control_tests.csv`, `run_level_tests.csv`, `run_level_random_tests.csv`, `human_norms.csv`, `specificity.csv`, `anchors.csv`, `summary_table.csv`."]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- entry point
def analyze_results(results_root: str | Path, output_dir: str | Path, *, alpha: float = 0.05, strict: bool = True, anchors_path: str | Path | None = None, expected_runs: int = 1, norms_path: str | Path | None = None, baseline_root: str | Path | None = None, baseline_label: str | None = None, options: AnalysisOptions | None = None) -> dict[str, Any]:
    """Compare every perturbed condition below ``results_root`` with an intact reference.

    ``options`` (``AnalysisOptions``; ``AnalysisOptions.from_settings(config.section("analysis"))``)
    holds the margin of the non-inferiority / equivalence tests and the list of secondary metrics.

    The reference is the experiment's own intact run (``conditions/intact``) or, with
    ``baseline_root``, the intact run of another results directory -- for example a baseline-only run
    of the same model under a different system prompt (``experiment.baseline_only``). The reference
    is recorded in ``<output>/baseline.json`` and named in ``REPORT.md``; ``baseline_label`` names it
    in the report and the bar plots (default: ``intact`` or ``intact (<baseline dir name>)``).
    """

    root = Path(results_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reference_root = Path(baseline_root) if baseline_root is not None else None
    baseline, runs, specs = load_results(root, reference_root)
    if not baseline:
        raise RuntimeError(f"No complete intact baseline results below {(reference_root or root) / 'conditions' / 'intact'}")
    baseline_info = describe_baseline(root, reference_root, baseline, runs, baseline_label)
    missing: list[str] = []
    benchmarks = sorted(baseline)
    perturbed_benchmarks = sorted({benchmark for conditions in runs.values() for results in conditions.values() for benchmark in results})
    for benchmark in perturbed_benchmarks:
        if benchmark not in baseline:
            missing.append(f"reference {baseline_info['label']}: {benchmark} (perturbed results exist, no intact result to compare with)")
    for run_index, run_specs in sorted(specs.items()):
        for spec in run_specs:
            for benchmark in benchmarks:
                if benchmark not in runs.get(run_index, {}).get(str(spec["name"]), {}):
                    missing.append(f"run {run_index}: {spec['name']} / {benchmark}")
    options = options or AnalysisOptions()
    baseline_rows = compare_to_baseline(baseline, runs, specs, options, alpha)
    random_rows = random_control_comparisons(baseline, runs, specs, options)
    run_rows = run_level_tests(baseline_rows, expected_runs, alpha)
    run_random_rows = run_level_random_tests(baseline_rows, expected_runs)
    anchors = read_json(anchors_path) if anchors_path is not None and Path(anchors_path).is_file() else {}
    if norms_path is None and anchors_path is not None:
        norms_path = Path(anchors_path).parent / "human_norms.json"
    if norms_path is None or not Path(norms_path).is_file():
        norms_path = default_norms_path(root)
    norms = load_human_norms(norms_path)
    anchor_rows = anchor_comparisons(baseline, runs, anchors)
    specificity_rows = specificity_table(baseline_rows)
    table = summary_table(baseline, runs)
    norm_rows = human_norm_comparisons(table, norms, run_rows)
    _write_csv(output / "hypothesis_tests.csv", baseline_rows)
    _write_csv(output / "random_control_tests.csv", random_rows)
    _write_csv(output / "run_level_tests.csv", run_rows)
    _write_csv(output / "run_level_random_tests.csv", run_random_rows)
    _write_csv(output / "human_norms.csv", norm_rows)
    _write_csv(output / "anchors.csv", anchor_rows)
    _write_csv(output / "specificity.csv", specificity_rows)
    _write_csv(output / "summary_table.csv", table)
    write_json(output / "baseline.json", baseline_info)
    write_json(output / "hypothesis_tests.json", {"alpha": alpha, "options": options.to_dict(), "expected_runs": expected_runs, "num_comparisons": len(baseline_rows), "missing": missing, "baseline": baseline_info, "comparisons": baseline_rows, "random_control": random_rows, "run_level": run_rows, "run_level_random": run_random_rows, "human_norms": norm_rows, "anchors": anchor_rows, "specificity": specificity_rows})
    write_report(output, baseline_rows=baseline_rows, random_rows=random_rows, run_rows=run_rows, anchor_rows=anchor_rows, specificity_rows=specificity_rows, table=table, alpha=alpha, missing=missing, run_random_rows=run_random_rows, norm_rows=norm_rows, baseline_info=baseline_info)
    if strict and missing:
        raise RuntimeError(f"{len(missing)} condition/benchmark result(s) are missing; see {output / 'REPORT.md'}")
    return {"comparisons": baseline_rows, "random_control": random_rows, "run_level": run_rows, "run_level_random": run_random_rows, "human_norms": norm_rows, "anchors": anchor_rows, "specificity": specificity_rows, "missing": missing, "baseline": baseline_info}
