from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

VALID_GOALS = frozenset({"greater", "lower", "different", "not_lower"})

# Capability controls (MMLU, MMMU, ASDiv, knowledge, face controls, their step-by-step readouts) must
# not get worse; getting better is fine. Their tests are therefore one-sided for a decrease
# (``not_lower``) whatever goal the result file declares -- older result files say ``different``.
CAPABILITY_GOAL = "not_lower"


@dataclass(frozen=True)
class Metric:
    metric_id: str
    label: str
    value: float | None
    goal: str
    family: str
    unit: str
    item_level: bool
    secondary: bool = False  # a second readout of responses another metric already scores (see ``is_secondary``)


def is_secondary(metric_id: str, subscale_scores: bool) -> bool:
    """Structural duplicates that must not be counted as separate evidence.

    * ``<name>_argmax``  the arg-max readout of a score whose expected-value readout is the primary one
    * ``total_score``    when the same scale also reports its subscale scores: the total is the sum of
                         the subscales (and identical to the subscale when there is only one)

    Secondary metrics are still tested and reported, but they form their own multiple-comparison
    family and are left out of family averages, counts and rankings.
    """

    return metric_id.endswith("_argmax") or (metric_id == "total_score" and subscale_scores)


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def extract_metrics(payload: dict[str, Any]) -> list[Metric]:
    """Every adapter declares its outcomes in summary['scored_metrics']."""

    rows = payload.get("summary", {}).get("scored_metrics", [])
    subscale_scores = any(
        isinstance(row, dict) and str(row.get("metric_id", "")).endswith("_score") and row.get("metric_id") != "total_score" and bool(row.get("item_level", False)) for row in rows
    )
    output: list[Metric] = []
    for row in rows:
        if not isinstance(row, dict) or "metric_id" not in row:
            continue
        goal = str(row.get("goal", "greater"))
        if goal not in VALID_GOALS:
            continue
        if str(row.get("family", "other")) == "capability" and goal == "different":
            goal = CAPABILITY_GOAL
        output.append(
            Metric(
                metric_id=str(row["metric_id"]),
                label=str(row.get("label", row["metric_id"])),
                value=_number(row.get("value")),
                goal=goal,
                family=str(row.get("family", "other")),
                unit=str(row.get("unit", "score")),
                item_level=bool(row.get("item_level", False)),
                secondary=bool(row.get("secondary", False)) or is_secondary(str(row["metric_id"]), subscale_scores),
            )
        )
    return output


def item_values(payload: dict[str, Any], metric_id: str) -> dict[str, float]:
    """Per-item contributions to one metric, keyed by item id (items without a value are skipped)."""

    output: dict[str, float] = {}
    for item in payload.get("items", []):
        metrics = item.get("metrics") if isinstance(item, dict) else None
        if not isinstance(metrics, dict) or metric_id not in metrics:
            continue
        value = _number(metrics[metric_id])
        if value is not None:
            output[str(item.get("id"))] = value
    return output


def item_clusters(payload: dict[str, Any], field: str = "actor") -> dict[str, str]:
    """{item id: cluster} for results whose items belong to clusters (several faces of one actor)."""

    output: dict[str, str] = {}
    for item in payload.get("items", []):
        if isinstance(item, dict) and item.get(field) not in (None, ""):
            output[str(item.get("id"))] = str(item[field])
    return output
