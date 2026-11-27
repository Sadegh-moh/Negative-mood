"""Scoring helpers shared by every adapter.

All tests read answers as teacher-forced option probabilities (graded and
deterministic); several prompt framings are averaged. Each adapter declares
its outcomes in ``summary['scored_metrics']`` and stores per-item
contributions in ``item['metrics']`` so the analysis can pair items across
conditions without knowing the test.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Sequence

import numpy as np

VALID_GOALS = frozenset({"greater", "lower", "different", "not_lower"})  # not_lower: a capability that must not decrease (one-sided test of a drop)


def average_framings(runtime: Any, images: Any, prompts: Sequence[str], option_sets: Sequence[Sequence[str]]) -> dict[str, float]:
    """Average option probabilities over prompt framings; option sets may be shuffled per framing."""

    totals: dict[str, float] = defaultdict(float)
    for index, (prompt, options) in enumerate(zip(prompts, option_sets)):
        probabilities = runtime.score_options(images, prompt, list(options), record_dialogue=index == 0)  # one transcript per item
        for option, value in probabilities.items():
            totals[option] += value / len(prompts)
    return dict(totals)


def expected_value(probabilities: dict[str, float], values: dict[str, float] | None = None) -> float:
    total = 0.0
    for option, probability in probabilities.items():
        total += probability * (values[option] if values is not None else float(option))
    return float(total)


def argmax_option(probabilities: dict[str, float]) -> str:
    return max(probabilities.items(), key=lambda pair: pair[1])[0]


def fit_pse(x: Sequence[float], p: Sequence[float]) -> dict[str, float]:
    """Least-squares logistic ``p = 1 / (1 + exp(-(x - mu) / s))``; returns the 50% point and slope."""

    xs = np.asarray(x, dtype=float)
    ps = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    logit = np.log(ps / (1 - ps))
    design = np.vstack([xs, np.ones_like(xs)]).T
    slope, intercept = np.linalg.lstsq(design, logit, rcond=None)[0]
    if abs(slope) < 1e-8:
        return {"pse": float("nan"), "slope": 0.0}
    return {"pse": float(-intercept / slope), "slope": float(slope)}


def cohens_d(first: Sequence[float], second: Sequence[float]) -> float:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / (pooled + 1e-12))


def metric(
    metric_id: str,
    label: str,
    value: float | None,
    *,
    goal: str,
    family: str,
    unit: str = "score",
    item_level: bool = False,
    note: str | None = None,
) -> dict[str, Any]:
    """One self-describing outcome for the analysis layer."""

    if goal not in VALID_GOALS:
        raise ValueError(f"goal must be one of {sorted(VALID_GOALS)}")
    row: dict[str, Any] = {
        "metric_id": metric_id,
        "label": label,
        "value": None if value is None or (isinstance(value, float) and not math.isfinite(value)) else float(value),
        "goal": goal,
        "family": family,
        "unit": unit,
        "item_level": bool(item_level),
    }
    if note:
        row["note"] = note
    return row


def mean_or_none(values: Sequence[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(clean)) if clean else None


def checkpoint_if_due(checkpoint: Any, items: list[dict[str, Any]], summary: dict[str, Any], *, every: int) -> None:
    if checkpoint is not None and every > 0 and len(items) % every == 0:
        checkpoint(items, summary)


def limited(items: Sequence[Any], limit: int, key: Callable[[Any], Any] | None = None) -> list[Any]:
    """First ``limit`` items (all when limit is 0); with ``key`` the first ``limit`` of every category."""

    rows = list(items)
    if int(limit) <= 0:
        return rows
    if key is None:
        return rows[: int(limit)]
    counts: dict[Any, int] = {}
    kept: list[Any] = []
    for row in rows:
        group = key(row)
        if counts.get(group, 0) < int(limit):
            counts[group] = counts.get(group, 0) + 1
            kept.append(row)
    return kept


def load_image(path: str) -> Any:
    from PIL import Image

    image = Image.open(path).convert("RGB")
    image.filename = path  # type: ignore[attr-defined]
    return image
