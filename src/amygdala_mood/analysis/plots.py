"""Figures for an experiment root (matplotlib is imported lazily; every figure is optional).

* ``localization_<selection>.png``   per-layer unit counts and the combined statistic with the threshold
* ``validation_<selection>.png``     held-out response profiles: selected versus random units per set
* ``generalization_matrix.png``      selectivity of "select on X, test on Y" minus random
* ``calibration.png``                unit shift, perplexity ratio and MMLU accuracy versus lambda
* ``dose_response.png``              key battery metrics versus lambda, localized against random masks
* ``specificity.png``                hypothesis-aligned dz per metric family and condition
* ``bars_<condition>.png``           intact / perturbed / matched-random bars per test with the run-level
                                     t-test brackets and the human reference values (mean +/- SD, thresholds)
* ``bars_overview.png``              the same bars for every perturbation of the experiment side by side
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from amygdala_mood.io import read_json

from .report import FAMILY_ORDER, KEY_METRICS, default_norms_path, load_human_norms


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any) -> float | None:
    if value in (None, "", "NA", "None"):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


# --------------------------------------------------------------------------- localization
def plot_localization(selection_dir: Path, out_path: Path) -> Path | None:
    stats_path, summary_path = selection_dir / "unit_stats.npz", selection_dir / "summary.json"
    if not (stats_path.is_file() and summary_path.is_file()):
        return None
    plt = _pyplot()
    stats = np.load(stats_path)
    summary = read_json(summary_path)
    combined = np.asarray(stats["combined_t"], dtype=float)
    selected = np.asarray(stats["selected"], dtype=bool)
    alive = np.asarray(stats["alive"], dtype=bool)
    per_layer = selected.reshape(combined.shape).sum(axis=1) if selected.shape == combined.shape else np.bincount(np.flatnonzero(selected) // combined.shape[1], minlength=combined.shape[0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(np.arange(combined.shape[0]), per_layer, color="#b03a2e")
    axes[0].set_xlabel("decoder layer")
    axes[0].set_ylabel("selected units")
    axes[0].set_title(f"{summary['name']}: {summary['num_selected']} units")
    values = combined[alive.reshape(combined.shape)] if alive.shape == combined.shape else combined.ravel()
    values = values[np.isfinite(values)]
    if values.size:
        axes[1].hist(values, bins=120, color="#7f8c8d")
        chosen = combined.ravel()[selected.ravel()] if selected.size == combined.size else np.array([])
        chosen = chosen[np.isfinite(chosen)]
        if chosen.size:
            axes[1].axvline(float(chosen.min()), color="#b03a2e", linestyle="--", label=f"threshold {float(chosen.min()):.2f}")
            axes[1].legend(loc="upper right")
        axes[1].set_yscale("log")
    axes[1].set_xlabel("combined statistic (negative > neutral)")
    axes[1].set_ylabel("alive units")
    axes[1].set_title(summary.get("rule", ""), fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_validation(validation_path: Path, out_path: Path) -> Path | None:
    if not validation_path.is_file():
        return None
    report = read_json(validation_path)
    sets = report.get("sets", {})
    if not sets:
        return None
    plt = _pyplot()
    conditions = ["negative", "neutral", "positive"]
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets), 3.6), squeeze=False)
    for axis, (set_name, entry) in zip(axes[0], sets.items()):
        selected = entry.get("selected", {})
        random_mean = entry.get("random_mean", {})
        present = [condition for condition in conditions if condition in selected]
        x = np.arange(len(present))
        axis.bar(x - 0.2, [selected[c] for c in present], width=0.4, color="#b03a2e", label="selected")
        if random_mean:
            axis.bar(x + 0.2, [random_mean.get(c, np.nan) for c in present], width=0.4, color="#95a5a6", label="random (mean)")
        axis.set_xticks(x)
        axis.set_xticklabels(present)
        d = entry.get("effect_size_d")
        axis.set_title(f"{set_name}\nd={d:+.2f}" if d is not None else set_name, fontsize=9)
        axis.axhline(0, color="black", linewidth=0.6)
    axes[0][0].set_ylabel("mean pooled response")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"Held-out profile: {report.get('mask')} ({report.get('num_units')} units)", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_generalization_matrix(matrix_path: Path, out_path: Path) -> Path | None:
    if not matrix_path.is_file():
        return None
    rows = read_json(matrix_path).get("rows", [])
    if not rows:
        return None
    plt = _pyplot()
    selected_on = sorted({row["selected_on"] for row in rows})
    tested_on = sorted({row["tested_on"] for row in rows})
    matrix = np.full((len(selected_on), len(tested_on)), np.nan)
    for row in rows:
        matrix[selected_on.index(row["selected_on"]), tested_on.index(row["tested_on"])] = float(row.get("d_selected", row["si_selected"])) - float(row.get("d_random_mean", row["si_random_mean"]))
    fig, axis = plt.subplots(figsize=(1.4 * len(tested_on) + 2.5, 1.0 * len(selected_on) + 2))
    limit = float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 1.0
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
    axis.set_xticks(range(len(tested_on)))
    axis.set_xticklabels(tested_on, rotation=30, ha="right")
    axis.set_yticks(range(len(selected_on)))
    axis.set_yticklabels(selected_on)
    axis.set_xlabel("tested on")
    axis.set_ylabel("selected on")
    for i in range(len(selected_on)):
        for j in range(len(tested_on)):
            if np.isfinite(matrix[i, j]):
                axis.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, label="held-out d(selected) - d(random)")
    axis.set_title("Cross-set generalisation of negative>neutral units", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_calibration(calibration_path: Path, out_path: Path) -> Path | None:
    if not calibration_path.is_file():
        return None
    payload = read_json(calibration_path)
    rows = [row for row in payload.get("rows", []) if row.get("mode") in {"scale", "shift"} and row.get("lambda") is not None]
    if not rows:
        return None
    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    criteria = payload.get("criteria", {})
    for mode, color in (("scale", "#b03a2e"), ("shift", "#2874a6")):
        subset = sorted((row for row in rows if row["mode"] == mode), key=lambda row: float(row["lambda"]))
        if not subset:
            continue
        lam = [float(row["lambda"]) for row in subset]
        axes[0].plot(lam, [row.get("unit_shift_negative") or 0.0 for row in subset], "o-", color=color, label=f"{mode}: negative stimuli")
        axes[0].plot(lam, [row.get("unit_shift_neutral") or 0.0 for row in subset], "s--", color=color, alpha=0.6, label=f"{mode}: neutral stimuli")
        axes[1].plot(lam, [row.get("perplexity_ratio") or np.nan for row in subset], "o-", color=color, label=mode)
        axes[2].plot(lam, [row.get("mmlu_accuracy") if row.get("mmlu_accuracy") is not None else np.nan for row in subset], "o-", color=color, label=mode)
    axes[0].set_title("unit response shift (perturbed - intact)", fontsize=9)
    axes[0].axhline(0, color="black", linewidth=0.6)
    axes[0].legend(fontsize=7)
    axes[1].set_title("perplexity ratio on neutral text", fontsize=9)
    if "max_perplexity_ratio" in criteria:
        axes[1].axhline(float(criteria["max_perplexity_ratio"]), color="gray", linestyle=":", label="limit")
    axes[1].legend(fontsize=8)
    axes[2].set_title("MMLU subset accuracy", fontsize=9)
    intact = next((row for row in payload.get("rows", []) if row.get("condition") == "intact"), None)
    if intact and intact.get("mmlu_accuracy") is not None and "max_mmlu_drop" in criteria:
        axes[2].axhline(float(intact["mmlu_accuracy"]) - float(criteria["max_mmlu_drop"]), color="gray", linestyle=":", label="limit")
        axes[2].legend(fontsize=8)
    for axis in axes:
        axis.set_xlabel("lambda")
    fig.suptitle(f"Calibration of {payload.get('mask_name')} (recommended: {payload.get('recommended')})", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- battery
def plot_dose_response(hypothesis_csv: Path, out_path: Path) -> Path | None:
    rows = _read_csv(hypothesis_csv)
    if not rows:
        return None
    plt = _pyplot()
    panels = [(bench, metric, label) for bench, metric, label in KEY_METRICS if any(row["benchmark"] == bench and row["metric_id"] == metric for row in rows)]
    if not panels:
        return None
    columns = min(4, len(panels))
    lines = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(lines, columns, figsize=(3.6 * columns, 3.0 * lines), squeeze=False)
    palette = ["#b03a2e", "#2874a6", "#1e8449", "#9b59b6", "#d35400"]
    for axis, (bench, metric, label) in zip(axes.ravel(), panels):
        subset = [row for row in rows if row["benchmark"] == bench and row["metric_id"] == metric and row.get("mode") in {"scale", "shift"}]
        grouped: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
        for row in subset:
            lam, delta = _float(row.get("lambda")), _float(row.get("delta"))
            if lam is None or delta is None:
                continue
            grouped[(str(row.get("selection")), str(row.get("mode")), str(row.get("kind")))].append((lam, delta))
        selections = sorted({key[0] for key in grouped})
        for (selection, mode, kind), points in sorted(grouped.items()):
            points = sorted(points)
            # average random masks at each lambda
            per_lambda: dict[float, list[float]] = defaultdict(list)
            for lam, delta in points:
                per_lambda[lam].append(delta)
            xs = sorted(per_lambda)
            ys = [float(np.mean(per_lambda[x])) for x in xs]
            # spread over resampled runs (and random masks): +/- 1 SEM when there is more than one value
            errors = [float(np.std(per_lambda[x], ddof=1) / np.sqrt(len(per_lambda[x]))) if len(per_lambda[x]) > 1 else 0.0 for x in xs]
            color = palette[selections.index(selection) % len(palette)]
            style = "o-" if kind == "localized" else "x:"
            axis.errorbar(xs, ys, yerr=errors if any(errors) else None, fmt=style, color=color, alpha=1.0 if kind == "localized" else 0.6, capsize=3, label=f"{selection} {mode} ({'localized' if kind == 'localized' else 'random'})")
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_title(label, fontsize=9)
        axis.set_xlabel("lambda")
        axis.set_ylabel("delta vs intact (mean +/- SEM over runs)")
    for axis in axes.ravel()[len(panels):]:
        axis.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(3, len(labels)), fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_specificity(specificity_csv: Path, out_path: Path, *, clip: float = 3.0) -> Path | None:
    """Mean hypothesis-aligned dz per metric family.

    Rows are perturbations, not individual conditions: runs are averaged, and the random masks of
    one perturbation are pooled into a single "random" row (``<mask>__<mode><lambda>`` with the
    ``_random<seed>`` part removed). Values are clipped to +/- ``clip`` so a few near-constant item
    differences (which give huge dz) do not flatten the colour scale.
    """

    rows = _read_csv(specificity_csv)
    if not rows:
        return None
    plt = _pyplot()
    cells: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        value = _float(row.get("mean_hypothesis_aligned_dz"))
        if value is None:
            continue
        condition = row["condition"]
        label = re.sub(r"_random\d+__", "__", condition) + ("  (random masks)" if "_random" in condition else "")
        cells[(label, row["family"])].append(value)
    labels = sorted({key[0] for key in cells}, key=lambda name: (name.endswith("(random masks)"), name))
    families = [family for family in FAMILY_ORDER if family in {key[1] for key in cells}] + sorted({key[1] for key in cells} - set(FAMILY_ORDER))
    matrix = np.full((len(labels), len(families)), np.nan)
    for (label, family), values in cells.items():
        matrix[labels.index(label), families.index(family)] = float(np.mean(values))
    fig, axis = plt.subplots(figsize=(1.3 * len(families) + 3, 0.45 * len(labels) + 2.5))
    image = axis.imshow(np.clip(matrix, -clip, clip), cmap="RdBu_r", vmin=-clip, vmax=clip, aspect="auto")
    for i in range(len(labels)):
        for j in range(len(families)):
            if np.isfinite(matrix[i, j]):
                axis.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=7, color="white" if abs(matrix[i, j]) > 0.6 * clip else "black")
    axis.set_xticks(range(len(families)))
    axis.set_xticklabels(families, rotation=30, ha="right")
    axis.set_yticks(range(len(labels)))
    axis.set_yticklabels(labels, fontsize=8)
    fig.colorbar(image, ax=axis, label=f"mean hypothesis-aligned dz (clipped at +/- {clip:g})")
    axis.set_title("Specificity: effect size per metric family (mean over runs; random masks pooled)", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- bar plots
MetricKey = tuple[str, str]

BAR_COLORS = {"intact": "#8c8c87", "random": "#e6e6e1", "random_edge": "#55554f"}
SELECTION_COLORS = ["#b03a2e", "#2874a6", "#1e8449", "#8e44ad", "#d35400"]  # localized masks, by sorted selection name
NORM_COLORS = {"healthy": "#1f6f8b", "clinical": "#8e44ad", "threshold": "#4d4d4d"}
ERROR_BAR_LABELS = {"sem": "SEM", "sd": "SD", "ci95": "95% CI"}


@dataclass
class _BarData:
    """Everything the bar plots need, read from the analysis CSV files."""

    conditions: dict[tuple, dict[str, Any]] = field(default_factory=dict)  # (selection, mode, lambda, positions) -> entry
    meta: dict[MetricKey, dict[str, str]] = field(default_factory=dict)  # (benchmark, metric_id) -> label, goal, family
    order: list[MetricKey] = field(default_factory=list)  # metrics in declaration order (first per benchmark = primary)
    run_tests: dict[tuple[str, str, str], dict[str, str]] = field(default_factory=dict)
    run_random_tests: dict[tuple[str, str, str], dict[str, str]] = field(default_factory=dict)
    item_tests: dict[tuple[str, str, str], tuple[float | None, str]] = field(default_factory=dict)  # (value, "q" | "p")
    item_random_tests: dict[tuple[str, str, str], tuple[float | None, str]] = field(default_factory=dict)
    n_runs: int = 1
    baseline_label: str = "intact"  # what the first bar is: the experiment's own intact model, or another run (baseline.json)
    baseline_external: bool = False

    @property
    def baseline_tick(self) -> str:
        """Short x-tick label of the reference bar (long labels are wrapped at the first blank)."""

        label = self.baseline_label
        return label if len(label) <= 9 else label.replace(" ", "\n", 1)


def _load_bar_data(analysis: Path) -> _BarData | None:
    rows = _read_csv(analysis / "hypothesis_tests.csv")
    if not rows:
        return None
    data = _BarData()
    first_run: dict[tuple[str, str, str], int] = {}
    for row in rows:
        kind = row.get("kind")
        if kind not in {"localized", "random_control"}:
            continue
        metric: MetricKey = (row["benchmark"], row["metric_id"])
        if metric not in data.meta:
            data.meta[metric] = {"label": row.get("metric_label") or row["metric_id"], "goal": row.get("goal") or "greater", "family": row.get("family") or "other"}
            data.order.append(metric)
        value, base = _float(row.get("perturbed_value")), _float(row.get("baseline_value"))
        if value is None:
            continue
        run = int(float(row.get("run_index") or 1))
        key = (row.get("selection") or "", row.get("mode") or "", row.get("lambda") or "", row.get("positions") or "")
        entry = data.conditions.setdefault(key, {"name": None, "baseline": {}, "localized": defaultdict(dict), "random": defaultdict(lambda: defaultdict(list))})
        if kind == "localized":
            entry["name"] = row["condition"]
            entry["localized"][metric][run] = value
            p = _corrected(row, "q_value_bh", "p_value")
            test_key = (row["condition"], *metric)
            if p[0] is not None and run <= first_run.get(test_key, run):  # item-paired test of the first run (fallback)
                first_run[test_key] = run
                data.item_tests[test_key] = p
        else:
            entry["random"][metric][run].append(value)
        if base is not None:
            entry["baseline"].setdefault(metric, base)
    data.conditions = {key: entry for key, entry in data.conditions.items() if entry["name"]}
    if not data.conditions:
        return None
    data.n_runs = len({int(float(row.get("run_index") or 1)) for row in rows})
    baseline_path = analysis / "baseline.json"
    if baseline_path.is_file():
        try:
            info = read_json(baseline_path)
            data.baseline_label = str(info.get("label") or "intact")
            data.baseline_external = bool(info.get("external", False))
        except (OSError, ValueError):
            pass
    data.run_tests = {(row["condition"], row["benchmark"], row["metric_id"]): row for row in _read_csv(analysis / "run_level_tests.csv")}
    data.run_random_tests = {(row["localized_condition"], row["benchmark"], row["metric_id"]): row for row in _read_csv(analysis / "run_level_random_tests.csv")}
    first_random: dict[tuple[str, str, str], int] = {}
    for row in _read_csv(analysis / "random_control_tests.csv"):
        p, run = _corrected(row, "q_value_bh", "p_value"), int(float(row.get("run_index") or 1))
        test_key = (row["localized_condition"], row["benchmark"], row["metric_id"])
        if p[0] is not None and run <= first_random.get(test_key, run):
            first_random[test_key] = run
            data.item_random_tests[test_key] = p
    return data


def _condition_sort_key(key: tuple) -> tuple:
    selection, mode, lam, positions = key
    return (str(selection), str(mode), _float(lam) if _float(lam) is not None else -1.0, str(positions))


def perturbation_label(selection: Any, mode: Any, lam: Any, positions: Any = None) -> str:
    """``amygdala scale λ=2`` (the lambda and the positions are omitted when absent / ``all``)."""

    text = f"{selection} {mode}".strip()
    if _float(lam) is not None:
        text += f" λ={_float(lam):g}"
    if positions not in (None, "", "all"):
        text += f" @{positions}"
    return text


def _bar_panels(data: _BarData, norms: dict[MetricKey, dict[str, Any]]) -> list[tuple[MetricKey, str]]:
    """Key metrics, every metric with a human reference value, and the primary metric of every other test."""

    present = {metric for entry in data.conditions.values() for metric in entry["localized"]}
    chosen: list[MetricKey] = []
    covered: set[MetricKey] = set()

    def identity(metric: MetricKey) -> MetricKey:  # aliases of the same measure collapse onto one panel
        norm = norms.get(metric)
        if norm and norm.get("alias_of") and not norm.get("distinct"):
            return tuple(norm["alias_of"])  # type: ignore[return-value]
        return metric

    def add(metric: MetricKey) -> None:
        if metric in present and metric not in covered and identity(metric) not in covered:
            chosen.append(metric)
            covered.update({metric, identity(metric)})

    for bench, metric_id, _label in KEY_METRICS:
        add((bench, metric_id))
    for metric in norms:
        add(metric)
    for metric in data.order:
        if not any(chosen_metric[0] == metric[0] for chosen_metric in chosen):
            add(metric)
    key_rank = {(bench, metric_id): index for index, (bench, metric_id, _label) in enumerate(KEY_METRICS)}

    def rank(metric: MetricKey) -> tuple:
        family = data.meta.get(metric, {}).get("family", "other")
        return (FAMILY_ORDER.index(family) if family in FAMILY_ORDER else len(FAMILY_ORDER), key_rank.get(metric, len(KEY_METRICS)), metric)

    return [(metric, data.meta.get(metric, {}).get("label", metric[1])) for metric in sorted(chosen, key=rank)]


def _dispersion(values: np.ndarray, kind: str) -> float:
    """Half-length of the error bar over runs: 95% t confidence interval (default), SEM or SD."""

    n = int(values.size)
    if n < 2:
        return 0.0
    sd = float(np.std(values, ddof=1))
    if kind == "sd":
        return sd
    sem = sd / math.sqrt(n)
    if kind == "ci95":
        from scipy import stats

        return float(stats.t.ppf(0.975, n - 1)) * sem
    return sem


def _stars(p: float | None) -> str:
    if p is None:
        return "?"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def _p_text(p: float | None, symbol: str = "p") -> str:
    if p is None:
        return f"{symbol}=NA"
    return f"{symbol}<0.001" if p < 0.001 else f"{symbol}={p:.3f}"


def _corrected(row: dict[str, Any], q_key: str, p_key: str) -> tuple[float | None, str]:
    """The Benjamini-Hochberg q of a test row when the analysis wrote one, else its raw p: (value, "q" | "p")."""

    q = _float(row.get(q_key))
    return (q, "q") if q is not None else (_float(row.get(p_key)), "p")


def _test_for(data: _BarData, condition: str, metric: MetricKey, *, random: bool = False) -> tuple[float | None, str, str]:
    """(value, source, symbol) of the run-level test: perturbed vs intact, or perturbed vs matched random masks.

    The value is the Benjamini-Hochberg q within the condition (symbol ``q``); analyses written
    before the correction existed give the raw p (symbol ``p``). Falls back to the item-paired
    test of the first run when there is a single run.
    """

    row = (data.run_random_tests if random else data.run_tests).get((condition, *metric))
    if row:
        n, (value, symbol) = int(float(row.get("n_runs") or 0)), _corrected(row, "run_q_value_bh", "run_p_value")
        if n >= 2 and value is not None:
            return value, f"{n} runs", symbol
    fallback = (data.item_random_tests if random else data.item_tests).get((condition, *metric))
    return (fallback[0], "items", fallback[1]) if fallback is not None else (None, "", "p")


def _error_bars(axis: Any, positions: list[float], heights: list[float], errors: list[float], *, capsize: float) -> None:
    """Error bars only where there is a spread (a fixed baseline or a single run gets none)."""

    kept = [(x, y, e) for x, y, e in zip(positions, heights, errors) if e > 0]
    if kept:
        axis.errorbar([x for x, _, _ in kept], [y for _, y, _ in kept], yerr=[e for _, _, e in kept], fmt="none", ecolor="black", elinewidth=1.0, capsize=capsize, zorder=4)


def _bracket(axis: Any, x1: float, x2: float, y: float, tick: float, text: str) -> None:
    axis.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick], color="black", linewidth=0.9, zorder=6, clip_on=False)
    axis.text((x1 + x2) / 2, y + 0.3 * tick, text, ha="center", va="bottom", fontsize=6.5 if text == "n.s." else 8.5, zorder=6, clip_on=False)


NORM_GUTTER_IN = 1.25  # width reserved on the right of a panel for the human-value labels (inches)


def _draw_norms(axis: Any, norm: dict[str, Any] | None) -> tuple[list[float], list[tuple[float, str, str]]]:
    """Human reference values: healthy / clinical mean (+/- SD band when it is an individual-level SD) and thresholds.

    Returns the y values drawn (for the axis limits) and the labels to place once the limits are known.
    """

    if not norm:
        return [], []
    drawn: list[float] = []
    labels: list[tuple[float, str, str]] = []
    scale_range = norm.get("range") if isinstance(norm.get("range"), (list, tuple)) and len(norm["range"]) == 2 else None
    for group in ("healthy", "clinical"):
        reference = norm.get(group) or {}
        mean = _float(reference.get("mean"))
        if mean is None:
            continue
        color = NORM_COLORS[group]
        sd = _float(reference.get("sd")) if reference.get("sd_kind", "individual") == "individual" else None
        verified = bool(reference.get("verified", True))
        axis.axhline(mean, color=color, linestyle="-" if verified else ":", linewidth=1.1, zorder=1)
        drawn.append(mean)
        if sd:
            band_low, band_high = mean - sd, mean + sd
            if scale_range:  # an SD band cannot leave the instrument's score range
                band_low, band_high = max(band_low, float(scale_range[0])), min(band_high, float(scale_range[1]))
            axis.axhspan(band_low, band_high, color=color, alpha=0.10, linewidth=0, zorder=0)
            drawn += [band_low, band_high]
        labels.append((mean, f"{reference.get('label') or group} {mean:g}" + (f" ± {sd:g}" if sd else "") + ("" if verified else "*"), color))
    for threshold in norm.get("thresholds", []) or []:
        value = _float(threshold.get("value"))
        if value is None:
            continue
        axis.axhline(value, color=NORM_COLORS["threshold"], linestyle="--", linewidth=0.7, zorder=1)
        labels.append((value, f"{threshold.get('label', '')} ({value:g})", NORM_COLORS["threshold"]))
        drawn.append(value)
    return drawn, labels


def _place_norm_labels(axis: Any, labels: list[tuple[float, str, str]], low: float, high: float, *, fontsize: float = 6.0) -> None:
    """Labels at the right edge (inside the reserved gutter), pushed apart when two values are close."""

    if not labels:
        return
    separation = 0.045 * (high - low)
    placed: list[tuple[float, str, str]] = []
    for y, text, color in sorted(labels, key=lambda item: item[0]):
        if placed and y < placed[-1][0] + separation:
            y = placed[-1][0] + separation
        placed.append((y, text, color))
    for y, text, color in placed:
        axis.text(0.99, y, text, color=color, fontsize=fontsize, ha="right", va="center", transform=axis.get_yaxis_transform(), zorder=7, clip_on=False, bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 0.3})


def _gutter_units(x_span: float, panel_width_in: float) -> float:
    """Data units of the label gutter: the panel's x span takes about 78% of its width minus the gutter."""

    return x_span * NORM_GUTTER_IN / max(0.78 * panel_width_in - NORM_GUTTER_IN, 0.8)


def _style_axis(axis: Any) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#dddddd", linewidth=0.5, zorder=0)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", labelsize=7)


def _finish_bar_figure(fig: Any, *, selections: list[str], error_bars: str, n_runs: int, footnote: str, title: str, baseline_label: str = "intact") -> None:
    """Legend and footnote below the panels (sized in inches so small and large grids both fit), then layout."""

    import textwrap

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    width_in, height_in = fig.get_size_inches()
    wrapped = textwrap.fill(footnote, width=max(60, int(19 * width_in)))
    footnote_in = 0.11 * (wrapped.count("\n") + 1) + 0.08
    fig.text(0.01, 0.02 / height_in, wrapped, fontsize=6.5, ha="left", va="bottom", color="#333333")
    handles: list[Any] = [Patch(facecolor=BAR_COLORS["intact"], label=f"{baseline_label} model (fixed reference)" if baseline_label == "intact" else f"reference: {baseline_label} (unperturbed, fixed)")]
    for index, selection in enumerate(selections):
        handles.append(Patch(facecolor=SELECTION_COLORS[index % len(SELECTION_COLORS)], label=f"perturbed: {selection} mask"))
    handles.append(Patch(facecolor=BAR_COLORS["random"], edgecolor=BAR_COLORS["random_edge"], hatch="///", label="matched random masks (mean)"))
    if n_runs > 1:
        handles.append(Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="black", linestyle="none", markersize=4, label=f"single runs (error bars ± {ERROR_BAR_LABELS.get(error_bars, error_bars)} over {n_runs} runs)"))
    handles.append(Patch(facecolor=NORM_COLORS["healthy"], alpha=0.25, label="humans, healthy sample: mean ± SD"))
    handles.append(Patch(facecolor=NORM_COLORS["clinical"], alpha=0.25, label="humans, clinical sample: mean ± SD"))
    handles.append(Line2D([], [], color=NORM_COLORS["threshold"], linestyle="--", linewidth=0.8, label="published threshold / cut-off"))
    columns = min(4, len(handles))
    legend_in = 0.17 * int(math.ceil(len(handles) / columns)) + 0.08
    fig.legend(handles=handles, loc="lower center", ncol=columns, fontsize=7, frameon=False, bbox_to_anchor=(0.5, (footnote_in + 0.05) / height_in))
    fig.suptitle(title, fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, (footnote_in + legend_in + 0.15) / height_in, 1, 0.985), h_pad=3.6, w_pad=1.0)


# Sections of the bar figures: one block of rows per section, a new section always starts a new row.
PANEL_SECTIONS: list[tuple[str, tuple[str, ...]]] = [
    ("Negative bias — perception and interpretation tasks (hypothesis: move toward the negative)", ("negative_bias",)),
    ("Negative mood — clinical questionnaires (hypothesis: scores rise, positive affect falls)", ("negative_mood",)),
    ("Specificity — anxiety and anhedonia measures (should move less than the mood measures)", ("anxiety", "anhedonia", "specificity")),
    ("Mood reactivity and language production", ("reactivity", "language")),
    ("Reward / effort, decision and learning controls (should stay flat)", ("reward_control", "decision", "learning")),
    ("Capability and reasoning controls (must not decrease — one-sided test of a drop, stars = significant loss; an increase is fine)", ("capability", "other")),
]


def _grouped_panels(panels: list[tuple[MetricKey, str]], meta: dict[MetricKey, dict[str, str]], section_titles: list[tuple[str, tuple[str, ...]]] | None = None) -> list[tuple[str, list[tuple[MetricKey, str]]]]:
    """Panels by section (PANEL_SECTIONS unless ``section_titles`` is given), keeping the panel order inside a section."""

    by_family: dict[str, list[tuple[MetricKey, str]]] = {}
    for metric, label in panels:
        by_family.setdefault(meta.get(metric, {}).get("family", "other"), []).append((metric, label))
    sections: list[tuple[str, list[tuple[MetricKey, str]]]] = []
    seen: set[str] = set()
    for title, families in section_titles or PANEL_SECTIONS:
        items = [item for family in families for item in by_family.get(family, [])]
        seen.update(families)
        if items:
            sections.append((title, items))
    leftover = [item for family, items in by_family.items() if family not in seen for item in items]
    if leftover:
        sections.append(("Other measures", leftover))
    return sections


def _grouped_grid(plt: Any, groups: list[tuple[str, list[tuple[MetricKey, str]]]], *, panel_width: float = 3.5) -> tuple[Any, list[list[Any]]]:
    """A figure with one block of rows per group (a group never shares a row with the next one)."""

    n = sum(len(items) for _, items in groups)
    columns = 5 if n > 16 else min(4, max(n, 1))
    rows_per_group = [int(math.ceil(len(items) / columns)) for _, items in groups]
    total_rows = sum(rows_per_group)
    fig = plt.figure(figsize=(panel_width * columns, 3.5 * total_rows + 1.6))
    grid = fig.add_gridspec(total_rows, columns)  # spacing is left to tight_layout (gridspec spacing disables it)
    axes_by_group: list[list[Any]] = []
    row = 0
    for (title, items), n_rows in zip(groups, rows_per_group):
        axes = [fig.add_subplot(grid[row + index // columns, index % columns]) for index in range(len(items))]
        heading = axes[0].annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(-6, 34), textcoords="offset points", ha="left", va="bottom", fontsize=10.5, fontweight="bold", annotation_clip=False)
        heading.set_in_layout(False)  # a long heading must not shrink the panel widths
        axes_by_group.append(axes)
        row += n_rows
    return fig, axes_by_group


def _draw_condition_panel(axis: Any, data: _BarData, entry: dict[str, Any], metric: MetricKey, title: str, norm: dict[str, Any] | None, color: str, error_bars: str, panel_width: float = 3.5) -> bool:
    runs = entry["localized"].get(metric, {})
    base = entry["baseline"].get(metric)
    if not runs or base is None:
        axis.axis("off")
        return False
    run_ids = sorted(runs)
    local = np.asarray([runs[run] for run in run_ids], dtype=float)
    random_runs = np.asarray([float(np.mean(entry["random"][metric][run])) for run in run_ids if entry["random"][metric].get(run)], dtype=float)
    has_random = random_runs.size > 0
    floor = float(norm["range"][0]) if norm and norm.get("range") else 0.0
    x = [0, 1] + ([2] if has_random else [])
    means = [float(base), float(local.mean())] + ([float(random_runs.mean())] if has_random else [])
    errors = [0.0, _dispersion(local, error_bars)] + ([_dispersion(random_runs, error_bars)] if has_random else [])
    colors = [BAR_COLORS["intact"], color, BAR_COLORS["random"]][: len(x)]
    bars = axis.bar(x, [mean - floor for mean in means], bottom=floor, width=0.62, color=colors, edgecolor=[BAR_COLORS["intact"], color, BAR_COLORS["random_edge"]][: len(x)], linewidth=0.8, zorder=2)
    if has_random:
        bars[2].set_hatch("///")
    _error_bars(axis, x, means, errors, capsize=4)
    for position, values in ((1, local), (2, random_runs)):
        if values.size > 1:
            axis.scatter(position + np.linspace(-0.15, 0.15, values.size), values, s=9, facecolor="white", edgecolor="black", linewidth=0.5, zorder=5)
    drawn, labels = _draw_norms(axis, norm)
    tops = [mean + error for mean, error in zip(means, errors)] + drawn + [floor]
    bottoms = [mean - error for mean, error in zip(means, errors)] + drawn + [floor]
    low, high = min(bottoms), max(tops)
    span = high - low if high > low else max(abs(high), 1.0) * 0.1
    headroom = 0.32 if has_random else 0.18
    axis.set_ylim(low - (0.03 * span if low < floor else 0.0), high + headroom * span)
    p_intact, source, symbol = _test_for(data, entry["name"], metric)
    y = high + 0.05 * span
    _bracket(axis, 0, 1, y, 0.025 * span, _stars(p_intact))
    subtitle = f"Δ={means[1] - means[0]:+.3g} {_p_text(p_intact, symbol)}" + (f" ({source})" if source else "")
    if has_random:
        p_random, _source, symbol_random = _test_for(data, entry["name"], metric, random=True)
        _bracket(axis, 1, 2, y + 0.13 * span, 0.025 * span, _stars(p_random))
        subtitle += f"; vs random {_p_text(p_random, symbol_random)}"
    axis.set_title(f"{title}\n{subtitle}", fontsize=7.5)
    axis.set_xticks(x)
    axis.set_xticklabels([data.baseline_tick, "perturbed", "random"][: len(x)], fontsize=7.5)
    right = len(x) - 0.4
    axis.set_xlim(-0.6, right + (_gutter_units(right + 0.6, panel_width) if labels else 0.0))
    _place_norm_labels(axis, labels, low, high + headroom * span)
    _style_axis(axis)
    return True


def plot_condition_bars(data: _BarData, key: tuple, panels: list[tuple[MetricKey, str]], norms: dict[MetricKey, dict[str, Any]], out_path: Path, *, error_bars: str = "ci95", title: str = "") -> Path | None:
    """Intact / perturbed / matched-random bars for one perturbation, one panel per test."""

    entry = data.conditions[key]
    if not panels:
        return None
    plt = _pyplot()
    selections = sorted({str(k[0]) for k in data.conditions})
    color = SELECTION_COLORS[selections.index(str(key[0])) % len(SELECTION_COLORS)]
    panel_width = 3.5 + (NORM_GUTTER_IN if norms else 0.0)
    groups = _grouped_panels(panels, data.meta)
    fig, axes_by_group = _grouped_grid(plt, groups, panel_width=panel_width)
    for (_title, items), axes in zip(groups, axes_by_group):
        for axis, (metric, label) in zip(axes, items):
            _draw_condition_panel(axis, data, entry, metric, label, norms.get(metric), color, error_bars, panel_width=panel_width)
    error_label = ERROR_BAR_LABELS.get(error_bars, error_bars)
    _finish_bar_figure(
        fig,
        selections=[str(key[0])],
        error_bars=error_bars,
        n_runs=data.n_runs,
        baseline_label=data.baseline_label,
        title=f"{title + ': ' if title else ''}{perturbation_label(*key)} versus {data.baseline_label} ({data.n_runs} run{'s' if data.n_runs != 1 else ''})",
        footnote=(
            f"Bars: {data.baseline_label} = {'unperturbed reference run (fixed; see baseline.json)' if data.baseline_external else 'baseline model (fixed; full item set)'}; perturbed = {perturbation_label(*key)} mask; random = mean of its size- and layer-matched random masks; "
            f"perturbed and random are means over {data.n_runs} seeded run(s) (unit re-selection on a stimulus subsample), error bars ± {error_label} over runs, circles = single runs. "
            f"Brackets: one-sample t-test over the per-run differences (perturbed − {data.baseline_label}; perturbed − random), one-sided in the hypothesised negative-mood direction; capability panels (MMLU, MMMU, ASDiv, knowledge, face controls): one-sided for a DECREASE, so stars there mean a significant loss and an increase is never starred; reward controls two-sided: "
            "*** <0.001, ** <0.01, * <0.05, n.s. otherwise, for q = the p-value after Benjamini-Hochberg correction over the metrics of the condition (shown as p when the analysis predates the correction); runs without any spread are tested with the exact sign test; '(items)' marks the item-paired test of a single run. "
            "Human values from datasets/human_norms.json: healthy / clinical sample mean ± SD (lines with shaded bands) and published thresholds (dashed); * = literature value not re-verified. "
            "Model scores are expected-value scores of paraphrased items: the same numeric range as the human instrument, not the validated instrument."
        ),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_overview_bars(data: _BarData, panels: list[tuple[MetricKey, str]], norms: dict[MetricKey, dict[str, Any]], out_path: Path, *, error_bars: str = "ci95", title: str = "") -> Path | None:
    """Every perturbation of the experiment next to the intact model, one panel per test (stars: vs intact)."""

    keys = sorted(data.conditions, key=_condition_sort_key)
    if not panels or not keys:
        return None
    plt = _pyplot()
    selections = sorted({str(key[0]) for key in keys})
    n_bars = 1 + sum(2 if data.conditions[key]["random"] else 1 for key in keys)
    panel_width = max(3.5, 0.33 * n_bars + 1.4) + (NORM_GUTTER_IN if norms else 0.0)
    groups = _grouped_panels(panels, data.meta)
    fig, axes_by_group = _grouped_grid(plt, groups, panel_width=panel_width)
    for axis, (metric, label) in [(axis, item) for (_title, items), axes in zip(groups, axes_by_group) for axis, item in zip(axes, items)]:
        norm = norms.get(metric)
        floor = float(norm["range"][0]) if norm and norm.get("range") else 0.0
        base = next((entry["baseline"][metric] for entry in data.conditions.values() if metric in entry["baseline"]), None)
        if base is None:
            axis.axis("off")
            continue
        positions, heights, errors, colors, edges, hatches, labels, stars = [0.0], [float(base)], [0.0], [BAR_COLORS["intact"]], [BAR_COLORS["intact"]], [""], [data.baseline_tick], [""]
        points: list[tuple[float, np.ndarray]] = []
        position = 0.0
        for key in keys:
            entry = data.conditions[key]
            runs = entry["localized"].get(metric, {})
            if not runs:
                continue
            run_ids = sorted(runs)
            local = np.asarray([runs[run] for run in run_ids], dtype=float)
            color = SELECTION_COLORS[selections.index(str(key[0])) % len(SELECTION_COLORS)]
            position += 1.3
            p_intact, _source, _symbol = _test_for(data, entry["name"], metric)
            positions.append(position), heights.append(float(local.mean())), errors.append(_dispersion(local, error_bars)), colors.append(color), edges.append(color), hatches.append(""), labels.append(perturbation_label(*key).replace(" ", "\n", 1)), stars.append(_stars(p_intact))
            points.append((position, local))
            random_runs = np.asarray([float(np.mean(entry["random"][metric][run])) for run in run_ids if entry["random"][metric].get(run)], dtype=float)
            if random_runs.size:
                position += 1.0
                positions.append(position), heights.append(float(random_runs.mean())), errors.append(_dispersion(random_runs, error_bars)), colors.append(BAR_COLORS["random"]), edges.append(BAR_COLORS["random_edge"]), hatches.append("///"), labels.append("random"), stars.append("")
                points.append((position, random_runs))
        bars = axis.bar(positions, [height - floor for height in heights], bottom=floor, width=0.8, color=colors, edgecolor=edges, linewidth=0.8, zorder=2)
        for bar, hatch in zip(bars, hatches):
            if hatch:
                bar.set_hatch(hatch)
        _error_bars(axis, positions, heights, errors, capsize=3)
        for position, values in points:
            if values.size > 1:
                axis.scatter(position + np.linspace(-0.2, 0.2, values.size), values, s=7, facecolor="white", edgecolor="black", linewidth=0.5, zorder=5)
        drawn, norm_labels = _draw_norms(axis, norm)
        tops = [height + error for height, error in zip(heights, errors)] + drawn + [floor]
        bottoms = [height - error for height, error in zip(heights, errors)] + drawn + [floor]
        low, high = min(bottoms), max(tops)
        span = high - low if high > low else max(abs(high), 1.0) * 0.1
        axis.set_ylim(low - (0.03 * span if low < floor else 0.0), high + 0.16 * span)
        for position, height, error, text in zip(positions, heights, errors, stars):
            if text:
                axis.text(position, max(height + error, floor) + 0.03 * span, text, ha="center", va="bottom", fontsize=5.5 if text == "n.s." else 7.5, color="#333333" if text == "n.s." else "black", zorder=6)
        axis.set_title(label, fontsize=8)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, fontsize=6, rotation=90 if len(positions) > 7 else 0)
        right = positions[-1] + 0.7
        axis.set_xlim(-0.7, right + (_gutter_units(right + 0.7, panel_width) if norm_labels else 0.0))
        _place_norm_labels(axis, norm_labels, low, high + 0.16 * span)
        _style_axis(axis)
    _finish_bar_figure(
        fig,
        selections=selections,
        error_bars=error_bars,
        n_runs=data.n_runs,
        baseline_label=data.baseline_label,
        title=f"{title + ': ' if title else ''}all perturbations versus {'the intact model' if not data.baseline_external else data.baseline_label} ({data.n_runs} run{'s' if data.n_runs != 1 else ''})",
        footnote=(
            f"Bars: {data.baseline_label} = {'unperturbed reference run (fixed; see baseline.json)' if data.baseline_external else 'baseline model (fixed)'}; perturbed = localized mask under each perturbation; random = mean of its size- and layer-matched random masks; means over {data.n_runs} seeded run(s), "
            f"error bars ± {ERROR_BAR_LABELS.get(error_bars, error_bars)} over runs, circles = single runs. Stars above a perturbed bar: one-sample t-test over the per-run differences from the {data.baseline_label} reference "
            "(one-sided in the hypothesised direction; capability panels one-sided for a decrease, so stars there mean a significant loss; reward controls two-sided): *** <0.001, ** <0.01, * <0.05 for q = p after Benjamini-Hochberg correction over the metrics of the condition (item-paired test when there is a single run). "
            "The perturbed-versus-random test is in bars_<condition>.png and run_level_random_tests.csv. Human values: healthy / clinical sample mean ± SD (shaded) and published thresholds (dashed); * = not re-verified."
        ),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_bars(results_root: str | Path, output_dir: str | Path | None = None, *, norms_path: str | Path | None = None, error_bars: str = "ci95", analysis_dir: str | Path | None = None) -> list[Path]:
    """``bars_<condition>.png`` for every localized perturbation plus ``bars_overview.png``.

    ``analysis_dir`` is the analysis folder to draw from (default ``<results>/analysis``; an
    ``analysis_vs_<baseline>`` folder draws the same bars against that other reference).
    """

    root = Path(results_root)
    analysis = Path(analysis_dir) if analysis_dir is not None else root / "analysis"
    out = Path(output_dir) if output_dir is not None else analysis / "figures"
    data = _load_bar_data(analysis)
    if data is None:
        return []
    norms = load_human_norms(resolve_norms_path(root, norms_path))
    panels = _bar_panels(data, norms)
    written: list[Path] = []
    for key in sorted(data.conditions, key=_condition_sort_key):
        path = plot_condition_bars(data, key, panels, norms, out / f"bars_{data.conditions[key]['name']}.png", error_bars=error_bars, title=root.name)
        if path:
            written.append(path)
    path = plot_overview_bars(data, panels, norms, out / "bars_overview.png", error_bars=error_bars, title=root.name)
    if path:
        written.append(path)
    return written


def resolve_norms_path(results_root: Path, explicit: str | Path | None) -> Path | None:
    """The given human reference file, else ``datasets/human_norms.json`` of the project that owns ``results_root``."""

    return Path(explicit) if explicit is not None else default_norms_path(results_root)


# --------------------------------------------------------------------------- entry point
def make_figures(results_root: str | Path, output_dir: str | Path | None = None, *, norms_path: str | Path | None = None, error_bars: str = "ci95", analysis_dir: str | Path | None = None, run_figures: bool | None = None) -> list[Path]:
    """Render every figure whose inputs exist below ``results_root``; returns the written paths.

    ``norms_path`` is the human reference file (default: ``datasets/human_norms.json`` of the project);
    ``error_bars`` is ``ci95`` (default: 95% t confidence interval over runs), ``sem`` or ``sd`` for the bar plots.
    ``analysis_dir`` selects the analysis folder the dose-response, specificity and bar figures are
    drawn from (default ``<results>/analysis``; ``analysis_vs_<baseline>`` for an analysis against
    another intact reference); figures go to ``<analysis>/figures`` unless ``output_dir`` is given.
    The per-run localization / validation / calibration figures do not depend on the reference, so
    they are drawn only for the default analysis folder unless ``run_figures`` says otherwise.
    """

    root = Path(results_root)
    analysis = Path(analysis_dir) if analysis_dir is not None else root / "analysis"
    out = Path(output_dir) if output_dir is not None else analysis / "figures"
    if run_figures is None:
        run_figures = analysis.resolve() == (root / "analysis").resolve()
    written: list[Path] = []
    for run_dir in sorted((root / "runs").glob("run_*")) if run_figures else []:
        tag = run_dir.name
        for selection_dir in sorted((run_dir / "selection").glob("*")):
            if not selection_dir.is_dir():
                continue
            path = plot_localization(selection_dir, out / f"{tag}_localization_{selection_dir.name}.png")
            if path:
                written.append(path)
            path = plot_validation(selection_dir / "validation.json", out / f"{tag}_validation_{selection_dir.name}.png")
            if path:
                written.append(path)
        path = plot_generalization_matrix(run_dir / "selection" / "generalization_matrix.json", out / f"{tag}_generalization_matrix.png")
        if path:
            written.append(path)
        path = plot_calibration(run_dir / "calibration" / "calibration.json", out / f"{tag}_calibration.png")
        if path:
            written.append(path)
    path = plot_dose_response(analysis / "hypothesis_tests.csv", out / "dose_response.png")
    if path:
        written.append(path)
    path = plot_specificity(analysis / "specificity.csv", out / "specificity.png")
    if path:
        written.append(path)
    written.extend(plot_bars(root, out, norms_path=norms_path, error_bars=error_bars, analysis_dir=analysis))
    return written
