"""Compare two intact (baseline-only) runs of the battery, e.g. two system prompts.

    python scripts/compare_baselines.py --reference results/baseline_default --other results/baseline_healthy
    python scripts/compare_baselines.py --reference results/baseline_default --other results/baseline_healthy --output results/compare_healthy

For every scored metric present in both runs: the two values, the difference (other - reference),
and for item-level metrics an item-paired t-test on the common items (two-sided; the hypothesised
direction of the metric is also reported, so a one-sided reading is possible) with Cohen's dz.
The output folder gets ``baseline_comparison.csv``, ``.json``, ``BASELINE_COMPARISON.md`` and
``baseline_comparison_bars.png`` (both baselines per test, item-level 95 % CI, the paired test's
stars, the human reference values). No hypothesis is imposed: the table says whether and how the
two prompts change each measure. ``--labels`` names the two runs on the figure.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amygdala_mood.analysis.hypotheses import benjamini_hochberg, paired_test  # noqa: E402
from amygdala_mood.analysis.metric_extraction import extract_metrics, item_values  # noqa: E402
from amygdala_mood.analysis.report import KEY_METRICS, default_norms_path, load_human_norms  # noqa: E402
from amygdala_mood.io import read_json, write_json  # noqa: E402


def load_intact(root: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "conditions" / "intact").glob("*.json")):
        payload = read_json(path)
        if isinstance(payload, dict) and payload.get("status") == "complete":
            results[path.stem] = payload
    if not results:
        raise SystemExit(f"no complete intact results below {root / 'conditions' / 'intact'}")
    return results


def compare(reference: dict[str, dict[str, Any]], other: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for benchmark in sorted(set(reference) & set(other)):
        base, alt = reference[benchmark], other[benchmark]
        alt_metrics = {metric.metric_id: metric for metric in extract_metrics(alt)}
        for metric in extract_metrics(base):
            counterpart = alt_metrics.get(metric.metric_id)
            if counterpart is None:
                continue
            row: dict[str, Any] = {
                "benchmark": benchmark, "metric_id": metric.metric_id, "label": metric.label, "family": metric.family, "goal": metric.goal, "secondary": metric.secondary,
                "reference_value": metric.value, "other_value": counterpart.value,
                "delta": None if metric.value is None or counterpart.value is None else counterpart.value - metric.value,
                "n_items": None, "paired_t": None, "p_value_two_sided": None, "cohens_dz": None, "ci_low": None, "ci_high": None,
            }
            if metric.item_level:
                reference_items, other_items = item_values(base, metric.metric_id), item_values(alt, metric.metric_id)
                test = paired_test(other_items, reference_items, "different")
                if test.n >= 2:
                    row.update({"n_items": test.n, "paired_t": test.t_statistic, "p_value_two_sided": test.p_value, "cohens_dz": test.cohens_dz, "ci_low": test.ci_low, "ci_high": test.ci_high, "delta": test.mean_difference})
                row["_reference_items"], row["_other_items"] = list(reference_items.values()), list(other_items.values())
            rows.append(row)
    # Benjamini-Hochberg over the primary metrics; arg-max scores and scale totals (second readouts of the
    # same responses) are a family of their own, as in the per-experiment analysis
    for secondary in (False, True):
        family = [row for row in rows if bool(row["secondary"]) == secondary]
        for row, q in zip(family, benjamini_hochberg([row["p_value_two_sided"] for row in family])):
            row["q_value_bh"] = q
    return rows


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def perturbed_bars(results_root: Path, *, selection: str = "amygdala") -> dict[tuple[str, str], list[tuple[str, float, float]]]:
    """Per metric: (label, mean over runs, 95 % CI half-width over runs) of every localized condition of ``selection``."""

    from amygdala_mood.analysis.plots import _condition_sort_key, _dispersion, _load_bar_data, perturbation_label

    data = _load_bar_data(results_root / "analysis")
    if data is None:
        raise SystemExit(f"no analysis tables below {results_root / 'analysis'} (run amygdala-mood-analyze first)")
    bars: dict[tuple[str, str], list[tuple[str, float, float]]] = {}
    for key in sorted(data.conditions, key=_condition_sort_key):
        if str(key[0]) != selection:
            continue
        entry = data.conditions[key]
        for metric, runs in entry["localized"].items():
            values = np.asarray([runs[run] for run in sorted(runs)], dtype=float)
            bars.setdefault(metric, []).append((perturbation_label(*key).replace(f"{selection} ", "", 1), float(values.mean()), _dispersion(values, "ci95")))
    return bars


def plot_comparison(rows: list[dict[str, Any]], output: Path, *, labels: tuple[str, str], norms: dict, title: str, perturbed: dict | None = None) -> Path | None:
    """One panel per key metric: the two baselines (item-level 95 % CI), the paired test's stars, human values,
    and optionally the perturbed conditions of an experiment (mean over its seeded runs, 95 % CI over runs)."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        return None
    from amygdala_mood.analysis.plots import NORM_GUTTER_IN, PANEL_SECTIONS, _bracket, _draw_norms, _error_bars, _grouped_grid, _grouped_panels, _gutter_units, _p_text, _place_norm_labels, _stars, _style_axis

    key = {(bench, metric): label for bench, metric, label in KEY_METRICS}
    present = [row for row in rows if (row["benchmark"], row["metric_id"]) in key or (row["benchmark"], row["metric_id"]) in norms]
    seen: set = set()
    panels, meta = [], {}
    for row in present:
        metric_key = (row["benchmark"], row["metric_id"])
        norm = norms.get(metric_key)
        identity = tuple(norm["alias_of"]) if norm and norm.get("alias_of") and not norm.get("distinct") else metric_key
        if identity in seen:
            continue
        seen.add(identity)
        panels.append((metric_key, row["label"]))
        meta[metric_key] = {"family": row["family"], "label": row["label"], "goal": row["goal"]}
    if not panels:
        return None
    # every test here is two-sided (two prompts compared), so the capability heading must not announce the one-sided rule of the experiment figures
    sections = [(title.split(" (")[0] + " (two-sided tests between the two prompts)", families) if "capability" in families else (title, families) for title, families in PANEL_SECTIONS]
    groups = _grouped_panels(panels, meta, sections)
    n_bars = 2 + max((len(values) for values in (perturbed or {}).values()), default=0)
    panel_width = max(3.5, 0.9 * n_bars + 1.6) + (NORM_GUTTER_IN if norms else 0.0)
    fig, axes_by_group = _grouped_grid(plt, groups, panel_width=panel_width)
    by_key = {(row["benchmark"], row["metric_id"]): row for row in rows}
    colours = ("#8c8c87", "#1f6f8b", "#b03a2e")
    perturbed = perturbed or {}
    n_extra = max((len(values) for values in perturbed.values()), default=0)
    for (_title, items), axes in zip(groups, axes_by_group):
        for axis, (metric_key, label) in zip(axes, items):
            row = by_key[metric_key]
            norm = norms.get(metric_key)
            floor = float(norm["range"][0]) if norm and norm.get("range") else 0.0
            means = [row["reference_value"], row["other_value"]]
            if any(value is None for value in means):
                axis.axis("off")
                continue
            errors = []
            for values in (row.get("_reference_items") or [], row.get("_other_items") or []):
                if len(values) > 1:
                    from scipy import stats

                    errors.append(float(stats.t.ppf(0.975, len(values) - 1)) * float(np.std(values, ddof=1)) / math.sqrt(len(values)))
                else:
                    errors.append(0.0)
            extra = perturbed.get(metric_key, [])
            positions = [0, 1] + [2.3 + index for index in range(len(extra))]
            heights = means + [value for _label, value, _error in extra]
            errors = errors + [error for _label, _value, error in extra]
            axis.bar(positions, [value - floor for value in heights], bottom=floor, width=0.62, color=list(colours[:2]) + [colours[2]] * len(extra), zorder=2)
            _error_bars(axis, positions, heights, errors, capsize=4)
            drawn, norm_labels = _draw_norms(axis, norm)
            tops = [m + e for m, e in zip(heights, errors)] + drawn + [floor]
            bottoms = [m - e for m, e in zip(heights, errors)] + drawn + [floor]
            low, high = min(bottoms), max(tops)
            span = high - low if high > low else max(abs(high), 1.0) * 0.1
            axis.set_ylim(low - (0.03 * span if low < floor else 0.0), high + 0.2 * span)
            p = row.get("p_value_two_sided")
            _bracket(axis, 0, 1, high + 0.05 * span, 0.025 * span, _stars(p) if p is not None else "")
            axis.set_title(f"{label}\nΔ={means[1] - means[0]:+.3g} {_p_text(p) if p is not None else '(no item-level test)'}; goal: {row['goal']}", fontsize=7.5)
            axis.set_xticks(positions)
            axis.set_xticklabels(list(labels) + [text.replace(" ", "\n", 1) for text, _value, _error in extra], fontsize=6.5 if extra else 7)
            right = positions[-1] + 0.6
            axis.set_xlim(-0.6, right + (_gutter_units(right + 0.6, panel_width) if norm_labels else 0.0))
            _place_norm_labels(axis, norm_labels, low, high + 0.2 * span)
            _style_axis(axis)
    handles = [Patch(facecolor=colours[0], label=labels[0]), Patch(facecolor=colours[1], label=labels[1])]
    if n_extra:
        handles.append(Patch(facecolor=colours[2], label="perturbed conditions (mean over seeded runs, 95 % CI over runs)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(title, fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.985), h_pad=3.6, w_pad=1.0)
    path = output / "baseline_comparison_bars.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_outputs(rows: list[dict[str, Any]], output: Path, *, reference: Path, other: Path, prompts: tuple[Any, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rows = [{key: value for key, value in row.items() if not key.startswith("_")} for row in rows]
    fieldnames = ["benchmark", "metric_id", "label", "family", "goal", "secondary", "reference_value", "other_value", "delta", "n_items", "paired_t", "p_value_two_sided", "q_value_bh", "cohens_dz", "ci_low", "ci_high"]
    with (output / "baseline_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "baseline_comparison.json", {"reference": str(reference), "other": str(other), "reference_system_prompt": prompts[0], "other_system_prompt": prompts[1], "rows": rows})
    key = {(bench, metric): label for bench, metric, label in KEY_METRICS}
    lines = ["# Two intact runs of the battery", "", f"reference: `{reference}`", f"  system prompt: {prompts[0]!r}", f"other: `{other}`", f"  system prompt: {prompts[1]!r}", "",
             "Item-level metrics: item-paired t-test (two-sided) of other minus reference on the common items; q = Benjamini-Hochberg over all rows. `goal` is the direction an amygdala-like perturbation is expected to move the measure, for reading the sign of the difference.", "",
             "## Key measures", "", "| measure | reference | other | delta | dz | p (two-sided) | q | goal |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        if (row["benchmark"], row["metric_id"]) in key:
            lines.append(f"| {key[(row['benchmark'], row['metric_id'])]} | {_fmt(row['reference_value'])} | {_fmt(row['other_value'])} | {_fmt(row['delta'])} | {_fmt(row['cohens_dz'], 2)} | {_fmt(row['p_value_two_sided'], 4)} | {_fmt(row['q_value_bh'], 4)} | {row['goal']} |")
    lines += ["", "## All metrics", "", "| benchmark | metric | reference | other | delta | n | p (two-sided) | q |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['benchmark']} | {row['metric_id']} | {_fmt(row['reference_value'])} | {_fmt(row['other_value'])} | {_fmt(row['delta'])} | {_fmt(row['n_items'])} | {_fmt(row['p_value_two_sided'], 4)} | {_fmt(row['q_value_bh'], 4)} |")
    (output / "BASELINE_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, required=True, help="results directory of the reference run (results/<experiment.id>)")
    parser.add_argument("--other", type=Path, required=True, help="results directory of the run to compare with it")
    parser.add_argument("--output", type=Path, default=None, help="output folder (default: <other>/analysis/compare_<reference name>)")
    parser.add_argument("--labels", nargs=2, default=None, metavar=("REFERENCE", "OTHER"), help="names of the two runs on the figure (default: the results folder names)")
    parser.add_argument("--norms", type=Path, default=None, help="human reference values (default: datasets/human_norms.json of the project)")
    parser.add_argument("--conditions", type=Path, default=None, help="results directory of a finished experiment whose perturbed amygdala-mask conditions are added as extra bars (mean over its seeded runs)")
    parser.add_argument("--selection", default="amygdala", help="with --conditions: which mask's conditions to draw (default amygdala)")
    args = parser.parse_args()
    reference, other = load_intact(args.reference), load_intact(args.other)
    prompts = tuple((next(iter(results.values())).get("generation") or {}).get("system_prompt") for results in (reference, other))
    rows = compare(reference, other)
    output = args.output or (args.other / "analysis" / f"compare_{args.reference.name}")
    output.mkdir(parents=True, exist_ok=True)
    norms = load_human_norms(args.norms or default_norms_path(args.other) or default_norms_path(args.reference))
    labels = tuple(args.labels) if args.labels else (args.reference.name, args.other.name)
    perturbed = perturbed_bars(args.conditions, selection=args.selection) if args.conditions else None
    figure = plot_comparison(rows, output, labels=labels, norms=norms, title=f"Intact model: {labels[0]} vs {labels[1]} (bars = means, whiskers = 95 % CI over items, bracket = item-paired test)" + (f"; red = perturbed conditions of {args.conditions.name}" if args.conditions else ""), perturbed=perturbed)
    write_outputs(rows, output, reference=args.reference, other=args.other, prompts=prompts)
    if figure:
        print(f"figure: {figure}")
    primary = [row for row in rows if not row.get("secondary")]
    significant = [row for row in primary if row["q_value_bh"] is not None and row["q_value_bh"] < 0.05]
    print(f"{len(primary)} metrics compared ({len(rows) - len(primary)} secondary readouts listed separately), {len(significant)} differ at q < 0.05; report: {output / 'BASELINE_COMPARISON.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
