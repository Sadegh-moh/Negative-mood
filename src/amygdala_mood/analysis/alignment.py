"""Across-run summary of the neural-alignment stage (tables, ALIGNMENT.md, figures).

Reads ``runs/run_XX/alignment/<test>.json`` and writes into ``analysis/alignment/``:

``alignment_tests.csv``  one row per run x test x selection x region x metric: the mask's value, the
                         mean / SD of its matched random unit sets, mask minus random, z and the
                         one-sided permutation p in the hypothesised direction
``alignment_runs.csv``   the same aggregated over the seeded runs: means, median permutation p, how
                         many runs are significant, and a one-sample t-test of (mask - random) over runs
``ALIGNMENT.md``         what was tested, the tables, the human reference values, how to read them
``figures/alignment_<test>.png``

Hypotheses (for a selection localized as negative > neutral): the units carry more of the fear
signal than random units (signed and unsigned tuning, held-out anchor separation, tracking of the
morph level, coupling to the model's judgment), and they predict the target region's recordings
better than random units, more so than they predict a control region's.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from amygdala_mood.io import read_json

from .hypotheses import one_sample_test

NEGATIVE_EMOTIONS = {"sad", "fear", "anger", "disgust"}
SIGNED_MORPH = {"fear_tracking_index", "frac_second_tracking", "second_share_of_emotion_units"}
POSITIVE_MORPH = {"tuning_strength", "frac_emotion_tracking", "anchor_d", "level_tracking_r", "choice_coupling"}
MORPH_LABELS = {
    "fear_tracking_index": "signed tuning: mean r(response, % {second})",
    "tuning_strength": "tuning strength: mean |r(response, % {second})|",
    "anchor_d": "anchor separation on the held-out-identity axis (d)",
    "level_tracking_r": "axis tracks the morph level (r, morphs only)",
    "choice_coupling": "axis follows the model's judgment (partial r)",
    "ambiguity_index": "ambiguity tuning: mean r(response, ambiguity)",
    "frac_emotion_tracking": "emotion-tracking units (fraction, p < alpha)",
    "frac_second_tracking": "{second}-tracking units (fraction)",
    "frac_first_tracking": "{first}-tracking units (fraction)",
    "second_share_of_emotion_units": "{second} share of the emotion-tracking units",
    "frac_ambiguity_coding": "ambiguity-coding units (fraction, p < alpha)",
    "frac_anchor_preferring": "anchor-preferring ambiguity units (fraction)",
    "anchor_share_of_ambiguity_units": "anchor share of the ambiguity units",
    "frac_both": "units of both kinds (fraction)",
    "linear_better_fraction": "emotion units fitted better by a line than a step",
}
MORPH_ORDER = list(MORPH_LABELS)
HUMAN_KEYS = {"frac_emotion_tracking": "frac_emotion_tracking", "second_share_of_emotion_units": "second_share_of_emotion_units", "frac_ambiguity_coding": "frac_ambiguity_coding", "anchor_share_of_ambiguity_units": "anchor_share_of_ambiguity_units", "frac_both": "frac_both"}
DATASET_LABELS = {"encoding": "encoding: median cross-validated r", "encoding_mean": "encoding: mean cross-validated r", "encoding_normalized": "encoding: median r / noise ceiling", "rsa": "RSA: Spearman rho of the distance matrices"}
SELECTION_COLORS = ["#b03a2e", "#2874a6", "#1e8449", "#8e44ad", "#d35400"]  # as in the bar figures: by sorted selection name
RANDOM_COLOR = "#8c8c87"
INK, MUTED = "#222222", "#555555"


# --------------------------------------------------------------------------- loading and rows
def collect_alignment(root: Path) -> list[dict[str, Any]]:
    payloads = []
    for run_dir in sorted((Path(root) / "runs").glob("run_*")):
        for path in sorted((run_dir / "alignment").glob("*.json")):
            try:
                payload = read_json(path)
            except (OSError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get("status") == "complete":
                payloads.append(payload)
    return payloads


def _polarity(payload: dict[str, Any], selection: str) -> int:
    condition = str((payload.get("selection_specs") or {}).get(selection, {}).get("condition_a") or "")
    return 1 if condition == "negative" else -1 if condition == "positive" else 0


def _morph_hypothesis(payload: dict[str, Any], selection: str, metric: str) -> str:
    if metric in POSITIVE_MORPH:
        return "greater"
    if metric in SIGNED_MORPH:
        sign = _polarity(payload, selection) * (1 if str(payload["info"].get("second")) in NEGATIVE_EMOTIONS else -1)
        return "greater" if sign > 0 else "lower" if sign < 0 else "different"
    return "different"


def _directional_p(entry: dict[str, Any], hypothesis: str) -> float | None:
    greater, less = entry.get("p_greater"), entry.get("p_less")
    if greater is None or less is None:
        return None
    return greater if hypothesis == "greater" else less if hypothesis == "lower" else min(1.0, 2.0 * min(greater, less))


def alignment_rows(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(payload: dict[str, Any], selection: str, region: str, metric: str, label: str, entry: dict[str, Any], hypothesis: str) -> None:
        rows.append({
            "run_index": payload["run_index"], "test": payload["test"], "kind": payload["kind"], "selection": selection, "region": region, "metric": metric, "label": label, "hypothesis": hypothesis,
            "mask": entry.get("mask"), "random_mean": entry.get("random_mean"), "random_sd": entry.get("random_sd"), "delta": entry.get("delta"), "z": entry.get("z"),
            "p": _directional_p(entry, hypothesis), "p_greater": entry.get("p_greater"), "p_less": entry.get("p_less"), "n_random": entry.get("n_random"),
        })

    for payload in payloads:
        for selection, result in payload["selections"].items():
            if payload["kind"] == "morph":
                names = {"first": payload["info"].get("first"), "second": payload["info"].get("second")}
                for metric in MORPH_ORDER:
                    if isinstance(result.get(metric), dict):
                        add(payload, selection, "", metric, MORPH_LABELS[metric].format(**names), result[metric], _morph_hypothesis(payload, selection, metric))
            else:
                target = payload["info"].get("target_region")
                for region, metrics in result["regions"].items():
                    for metric, entry in metrics.items():
                        add(payload, selection, region, metric, DATASET_LABELS.get(metric, metric), entry, "greater" if region == target else "different")
                for contrast, metrics in result["contrasts"].items():
                    for metric, entry in metrics.items():
                        add(payload, selection, contrast, metric, DATASET_LABELS.get(metric, metric) + " (region difference)", entry, "greater")
    return rows


def _mean(values: list[Any]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def aggregate_rows(rows: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["test"], row["kind"], row["selection"], row["region"], row["metric"])].append(row)
    output = []
    for (test, kind, selection, region, metric), members in grouped.items():
        hypothesis = members[0]["hypothesis"]
        deltas = [row["delta"] for row in members if row["delta"] is not None]
        masks = [row["mask"] for row in members if row["mask"] is not None]
        ps = [row["p"] for row in members if row["p"] is not None]
        # a t-test over runs needs at least three runs and deltas that differ (identical deltas have no variance to test against)
        run_test = one_sample_test(deltas, hypothesis) if len(deltas) >= 3 and float(np.std(deltas)) > 0 else None
        output.append({
            "test": test, "kind": kind, "selection": selection, "region": region, "metric": metric, "label": members[0]["label"], "hypothesis": hypothesis,
            "n_runs": len(members), "mask_mean": _mean(masks), "mask_sd": float(np.std(masks, ddof=1)) if len(masks) > 1 else None,
            "random_mean": _mean([row["random_mean"] for row in members]), "random_sd": _mean([row["random_sd"] for row in members]),
            "delta_mean": _mean(deltas), "z_mean": _mean([row["z"] for row in members]),
            "p_median": float(np.median(ps)) if ps else None, "runs_significant": sum(1 for p in ps if p < alpha), "runs_tested": len(ps),
            "run_t": run_test.t_statistic if run_test else None, "run_p": run_test.p_value if run_test else None,
        })
    return output


# --------------------------------------------------------------------------- writers
def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def _fmt(value: Any, digits: int = 3, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return str(value)
    return f"{float(value):+.{digits}f}" if signed else f"{float(value):.{digits}f}"


def _table(lines: list[str], rows: list[dict[str, Any]], *, human: dict[str, Any] | None = None, region: bool = False) -> None:
    header = "| " + ("region | " if region else "") + "measure | expected | mask | random (SD) | mask − random | z | permutation p (median) | runs p < α | run-level p |" + (" human amygdala |" if human is not None else "")
    lines += [header, "|" + "---|" * (header.count("|") - 1)]
    for row in rows:
        cells = ([row["region"]] if region else []) + [
            row["label"], {"greater": "mask > random", "lower": "mask < random", "different": "—"}[row["hypothesis"]], _fmt(row["mask_mean"]),
            f"{_fmt(row['random_mean'])} ({_fmt(row['random_sd'])})", _fmt(row["delta_mean"], signed=True), _fmt(row["z_mean"], 1, signed=True), _fmt(row["p_median"], 3),
            f"{row['runs_significant']}/{row['runs_tested']}", _fmt(row["run_p"], 4),
        ]
        if human is not None:
            cells.append(_fmt(human.get(HUMAN_KEYS.get(row["metric"], "")), 3) if row["metric"] in HUMAN_KEYS else "")
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |")
    lines.append("")


def write_markdown(path: Path, payloads: list[dict[str, Any]], aggregated: list[dict[str, Any]], *, alpha: float, anchors: dict[str, Any], figures: list[Path]) -> None:
    lines = ["# Neural alignment of the localized units", "",
             "Do the localized units represent stimuli the way human amygdala neurons do? No perturbation is involved: the intact model's responses to the alignment "
             "stimuli are recorded once for every unit of the site, and each selection's mask is compared with size- and layer-matched random unit sets "
             "(`random`: mean and SD over the random sets; permutation p: fraction of random sets at least as extreme as the mask, one-sided in the expected direction). "
             f"Values are means over the seeded runs; `runs p < α` counts runs with permutation p < {alpha:g}; `run-level p` is a one-sample t-test of (mask − random) over the runs (NA with fewer than three runs or identical differences). "
             "Figures: " + (", ".join(f"`figures/{figure.name}`" for figure in figures) or "none") + ".", ""]
    by_test: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for payload in payloads:
        by_test[payload["test"]].append(payload)
    for test, members in by_test.items():
        info = members[0]["info"]
        selections = list(members[0]["selections"])
        rows = [row for row in aggregated if row["test"] == test]
        if members[0]["kind"] == "morph":
            human = anchors.get("wang2017_fear_happy") if (info.get("first"), info.get("second")) == ("happy", "fear") else None
            lines += [f"## Morph tuning: {info['first']} → {info['second']} continuum", "",
                      f"{info['n_actors']} identities ({info['actors_source']} part of the face set) x {len(info['levels'])} levels ({', '.join(f'{level:g}' for level in info['levels'])} % {info['second']}), "
                      f"{info['n_stimuli']} stimuli, {info['method']} morphs. Unit statistics are within identity (identity means removed), unit criterion p < {info['alpha']:g}. "
                      "The decision axis of a unit set is its fear-minus-happy anchor difference estimated on the *other* identities.", ""]
            site = info.get("site_units") or {}
            lines += [f"All {site.get('n_units')} responsive units of the site: emotion-tracking {_fmt(site.get('frac_emotion_tracking'))}, "
                      f"{info['second']} share {_fmt(site.get('second_share_of_emotion_units'))}, ambiguity-coding {_fmt(site.get('frac_ambiguity_coding'))}, "
                      f"anchor share {_fmt(site.get('anchor_share_of_ambiguity_units'))}, mean signed r {_fmt(site.get('fear_tracking_index'), signed=True)}, mean |r| {_fmt(site.get('tuning_strength'))}.", ""]
            judgment = info.get("judgment")
            if judgment:
                curve = ", ".join(f"{level:g} %: {value:.2f}" for level, value in zip(judgment["levels"], judgment["p_second_by_level"]))
                lines += [f"The intact model's own judgment, P({info['second']}) by morph level: {curve}; point of subjective equality {_fmt(judgment.get('pse_percent'), 1)} % {info['second']}, "
                          f"anchor accuracy {_fmt(judgment.get('anchor_accuracy'), 2)}.", ""]
            for selection in selections:
                lines += [f"### {selection}", ""]
                _table(lines, [row for row in rows if row["selection"] == selection], human=human)
            if human:
                lines += [f"Human reference: {human['source']}. {human['n_neurons']} neurons: {human['n_emotion_tracking']} emotion-tracking ({human['n_fear_tracking']} fear, {human['n_happy_tracking']} happy), "
                          f"{human['n_ambiguity_coding']} ambiguity-coding ({human['n_ambiguity_units_firing_most_for_anchors']} firing most for the anchors); {human['linear_versus_step']}; {human['judgment']}. "
                          "Single neurons are noisy and model units are not, so a model unit passes p < α far more easily: read the *shares* and the mask-versus-random columns against the human pattern, not the raw fractions.", ""]
        else:
            counts = ", ".join(f"{region} {count} ({info['usable_units'].get(region, 0)} usable)" for region, count in info["regions"].items())
            lines += [f"## Neural dataset: {test}", "",
                      f"{info['n_stimuli']} stimuli; recorded units: {counts}. Target region **{info['target_region']}**, control regions: {', '.join(info['control_regions']) or 'none'}. "
                      "Encoding = cross-validated ridge regression from the unit set to every recorded unit (score: median Pearson r between held-out predictions and responses"
                      + (", folds grouped by the stimulus `group`" if info.get("folds_grouped_by") else "") + "); RSA = Spearman correlation of the stimulus-by-stimulus distance matrices (mean squared difference of the z-scored units)"
                      + ("; a noise-ceiling-normalized score is given because split-half reliabilities exist." if info.get("noise_ceiling") else ".")
                      + (f" Source: {info['meta'].get('source')}." if (info.get("meta") or {}).get("source") else ""), ""]
            profile = info.get("site_profile")
            if profile:
                parts = []
                for region, values in profile["full_site"].items():
                    layer_scores = [layer.get(region, {}).get("encoding") for layer in profile["layers"]]
                    finite = [(score, index) for index, score in enumerate(layer_scores) if score is not None]
                    best = max(finite) if finite else None
                    parts.append(f"{region}: all units of the site r = {_fmt(values.get('encoding'))}" + (f", RSA {_fmt(values.get('rsa'))}" if values.get("rsa") is not None else "") + (f", best single layer {best[1]} (r = {_fmt(best[0])})" if best else ""))
                lines += ["Reference, every unit of the site as one feature set — " + "; ".join(parts) + ".", ""]
            for selection in selections:
                lines += [f"### {selection}", ""]
                _table(lines, [row for row in rows if row["selection"] == selection], region=True)
    lines += ["## How to read it", "",
              "- **mask − random > 0 with a small permutation p** means the selected units carry more of that signal than arbitrary units of the same layers; "
              "`z` is the difference in SDs of the random sets. With several runs, look for the same sign in every run (`runs p < α`, `run-level p`).",
              "- A selection localized for negative valence should show positive signed tuning to the amount of fear, a held-out anchor separation and morph-level tracking above random, "
              "and, if the units take part in the model's decision, a positive coupling to its judgment. The positive mirror should show the opposite signed tuning.",
              "- The ambiguity measures are descriptive only: the anchors are unblended photographs and the morphs are blends, so a unit that responds to the slight blur of a morph "
              "looks like an ambiguity-coding unit. The signed and unsigned tuning to the morph level and the decision axis are not affected (the blur is symmetric around 50 %).",
              "- For recordings, a better-than-random prediction of the **target** region is not enough: units picked by any contrast are more stimulus-driven than random ones. "
              "The region-difference rows (target minus control region) and the comparison with the mirror selection are the specific tests.",
              "- Linear predictivity is permissive and single-trial recordings are noisy, so absolute r values are small; the contrasts carry the evidence, the absolute values do not.", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- figures
def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(axis: Any) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", color="#e3e3e0", linewidth=0.5, zorder=0)
    axis.set_axisbelow(True)
    axis.tick_params(labelsize=7.5, colors=MUTED)


def _colors(selections: list[str]) -> dict[str, str]:
    return {name: SELECTION_COLORS[index % len(SELECTION_COLORS)] for index, name in enumerate(sorted(selections))}


def _interval_panel(axis: Any, rows: dict[str, dict[str, Any]], selections: list[str], colors: dict[str, str], title: str, *, reference: tuple[float, str] | None = None, stars_alpha: float = 0.05) -> None:
    """One measure: per selection the random sets (gray bar = mean ± SD) and the mask (colored dot, whiskers = SD over runs)."""

    values: list[float] = []
    for position, selection in enumerate(selections):
        row = rows.get(selection)
        if not row or row["mask_mean"] is None:
            continue
        if row["random_mean"] is not None:
            sd = row["random_sd"] or 0.0
            axis.plot([position - 0.2, position - 0.2], [row["random_mean"] - sd, row["random_mean"] + sd], color=RANDOM_COLOR, linewidth=5, solid_capstyle="butt", alpha=0.45, zorder=2)
            axis.plot([position - 0.3, position - 0.1], [row["random_mean"]] * 2, color=RANDOM_COLOR, linewidth=1.6, zorder=3)
            values += [row["random_mean"] - sd, row["random_mean"] + sd]
        spread = row["mask_sd"] or 0.0
        axis.errorbar([position + 0.12], [row["mask_mean"]], yerr=[spread] if spread else None, fmt="o", color=colors[selection], markersize=6.5, markeredgecolor="white", markeredgewidth=1.2, elinewidth=1.4, capsize=2.5, zorder=4)
        values += [row["mask_mean"] - spread, row["mask_mean"] + spread]
        p = row.get("p_median")
        if p is not None and row["hypothesis"] != "different":
            mark = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < stars_alpha else "n.s."
            axis.annotate(mark, (position + 0.12, row["mask_mean"] + spread), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=6.5 if mark == "n.s." else 9, color=MUTED if mark == "n.s." else INK)
    if reference is not None:  # named in the figure legend
        axis.axhline(reference[0], color=INK, linestyle=(0, (4, 3)), linewidth=0.9, zorder=1)
        values.append(reference[0])
    if values:
        low, high = min(values + [0.0]), max(values + [0.0])
        span = (high - low) or 1.0
        axis.set_ylim(low - 0.08 * span, high + 0.22 * span)
    axis.axhline(0.0, color="#9a9a96", linewidth=0.7, zorder=1)
    axis.set_xticks(range(len(selections)))
    axis.set_xticklabels([name.replace("_", "\n") for name in selections], fontsize=7.5, color=INK)
    axis.set_xlim(-0.6, len(selections) - 0.4)
    axis.set_title(title, fontsize=8.2, color=INK, loc="left")
    _style(axis)


def _legend_handles(selections: list[str], colors: dict[str, str], extra: list[Any] | None = None) -> list[Any]:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles: list[Any] = [Line2D([], [], marker="o", linestyle="none", color=colors[name], markeredgecolor="white", markersize=7, label=f"{name} mask (whiskers: SD over runs)") for name in selections]
    handles.append(Patch(facecolor=RANDOM_COLOR, alpha=0.45, label="matched random unit sets (mean ± SD)"))
    return handles + (extra or [])


def _legend(fig: Any, handles: list[Any], *, x: float, y: float, columns: int) -> None:
    fig.legend(handles=handles, loc="lower left", ncol=columns, fontsize=7.5, frameon=False, bbox_to_anchor=(x, y), borderaxespad=0.0, columnspacing=1.6, handletextpad=0.5)


def plot_morph_tuning(members: list[dict[str, Any]], aggregated: list[dict[str, Any]], out_path: Path, *, anchors: dict[str, Any], title: str = "") -> Path | None:
    plt = _pyplot()
    from matplotlib.lines import Line2D

    info = members[0]["info"]
    selections = list(members[0]["selections"])
    colors = _colors(selections)
    levels = np.asarray(info["levels"], dtype=float)
    lookup = {(row["selection"], row["metric"]): row for row in aggregated if row["test"] == members[0]["test"]}
    human = anchors.get("wang2017_fear_happy") if (info.get("first"), info.get("second")) == ("happy", "fear") else None
    judgment = info.get("judgment")
    fig = plt.figure(figsize=(13.5, 8.6))
    grid = fig.add_gridspec(2, 12, height_ratios=[1.15, 1.0], hspace=0.62, wspace=1.6, left=0.055, right=0.985, top=0.9, bottom=0.2)
    # --- tuning curves: one small panel per selection (same y axis), mask line over the random band
    n_curves = len(selections)
    curve_grid = grid[0, : (8 if judgment else 12)].subgridspec(1, n_curves, wspace=0.07)
    labelled = {0.0, 50.0, 100.0} | ({30.0, 70.0} if n_curves <= 2 else set())
    tick_labels = [f"{level:g}" if level in labelled or len(levels) <= 5 else "" for level in levels]
    first_axis = None
    for index, selection in enumerate(selections):
        axis = fig.add_subplot(curve_grid[0, index], sharey=first_axis)
        first_axis = first_axis or axis
        curves = np.asarray([member["selections"][selection]["curve"] for member in members if member["selections"][selection].get("curve")], dtype=float)
        random_mean = np.asarray([member["selections"][selection]["random_curve_mean"] for member in members if member["selections"][selection].get("random_curve_mean")], dtype=float)
        random_sd = np.asarray([member["selections"][selection]["random_curve_sd"] for member in members if member["selections"][selection].get("random_curve_sd")], dtype=float)
        if random_mean.size:
            center = random_mean.mean(axis=0)
            band = random_sd.mean(axis=0) if random_sd.size else np.zeros_like(center)
            axis.fill_between(levels, center - band, center + band, color=RANDOM_COLOR, alpha=0.3, linewidth=0, zorder=1)
            axis.plot(levels, center, color=RANDOM_COLOR, linewidth=1.4, zorder=2)
        if curves.size:
            mean = curves.mean(axis=0)
            if curves.shape[0] > 1:
                spread = curves.std(axis=0, ddof=1)
                axis.fill_between(levels, mean - spread, mean + spread, color=colors[selection], alpha=0.18, linewidth=0, zorder=3)
            axis.plot(levels, mean, color=colors[selection], linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1, zorder=4)
        axis.axhline(0.0, color="#9a9a96", linewidth=0.7, zorder=1)
        axis.set_xticks(levels)
        axis.set_xticklabels(tick_labels, fontsize=7)
        if index == (n_curves - 1) // 2:
            axis.set_xlabel(f"% {info['second']} in the morph (0 = the {info['first']} photograph, 100 = the {info['second']} photograph)", fontsize=8, color=MUTED, loc="left" if n_curves > 1 else "center")
        if index == 0:
            axis.set_ylabel("mean response of the unit set\n(z within identity)", fontsize=8, color=MUTED)
        else:
            plt.setp(axis.get_yticklabels(), visible=False)
        axis.set_title(selection, fontsize=9, color=INK, loc="left")
        _style(axis)
    if judgment:
        axis = fig.add_subplot(grid[0, 8:12])
        axis.plot(judgment["levels"], judgment["p_second_by_level"], color=INK, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1)
        axis.axhline(0.5, color="#9a9a96", linewidth=0.7)
        axis.set_ylim(-0.03, 1.03)
        axis.set_xticks(levels)
        axis.set_xticklabels([f"{level:g}" if level in {0.0, 30.0, 50.0, 70.0, 100.0} or len(levels) <= 5 else "" for level in levels], fontsize=7)
        axis.set_xlabel(f"% {info['second']} in the morph", fontsize=8, color=MUTED)
        axis.set_ylabel(f"P(model answers \"{info['second']}\")", fontsize=8, color=MUTED)
        pse = judgment.get("pse_percent")
        axis.set_title("the intact model's judgment" + (f" (PSE {pse:.0f} %)" if pse is not None and -50 < pse < 150 else ""), fontsize=9, color=INK, loc="left")
        _style(axis)
    # --- measures: mask versus random, one panel per measure (each on its own scale)
    panels = [("fear_tracking_index", f"signed tuning\nmean r with % {info['second']}", None), ("tuning_strength", f"tuning strength\nmean |r| with % {info['second']}", None), ("level_tracking_r", "held-out axis tracks\nthe morph level (r)", None),
              ("choice_coupling", "axis follows the model's\njudgment (partial r)", None),
              ("second_share_of_emotion_units", f"{info['second']} share of\nemotion-tracking units", (human["second_share_of_emotion_units"], "human amygdala") if human else None)]
    # (the ambiguity measures stay in the tables only: anchors are unblended photographs, so "ambiguity" is confounded with the morphing blur)
    panels = [panel for panel in panels if any((selection, panel[0]) in lookup and lookup[(selection, panel[0])]["mask_mean"] is not None for selection in selections)]
    panel_grid = grid[1, :].subgridspec(1, max(len(panels), 1), wspace=0.42)
    for index, (metric, label, reference) in enumerate(panels):
        axis = fig.add_subplot(panel_grid[0, index])
        _interval_panel(axis, {selection: lookup[(selection, metric)] for selection in selections if (selection, metric) in lookup}, selections, colors, label, reference=reference)
    extra = [Line2D([], [], color=INK, linestyle=(0, (4, 3)), linewidth=0.9, label="human amygdala neurons (Wang et al. 2017)")] if human else []
    _legend(fig, _legend_handles(selections, colors, extra), x=0.05, y=0.085, columns=4)
    n_runs = len(members)
    fig.suptitle(f"{title + ': ' if title else ''}tuning of the localized units along the {info['first']}–{info['second']} morph continuum ({info['n_actors']} identities, {n_runs} run{'s' if n_runs != 1 else ''})", fontsize=11, color=INK, x=0.055, ha="left")
    fig.text(0.055, 0.012,
             "Top: mean within-identity z-scored response of each unit set at every morph level; gray = matched random unit sets (mean ± SD), shaded color = SD over runs. Bottom: each measure for the mask and its random sets;\n"
             "stars = median one-sided permutation p over runs against the random sets (* < .05, ** < .01, *** < .001). The decision axis is the unit set's fear-minus-happy anchor difference estimated on the other identities.\n"
             "The human value is a share among significant neurons; raw fractions of significant units are not comparable between noisy neurons and deterministic model units.",
             fontsize=6.8, color=MUTED, ha="left", va="bottom")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_dataset(members: list[dict[str, Any]], aggregated: list[dict[str, Any]], out_path: Path, *, title: str = "") -> Path | None:
    plt = _pyplot()
    from matplotlib.lines import Line2D

    info = members[0]["info"]
    test = members[0]["test"]
    selections = list(members[0]["selections"])
    colors = _colors(selections)
    regions = list(info["regions"])
    target = info["target_region"]
    regions = [target] + [region for region in regions if region != target]
    contrasts = list(next(iter(members[0]["selections"].values()))["contrasts"])
    lookup = {(row["selection"], row["region"], row["metric"]): row for row in aggregated if row["test"] == test}
    metrics = [metric for metric in ("encoding", "rsa") if any((selection, target, metric) in lookup for selection in selections)]
    profile = info.get("site_profile")
    columns = len(regions) + len(contrasts)
    rows_n = len(metrics) + (1 if profile else 0)
    width = max(10.0, 3.1 * columns + 1.0)
    legend_columns = 2 if width < 12 else 3 if width < 15 else 4
    legend_rows = math.ceil((len(selections) + 1 + (1 if profile else 0)) / legend_columns)
    bottom_in = 0.4 + 0.2 * legend_rows + 0.75  # footnote, legend, x label of the last row
    height = 2.75 * rows_n + 0.75 + bottom_in
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(rows_n, columns, hspace=0.62, wspace=0.4, left=0.75 / width, right=1 - 0.2 / width, top=1 - 0.75 / height, bottom=bottom_in / height)
    names = {"encoding": "encoding (median held-out r)", "rsa": "RSA (Spearman ρ)"}
    for row_index, metric in enumerate(metrics):
        for column, region in enumerate(regions):
            axis = fig.add_subplot(grid[row_index, column])
            reference = None
            if profile and profile["full_site"].get(region, {}).get(metric) is not None:
                reference = (float(profile["full_site"][region][metric]), "all units of the site")
            _interval_panel(axis, {selection: lookup[(selection, region, metric)] for selection in selections if (selection, region, metric) in lookup}, selections, colors, f"{region}{' (target)' if region == target else ' (control)'}\n{names[metric]}", reference=reference)
        for offset, contrast in enumerate(contrasts):
            axis = fig.add_subplot(grid[row_index, len(regions) + offset])
            _interval_panel(axis, {selection: lookup[(selection, contrast, metric)] for selection in selections if (selection, contrast, metric) in lookup}, selections, colors, f"{contrast.replace('_minus_', ' − ')}\n{'encoding' if metric == 'encoding' else 'RSA'} difference")
    extra: list[Any] = []
    if profile:
        axis = fig.add_subplot(grid[rows_n - 1, :])
        layers = range(len(profile["layers"]))
        region_styles = {region: style for region, style in zip(regions, ["-", (0, (5, 2)), (0, (1, 1.5)), (0, (3, 1, 1, 1))] * 3)}
        for region in regions:
            scores = [layer.get(region, {}).get("encoding") for layer in profile["layers"]]
            axis.plot(list(layers), [np.nan if score is None else score for score in scores], color=INK if region == target else MUTED, linestyle=region_styles[region], linewidth=2 if region == target else 1.4, marker="o", markersize=3.5, label=f"{region}{' (target)' if region == target else ''}")
        axis.axhline(0.0, color="#9a9a96", linewidth=0.7)
        step = max(1, len(profile["layers"]) // 14)
        axis.set_xticks(list(layers)[::step])
        axis.set_xlabel("layer (all units of the layer as one feature set)", fontsize=8, color=MUTED)
        axis.set_ylabel("encoding\n(median held-out r)", fontsize=8, color=MUTED)
        axis.set_title("where in the model the regions are predicted from", fontsize=8.5, color=INK, loc="left")
        axis.legend(fontsize=7.5, frameon=False, ncol=len(regions), loc="upper right")
        _style(axis)
        extra.append(Line2D([], [], color=INK, linestyle=(0, (4, 3)), linewidth=0.9, label="all units of the site as one feature set"))
    _legend(fig, _legend_handles(selections, colors, extra), x=0.7 / width, y=0.38 / height, columns=legend_columns)
    n_runs = len(members)
    counts = ", ".join(f"{region} {info['usable_units'].get(region, 0)}" for region in regions)
    fig.suptitle(f"{title + ': ' if title else ''}alignment with {test} ({info['n_stimuli']} stimuli; usable recorded units: {counts}; {n_runs} run{'s' if n_runs != 1 else ''})", fontsize=10.5, color=INK, x=0.75 / width, y=1 - 0.2 / height, ha="left")
    fig.text(0.75 / width, 0.08 / height, "Stars: median one-sided permutation p over runs against the matched random unit sets (* < .05, ** < .01, *** < .001);\ncontrol regions carry no directional test (the region-difference panels test the specificity).", fontsize=6.8, color=MUTED, ha="left", va="bottom")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- entry point
def summarize_alignment(root: str | Path, output_dir: str | Path | None = None, *, alpha: float = 0.05, figures: bool = True, anchors_path: str | Path | None = None) -> dict[str, Any]:
    root = Path(root)
    output = Path(output_dir) if output_dir is not None else root / "analysis" / "alignment"
    payloads = collect_alignment(root)
    if not payloads:
        return {"output": output, "rows": [], "runs": [], "figures": []}
    rows = alignment_rows(payloads)
    aggregated = aggregate_rows(rows, alpha)
    _write_csv(output / "alignment_tests.csv", rows)
    _write_csv(output / "alignment_runs.csv", aggregated)
    if anchors_path is None:
        for parent in list(root.resolve().parents)[:3]:
            if (parent / "datasets" / "neural_anchors.json").is_file():
                anchors_path = parent / "datasets" / "neural_anchors.json"
                break
    anchors = read_json(anchors_path) if anchors_path is not None and Path(anchors_path).is_file() else {}
    written: list[Path] = []
    if figures:
        by_test: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for payload in payloads:
            by_test[payload["test"]].append(payload)
        for test, members in by_test.items():
            path = output / "figures" / f"alignment_{test}.png"
            drawn = plot_morph_tuning(members, aggregated, path, anchors=anchors, title=root.name) if members[0]["kind"] == "morph" else plot_dataset(members, aggregated, path, title=root.name)
            if drawn:
                written.append(drawn)
    write_markdown(output / "ALIGNMENT.md", payloads, aggregated, alpha=alpha, anchors=anchors, figures=written)
    return {"output": output, "rows": rows, "runs": aggregated, "figures": written}
