"""Cross-experiment summary of a sweep (K x perturbation x site): which units behave amygdala-like?

For every finished experiment the per-experiment analysis (tests, REPORT.md) and figures are
(re)generated when missing, then everything is read from the analysis CSV files:

* ``run_level_tests.csv``          per condition x metric: mean change over the seeded runs, p
* ``run_level_random_tests.csv``   per condition x metric: localized minus matched random masks, p
* ``hypothesis_tests.csv``         per run: the item-level Cohen's dz (effect size in item units)
* ``runs/run_01/selection/*``      localization quality (units, held-out effect sizes)

and condensed into, per experiment and localized condition, a few profile numbers:

mood_effect        mean hypothesis-aligned dz over the negative-bias and negative-mood metrics
                   (positive = moved toward the negative-mood profile), dz clipped to +/- 3
specificity_effect the same over the anxiety and anhedonia metrics (should be smaller)
specificity_margin mood_effect - specificity_effect
capability_drop_dz mean standardized *decrease* over the capability metrics (MMLU, MMMU, ASDiv, knowledge,
                   face controls, step-by-step readouts): max(0, -dz) per metric, so an increase counts as 0
                   and a drop as its size in dz; should be ~0.  (capability_abs_dz = the old mean |dz| is kept)
beyond_random      fraction of mood / bias metrics where the run-level localized-minus-random test is significant in the hypothesised direction
mood_significant   fraction of mood / bias metrics with a significant run-level change in the hypothesised direction
score              mood_effect - specificity_effect - capability_drop_dz  (a transparent ranking aid, not a statistic)

Outputs (``results/site_sweep/`` by default): ``site_sweep_conditions.csv`` (profile per condition),
``site_sweep_metrics.csv`` (every key metric per condition), ``site_sweep_localization.csv``,
``SITE_SWEEP.md`` and heat-maps (``heatmap_<quantity>.png``, ``heatmap_key_metrics.png``).
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from amygdala_mood.config import ExperimentConfig, load_config, localization_seeds
from amygdala_mood.experiment.paths import analysis_dir, experiment_root
from amygdala_mood.io import read_json

from .hypotheses import benjamini_hochberg
from .metric_extraction import is_secondary
from .report import KEY_METRICS

MOOD_FAMILIES = ("negative_bias", "negative_mood")
SPECIFICITY_FAMILIES = ("anxiety", "anhedonia")
CAPABILITY_FAMILIES = ("capability",)
CLIP = 3.0
CAPABILITY_MIN_DROP_DZ = 0.1  # a consistent decrease smaller than a tenth of an item SD is not counted as a capability loss


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _is_secondary(row: dict[str, Any]) -> bool:
    """Secondary readouts (arg-max scores, scale totals) are not counted as separate evidence.

    Analyses written before the ``secondary`` column existed are classified by the metric's name.
    """

    value = row.get("secondary")
    if value not in (None, ""):
        return str(value).strip().lower() == "true"
    return is_secondary(str(row.get("metric_id", "")), subscale_scores=True)


def _signed(value: float | None, goal: str) -> float | None:
    if value is None or goal not in {"greater", "lower"}:
        return None
    return value if goal == "greater" else -value


def experiment_meta(config: ExperimentConfig) -> dict[str, Any]:
    experiment_id = str(config.section("experiment")["id"])
    target = config.selections()[0]
    rule = target.get("rule", {})
    modes = sorted({str(entry.get("mode")) for entry in config.section("perturbations").get("manipulations", [])})
    return {
        "experiment": experiment_id,
        "site": str(config.section("extraction").get("site", "neuron")),
        "topk_pct": _float(rule.get("value")),
        "rule": str(rule.get("method", "topk_pct")),
        "modes": "+".join(modes),
        "sweep_point": re.sub(r"_(neuron|gate|act|up|mlp_in|mlp_out|attn_out|residual)$", "", experiment_id),
        "num_runs": len(localization_seeds(config)),
        "target_selection": str(target["name"]),
        "results_root": str(experiment_root(config.path(config.data.get("results_root", "results")), experiment_id)),
    }


def ensure_analysis(config: ExperimentConfig, root: Path, *, reanalyze: bool = False, plots: bool = True, replot: bool = False, error_bars: str = "ci95", baseline_root: Path | None = None, baseline_label: str | None = None) -> str:
    """Run the per-experiment analysis / figures when missing (or forced); returns the experiment status.

    ``baseline_root`` compares the perturbed conditions with the intact results of that other results
    directory (``analysis_vs_<name>/`` instead of ``analysis/``), e.g. a baseline-only run under a
    different system prompt.
    """

    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return "not started"
    status = str(read_json(manifest_path).get("jobs", {}).get("experiment", {}).get("status", "running"))
    if status != "complete":
        return status
    settings = config.section("analysis")
    anchors = config.path(str(settings.get("anchors_path", "datasets/human_anchors.json")))
    norms = config.path(str(settings.get("norms_path", "datasets/human_norms.json")))
    analysis = analysis_dir(root, baseline_root)
    if reanalyze or not (analysis / "run_level_tests.csv").is_file():
        from amygdala_mood.analysis import AnalysisOptions, analyze_results

        analyze_results(root, analysis, alpha=float(settings.get("alpha", 0.05)), strict=False, anchors_path=anchors if anchors.is_file() else None, expected_runs=len(localization_seeds(config)), norms_path=norms if norms.is_file() else None, baseline_root=baseline_root, baseline_label=baseline_label, options=AnalysisOptions.from_settings(settings))
    if plots and (replot or not (analysis / "figures" / "bars_overview.png").is_file()):
        from amygdala_mood.analysis.plots import make_figures

        make_figures(root, norms_path=norms if norms.is_file() else None, error_bars=error_bars, analysis_dir=analysis)
    return status


def _prepare_one(config_path: str, reanalyze: bool, plots: bool, replot: bool, error_bars: str, baseline: str | None, baseline_label: str | None) -> tuple[str, str]:
    config = load_config(config_path)
    root = experiment_root(config.path(config.data.get("results_root", "results")), str(config.section("experiment")["id"]))
    return config_path, ensure_analysis(config, root, reanalyze=reanalyze, plots=plots, replot=replot, error_bars=error_bars, baseline_root=Path(baseline) if baseline else None, baseline_label=baseline_label)


def prepare_experiments(configs: Iterable[str | Path], *, jobs: int = 1, reanalyze: bool = False, plots: bool = True, replot: bool = False, error_bars: str = "ci95", baseline_root: str | Path | None = None, baseline_label: str | None = None) -> dict[str, str]:
    """The per-experiment analyses and figures of ``configs`` (made when missing or forced), ``jobs`` at a time; returns {config: status}."""

    paths = [str(path) for path in configs]
    baseline = str(Path(baseline_root).resolve()) if baseline_root is not None else None
    statuses: dict[str, str] = {}
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(_prepare_one, path, reanalyze, plots, replot, error_bars, baseline, baseline_label) for path in paths]
            for future in as_completed(futures):
                path, status = future.result()
                statuses[path] = status
                print(f"[{status:>11}] {Path(path).stem}", flush=True)
    else:
        for path in paths:
            _path, status = _prepare_one(path, reanalyze, plots, replot, error_bars, baseline, baseline_label)
            statuses[path] = status
    return statuses


def localization_quality(root: Path, selection: str) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    run_dirs = sorted((root / "runs").glob("run_*")) if (root / "runs").is_dir() else []
    units, effect_sizes, beats = [], defaultdict(list), defaultdict(list)
    for run_dir in run_dirs:
        mask_path = run_dir / "selection" / selection / "mask.json"
        validation_path = mask_path.parent / "validation.json"
        if mask_path.is_file():
            units.append(int(read_json(mask_path).get("num_selected", 0)))
        if validation_path.is_file():
            for set_name, values in read_json(validation_path).get("sets", {}).items():
                if values.get("effect_size_d") is not None:
                    effect_sizes[set_name].append(float(values["effect_size_d"]))
                if values.get("beats_random") is not None:
                    beats[set_name].append(float(bool(values["beats_random"])))
    entry["num_units"] = int(np.median(units)) if units else None
    for set_name, values in sorted(effect_sizes.items()):
        entry[f"heldout_d:{set_name}"] = float(np.mean(values))
        entry[f"beats_random:{set_name}"] = float(np.mean(beats[set_name])) if beats.get(set_name) else None
    entry["heldout_d_mean"] = float(np.mean([v for values in effect_sizes.values() for v in values])) if effect_sizes else None
    return entry


def condition_profiles(root: Path, meta: dict[str, Any], *, alpha: float = 0.05, analysis: Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per localized condition: profile numbers; plus one row per key metric (read from ``analysis``, default ``<root>/analysis``)."""

    analysis = analysis if analysis is not None else analysis_dir(root)
    run_rows = _read_csv(analysis / "run_level_tests.csv")
    random_rows = {(row["localized_condition"], row["benchmark"], row["metric_id"]): row for row in _read_csv(analysis / "run_level_random_tests.csv")}
    item_rows = _read_csv(analysis / "hypothesis_tests.csv")
    # mean item-level dz over runs per (condition, benchmark, metric)
    dz_values: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    condition_info: dict[str, dict[str, Any]] = {}
    for row in item_rows:
        if row.get("kind") != "localized":
            continue
        key = (row["condition"], row["benchmark"], row["metric_id"])
        dz = None if _is_secondary(row) else _float(row.get("cohens_dz"))
        if dz is not None:
            dz_values[key].append(max(-CLIP, min(CLIP, dz)))
        condition_info.setdefault(row["condition"], {"selection": row.get("selection"), "mode": row.get("mode"), "lambda": _float(row.get("lambda")), "positions": row.get("positions"), "num_units": _float(row.get("num_units"))})
    if not run_rows:  # single run: fall back to the item-level rows of run 1
        run_rows = [{"condition": row["condition"], "benchmark": row["benchmark"], "metric_id": row["metric_id"], "metric_label": row.get("metric_label"), "family": row.get("family"), "goal": row.get("goal"), "n_runs": "1", "run_mean_difference": row.get("delta"), "run_p_value": row.get("p_value"), "run_q_value_bh": row.get("q_value_bh"), "secondary": row.get("secondary"), "verdict": row.get("verdict")} for row in item_rows if row.get("kind") == "localized" and str(row.get("run_index")) == "1"]
    per_condition: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
    metric_rows: list[dict[str, Any]] = []
    key_lookup = {(bench, metric): label for bench, metric, label in KEY_METRICS}
    for row in run_rows:
        condition = row["condition"]
        if condition not in condition_info or _is_secondary(row):
            continue
        family, goal = row.get("family") or "other", row.get("goal") or "different"
        key = (condition, row["benchmark"], row["metric_id"])
        mean_dz = float(np.mean(dz_values[key])) if dz_values.get(key) else None
        signed_dz = _signed(mean_dz, goal)
        delta, p = _float(row.get("run_mean_difference")), _float(row.get("run_p_value"))
        random_row = random_rows.get(key, {})
        p_random, delta_random = _float(random_row.get("run_p_value")), _float(random_row.get("run_mean_difference"))
        # significance = Benjamini-Hochberg q within the condition (analyses made before the q columns existed: raw p)
        q, q_random = _float(row.get("run_q_value_bh")), _float(random_row.get("run_q_value_bh"))
        significance = q if q is not None else p
        significance_random = q_random if q_random is not None else p_random
        aligned = (delta is not None) and ((goal == "greater" and delta > 0) or (goal == "lower" and delta < 0) or (goal == "not_lower" and delta >= 0))
        bucket = per_condition[condition]
        if family in MOOD_FAMILIES and signed_dz is not None:
            bucket["mood_dz"].append(signed_dz)
            bucket["mood_significant"].append(float(aligned and significance is not None and significance < alpha))
            bucket["beyond_random"].append(float(aligned and significance_random is not None and significance_random < alpha))
        elif family in SPECIFICITY_FAMILIES and signed_dz is not None:
            bucket["specificity_dz"].append(signed_dz)
        elif family in CAPABILITY_FAMILIES and mean_dz is not None:
            bucket["capability_abs_dz"].append(abs(mean_dz))
            bucket["capability_drop_dz"].append(max(0.0, -mean_dz) if goal == "not_lower" else abs(mean_dz))  # only a loss counts
            # one-sided p of a decrease (analyses made before the one-sided rule stored a two-sided p)
            p_drop = p if goal == "not_lower" else None if p is None or delta is None else (p / 2 if delta < 0 else 1 - p / 2)
            bucket["capability_tests"].append((f"{row['benchmark']}:{row['metric_id']}", mean_dz, p_drop))
        if family in CAPABILITY_FAMILIES and row.get("verdict"):
            bucket["capability_verdicts"].append(str(row["verdict"]))
        if family in MOOD_FAMILIES and signed_dz is not None:
            bucket["mood_aligned"].append(float(aligned))
        if (row["benchmark"], row["metric_id"]) in key_lookup:
            metric_rows.append({**meta, "condition": condition, **condition_info[condition], "metric": key_lookup[(row["benchmark"], row["metric_id"])], "benchmark": row["benchmark"], "metric_id": row["metric_id"], "goal": goal, "n_runs": int(float(row.get("n_runs") or 0)), "mean_delta": delta, "p": p, "q": q, "mean_dz": mean_dz, "aligned": aligned, "delta_vs_random": delta_random, "p_vs_random": p_random, "q_vs_random": q_random})
    profiles: list[dict[str, Any]] = []
    for condition, info in sorted(condition_info.items()):
        bucket = per_condition[condition]
        mood = float(np.mean(bucket["mood_dz"])) if bucket["mood_dz"] else None
        specificity = float(np.mean(bucket["specificity_dz"])) if bucket["specificity_dz"] else None
        capability_abs = float(np.mean(bucket["capability_abs_dz"])) if bucket["capability_abs_dz"] else None
        capability = float(np.mean(bucket["capability_drop_dz"])) if bucket["capability_drop_dz"] else None
        # a capability metric counts as dropped when the decrease is consistent over runs (BH within the condition)
        # AND not negligible (item-level dz below -CAPABILITY_MIN_DROP_DZ): identical runs make any tiny change "significant"
        tests = bucket["capability_tests"]
        adjusted = benjamini_hochberg([test[2] for test in tests]) if tests else []
        dropped = [name for (name, dz, _p), q in zip(tests, adjusted) if q is not None and q < alpha and dz < -CAPABILITY_MIN_DROP_DZ]
        profile = {
            **meta, "condition": condition, **info,
            "mood_effect": mood, "specificity_effect": specificity,
            "specificity_margin": None if mood is None or specificity is None else mood - specificity,
            "capability_drop_dz": capability,
            "capability_abs_dz": capability_abs,
            "capability_dropped": len(dropped) if tests else None,
            "n_capability_metrics": len(tests),
            "capability_dropped_metrics": "|".join(dropped),
            "capability_worst_dz": min((test[1] for test in tests), default=None),
            # margin tests (non-inferiority): how many capability metrics are shown to be preserved, lost, or undecided
            "capability_preserved": sum(1 for verdict in bucket["capability_verdicts"] if verdict in {"preserved", "small drop within margin"}) if bucket["capability_verdicts"] else None,
            "capability_beyond_margin": sum(1 for verdict in bucket["capability_verdicts"] if verdict == "dropped") if bucket["capability_verdicts"] else None,
            "capability_inconclusive": sum(1 for verdict in bucket["capability_verdicts"] if verdict in {"inconclusive", "no significant drop"}) if bucket["capability_verdicts"] else None,
            "n_capability_verdicts": len(bucket["capability_verdicts"]) or None,
            "mood_significant": float(np.mean(bucket["mood_significant"])) if bucket["mood_significant"] else None,
            "mood_aligned": float(np.mean(bucket["mood_aligned"])) if bucket["mood_aligned"] else None,
            "beyond_random": float(np.mean(bucket["beyond_random"])) if bucket["beyond_random"] else None,
            "n_mood_metrics": len(bucket["mood_dz"]),
        }
        profile["score"] = None if mood is None else mood - (specificity or 0.0) - (capability or 0.0)
        profiles.append(profile)
    return profiles, metric_rows


def summarize_site_sweep(configs: Iterable[str | Path], output_dir: str | Path, *, reanalyze: bool = False, plots: bool = True, replot: bool = False, error_bars: str = "ci95", alpha: float = 0.05, baseline_root: str | Path | None = None, baseline_label: str | None = None) -> dict[str, Any]:
    """Per-experiment analyses (made when missing) condensed into one cross-experiment summary.

    With ``baseline_root`` every experiment is analysed against the intact results of that directory
    (``analysis_vs_<name>/`` per experiment) instead of its own intact run.
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    reference = Path(baseline_root) if baseline_root is not None else None
    profiles: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    localization: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    baseline_info: dict[str, Any] = {}
    for config_path in configs:
        config = load_config(config_path)
        meta = experiment_meta(config)
        root = Path(meta["results_root"])
        status = ensure_analysis(config, root, reanalyze=reanalyze, plots=plots, replot=replot, error_bars=error_bars, baseline_root=reference, baseline_label=baseline_label)
        entry = {**meta, "status": status, **(localization_quality(root, config.selections()[0]["name"]) if root.is_dir() else {})}
        localization.append(entry)
        print(f"[{status:>11}] {meta['experiment']}", flush=True)
        if status != "complete":
            continue
        analysis = analysis_dir(root, reference)
        if not baseline_info and (analysis / "baseline.json").is_file():
            baseline_info = read_json(analysis / "baseline.json")
        condition_rows, key_rows = condition_profiles(root, meta, alpha=alpha, analysis=analysis)
        profiles.extend(condition_rows)
        metric_rows.extend(key_rows)
        alignment_rows.extend(alignment_rows_for(root, meta, str(config.selections()[0]["name"])))
    _write(out / "site_sweep_conditions.csv", profiles)
    _write(out / "site_sweep_metrics.csv", metric_rows)
    _write(out / "site_sweep_localization.csv", localization)
    alignment_figure = None
    if alignment_rows:  # neural alignment of the masks (amygdala-mood-align); independent of the reference and of the perturbation
        _write(out / "site_sweep_alignment.csv", alignment_rows)
        alignment_figure = plot_alignment_heatmaps(alignment_rows, out / "heatmap_alignment.png")
    if baseline_info:
        from amygdala_mood.io import write_json

        write_json(out / "baseline.json", baseline_info)
    figures = plot_site_sweep(profiles, metric_rows, out, baseline_label=baseline_info.get("label") if baseline_info.get("external") else None)
    if alignment_figure:
        figures.append(alignment_figure)
    from .ranking import rank_configs  # one row per experiment: which configuration is the best?

    ranking = rank_configs(profiles, localization, alignment_rows, out, alpha=alpha, reference_label=baseline_info.get("label") if baseline_info.get("external") else None)
    if ranking.get("figure"):
        figures.append(ranking["figure"])
    _write_markdown(out / "SITE_SWEEP.md", profiles, metric_rows, localization, figures, baseline_info=baseline_info, alignment_rows=alignment_rows)
    return {"conditions": profiles, "metrics": metric_rows, "localization": localization, "figures": figures, "baseline": baseline_info, "alignment": alignment_rows, "ranking": ranking}


# --------------------------------------------------------------------------- neural alignment across the sweep
ALIGNMENT_MORPH_METRICS = ("fear_tracking_index", "tuning_strength", "level_tracking_r", "choice_coupling")


def alignment_rows_for(root: Path, meta: dict[str, Any], selection: str) -> list[dict[str, Any]]:
    """Key alignment results of one experiment's first selection (``analysis/alignment/alignment_runs.csv``).

    The masks, and so these numbers, depend on the site, K and the seeds but not on the perturbation:
    the scale / shift / patch experiments of one K and site repeat the same row.
    """

    rows = []
    for row in _read_csv(root / "analysis" / "alignment" / "alignment_runs.csv"):
        if row.get("selection") != selection:
            continue
        keep = (row.get("kind") == "morph" and row.get("metric") in ALIGNMENT_MORPH_METRICS) or (row.get("kind") == "dataset" and row.get("metric") in {"encoding", "rsa"} and row.get("hypothesis") == "greater")
        if not keep:
            continue
        rows.append({
            "experiment": meta["experiment"], "site": meta["site"], "sweep_point": meta["sweep_point"], "topk_pct": meta["topk_pct"], "selection": selection,
            "test": row["test"], "region": row.get("region") or "", "metric": row["metric"], "label": row.get("label"),
            "mask_mean": _float(row.get("mask_mean")), "random_mean": _float(row.get("random_mean")), "delta_mean": _float(row.get("delta_mean")), "z_mean": _float(row.get("z_mean")),
            "p_median": _float(row.get("p_median")), "runs_significant": row.get("runs_significant"), "runs_tested": row.get("runs_tested"), "run_p": _float(row.get("run_p")),
        })
    return rows


def _alignment_cells(rows: list[dict[str, Any]]) -> tuple[list[tuple[str, str, str]], list[float], list[str], dict[tuple, dict[str, float | None]]]:
    """Measures, K values, sites and the mean cell values over the experiments that share a K and site."""

    measures = list(dict.fromkeys((row["test"], row["region"], row["metric"]) for row in rows))
    ks = sorted({row["topk_pct"] for row in rows if row["topk_pct"] is not None})
    sites = [site for site in SITE_ORDER if any(row["site"] == site for row in rows)] + sorted({row["site"] for row in rows} - set(SITE_ORDER))
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["test"], row["region"], row["metric"], row["topk_pct"], row["site"])].append(row)
    cells: dict[tuple, dict[str, float | None]] = {}
    for key, members in grouped.items():
        def mean(name: str) -> float | None:
            values = [member[name] for member in members if member[name] is not None]
            return float(np.mean(values)) if values else None

        cells[key] = {"delta": mean("delta_mean"), "z": mean("z_mean"), "p": mean("p_median"), "mask": mean("mask_mean"), "random": mean("random_mean")}
    return measures, ks, sites, cells


def _alignment_measure_label(measure: tuple[str, str, str], rows: list[dict[str, Any]]) -> str:
    test, region, metric = measure
    if test == "morph_tuning":
        return {"fear_tracking_index": "signed tuning to fear (mean r)", "tuning_strength": "tuning strength (mean |r|)", "level_tracking_r": "held-out axis tracks the morph level (r)", "choice_coupling": "axis follows the model's judgment (partial r)"}.get(metric, metric)
    return f"{test}: {region.replace('_minus_', ' − ')} {'encoding r' if metric == 'encoding' else 'RSA'}"


def plot_alignment_heatmaps(rows: list[dict[str, Any]], path: Path) -> Path | None:
    """One panel per alignment measure: mask minus matched random units, rows = K, columns = site (stars: median permutation p)."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    measures, ks, sites, cells = _alignment_cells(rows)
    if not measures or not ks:
        return None
    columns = min(3, len(measures))
    rows_n = int(math.ceil(len(measures) / columns))
    fig, axes = plt.subplots(rows_n, columns, figsize=(max(1.0 * len(sites), 4.5) * columns + 1.5, (0.5 * len(ks) + 1.9) * rows_n + 1.0), squeeze=False)
    for axis, measure in zip(axes.ravel(), measures):
        matrix = np.full((len(ks), len(sites)), np.nan)
        stars = np.full((len(ks), len(sites)), "", dtype=object)
        for i, k in enumerate(ks):
            for j, site in enumerate(sites):
                cell = cells.get((*measure, k, site))
                if cell and cell["delta"] is not None:
                    matrix[i, j] = cell["delta"]
                    p = cell["p"]
                    stars[i, j] = "***" if p is not None and p < 0.001 else "**" if p is not None and p < 0.01 else "*" if p is not None and p < 0.05 else ""
        limit = (1.25 * float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 1.0) or 1.0  # headroom: the largest cell is not the darkest color
        image = axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if np.isfinite(matrix[i, j]):
                    axis.text(j, i, f"{matrix[i, j]:+.2f}{stars[i, j]}", ha="center", va="center", fontsize=7, color="white" if abs(matrix[i, j]) > 0.6 * limit else "black")
        axis.set_xticks(range(len(sites)))
        axis.set_xticklabels(sites, rotation=30, ha="right", fontsize=7.5)
        axis.set_yticks(range(len(ks)))
        axis.set_yticklabels([f"K = {k:g} %" for k in ks], fontsize=7.5)
        axis.set_title(_alignment_measure_label(measure, rows), fontsize=8.5, loc="left")
        fig.colorbar(image, ax=axis, fraction=0.035, pad=0.02)
    for axis in axes.ravel()[len(measures):]:
        axis.axis("off")
    fig.suptitle("Neural alignment of the first selection's mask: mask minus matched random unit sets, mean over the seeded runs\n* p < .05, ** p < .01, *** p < .001 (median one-sided permutation p against the random sets; rows = selection size K, columns = site)", fontsize=9.5, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92 if rows_n > 1 else 0.86))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _alignment_section(rows: list[dict[str, Any]]) -> list[str]:
    measures, ks, sites, cells = _alignment_cells(rows)
    lines = ["## Neural alignment of the masks (intact model; `amygdala-mood-align`)", "",
             "Mask minus matched random unit sets (z in SDs of the random sets), mean over the seeded runs; `*` = median one-sided permutation p < .05. "
             "These numbers depend on the site and K, not on the perturbation or the reference. Details per experiment: `results/<experiment>/analysis/alignment/ALIGNMENT.md`; "
             "table: `site_sweep_alignment.csv`; figure: `heatmap_alignment.png`.", ""]
    for measure in measures:
        lines += [f"**{_alignment_measure_label(measure, rows)}**", "", "| K % | " + " | ".join(sites) + " |", "|---:|" + "---:|" * len(sites)]
        for k in ks:
            texts = []
            for site in sites:
                cell = cells.get((*measure, k, site))
                texts.append("NA" if not cell or cell["delta"] is None else f"{cell['delta']:+.3f}" + (f" (z {cell['z']:+.1f})" if cell["z"] is not None else "") + ("*" if cell["p"] is not None and cell["p"] < 0.05 else ""))
            lines.append(f"| {k:g} | " + " | ".join(texts) + " |")
        lines.append("")
    return lines


# --------------------------------------------------------------------------- figures
SITE_ORDER = ["neuron", "gate", "act", "up", "mlp_in", "mlp_out", "attn_out", "residual"]


def _condition_label(row: dict[str, Any]) -> str:
    k = row.get("topk_pct")
    lam = row.get("lambda")
    return f"K={k:g}% {row.get('selection')} {row.get('mode')}" + (f" λ={lam:g}" if lam is not None else "")


def _heatmap(matrix: np.ndarray, row_labels: list[str], col_labels: list[str], title: str, path: Path, *, cmap: str, vmin: float | None, vmax: float | None, fmt: str = "{:+.2f}", stars: np.ndarray | None = None) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, axis = plt.subplots(figsize=(1.1 * len(col_labels) + 4.5, 0.32 * len(row_labels) + 2.2))
    image = axis.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            if np.isfinite(matrix[i, j]):
                text = fmt.format(matrix[i, j]) + (stars[i, j] if stars is not None else "")
                limit = max(abs(vmin or 0), abs(vmax or 0)) or 1.0
                axis.text(j, i, text, ha="center", va="center", fontsize=6.5, color="white" if abs(matrix[i, j]) > 0.6 * limit else "black")
    axis.set_xticks(range(len(col_labels)))
    axis.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=8)
    axis.set_yticks(range(len(row_labels)))
    axis.set_yticklabels(row_labels, fontsize=7)
    axis.set_title(title, fontsize=10)
    fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_site_sweep(profiles: list[dict[str, Any]], metric_rows: list[dict[str, Any]], out: Path, *, baseline_label: str | None = None) -> list[Path]:
    """Heat-maps over sweep point x condition (rows) and site (columns); ``baseline_label`` names a non-default reference in the titles."""

    if not profiles:
        return []
    versus = f" (versus {baseline_label})" if baseline_label else ""
    sites = [site for site in SITE_ORDER if any(row["site"] == site for row in profiles)] + sorted({row["site"] for row in profiles} - set(SITE_ORDER))
    conditions = sorted({(row["sweep_point"], row["condition"]) for row in profiles}, key=lambda item: (item[0], item[1]))
    labels = [f"{point}: {_condition_label(next(row for row in profiles if row['sweep_point'] == point and row['condition'] == condition))}" for point, condition in conditions]
    written: list[Path] = []
    quantities = [
        ("mood_effect", "Negative-mood / bias effect (mean hypothesis-aligned dz, clipped ±3)", "RdBu_r", -2.0, 2.0),
        ("specificity_margin", "Specificity margin: mood effect − anxiety/anhedonia effect", "RdBu_r", -2.0, 2.0),
        ("capability_drop_dz", "Capability drop (mean standardized decrease over MMLU, MMMU, ASDiv, knowledge, face controls; increases count 0)", "Reds", 0.0, 2.0),
        ("beyond_random", "Fraction of mood / bias metrics beyond the matched random masks (run-level p < .05, aligned)", "Greens", 0.0, 1.0),
        ("mood_significant", "Fraction of mood / bias metrics with a significant aligned change (run-level p < .05)", "Greens", 0.0, 1.0),
        ("score", "Score = mood effect − specificity effect − capability drop", "RdBu_r", -3.0, 3.0),
    ]
    lookup = {(row["sweep_point"], row["condition"], row["site"]): row for row in profiles}
    for key, title, cmap, vmin, vmax in quantities:
        matrix = np.full((len(conditions), len(sites)), np.nan)
        for i, (point, condition) in enumerate(conditions):
            for j, site in enumerate(sites):
                row = lookup.get((point, condition, site))
                if row and row.get(key) is not None:
                    matrix[i, j] = float(row[key])
        path = _heatmap(matrix, labels, sites, title + versus, out / f"heatmap_{key}.png", cmap=cmap, vmin=vmin, vmax=vmax, fmt="{:+.2f}" if vmin is not None and vmin < 0 else "{:.2f}")
        if path:
            written.append(path)
    # key metrics: one heat-map per metric (run-level mean change, stars = run-level p)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return written
    metrics = [label for _b, _m, label in KEY_METRICS if any(row["metric"] == label for row in metric_rows)]
    if metrics:
        columns = 3
        rows_n = int(math.ceil(len(metrics) / columns))
        fig, axes = plt.subplots(rows_n, columns, figsize=(1.0 * len(sites) * columns + 6, 0.3 * len(conditions) * rows_n + 2.5 * rows_n), squeeze=False)
        for index, (axis, metric) in enumerate(zip(axes.ravel(), metrics)):
            matrix = np.full((len(conditions), len(sites)), np.nan)
            stars = np.full((len(conditions), len(sites)), "", dtype=object)
            for row in metric_rows:
                if row["metric"] != metric or (row["sweep_point"], row["condition"]) not in conditions or row["site"] not in sites:
                    continue
                i, j = conditions.index((row["sweep_point"], row["condition"])), sites.index(row["site"])
                if row.get("mean_delta") is not None:
                    matrix[i, j] = float(row["mean_delta"])
                    p = row.get("q") if row.get("q") is not None else row.get("p")  # Benjamini-Hochberg q when the analysis wrote one
                    stars[i, j] = "***" if p is not None and p < 0.001 else "**" if p is not None and p < 0.01 else "*" if p is not None and p < 0.05 else ""
            limit = float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 1.0
            image = axis.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    if np.isfinite(matrix[i, j]):
                        axis.text(j, i, f"{matrix[i, j]:+.2g}{stars[i, j]}", ha="center", va="center", fontsize=5.5, color="white" if abs(matrix[i, j]) > 0.6 * limit else "black")
            axis.set_xticks(range(len(sites)))
            axis.set_xticklabels(sites, rotation=30, ha="right", fontsize=7)
            axis.set_yticks(range(len(conditions)))
            axis.set_yticklabels(labels if index % columns == 0 else [""] * len(conditions), fontsize=5.5)
            axis.set_title(metric, fontsize=9)
            fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
        for axis in axes.ravel()[len(metrics):]:
            axis.axis("off")
        fig.suptitle(f"Key measures: mean change from {baseline_label or 'intact'} over the seeded runs, per sweep point (rows) and perturbation site (columns)\n* q < .05, ** q < .01, *** q < .001 (run-level test after Benjamini-Hochberg correction within the condition, one-sided in the hypothesised direction; MMLU / MMMU / ASDiv: one-sided for a decrease, stars = significant drop; reward controls two-sided)", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.965))
        path = out / "heatmap_key_metrics.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


# --------------------------------------------------------------------------- writers
def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _write_markdown(path: Path, profiles: list[dict[str, Any]], metric_rows: list[dict[str, Any]], localization: list[dict[str, Any]], figures: list[Path], *, baseline_info: dict[str, Any] | None = None, alignment_rows: list[dict[str, Any]] | None = None) -> None:
    info = baseline_info or {}
    lines = ["# Site sweep summary" + (f" — versus {info['label']}" if info.get("external") else ""), ""]
    if info.get("external"):
        lines += [f"Reference for every delta, dz and test: **{info['label']}**, the intact (unperturbed) results of `{info['root']}`"
                  + ("" if info.get("same_system_prompt", True) else f" (system prompt {info.get('system_prompt')!r}; the perturbed conditions ran under {info.get('perturbed_system_prompt')!r}, so each effect mixes the prompt change with the perturbation)")
                  + ". The per-experiment tables and figures of this analysis are in each `results/<experiment>/analysis_vs_" + Path(str(info["root"])).name + "/`.", ""]
    lines += ["**Which configuration is the best? See `BEST_CONFIGS.md`** (one row per experiment, explicit pass / fail criteria, `config_ranking.csv`, `config_ranking.png`).", "",
              "Every row below is one localized condition of one experiment (sweep point x site), summarised over its seeded runs. "
             "mood_effect = mean hypothesis-aligned Cohen's dz over the negative-bias and negative-mood metrics (clipped to ±3); "
             "specificity = the same over anxiety / anhedonia metrics; capability drop = mean standardized decrease over the capability controls (max(0, −dz) per metric: an increase counts as 0, only a loss counts); "
             "beyond random = fraction of mood / bias metrics whose run-level localized-minus-random test is significant in the hypothesised direction; "
             "score = mood − specificity − capability drop (a ranking aid, not a statistic). Capability tests are one-sided for a decrease (stars in the key-metric heat-map = a significant drop). Figures: " + ", ".join(f"`{p.name}`" for p in figures) + ".", ""]
    statuses = defaultdict(int)
    for entry in localization:
        statuses[entry["status"]] += 1
    lines += ["## Completeness", "", ", ".join(f"{count} {status}" for status, count in sorted(statuses.items())), ""]
    incomplete = [entry["experiment"] for entry in localization if entry["status"] != "complete"]
    if incomplete:
        lines += ["Not complete: " + ", ".join(incomplete), ""]
    ranked = sorted((row for row in profiles if row.get("score") is not None and row.get("selection") == "amygdala"), key=lambda row: -row["score"])
    lines += ["## Ranking of the amygdala-mask conditions (best first)", "", "| rank | experiment | condition | site | K % | mode | λ | units | mood effect | specificity | margin | capability drop | beyond random | mood sig. | score |", "|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rank, row in enumerate(ranked[:40], 1):
        lines.append(f"| {rank} | {row['experiment']} | {row['condition']} | {row['site']} | {_fmt(row['topk_pct'], 2)} | {row['mode']} | {_fmt(row['lambda'], 1)} | {_fmt(row.get('num_units'), 0)} | {_fmt(row['mood_effect'])} | {_fmt(row['specificity_effect'])} | {_fmt(row['specificity_margin'])} | {_fmt(row['capability_drop_dz'])} | {_fmt(row['beyond_random'])} | {_fmt(row['mood_significant'])} | {_fmt(row['score'])} |")
    lines.append("")
    lines += ["## Best condition per site", "", "| site | experiment | condition | mood effect | margin | capability drop | beyond random | score |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for site in SITE_ORDER + sorted({row["site"] for row in profiles} - set(SITE_ORDER)):
        best = max((row for row in ranked if row["site"] == site), key=lambda row: row["score"], default=None)
        if best:
            lines.append(f"| {site} | {best['experiment']} | {best['condition']} | {_fmt(best['mood_effect'])} | {_fmt(best['specificity_margin'])} | {_fmt(best['capability_drop_dz'])} | {_fmt(best['beyond_random'])} | {_fmt(best['score'])} |")
    lines.append("")
    set_keys = sorted({key.split(":", 1)[1] for entry in localization for key in entry if key.startswith("heldout_d:")})
    lines += ["## Localization quality per experiment (median units over runs; held-out Cohen's d of the selected units, mean over runs; fraction of runs beating the random masks)", "", "| experiment | site | K % | units | " + " | ".join(f"d {name}" for name in set_keys) + " |", "|---|---|---:|---:|" + "---:|" * len(set_keys)]
    for entry in localization:
        cells = [f"{_fmt(entry.get(f'heldout_d:{name}'))}" + (f" ({_fmt(entry.get(f'beats_random:{name}'), 1)} > rand)" if entry.get(f"beats_random:{name}") is not None else "") for name in set_keys]
        lines.append(f"| {entry['experiment']} | {entry['site']} | {_fmt(entry.get('topk_pct'), 2)} | {_fmt(entry.get('num_units'), 0)} | " + " | ".join(cells) + " |")
    lines.append("")
    if alignment_rows:
        lines += _alignment_section(alignment_rows)
    lines += ["## How to read it", "",
              "An amygdala-like site should give a positive mood effect that grows with lambda, a positive specificity margin, a capability drop near zero, "
              "a high beyond-random fraction, and the same ordering across the sweep points of that site. The random-mask comparison is the decisive one: a large "
              "mood effect with beyond-random near 0 means any units of that size move the scales (a generic disruption), not the selected ones. "
              "Per-experiment details, bar plots with human reference values and the transcripts are in each `results/<experiment>/analysis/`.", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- two references side by side
PROFILE_QUANTITIES = [
    ("mood_effect", "Negative-mood / bias effect (mean aligned dz)"),
    ("specificity_margin", "Specificity margin (mood − anxiety/anhedonia)"),
    ("capability_drop_dz", "Capability drop (mean standardized decrease)"),
    ("beyond_random", "Beyond matched random masks (fraction)"),
    ("score", "Score = mood − specificity − capability drop"),
]


def _rank_correlation(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def compare_references(summaries: list[tuple[str, str | Path]], output_dir: str | Path) -> dict[str, Any]:
    """Put two (or more) site-sweep summaries made against different references side by side.

    ``summaries`` = [(label, folder with site_sweep_conditions.csv / site_sweep_metrics.csv), ...], e.g.
    [("intact", "results/site_sweep"), ("healthy prompt", "results/site_sweep_vs_baseline_healthy_prompt")].
    Writes ``conditions_side_by_side.csv`` (every profile number under each reference), ``metrics_side_by_side.csv``
    (every key metric: mean change and p under each reference), ``REFERENCES_SIDE_BY_SIDE.md`` and the figure
    ``references_side_by_side.png`` (one panel per profile number: reference A on x, reference B on y, one point per
    condition coloured by site; a point on the diagonal means the same effect whichever reference is used).
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = [label for label, _ in summaries]
    conditions: dict[tuple[str, str], dict[str, Any]] = {}
    metrics: dict[tuple[str, str, str], dict[str, Any]] = {}
    for label, folder in summaries:
        folder = Path(folder)
        for row in _read_csv(folder / "site_sweep_conditions.csv"):
            key = (row["experiment"], row["condition"])
            entry = conditions.setdefault(key, {"experiment": row["experiment"], "condition": row["condition"], "site": row.get("site"), "sweep_point": row.get("sweep_point"), "topk_pct": _float(row.get("topk_pct")), "selection": row.get("selection"), "mode": row.get("mode"), "lambda": _float(row.get("lambda")), "num_units": _float(row.get("num_units"))})
            for quantity, _title in PROFILE_QUANTITIES:
                entry[f"{quantity} [{label}]"] = _float(row.get(quantity))
            entry[f"mood_significant [{label}]"] = _float(row.get("mood_significant"))
        for row in _read_csv(folder / "site_sweep_metrics.csv"):
            key = (row["experiment"], row["condition"], row["metric"])
            entry = metrics.setdefault(key, {"experiment": row["experiment"], "condition": row["condition"], "site": row.get("site"), "sweep_point": row.get("sweep_point"), "metric": row["metric"], "benchmark": row.get("benchmark"), "metric_id": row.get("metric_id"), "goal": row.get("goal")})
            entry[f"mean_delta [{label}]"] = _float(row.get("mean_delta"))
            entry[f"p [{label}]"] = _float(row.get("p"))
            entry[f"mean_dz [{label}]"] = _float(row.get("mean_dz"))
    condition_rows = [conditions[key] for key in sorted(conditions)]
    metric_rows = [metrics[key] for key in sorted(metrics)]
    for row in condition_rows:
        if len(labels) >= 2:
            a, b = row.get(f"score [{labels[0]}]"), row.get(f"score [{labels[1]}]")
            row["score_difference"] = None if a is None or b is None else b - a
    _write(out / "conditions_side_by_side.csv", condition_rows)
    _write(out / "metrics_side_by_side.csv", metric_rows)
    agreement: dict[str, float | None] = {}
    figure = None
    if len(labels) >= 2:
        first, second = labels[0], labels[1]
        amygdala = [row for row in condition_rows if row.get("selection") == "amygdala"]
        for quantity, _title in PROFILE_QUANTITIES:
            pairs = [(row[f"{quantity} [{first}]"], row[f"{quantity} [{second}]"]) for row in amygdala if row.get(f"{quantity} [{first}]") is not None and row.get(f"{quantity} [{second}]") is not None]
            agreement[quantity] = _rank_correlation([a for a, _ in pairs], [b for _, b in pairs])
        figure = _plot_side_by_side(amygdala, first, second, out / "references_side_by_side.png")
    _write_side_by_side_markdown(out / "REFERENCES_SIDE_BY_SIDE.md", condition_rows, metric_rows, labels, agreement, figure)
    return {"conditions": condition_rows, "metrics": metric_rows, "agreement": agreement, "figure": figure}


def _plot_side_by_side(rows: list[dict[str, Any]], first: str, second: str, path: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    if not rows:
        return None
    sites = [site for site in SITE_ORDER if any(row.get("site") == site for row in rows)] + sorted({str(row.get("site")) for row in rows} - set(SITE_ORDER))
    colors = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, len(PROFILE_QUANTITIES), figsize=(3.6 * len(PROFILE_QUANTITIES), 4.2))
    for axis, (quantity, title) in zip(axes, PROFILE_QUANTITIES):
        values = []
        for index, site in enumerate(sites):
            points = [(row[f"{quantity} [{first}]"], row[f"{quantity} [{second}]"]) for row in rows if row.get("site") == site and row.get(f"{quantity} [{first}]") is not None and row.get(f"{quantity} [{second}]") is not None]
            if points:
                axis.scatter([a for a, _ in points], [b for _, b in points], s=16, color=colors(index % 10), label=site, alpha=0.85, edgecolor="white", linewidth=0.4)
                values.extend(points)
        if values:
            low = min(min(a, b) for a, b in values)
            high = max(max(a, b) for a, b in values)
            pad = 0.05 * (high - low if high > low else 1.0)
            axis.plot([low - pad, high + pad], [low - pad, high + pad], color="#999999", linewidth=0.8, linestyle="--", zorder=0)
            axis.set_xlim(low - pad, high + pad)
            axis.set_ylim(low - pad, high + pad)
            rho = _rank_correlation([a for a, _ in values], [b for _, b in values])
            axis.set_title(f"{title}\nrank correlation ρ = {rho:.2f}" if rho is not None else title, fontsize=8)
        else:
            axis.set_title(title, fontsize=8)
        axis.set_xlabel(f"versus {first}", fontsize=8)
        axis.set_ylabel(f"versus {second}", fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(color="#e5e5e5", linewidth=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(8, max(1, len(labels))), fontsize=7, frameon=False, title="perturbation site", title_fontsize=7)
    fig.suptitle(f"Amygdala-mask conditions: the same profile numbers computed against two references ({first} on x, {second} on y); points on the dashed diagonal agree", fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _write_side_by_side_markdown(path: Path, condition_rows: list[dict[str, Any]], metric_rows: list[dict[str, Any]], labels: list[str], agreement: dict[str, float | None], figure: Path | None) -> None:
    lines = ["# The sweep against two references: " + " versus ".join(labels), "",
             "Every localized condition of every experiment, with the same profile numbers computed against each reference "
             "(columns `[reference]`). Reference 1 is normally the experiment's own intact run (perturbation effect alone); "
             "reference 2 the intact model under another system prompt (then an effect = prompt change + perturbation, see "
             "`scripts/compare_baselines.py` for the prompt change alone). Tables: `conditions_side_by_side.csv`, `metrics_side_by_side.csv`"
             + (f"; figure: `{figure.name}`." if figure else "."), ""]
    if agreement:
        lines += ["## Do the two references rank the conditions the same way? (Spearman rank correlation over the amygdala-mask conditions)", "", "| quantity | ρ |", "|---|---:|"]
        for quantity, title in PROFILE_QUANTITIES:
            lines.append(f"| {title} | {_fmt(agreement.get(quantity))} |")
        lines.append("")
    amygdala = [row for row in condition_rows if row.get("selection") == "amygdala"]
    for label in labels:
        key = f"score [{label}]"
        ranked = sorted((row for row in amygdala if row.get(key) is not None), key=lambda row: -row[key])
        lines += [f"## Ranking versus {label} (best first, top 25)", "", "| rank | experiment | condition | site | " + " | ".join(f"{q} [{lab}]" for q, _ in PROFILE_QUANTITIES for lab in labels) + " |", "|---:|---|---|---|" + "---:|" * (len(PROFILE_QUANTITIES) * len(labels))]
        for rank, row in enumerate(ranked[:25], 1):
            lines.append(f"| {rank} | {row['experiment']} | {row['condition']} | {row.get('site')} | " + " | ".join(_fmt(row.get(f"{q} [{lab}]")) for q, _ in PROFILE_QUANTITIES for lab in labels) + " |")
        lines.append("")
    if metric_rows and len(labels) >= 2:
        first, second = labels[0], labels[1]
        lines += [f"## Key measures: mean change and p under each reference (amygdala masks; first 60 rows of `metrics_side_by_side.csv`)", "", f"| experiment | condition | measure | Δ vs {first} | p | Δ vs {second} | p |", "|---|---|---|---:|---:|---:|---:|"]
        shown = 0
        for row in metric_rows:
            if "amygdala" not in str(row.get("condition")) or "_random" in str(row.get("condition")):
                continue
            lines.append(f"| {row['experiment']} | {row['condition']} | {row['metric']} | {_fmt(row.get(f'mean_delta [{first}]'), 3)} | {_fmt(row.get(f'p [{first}]'), 4)} | {_fmt(row.get(f'mean_delta [{second}]'), 3)} | {_fmt(row.get(f'p [{second}]'), 4)} |")
            shown += 1
            if shown >= 60:
                break
        lines.append("")
    lines += ["## How to read it", "",
              "Reference 1 (own intact run) answers: does switching the selected units on change the model? Reference 2 (healthy-prompt run) answers: "
              "how far is the perturbed model from a model told that it is healthy — the prompt change and the perturbation together. If a condition "
              "scores high under both and the two rankings agree (ρ near 1), the result does not depend on the choice of reference; a condition that "
              "scores high only under reference 2 is mostly a prompt effect (check `BASELINE_COMPARISON.md`).", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
