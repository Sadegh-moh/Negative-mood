"""Which configuration is the best? One row per experiment, judged on explicit criteria.

The sweep summary has one row per *condition*; a configuration (site x K x perturbation mode) has
several. Here every experiment is represented by its best **amplification** condition of the target
selection (``scale`` with lambda > 1, ``shift`` with lambda > 0, ``patch_negative``): these are the
conditions that should produce the negative-mood profile; ablations (``scale 0``, ``patch``) and the
mirror selection are used as checks, not as candidates.

A candidate is "amygdala-like" when it passes every applicable criterion:

E  effect            mean hypothesis-aligned dz over the negative-bias / negative-mood metrics
R  beyond random     fraction of those metrics where the mask beats its matched random masks (run level)
S  specific          mood effect larger than the anxiety / anhedonia effect
C  capability kept   no capability metric with a consistent, non-negligible decrease
L  localization      the mask's negative-versus-neutral effect holds on held-out stimuli
A  aligned           the units track the amount of fear more than random units (alignment stage, when run)
H  reference-robust  the mood effect is also positive against the healthy-prompt model (when analysed)

Criteria without data are skipped (and listed as not applicable). Configurations are ordered by
the number of failed criteria, then by ``rank_score``: the mean percentile rank, among all
amplification conditions of the sweep, of the mood effect, the beyond-random fraction, the
specificity margin and (reversed) the capability drop - a scale-free composite, no weights to tune
(capability drops below 0.1 dz count as equal, so harmless conditions are not reordered by noise).
The Pareto front marks configurations that no other configuration beats on all four at once.

Outputs in the sweep folder: ``BEST_CONFIGS.md`` (the answer first), ``config_ranking.csv`` (every
configuration with every number) and ``config_ranking.png``.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

SITE_ORDER = ["neuron", "gate", "act", "up", "mlp_in", "mlp_out", "attn_out", "residual"]
CRITERION_ORDER = ("E", "R", "S", "C", "L", "A", "H")
NUMERIC = (
    "topk_pct", "lambda", "num_units", "num_runs", "mood_effect", "specificity_effect", "specificity_margin", "capability_drop_dz", "capability_abs_dz", "capability_dropped",
    "n_capability_metrics", "capability_worst_dz", "capability_preserved", "capability_beyond_margin", "capability_inconclusive", "n_capability_verdicts", "mood_significant", "mood_aligned", "beyond_random", "n_mood_metrics", "score",
)


@dataclass
class Criteria:
    """Thresholds of the pass / fail criteria (every one can be changed on the command line of scripts/rank_configs.py)."""

    min_mood_effect: float = 0.1  # E: mean aligned dz of at least a tenth of an item SD
    min_beyond_random: float = 0.25  # R: at least a quarter of the mood / bias metrics beat the matched random masks
    min_specificity_margin: float = 0.0  # S: mood effect minus anxiety / anhedonia effect above this
    max_capability_dropped: int = 0  # C: capability metrics with a consistent, non-negligible decrease
    max_capability_drop_dz: float = 0.2  # C when the per-metric count is unavailable (older summaries): mean standardized decrease
    min_heldout_beats_random: float = 0.5  # L: fraction of runs / held-out sets where the mask beats its random masks
    alpha: float = 0.05  # A: median permutation p of the alignment test

    def describe(self) -> dict[str, str]:
        return {
            "E": f"mood effect ≥ {self.min_mood_effect:g} (mean hypothesis-aligned dz over the negative-bias and negative-mood metrics)",
            "R": f"beyond random ≥ {self.min_beyond_random:g} (fraction of those metrics where mask − matched random masks is significant over runs after Benjamini-Hochberg correction, in the expected direction)",
            "S": f"specificity margin > {self.min_specificity_margin:g} (mood effect minus the effect on the anxiety / anhedonia measures)",
            "C": f"at most {self.max_capability_dropped} capability metric(s) dropped (consistent over runs after BH correction and item-level dz below −0.1; MMLU, MMMU, ASDiv, knowledge, face controls, step-by-step readouts)",
            "L": f"localization generalises (held-out negative-versus-neutral d > 0 and above the random masks in ≥ {self.min_heldout_beats_random:g} of the runs and sets)",
            "A": f"aligned (alignment stage: the units' signed tuning to fear exceeds matched random units, median permutation p < {self.alpha:g})",
            "H": "reference-robust (the mood effect is also > 0 against the healthy-prompt model)",
        }


# --------------------------------------------------------------------------- helpers
def _number(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _typed(row: dict[str, Any]) -> dict[str, Any]:
    """A profile row with numeric fields as floats (rows may come from memory or from a CSV file)."""

    output = dict(row)
    for key in NUMERIC:
        if key in output:
            output[key] = _number(output[key])
    return output


def read_csv(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def direction(mode: str | None, lam: float | None) -> int:
    """+1 for a perturbation that amplifies the selected units, -1 for one that removes their signal, 0 otherwise."""

    mode = str(mode or "")
    if mode == "scale":
        return 0 if lam is None or lam == 1 else (1 if lam > 1 else -1)
    if mode == "shift":
        return 0 if not lam else (1 if lam > 0 else -1)
    if mode == "patch_negative":
        return 1
    if mode in {"patch", "patch_positive"}:
        return -1
    return 0


def _percentile_ranks(values: list[float | None], *, higher_is_better: bool = True) -> list[float | None]:
    finite = [value for value in values if value is not None]
    if not finite:
        return [None] * len(values)
    ordered = np.sort(np.asarray(finite, dtype=float))
    output: list[float | None] = []
    for value in values:
        if value is None:
            output.append(None)
            continue
        below = float(np.searchsorted(ordered, value, side="left"))
        equal = float(np.searchsorted(ordered, value, side="right")) - below
        rank = (below + 0.5 * equal) / ordered.size  # mid-rank in (0, 1)
        output.append(rank if higher_is_better else 1.0 - rank)
    return output


def _pareto(points: list[tuple[float, ...]]) -> list[bool]:
    """True for points no other point matches or beats on every objective (all objectives: higher is better)."""

    flags = []
    for index, point in enumerate(points):
        dominated = any(other != point and all(o >= p for o, p in zip(other, point)) and any(o > p for o, p in zip(other, point)) for position, other in enumerate(points) if position != index)
        flags.append(not dominated)
    return flags


# --------------------------------------------------------------------------- per-experiment information
def _localization_info(localization: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output = {}
    for entry in localization:
        beats = [_number(value) for key, value in entry.items() if str(key).startswith("beats_random:")]
        beats = [value for value in beats if value is not None]
        output[str(entry.get("experiment"))] = {"status": str(entry.get("status", "")), "heldout_d": _number(entry.get("heldout_d_mean")), "heldout_beats_random": float(np.mean(beats)) if beats else None}
    return output


def _alignment_info(alignment_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in alignment_rows:
        if row.get("test") != "morph_tuning":
            continue
        experiment = str(row.get("experiment"))
        if row.get("metric") == "fear_tracking_index":
            output[experiment].update({"align_delta": _number(row.get("delta_mean")), "align_z": _number(row.get("z_mean")), "align_p": _number(row.get("p_median"))})
        elif row.get("metric") == "choice_coupling":
            output[experiment].update({"align_choice_delta": _number(row.get("delta_mean")), "align_choice_p": _number(row.get("p_median"))})
    return dict(output)


def evaluate(row: dict[str, Any], criteria: Criteria, *, localization: dict[str, Any] | None, alignment: dict[str, Any] | None, versus: dict[str, Any] | None) -> dict[str, bool | None]:
    """Pass (True), fail (False) or not applicable (None) for every criterion."""

    mood, beyond, margin = row.get("mood_effect"), row.get("beyond_random"), row.get("specificity_margin")
    dropped, drop_dz = row.get("capability_dropped"), row.get("capability_drop_dz")
    gates: dict[str, bool | None] = {
        "E": bool(mood is not None and mood >= criteria.min_mood_effect),
        "R": None if beyond is None else bool(beyond >= criteria.min_beyond_random),
        "S": None if margin is None else bool(margin > criteria.min_specificity_margin),
        "C": bool(dropped <= criteria.max_capability_dropped) if dropped is not None else (None if drop_dz is None else bool(drop_dz <= criteria.max_capability_drop_dz)),
        "L": None,
        "A": None,
        "H": None,
    }
    if localization and localization.get("heldout_d") is not None:
        beats = localization.get("heldout_beats_random")
        gates["L"] = bool(localization["heldout_d"] > 0 and (beats is None or beats >= criteria.min_heldout_beats_random))
    if alignment and alignment.get("align_delta") is not None:
        gates["A"] = bool(alignment["align_delta"] > 0 and alignment.get("align_p") is not None and alignment["align_p"] < criteria.alpha)
    if versus is not None:
        gates["H"] = bool(versus.get("mood_effect") is not None and versus["mood_effect"] > 0)
    return gates


# --------------------------------------------------------------------------- the ranking
ORDER_KEYS = ("rank_score", "mood_effect", "beyond_random", "specificity_margin")
NEGLIGIBLE_CAPABILITY_DROP = 0.1  # mean standardized decrease (dz) below which conditions are not told apart on capability


def build_ranking(profiles: list[dict[str, Any]], localization: list[dict[str, Any]], alignment_rows: list[dict[str, Any]], *, criteria: Criteria | None = None, versus_profiles: list[dict[str, Any]] | None = None, selection: str | None = None, order_by: str = "rank_score") -> dict[str, Any]:
    """One row per experiment (its best amplification condition), ordered best first.

    ``order_by`` is the quantity that orders configurations with the same number of failed criteria
    (default: the composite ``rank_score``; or one of mood_effect, beyond_random, specificity_margin).
    """

    if order_by not in ORDER_KEYS:
        raise ValueError(f"order_by must be one of {ORDER_KEYS}")
    criteria = criteria or Criteria()
    rows = [_typed(row) for row in profiles]
    localization_info = _localization_info(localization)
    alignment_info = _alignment_info(alignment_rows)
    versus_lookup = None if versus_profiles is None else {(str(row.get("experiment")), str(row.get("condition"))): _typed(row) for row in versus_profiles}
    by_experiment: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_experiment[str(row["experiment"])].append(row)

    def target_of(members: list[dict[str, Any]]) -> str:
        declared = members[0].get("target_selection")
        if declared:
            return str(declared)
        names = [str(member.get("selection")) for member in members]
        return selection or ("amygdala" if "amygdala" in names else names[0])

    candidates: list[dict[str, Any]] = []
    for experiment, members in by_experiment.items():
        target = selection or target_of(members)
        for row in members:
            if str(row.get("selection")) != target or direction(row.get("mode"), row.get("lambda")) != 1:
                continue
            versus = None if versus_lookup is None else versus_lookup.get((experiment, str(row["condition"])))  # None: not analysed against the other reference
            gates = evaluate(row, criteria, localization=localization_info.get(experiment), alignment=alignment_info.get(experiment), versus=versus)
            candidates.append({**row, "gates": gates, "target": target, "mood_effect_versus": versus.get("mood_effect") if versus else None, "beyond_random_versus": versus.get("beyond_random") if versus else None})
    # scale-free composite over all amplification candidates
    ranks = [
        _percentile_ranks([row.get("mood_effect") for row in candidates]),
        _percentile_ranks([row.get("beyond_random") for row in candidates]),
        _percentile_ranks([row.get("specificity_margin") for row in candidates]),
        # capability: only a real loss costs rank; decreases below the negligible level are all equally good (ties),
        # otherwise a difference of 0.02 dz between two harmless conditions would reorder them
        _percentile_ranks([None if row.get("capability_drop_dz") is None else (0.0 if row["capability_drop_dz"] <= NEGLIGIBLE_CAPABILITY_DROP else row["capability_drop_dz"]) for row in candidates], higher_is_better=False),
    ]
    for index, row in enumerate(candidates):
        available = [rank[index] for rank in ranks if rank[index] is not None]
        row["rank_score"] = float(np.mean(available)) if available else 0.0
        row["failed"] = [code for code in CRITERION_ORDER if row["gates"][code] is False]
        row["passed"] = [code for code in CRITERION_ORDER if row["gates"][code] is True]
        row["not_applicable"] = [code for code in CRITERION_ORDER if row["gates"][code] is None]

    def order(row: dict[str, Any]) -> tuple:
        value = row.get(order_by)
        return (len(row["failed"]), -(value if value is not None else -math.inf), str(row["experiment"]), str(row["condition"]))

    ranking: list[dict[str, Any]] = []
    for experiment, members in by_experiment.items():
        own = sorted((row for row in candidates if str(row["experiment"]) == experiment), key=order)
        if not own:
            continue
        best = own[0]
        target = best["target"]
        same_mode = sorted((row for row in own if row.get("mode") == best.get("mode") and row.get("lambda") is not None and row.get("mood_effect") is not None), key=lambda row: row["lambda"])
        dose = None if len(same_mode) < 2 else bool(all(later["mood_effect"] > earlier["mood_effect"] for earlier, later in zip(same_mode, same_mode[1:])))
        ablations = [row["mood_effect"] for row in members if str(row.get("selection")) == target and direction(row.get("mode"), row.get("lambda")) == -1 and row.get("mood_effect") is not None]
        mirrors = [row["mood_effect"] for row in members if str(row.get("selection")) != target and direction(row.get("mode"), row.get("lambda")) == 1 and row.get("mood_effect") is not None]
        info_l, info_a = localization_info.get(experiment, {}), alignment_info.get(experiment, {})
        ranking.append({
            "experiment": experiment, "site": best.get("site"), "topk_pct": best.get("topk_pct"), "mode": best.get("mode"), "condition": best.get("condition"), "lambda": best.get("lambda"), "num_units": best.get("num_units"),
            "passes_all": not best["failed"], "criteria_passed": " ".join(best["passed"]), "criteria_failed": " ".join(best["failed"]), "criteria_not_applicable": " ".join(best["not_applicable"]),
            "n_failed": len(best["failed"]), "rank_score": best["rank_score"],
            "mood_effect": best.get("mood_effect"), "mood_significant": best.get("mood_significant"), "mood_aligned": best.get("mood_aligned"), "beyond_random": best.get("beyond_random"),
            "specificity_margin": best.get("specificity_margin"), "capability_dropped": best.get("capability_dropped"), "capability_dropped_metrics": best.get("capability_dropped_metrics") or "",
            "capability_drop_dz": best.get("capability_drop_dz"), "capability_worst_dz": best.get("capability_worst_dz"),
            "n_capability_metrics": best.get("n_capability_metrics"), "capability_preserved": best.get("capability_preserved"), "capability_beyond_margin": best.get("capability_beyond_margin"), "capability_inconclusive": best.get("capability_inconclusive"), "n_capability_verdicts": best.get("n_capability_verdicts"),
            "heldout_d": info_l.get("heldout_d"), "heldout_beats_random": info_l.get("heldout_beats_random"),
            "align_delta": info_a.get("align_delta"), "align_z": info_a.get("align_z"), "align_p": info_a.get("align_p"), "align_choice_delta": info_a.get("align_choice_delta"), "align_choice_p": info_a.get("align_choice_p"),
            "mood_effect_versus": best.get("mood_effect_versus"), "beyond_random_versus": best.get("beyond_random_versus"),
            "dose_monotonic": dose, "ablation_effect": float(np.mean(ablations)) if ablations else None, "mirror_effect": float(np.max(mirrors)) if mirrors else None,
            "n_amplification_conditions": len(own), "num_runs": best.get("num_runs"), "results_root": best.get("results_root"),
        })
    ranking.sort(key=lambda row: (row["n_failed"], -(row[order_by] if row.get(order_by) is not None else -math.inf), str(row["experiment"])))

    def objective(value: float | None, sign: float = 1.0) -> float:
        return -math.inf if value is None else sign * value

    flags = _pareto([(objective(row["mood_effect"]), objective(row["beyond_random"]), objective(row["specificity_margin"]), objective(row["capability_drop_dz"], -1.0)) for row in ranking])
    for position, (row, flag) in enumerate(zip(ranking, flags), 1):
        row["rank"] = position
        row["pareto"] = bool(flag)
    ranked = {row["experiment"] for row in ranking}
    unranked = [{"experiment": name, "reason": info["status"] if info["status"] != "complete" else "no amplification condition of the target selection"} for name, info in localization_info.items() if name not in ranked]
    return {"ranking": ranking, "unranked": unranked, "criteria": criteria, "n_candidates": len(candidates), "order_by": order_by}


def factor_summary(ranking: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Mean criteria per level of one factor (site, K or mode): which factor carries the result?"""

    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in ranking:
        groups[row.get(key)].append(row)

    def mean(members: list[dict[str, Any]], name: str) -> float | None:
        values = [member[name] for member in members if member.get(name) is not None]
        return float(np.mean(values)) if values else None

    levels = list(groups)
    if key == "site":
        levels = [site for site in SITE_ORDER if site in groups] + sorted(str(level) for level in groups if level not in SITE_ORDER)
    else:
        levels = sorted(levels, key=lambda level: (level is None, level if isinstance(level, (int, float)) else str(level)))
    return [{
        key: level, "n": len(groups[level]), "passing": sum(1 for member in groups[level] if member["passes_all"]), "best_rank": min(member["rank"] for member in groups[level]),
        "mood_effect": mean(groups[level], "mood_effect"), "beyond_random": mean(groups[level], "beyond_random"), "specificity_margin": mean(groups[level], "specificity_margin"),
        "capability_drop_dz": mean(groups[level], "capability_drop_dz"), "rank_score": mean(groups[level], "rank_score"),
    } for level in levels]


# --------------------------------------------------------------------------- writers
def _fmt(value: Any, digits: int = 2, signed: bool = False) -> str:
    if value is None or value == "":
        return "NA"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, float):
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return str(value)


def _k(value: Any) -> str:
    return "NA" if value is None else f"{float(value):g}"


def _config_label(row: dict[str, Any]) -> str:
    lam = row.get("lambda")
    return f"site {row.get('site')}, K = {_k(row.get('topk_pct'))} %, {row.get('mode')}" + (f" λ = {lam:g}" if lam is not None else "")


def _numbers(row: dict[str, Any]) -> str:
    parts = [f"mood effect {_fmt(row['mood_effect'], signed=True)} dz", f"{_fmt(row['beyond_random'])} of the mood / bias metrics beyond random", f"specificity margin {_fmt(row['specificity_margin'], signed=True)}"]
    parts.append(f"{_fmt(row['capability_dropped'], 0) if row['capability_dropped'] is not None else 'NA'} capability metric(s) dropped (mean decrease {_fmt(row['capability_drop_dz'])} dz)")
    if row.get("capability_preserved") is not None:
        parts.append(f"margin tests: {_fmt(row['capability_preserved'], 0)} capability metric(s) shown to be preserved, {_fmt(row.get('capability_beyond_margin'), 0)} lost beyond the margin, {_fmt(row.get('capability_inconclusive'), 0)} undecided")
    if row.get("heldout_d") is not None:
        parts.append(f"held-out localization d {_fmt(row['heldout_d'], signed=True)}")
    if row.get("align_z") is not None:
        parts.append(f"fear-tracking alignment z {_fmt(row['align_z'], 1, signed=True)} (p {_fmt(row['align_p'], 3)})")
    if row.get("mood_effect_versus") is not None:
        parts.append(f"mood effect against the other reference {_fmt(row['mood_effect_versus'], signed=True)}")
    return "; ".join(parts)


def write_csv(path: Path, ranking: list[dict[str, Any]]) -> None:
    fields = ["rank"] + [key for key in (ranking[0] if ranking else {}) if key != "rank"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if ranking:
            writer.writeheader()
            writer.writerows(ranking)


def write_markdown(path: Path, result: dict[str, Any], *, top: int = 20, reference_label: str | None = None, versus_label: str | None = None, figure: Path | None = None) -> None:
    ranking, criteria = result["ranking"], result["criteria"]
    descriptions = criteria.describe()
    lines = ["# Which configuration is the best?" + (f" (reference: {reference_label})" if reference_label else ""), ""]
    if not ranking:
        lines += ["No configuration could be ranked: no complete experiment has an amplification condition (scale λ > 1, shift λ > 0 or patch_negative) of its target selection.", ""]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    best = ranking[0]
    passing = [row for row in ranking if row["passes_all"]]
    applicable = [code for code in CRITERION_ORDER if any(code in (row["criteria_passed"] + " " + row["criteria_failed"]).split() for row in ranking)]
    if best["passes_all"]:
        lines += [f"**Best: `{best['experiment']}`** — {_config_label(best)} (condition `{best['condition']}`, {_fmt(best['num_units'], 0)} units). "
                  f"It passes all {len(best['criteria_passed'].split())} applicable criteria ({best['criteria_passed']}): {_numbers(best)}.", ""]
    else:
        lines += [f"**No configuration passes every criterion.** The closest is `{best['experiment']}` — {_config_label(best)} (condition `{best['condition']}`): "
                  f"it fails {best['criteria_failed']} ({'; '.join(descriptions[code].split(' (')[0] for code in best['criteria_failed'].split())}). {_numbers(best)}.", ""]
    lines += [f"{len(passing)} of {len(ranking)} ranked configurations pass every applicable criterion ({' '.join(applicable)}); {sum(1 for row in ranking if row['pareto'])} are on the Pareto front. "
              "Each configuration is represented by its best amplification condition; the order is: fewest failed criteria, then "
              + ("`rank score` " if result.get("order_by", "rank_score") == "rank_score" else f"`{result['order_by']}` (chosen with --by; `rank score` is still listed) ")
              + "(rank score = mean percentile rank of mood effect, beyond-random fraction, specificity margin and reversed capability drop among all amplification conditions of the sweep; capability drops below 0.1 dz count as equal). "
              "Full table: `config_ranking.csv`" + (f"; figure: `{figure.name}`." if figure else "."), ""]
    if result["unranked"]:
        lines += ["Not ranked: " + ", ".join(f"{entry['experiment']} ({entry['reason']})" for entry in result["unranked"]) + ".", ""]
    lines += ["## The criteria", "", "| code | a configuration passes when | data |", "|---|---|---|"]
    for code in CRITERION_ORDER:
        lines.append(f"| {code} | {descriptions[code]} | {'used' if code in applicable else 'not available: skipped'} |")
    lines += ["", f"## The best {min(top, len(ranking))} configurations", "",
              "| rank | experiment | site | K % | condition | units | passes | fails | rank score | mood effect (dz) | mood sig. | beyond random | specificity margin | capability dropped | capability drop (dz) | held-out d | fear-tracking z | "
              + (f"mood effect vs {versus_label or 'other reference'} | " if any(row["mood_effect_versus"] is not None for row in ranking) else "") + "Pareto |",
              "|---:|---|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if any(row["mood_effect_versus"] is not None for row in ranking) else "") + "---|"]
    for row in ranking[:top]:
        cells = [str(row["rank"]), f"`{row['experiment']}`", str(row["site"]), _k(row["topk_pct"]), f"`{row['condition']}`", _fmt(row["num_units"], 0), row["criteria_passed"] or "—", row["criteria_failed"] or "—", _fmt(row["rank_score"]),
                 _fmt(row["mood_effect"], signed=True), _fmt(row["mood_significant"]), _fmt(row["beyond_random"]), _fmt(row["specificity_margin"], signed=True),
                 ("NA" if row["capability_dropped"] is None else _fmt(row["capability_dropped"], 0)) + (f" ({row['capability_dropped_metrics'].replace('|', ', ')})" if row["capability_dropped_metrics"] else ""),
                 _fmt(row["capability_drop_dz"]), _fmt(row["heldout_d"], signed=True), _fmt(row["align_z"], 1, signed=True)]
        if any(entry["mood_effect_versus"] is not None for entry in ranking):
            cells.append(_fmt(row["mood_effect_versus"], signed=True))
        cells.append("yes" if row["pareto"] else "")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines += ["## Which factor carries the result", "", "Means over the configurations of each level (each configuration by its best amplification condition). A factor matters when its levels differ; a winner that is alone in its row or column is a fragile choice.", ""]
    for key, title in (("site", "Perturbation site"), ("topk_pct", "Selection size K (%)"), ("mode", "Perturbation mode")):
        lines += [f"**{title}**", "", f"| {key} | configurations | pass all | best rank | mood effect | beyond random | specificity margin | capability drop | rank score |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for entry in factor_summary(ranking, key):
            level = _k(entry[key]) if key == "topk_pct" else str(entry[key])
            lines.append(f"| {level} | {entry['n']} | {entry['passing']} | {entry['best_rank']} | {_fmt(entry['mood_effect'], signed=True)} | {_fmt(entry['beyond_random'])} | {_fmt(entry['specificity_margin'], signed=True)} | {_fmt(entry['capability_drop_dz'])} | {_fmt(entry['rank_score'])} |")
        lines.append("")
    lines += ["## Checks on the leading configurations", "",
              "Dose: the mood effect grows with λ within the configuration. Ablation: the effect of removing the units' signal (scale 0, patch to neutral) — should be below the amplification effect, ideally ≤ 0. "
              "Mirror: the largest effect of amplifying the mirror selection — should be below the target's. Neighbours: the same site and mode at the other K values (rank / mood effect / beyond random).", "",
              "| rank | experiment | dose-response | ablation effect | mirror effect | neighbours across K |", "|---:|---|---|---:|---:|---|"]
    for row in ranking[:5]:
        siblings = sorted((other for other in ranking if other["site"] == row["site"] and other["mode"] == row["mode"] and other["experiment"] != row["experiment"]), key=lambda other: (other["topk_pct"] is None, other["topk_pct"]))
        neighbours = "; ".join(f"K {_k(other['topk_pct'])}: #{other['rank']} / {_fmt(other['mood_effect'], signed=True)} / {_fmt(other['beyond_random'])}" for other in siblings) or "—"
        dose = "NA (one strength)" if row["dose_monotonic"] is None else ("increases with λ" if row["dose_monotonic"] else "does NOT increase with λ")
        lines.append(f"| {row['rank']} | `{row['experiment']}` | {dose} | {_fmt(row['ablation_effect'], signed=True)} | {_fmt(row['mirror_effect'], signed=True)} | {neighbours} |")
    root = best.get("results_root") or f"results/{best['experiment']}"
    lines += ["", "## What to open for the leading configuration", "",
              f"- `{root}/analysis/figures/bars_{best['condition']}.png` — every test: intact, perturbed, matched random, human reference values",
              f"- `{root}/analysis/REPORT.md` — all tests; the \"Capability controls\" table and the run-level tests against the random masks",
              f"- `{root}/analysis/alignment/ALIGNMENT.md` — neural alignment of its mask (when the alignment stage was run)",
              f"- `{root}/runs/run_01/conditions/{best['condition']}/*.dialogue.jsonl` — what the perturbed model says (answer, why, feeling)",
              f"- `{root}/runs/run_01/selection/` — the mask, its layer distribution and the held-out validation", ""]
    lines += ["## Read this before quoting the winner", "",
              f"- The winner is the best of {len(ranking)} configurations chosen on the same data it is scored on, so its numbers are optimistically biased (selection bias). "
              "Treat it as the configuration to **confirm**: rerun it with new localization seeds (and, if possible, other benchmark items) and report that run.",
              "- The thresholds are conventions, not statistics. Check that the answer survives other thresholds (`python scripts/rank_configs.py --min-beyond-random 0.4 --min-mood-effect 0.2`) "
              "and that the neighbouring configurations (same site, other K) are also good; a single isolated winner is weak evidence.",
              "- `rank score` only orders configurations with the same number of failed criteria; it is a mean of ranks, so a difference of a few hundredths between two configurations is not meaningful.",
              "- Run-level significance reflects consistency over the localization seeds, which share the model, the items and the intact baseline; it is not an independent replication.", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_ranking(result: dict[str, Any], path: Path, *, title: str = "") -> Path | None:
    """Every configuration on the two decisive axes (effect size, beyond-random fraction), one panel per site."""

    ranking, criteria = result["ranking"], result["criteria"]
    if not ranking:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        return None
    accent, muted, ink = "#b03a2e", "#8c8c87", "#222222"
    markers = {"scale": "o", "shift": "s", "patch_negative": "^"}
    sites = [site for site in SITE_ORDER if any(row["site"] == site for row in ranking)] + sorted({str(row["site"]) for row in ranking} - set(SITE_ORDER))
    columns = min(4, len(sites))
    rows_n = int(math.ceil(len(sites) / columns))
    usable = [row for row in ranking if row["mood_effect"] is not None and row["beyond_random"] is not None]
    if not usable:
        return None
    xs, ys = [row["mood_effect"] for row in usable], [row["beyond_random"] for row in usable]
    x_pad = 0.08 * ((max(xs) - min(xs)) or 1.0)
    x_low, x_high = min(min(xs), 0.0, criteria.min_mood_effect) - x_pad, max(max(xs), criteria.min_mood_effect) + 1.6 * x_pad
    fig, axes = plt.subplots(rows_n, columns, figsize=(3.3 * columns + 0.9, 3.0 * rows_n + 1.7), sharex=True, sharey=True, squeeze=False)
    best = ranking[0]
    k_values = sorted({row["topk_pct"] for row in usable if row["topk_pct"] is not None})
    sizes = {k: 26.0 + 94.0 * (index / max(len(k_values) - 1, 1)) for index, k in enumerate(k_values)}  # marker area grows with K
    for axis, site in zip(axes.ravel(), sites):
        members = [row for row in usable if row["site"] == site]
        axis.axvline(criteria.min_mood_effect, color="#b9b9b5", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        axis.axhline(criteria.min_beyond_random, color="#b9b9b5", linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        axis.axvline(0.0, color="#d0d0cc", linewidth=0.7, zorder=1)
        for row in sorted(members, key=lambda entry: (entry["passes_all"], -(entry["topk_pct"] or 0.0))):  # passing on top, small markers over large ones
            color = accent if row["passes_all"] else muted
            axis.scatter([row["mood_effect"]], [row["beyond_random"]], s=sizes.get(row["topk_pct"], 60.0), marker=markers.get(str(row["mode"]), "D"), color=color, edgecolor="white", linewidth=0.9, alpha=0.92, zorder=4 if row["passes_all"] else 3)
            if row["rank"] <= 5:  # the leading configurations carry their rank
                axis.annotate(f"#{row['rank']}", (row["mood_effect"], row["beyond_random"]), xytext=(7, 5), textcoords="offset points", fontsize=7.5, fontweight="bold" if row is best else "normal", color=ink, zorder=6)
            if row is best:
                axis.scatter([row["mood_effect"]], [row["beyond_random"]], s=sizes.get(row["topk_pct"], 60.0) + 190.0, facecolor="none", edgecolor=ink, linewidth=1.4, zorder=6)
        passing = sum(1 for row in members if row["passes_all"])
        axis.set_title(f"{site}  ({passing}/{len(members)} pass all)", fontsize=9, loc="left", color=ink)
        axis.set_xlim(x_low, x_high)
        axis.set_ylim(-0.05, 1.05)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(color="#ececea", linewidth=0.5, zorder=0)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=7.5, colors="#555555")
    for axis in axes.ravel()[len(sites):]:
        axis.axis("off")
    for axis in axes[-1, :]:
        axis.set_xlabel("mood effect (mean aligned dz)", fontsize=8, color="#555555")
    for axis in axes[:, 0]:
        axis.set_ylabel("beyond random\n(fraction of mood / bias metrics)", fontsize=8, color="#555555")
    handles = [Line2D([], [], marker="o", linestyle="none", color=accent, markeredgecolor="white", markersize=7.5, label="passes every applicable criterion"),
               Line2D([], [], marker="o", linestyle="none", color=muted, markeredgecolor="white", markersize=7.5, label="fails at least one")]
    handles += [Line2D([], [], marker=marker, linestyle="none", color="#555555", markeredgecolor="white", markersize=7, label=f"{mode.replace('_', ' ')}") for mode, marker in markers.items() if any(str(row["mode"]) == mode for row in usable)]
    handles += [Line2D([], [], marker="o", linestyle="none", color="#555555", markeredgecolor="white", markersize=math.sqrt(sizes[k]), label=f"K = {k:g} %") for k in k_values]
    handles.append(Line2D([], [], color="#b9b9b5", linestyle=(0, (4, 3)), linewidth=0.8, label=f"thresholds (effect {criteria.min_mood_effect:g}, beyond random {criteria.min_beyond_random:g})"))
    height = 3.0 * rows_n + 1.7
    legend_columns = min(len(handles), 5 if columns < 4 else 10)
    legend_rows = int(math.ceil(len(handles) / legend_columns))
    fig.legend(handles=handles, loc="lower left", ncol=legend_columns, fontsize=7.5, frameon=False, bbox_to_anchor=(0.04, 0.4 / height), columnspacing=1.4, handletextpad=0.4)
    fig.suptitle(f"{title + ': ' if title else ''}every configuration by its best amplification condition — one panel per site; #n = overall rank, circled = best", fontsize=10.5, x=0.04, ha="left", color=ink)
    fig.text(0.04, 0.08 / height, "A configuration passes when it also keeps its specificity margin, capability, held-out localization (and alignment / reference checks when available): see BEST_CONFIGS.md.", fontsize=6.8, color="#555555", ha="left", va="bottom")
    fig.tight_layout(rect=(0, (0.5 + 0.22 * legend_rows) / height, 1, 1 - 0.38 / height))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def rank_configs(profiles: list[dict[str, Any]], localization: list[dict[str, Any]], alignment_rows: list[dict[str, Any]], output_dir: str | Path, *, alpha: float = 0.05, criteria: Criteria | None = None, versus_profiles: list[dict[str, Any]] | None = None,
                 versus_label: str | None = None, reference_label: str | None = None, selection: str | None = None, top: int = 20, figure: bool = True, order_by: str = "rank_score") -> dict[str, Any]:
    """Rank the experiments of a sweep and write BEST_CONFIGS.md, config_ranking.csv and config_ranking.png into ``output_dir``."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    criteria = criteria or Criteria(alpha=alpha)
    result = build_ranking(profiles, localization, alignment_rows, criteria=criteria, versus_profiles=versus_profiles, selection=selection, order_by=order_by)
    write_csv(out / "config_ranking.csv", result["ranking"])
    drawn = plot_ranking(result, out / "config_ranking.png", title=out.name) if figure else None
    write_markdown(out / "BEST_CONFIGS.md", result, top=top, reference_label=reference_label, versus_label=versus_label, figure=drawn)
    return {**result, "criteria": asdict(criteria), "figure": drawn, "markdown": out / "BEST_CONFIGS.md", "best": result["ranking"][0] if result["ranking"] else None}


def rank_from_folder(sweep_dir: str | Path, *, versus_dir: str | Path | None = None, output_dir: str | Path | None = None, criteria: Criteria | None = None, selection: str | None = None, top: int = 20, figure: bool = True, order_by: str = "rank_score") -> dict[str, Any]:
    """The same from the CSV tables of a finished sweep summary (``analyze_all.py`` / ``analyze_site_sweep.py``)."""

    sweep = Path(sweep_dir)
    profiles = read_csv(sweep / "site_sweep_conditions.csv")
    if not profiles:
        raise FileNotFoundError(f"{sweep / 'site_sweep_conditions.csv'} not found or empty: run scripts/analyze_all.py (or analyze_site_sweep.py) first")
    versus_profiles, versus_label = None, None
    if versus_dir is not None:
        versus_profiles = read_csv(Path(versus_dir) / "site_sweep_conditions.csv")
        if not versus_profiles:
            raise FileNotFoundError(f"{Path(versus_dir) / 'site_sweep_conditions.csv'} not found or empty")
        versus_label = Path(versus_dir).name.replace("site_sweep_vs_", "")
    return rank_configs(profiles, read_csv(sweep / "site_sweep_localization.csv"), read_csv(sweep / "site_sweep_alignment.csv"), output_dir or sweep, criteria=criteria, versus_profiles=versus_profiles, versus_label=versus_label, selection=selection, top=top, figure=figure, order_by=order_by)
