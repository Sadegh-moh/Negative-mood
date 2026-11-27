"""Which configuration is the best: one row per experiment, explicit criteria, ordering, tables."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from amygdala_mood.analysis.ranking import Criteria, build_ranking, direction, factor_summary, rank_configs, rank_from_folder
from conftest import ROOT

SITES = ["neuron", "gate", "act", "up", "mlp_in", "mlp_out", "attn_out", "residual"]
SITE_STRENGTH = {"neuron": 0.9, "gate": 0.5, "act": 0.6, "up": 0.3, "mlp_in": 0.2, "mlp_out": 0.7, "attn_out": 0.15, "residual": 1.3}


def synthetic_sweep(seed: int = 0) -> tuple[list[dict], list[dict], list[dict]]:
    """A made-up 8 sites x 4 K x 3 modes sweep with a known structure (profiles, localization, alignment rows).

    ``neuron`` is strong and specific; ``residual`` is the strongest but breaks capability and is not
    beyond random (a generic disruption); ``attn_out`` and ``mlp_in`` do little.
    """

    rng = np.random.default_rng(seed)
    profiles, localization, alignment = [], [], []
    for site in SITES:
        for k in (0.25, 0.5, 1.0, 2.0):
            for mode in ("scale", "shift", "patch"):
                experiment = f"sweep_k{str(k).replace('.', 'p')}_{mode}_{site}"
                meta = {"experiment": experiment, "site": site, "topk_pct": k, "sweep_point": f"sweep_k{k}_{mode}", "num_runs": 10, "target_selection": "amygdala", "results_root": f"results/{experiment}"}
                strength = SITE_STRENGTH[site] * (0.6 + 0.4 * min(k, 1.0))
                conditions = {"scale": [("amygdala", "scale", 0.0), ("amygdala", "scale", 2.0), ("amygdala", "scale", 4.0)],
                              "shift": [("amygdala", "shift", 1.0), ("amygdala", "shift", 2.0), ("positive_mirror", "shift", 1.0), ("positive_mirror", "shift", 2.0)],
                              "patch": [("amygdala", "patch", None), ("amygdala", "patch_negative", None)]}[mode]
                for selection, condition_mode, lam in conditions:
                    sign = direction(condition_mode, lam)
                    dose = {0.0: 1.0, 1.0: 0.6, 2.0: 1.0, 4.0: 1.5}.get(lam, 1.0)
                    mood = sign * strength * dose * (0.25 if selection != "amygdala" else 1.0) + 0.03 * rng.normal()
                    generic = site == "residual"
                    drop = max(0.0, (0.9 if generic else 0.05) * dose * (sign == 1) + 0.02 * rng.normal())
                    profiles.append({
                        **meta, "condition": f"{selection}__{condition_mode}" + ("" if lam is None else f"{lam:g}"), "selection": selection, "mode": condition_mode, "lambda": lam, "num_units": 5304 * k,
                        "mood_effect": mood, "specificity_effect": mood * (0.9 if generic else 0.4), "specificity_margin": mood * (0.1 if generic else 0.6),
                        "capability_drop_dz": drop, "capability_abs_dz": drop + 0.02, "capability_dropped": 3 if drop > 0.3 else 0, "n_capability_metrics": 9,
                        "capability_dropped_metrics": "mmlu:accuracy|mmmu:accuracy|asdiv:accuracy" if drop > 0.3 else "", "capability_worst_dz": -drop * 1.5,
                        "mood_significant": float(np.clip(mood / 1.2, 0, 1)), "mood_aligned": float(np.clip(0.5 + mood / 2, 0, 1)),
                        "beyond_random": float(np.clip((0.1 if generic else 0.8) * mood, 0, 1)), "n_mood_metrics": 28, "score": mood,
                    })
                localization.append({**meta, "status": "complete", "heldout_d_mean": 1.5 if site != "attn_out" else -0.1, "beats_random:faces_kdef_heldout": 0.9 if site != "attn_out" else 0.2, "beats_random:words_heldout": 0.8 if site != "attn_out" else 0.1})
                good = site in {"neuron", "mlp_out", "act"}
                alignment.append({**meta, "selection": "amygdala", "test": "morph_tuning", "region": "", "metric": "fear_tracking_index", "delta_mean": 0.2 if good else 0.01, "z_mean": 4.0 if good else 0.2, "p_median": 0.01 if good else 0.4})
    localization.append({"experiment": "sweep_k9_scale_neuron", "site": "neuron", "status": "running"})
    return profiles, localization, alignment


def test_direction_of_a_perturbation() -> None:
    assert [direction("scale", lam) for lam in (0.0, 0.5, 1.0, 2.0)] == [-1, -1, 0, 1]
    assert [direction("shift", lam) for lam in (-1.0, 0.0, 1.0)] == [-1, 0, 1]
    assert direction("patch_negative", None) == 1 and direction("patch", None) == -1 and direction("patch_positive", None) == -1 and direction("other", 3.0) == 0


def test_ranking_picks_the_specific_configuration_not_the_strongest() -> None:
    profiles, localization, alignment = synthetic_sweep()
    result = build_ranking(profiles, localization, alignment)
    ranking = result["ranking"]
    assert len(ranking) == 96 and [row["rank"] for row in ranking] == list(range(1, 97)) and result["n_candidates"] == 8 * 4 * (2 + 2 + 1)
    assert result["unranked"] == [{"experiment": "sweep_k9_scale_neuron", "reason": "running"}]
    best = ranking[0]
    assert best["site"] == "neuron" and best["passes_all"] and best["criteria_passed"] == "E R S C L A" and best["criteria_not_applicable"] == "H"
    # every configuration is represented by an amplification condition of the target selection
    assert all(row["condition"].startswith("amygdala__") and direction(row["mode"], row["lambda"]) == 1 for row in ranking)
    assert {row["condition"] for row in ranking if "_scale_" in row["experiment"]} <= {"amygdala__scale2", "amygdala__scale4"}
    # the strongest site fails: its effect is not beyond random and it costs capability
    residual = [row for row in ranking if row["site"] == "residual"]
    strongest = max(ranking, key=lambda row: row["mood_effect"])
    assert strongest["site"] == "residual" and not strongest["passes_all"] and {"R", "C"} <= set(strongest["criteria_failed"].split())
    assert all(row["rank"] > max(entry["rank"] for entry in ranking if entry["passes_all"]) for row in residual)
    assert "mmlu:accuracy" in strongest["capability_dropped_metrics"]
    # passing configurations come first, ordered by the composite
    flags = [row["passes_all"] for row in ranking]
    assert flags == sorted(flags, reverse=True) and 0 < sum(flags) < 96
    passing = [row["rank_score"] for row in ranking if row["passes_all"]]
    assert passing == sorted(passing, reverse=True)
    assert all("L" in row["criteria_failed"].split() for row in ranking if row["site"] == "attn_out")
    assert all("A" in row["criteria_failed"].split() for row in ranking if row["site"] in {"gate", "up"})
    assert best["pareto"] and any(not row["pareto"] for row in ranking)
    # checks: dose-response, ablation and mirror
    scale_best = next(row for row in ranking if row["site"] == "neuron" and "_scale_" in row["experiment"])
    assert scale_best["dose_monotonic"] is True and scale_best["ablation_effect"] < 0 < scale_best["mood_effect"] and scale_best["mirror_effect"] is None
    shift_row = next(row for row in ranking if row["site"] == "neuron" and "_shift_" in row["experiment"])
    assert shift_row["mirror_effect"] is not None and shift_row["mirror_effect"] < shift_row["mood_effect"] and shift_row["ablation_effect"] is None
    patch_row = next(row for row in ranking if row["site"] == "neuron" and "_patch_" in row["experiment"])
    assert patch_row["condition"] == "amygdala__patch_negative" and patch_row["dose_monotonic"] is None and patch_row["ablation_effect"] < 0
    sites = {entry["site"]: entry for entry in factor_summary(ranking, "site")}
    assert list(sites) == SITES and sites["neuron"]["passing"] == 12 and sites["residual"]["passing"] == 0 and sites["residual"]["mood_effect"] > sites["neuron"]["mood_effect"]
    assert [entry["topk_pct"] for entry in factor_summary(ranking, "topk_pct")] == [0.25, 0.5, 1.0, 2.0] and {entry["mode"] for entry in factor_summary(ranking, "mode")} == {"scale", "shift", "patch_negative"}


def test_criteria_thresholds_optional_criteria_and_ordering() -> None:
    profiles, localization, alignment = synthetic_sweep()
    default = build_ranking(profiles, localization, alignment)
    strict = build_ranking(profiles, localization, alignment, criteria=Criteria(min_mood_effect=0.8, min_beyond_random=0.6))
    assert 0 < sum(row["passes_all"] for row in strict["ranking"]) < sum(row["passes_all"] for row in default["ranking"])
    # without alignment rows criterion A is skipped, so more configurations pass; nothing is failed for missing data
    without = build_ranking(profiles, localization, [])
    assert sum(row["passes_all"] for row in without["ranking"]) > sum(row["passes_all"] for row in default["ranking"])
    assert all("A" in row["criteria_not_applicable"].split() for row in without["ranking"])
    # a second reference adds criterion H; a configuration whose effect vanishes against it fails
    versus = [{**row, "mood_effect": -0.2 if row["site"] == "neuron" and row["topk_pct"] == 2.0 else row["mood_effect"]} for row in profiles]
    robust = build_ranking(profiles, localization, alignment, versus_profiles=versus)
    assert robust["ranking"][0]["criteria_passed"] == "E R S C L A H" and robust["ranking"][0]["mood_effect_versus"] > 0
    assert all("H" in row["criteria_failed"].split() for row in robust["ranking"] if row["site"] == "neuron" and row["topk_pct"] == 2.0)
    # older summaries without the per-metric drop count fall back to the mean standardized decrease
    old = [{key: value for key, value in row.items() if key not in {"capability_dropped", "target_selection"}} for row in profiles]
    fallback = build_ranking(old, localization, alignment)
    assert fallback["ranking"][0]["site"] == "neuron" and all("C" in row["criteria_failed"].split() for row in fallback["ranking"] if row["site"] == "residual")
    by_effect = build_ranking(profiles, localization, alignment, order_by="mood_effect")
    passing = [row["mood_effect"] for row in by_effect["ranking"] if row["passes_all"]]
    assert passing == sorted(passing, reverse=True) and by_effect["order_by"] == "mood_effect"
    with pytest.raises(ValueError, match="order_by"):
        build_ranking(profiles, localization, alignment, order_by="alphabet")
    nothing = build_ranking(profiles, localization, alignment, criteria=Criteria(min_mood_effect=99))
    assert not any(row["passes_all"] for row in nothing["ranking"]) and nothing["ranking"][0]["criteria_failed"] == "E"


def test_ranking_files_and_command_line(tmp_path: Path) -> None:
    profiles, localization, alignment = synthetic_sweep()
    sweep = tmp_path / "site_sweep"
    result = rank_configs(profiles, localization, alignment, sweep, top=10)
    assert result["best"]["site"] == "neuron" and result["figure"].stat().st_size > 30_000 and result["criteria"]["min_beyond_random"] == 0.25
    text = (sweep / "BEST_CONFIGS.md").read_text(encoding="utf-8")
    assert text.startswith("# Which configuration is the best?") and f"**Best: `{result['best']['experiment']}`**" in text and "passes all 6 applicable criteria (E R S C L A)" in text
    assert "## The criteria" in text and "| H | reference-robust" in text and "not available: skipped" in text and "## Which factor carries the result" in text
    assert "increases with λ" in text and "selection bias" in text and "Not ranked: sweep_k9_scale_neuron (running)" in text and text.count("| `sweep_k") == 10 + 5
    with (sweep / "config_ranking.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 96 and rows[0]["rank"] == "1" and rows[0]["experiment"] == result["best"]["experiment"] and rows[0]["passes_all"] == "True"
    # the same from the CSV tables of a sweep summary, as the script does
    for name, table in (("site_sweep_conditions.csv", profiles), ("site_sweep_localization.csv", localization), ("site_sweep_alignment.csv", alignment)):
        fields = list(dict.fromkeys(key for row in table for key in row))
        with (sweep / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
    again = rank_from_folder(sweep, output_dir=tmp_path / "again", figure=False)
    assert [row["experiment"] for row in again["ranking"]] == [row["experiment"] for row in result["ranking"]]
    completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "rank_configs.py"), "--sweep", str(sweep), "--versus", str(sweep), "--min-beyond-random", "0.5", "--output", str(tmp_path / "strict"), "--top", "5"], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "96 configurations ranked" in completed.stdout and "#1" in completed.stdout and "E R S C L A H" in completed.stdout
    strict = (tmp_path / "strict" / "BEST_CONFIGS.md").read_text(encoding="utf-8")
    assert "beyond random ≥ 0.5" in strict and "mood effect vs site_sweep" in strict
    with pytest.raises(FileNotFoundError, match="analyze_all"):
        rank_from_folder(tmp_path / "missing")
    # nothing passes: the report says so and names what the closest configuration fails
    rank_configs(profiles, localization, alignment, tmp_path / "none", criteria=Criteria(min_beyond_random=2.0), figure=False)
    assert "**No configuration passes every criterion.**" in (tmp_path / "none" / "BEST_CONFIGS.md").read_text(encoding="utf-8")
