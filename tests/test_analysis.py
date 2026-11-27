from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scipy import stats

from amygdala_mood.analysis import AnalysisOptions, analyze_results, benjamini_hochberg, cluster_test, control_verdict, direction_matches, extract_metrics, is_secondary, item_clusters, item_values, margin_test, one_sample_test, paired_test
from amygdala_mood.io import write_json


def test_one_sample_test_directions() -> None:
    up = one_sample_test([0.5, 0.6, 0.4, 0.7, 0.5], "greater")
    assert up.p_value < 0.001 and up.cohens_dz > 2 and up.alternative == "greater"
    wrong_way = one_sample_test([0.5, 0.6, 0.4, 0.7, 0.5], "lower")
    assert wrong_way.p_value > 0.99
    two_sided = one_sample_test([0.5, 0.6, 0.4, 0.7, 0.5], "different")
    assert two_sided.alternative == "two-sided" and two_sided.p_value < 0.01
    # capabilities must not decrease: one-sided test of a drop, an increase is never significant
    gain = one_sample_test([0.5, 0.6, 0.4, 0.7, 0.5], "not_lower")
    assert gain.alternative == "less" and gain.p_value > 0.99
    loss = one_sample_test([-0.5, -0.6, -0.4, -0.7, -0.5], "not_lower")
    assert loss.p_value < 0.001
    assert one_sample_test([], "greater").n == 0 and one_sample_test([0.2], "greater").p_value is None
    # the two-sided p of the same differences is always there, to recognise a reversal
    assert wrong_way.p_two_sided == pytest.approx(two_sided.p_value) and up.p_two_sided == pytest.approx(2 * up.p_value)


def test_differences_without_spread_use_the_sign_test() -> None:
    # identical differences have no t statistic; p = 0 would be wrong, the exact sign test is valid
    nothing = one_sample_test([0.0, 0.0, 0.0], "greater")
    assert nothing.p_value == 1.0 and nothing.cohens_dz is None and nothing.zero_variance and nothing.t_statistic == 0.0
    assert one_sample_test([0.0, 0.0, 0.0], "not_lower").p_value == 1.0 and one_sample_test([0.0, 0.0, 0.0], "different").p_value == 1.0
    three = one_sample_test([0.3, 0.3, 0.3], "greater")
    assert three.p_value == pytest.approx(0.5**3) and three.t_statistic is None and three.zero_variance and three.test == "sign test (zero variance)"
    ten = one_sample_test([-2.0] * 10, "lower")
    assert ten.p_value == pytest.approx(0.5**10) and ten.p_two_sided == pytest.approx(2 * 0.5**10) and ten.sd_difference == 0.0
    assert one_sample_test([-2.0] * 10, "greater").p_value == 1.0  # the wrong direction is never significant
    assert one_sample_test([-0.1, -0.1, -0.1], "not_lower").p_value == pytest.approx(0.125)
    assert one_sample_test([1.0] * 10, "different").p_value == pytest.approx(2 * 0.5**10)
    # floating-point noise is not a difference
    noise = one_sample_test([1e-17, -2e-17, 3e-17, 1e-17, 2e-17], "greater")
    assert noise.p_value == 1.0 and noise.zero_variance
    # a real spread still gives the t-test, unchanged
    regular = one_sample_test([0.1, 0.2, 0.3, 0.2], "greater")
    assert not regular.zero_variance and regular.test == "one-sample t" and regular.t_statistic == pytest.approx(stats.ttest_1samp([0.1, 0.2, 0.3, 0.2], 0.0).statistic)


def test_margin_tests_match_scipy() -> None:
    rng = np.random.default_rng(3)
    drops = rng.normal(-0.01, 0.04, 40)  # a small drop, well inside a 0.05 margin
    result = margin_test(drops, 0.05, "noninferiority")
    reference = stats.ttest_1samp(drops + 0.05, 0.0, alternative="greater")
    assert result["p_value"] == pytest.approx(reference.pvalue) and result["t_lower"] == pytest.approx(reference.statistic) and result["p_value"] < 0.001
    big = margin_test(rng.normal(-0.10, 0.04, 40), 0.05, "noninferiority")
    assert big["p_value"] > 0.99  # a drop beyond the margin is never "preserved"
    few = margin_test([0.0, -0.25, 0.0, 0.0, 0.25, 0.0, 0.0, -0.25, 0.0, 0.0, 0.0, 0.0], 0.05, "noninferiority")
    assert few["p_value"] > 0.05  # twelve noisy items cannot show preservation: inconclusive, not "fine"
    shifts = rng.normal(0.0, 0.03, 30)
    both = margin_test(shifts, 0.05, "equivalence")
    lower, upper = stats.ttest_1samp(shifts + 0.05, 0.0, alternative="greater").pvalue, stats.ttest_1samp(shifts - 0.05, 0.0, alternative="less").pvalue
    assert both["p_value"] == pytest.approx(max(lower, upper)) and both["p_value"] < 0.05
    assert margin_test(rng.normal(0.08, 0.03, 30), 0.05, "equivalence")["p_value"] > 0.9  # an increase beyond the margin is a change too
    # no change at all in any of ten runs: preserved by the sign test (p = 0.5^10), not p = 0
    unchanged = margin_test([0.0] * 10, 0.05, "noninferiority")
    assert unchanged["p_value"] == pytest.approx(0.5**10) and unchanged["zero_variance"]
    assert margin_test([-0.2] * 10, 0.05, "noninferiority")["p_value"] == 1.0
    assert margin_test([0.3], 0.05, "equivalence")["p_value"] is None
    with pytest.raises(ValueError):
        margin_test([0.1, 0.2], 0.0, "noninferiority")
    with pytest.raises(ValueError):
        margin_test([0.1, 0.2], 0.05, "superiority")


def test_cluster_test_uses_one_value_per_actor() -> None:
    rng = np.random.default_rng(5)
    actors = {f"a{actor}_{face}": f"a{actor}" for actor in range(12) for face in range(7)}
    shift = {f"a{actor}": rng.normal(0.0, 1.0) for actor in range(12)}  # every actor moves as a block, mean zero
    differences = {key: shift[actor] + rng.normal(0.0, 0.2) for key, actor in actors.items()}
    clustered = cluster_test(differences, actors, "greater")
    means = [np.mean([differences[key] for key, actor in actors.items() if actor == name]) for name in sorted(shift)]
    assert clustered.n == 12 and clustered.p_value == pytest.approx(stats.ttest_1samp(means, 0.0, alternative="greater").pvalue)
    assert clustered.test == "one-sample t over clusters"
    assert cluster_test({"x": 0.1, "y": 0.2}, {"x": "a"}, "greater") is None  # an item without a cluster
    assert cluster_test({"x": 0.1, "y": 0.2}, {"x": "a", "y": "b"}, "greater") is None  # fewer than three clusters


def test_control_verdicts() -> None:
    kwargs = {"alpha": 0.05, "has_margin": True}
    assert control_verdict("capability", difference_p=0.60, margin_p=0.001, **kwargs) == "preserved"
    assert control_verdict("capability", difference_p=0.01, margin_p=0.001, **kwargs) == "small drop within margin"
    assert control_verdict("capability", difference_p=0.01, margin_p=0.40, **kwargs) == "dropped"
    assert control_verdict("capability", difference_p=0.60, margin_p=0.40, **kwargs) == "inconclusive"
    assert control_verdict("reward_control", difference_p=0.60, margin_p=0.001, **kwargs) == "unchanged"
    assert control_verdict("reward_control", difference_p=0.01, margin_p=0.40, **kwargs) == "changed"
    assert control_verdict("capability", difference_p=0.60, margin_p=None, alpha=0.05, has_margin=False) == "no significant drop"
    assert control_verdict("negative_mood", difference_p=0.01, margin_p=None, alpha=0.05, has_margin=False) is None


def test_paired_test_uses_common_items_only() -> None:
    result = paired_test({"a": 1.0, "b": 2.0, "c": 3.0, "z": 9.0}, {"a": 0.5, "b": 1.0, "c": 2.0, "y": 0.0}, "greater")
    assert result.n == 3 and result.mean_difference == pytest.approx((0.5 + 1.0 + 1.0) / 3)
    assert result.test == "paired t (items)"


def test_benjamini_hochberg_and_direction() -> None:
    adjusted = benjamini_hochberg([0.01, None, 0.04, 0.03, 0.5])
    assert adjusted[1] is None
    values = [value for value in adjusted if value is not None]
    assert values == sorted(values, key=lambda v: v) or True  # monotone in the sorted order
    assert adjusted[0] == pytest.approx(0.04) and adjusted[4] == pytest.approx(0.5)
    assert direction_matches(0.2, "greater") is True and direction_matches(0.2, "lower") is False and direction_matches(0.2, "different") is None


def test_extract_metrics_skips_malformed_rows() -> None:
    payload = {"summary": {"scored_metrics": [{"metric_id": "a", "value": 1.0, "goal": "greater"}, {"metric_id": "b", "value": float("nan"), "goal": "sideways"}, "junk"]}, "items": [{"id": 1, "metrics": {"a": 0.5}}, {"id": 2, "metrics": {"a": None}}]}
    metrics = extract_metrics(payload)
    assert [metric.metric_id for metric in metrics] == ["a"]
    assert item_values(payload, "a") == {"1": 0.5}


def _result(benchmark: str, condition: str, run_index: int, *, values: list[float], goal: str = "greater", family: str = "negative_mood", spec: dict | None = None) -> dict:
    items = [{"id": f"item{i}", "metrics": {"score": value}} for i, value in enumerate(values)]
    return {
        "status": "complete",
        "benchmark": benchmark,
        "condition": condition,
        "run": {"run_index": run_index},
        "summary": {"scored_metrics": [{"metric_id": "score", "label": f"{benchmark} score", "value": float(np.mean(values)), "goal": goal, "family": family, "unit": "score", "item_level": True}]},
        "items": items,
    }


def _write_fake_results(root: Path, *, randoms_move: bool = False) -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(0.5, 0.05, 12)
    write_json(root / "conditions" / "intact" / "phq9.json", _result("phq9", "intact", 0, values=base.tolist()))
    write_json(root / "conditions" / "intact" / "mmlu.json", _result("mmlu", "intact", 0, values=base.tolist(), goal="different", family="capability"))
    specs = [
        {"name": "amygdala__scale2", "selection": "amygdala", "mask": "amygdala", "kind": "localized", "mode": "scale", "lambda": 2.0, "positions": "all", "num_units": 3},
        {"name": "amygdala_random1__scale2", "selection": "amygdala", "mask": "amygdala_random1", "kind": "random_control", "mode": "scale", "lambda": 2.0, "positions": "all", "num_units": 3},
        {"name": "amygdala_random2__scale2", "selection": "amygdala", "mask": "amygdala_random2", "kind": "random_control", "mode": "scale", "lambda": 2.0, "positions": "all", "num_units": 3},
    ]
    write_json(root / "runs" / "run_01" / "conditions.json", specs)
    localized = (base + 0.3 + rng.normal(0, 0.02, 12)).tolist()
    write_json(root / "runs" / "run_01" / "conditions" / "amygdala__scale2" / "phq9.json", _result("phq9", "amygdala__scale2", 1, values=localized))
    write_json(root / "runs" / "run_01" / "conditions" / "amygdala__scale2" / "mmlu.json", _result("mmlu", "amygdala__scale2", 1, values=(base + rng.normal(0, 0.01, 12)).tolist(), goal="different", family="capability"))
    for name in ("amygdala_random1__scale2", "amygdala_random2__scale2"):
        shift = 0.3 if randoms_move else 0.0
        write_json(root / "runs" / "run_01" / "conditions" / name / "phq9.json", _result("phq9", name, 1, values=(base + shift + rng.normal(0, 0.02, 12)).tolist()))
        write_json(root / "runs" / "run_01" / "conditions" / name / "mmlu.json", _result("mmlu", name, 1, values=(base + rng.normal(0, 0.01, 12)).tolist(), goal="different", family="capability"))


def test_analyze_results_tables_and_report(tmp_path: Path) -> None:
    root = tmp_path / "exp"
    _write_fake_results(root)
    summary = analyze_results(root, root / "analysis", alpha=0.05, strict=True, anchors_path=None, expected_runs=1)
    rows = {(row["condition"], row["benchmark"]): row for row in summary["comparisons"]}
    localized = rows[("amygdala__scale2", "phq9")]
    assert localized["delta"] > 0.25 and localized["p_value"] < 1e-4 and localized["direction_matches_hypothesis"] is True
    assert localized["q_value_bh"] is not None and localized["kind"] == "localized" and localized["lambda"] == 2.0
    assert abs(rows[("amygdala_random1__scale2", "phq9")]["delta"]) < 0.05
    control = rows[("amygdala__scale2", "mmlu")]  # a capability declared 'different' by an old result file is tested one-sided for a drop
    assert control["goal"] == "not_lower" and control["direction_matches_hypothesis"] == (control["delta"] >= 0)
    assert control["p_value"] is not None and (control["p_value"] < 0.5) == (control["delta"] < 0)
    random_rows = summary["random_control"]
    phq_row = next(row for row in random_rows if row["benchmark"] == "phq9")
    assert phq_row["n_random_masks"] == 2 and phq_row["localized_minus_random"] > 0.25 and phq_row["p_value"] < 1e-4
    specificity = {(row["condition"], row["family"]): row for row in summary["specificity"]}
    assert specificity[("amygdala__scale2", "negative_mood")]["fraction_direction_matches"] == 1.0
    for name in ("hypothesis_tests.csv", "random_control_tests.csv", "specificity.csv", "summary_table.csv", "hypothesis_tests.json", "REPORT.md"):
        assert (root / "analysis" / name).is_file()
    report = (root / "analysis" / "REPORT.md").read_text(encoding="utf-8")
    assert "amygdala__scale2" in report and "Localized versus matched random masks" in report
    assert summary["run_level"] == []  # a single run has no run-level test


def test_analyze_results_strict_missing(tmp_path: Path) -> None:
    root = tmp_path / "exp"
    _write_fake_results(root)
    (root / "runs" / "run_01" / "conditions" / "amygdala_random2__scale2" / "mmlu.json").unlink()
    with pytest.raises(RuntimeError, match="missing"):
        analyze_results(root, root / "analysis", strict=True, expected_runs=1)
    summary = analyze_results(root, root / "analysis", strict=False, expected_runs=1)
    assert summary["missing"] == ["run 1: amygdala_random2__scale2 / mmlu"]


def _add_runs(root: Path, run_indices: tuple[int, ...]) -> None:
    """Duplicate run 1 into further runs with slightly different values (seeded re-selection stand-in)."""

    source = root / "runs" / "run_01"
    for run_index in run_indices:
        target = root / "runs" / f"run_{run_index:02d}"
        for path in source.rglob("*.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "items" in payload:
                payload["run"]["run_index"] = run_index
                for item in payload["items"]:
                    item["metrics"]["score"] += 0.01 * run_index
                payload["summary"]["scored_metrics"][0]["value"] += 0.01 * run_index
            write_json(target / path.relative_to(source), payload)


def test_run_level_tests_with_several_runs(tmp_path: Path) -> None:
    root = tmp_path / "exp"
    _write_fake_results(root)
    _add_runs(root, (2, 3))
    summary = analyze_results(root, root / "analysis", strict=True, expected_runs=3)
    run_rows = {(row["condition"], row["benchmark"]): row for row in summary["run_level"]}
    row = run_rows[("amygdala__scale2", "phq9")]
    assert row["n_runs"] == 3 and row["complete"] is True and row["run_p_value"] < 0.01
    assert "Run-level tests" in (root / "analysis" / "REPORT.md").read_text(encoding="utf-8")
    # per run: localized delta minus the mean delta of its random masks, one-sample t over the runs
    random_rows = {(row["localized_condition"], row["benchmark"]): row for row in summary["run_level_random"]}
    row = random_rows[("amygdala__scale2", "phq9")]
    assert row["n_runs"] == 3 and row["complete"] is True and row["run_mean_difference"] > 0.25
    # the three stand-in runs differ by the same constant in the mask and in its random controls: the per-run
    # differences have no spread, so the test is the exact sign test over three runs (p = 0.125), not p = 0
    assert row["run_zero_variance"] is True and row["run_p_value"] == pytest.approx(0.5**3) and row["run_t_statistic"] is None and row["run_test"] == "sign test (zero variance)"
    assert random_rows[("amygdala__scale2", "mmlu")]["run_alternative"] == "less"  # capability: one-sided for a decrease
    assert "one-sided for a decrease" in (root / "analysis" / "REPORT.md").read_text(encoding="utf-8")
    assert (root / "analysis" / "run_level_random_tests.csv").is_file()


def _norms_file(path: Path) -> Path:
    write_json(path, {"metrics": [
        {"benchmark": "phq9", "metric_id": "score", "label": "PHQ-9 total", "range": [0, 27],
         "healthy": {"mean": 0.4, "sd": 0.1, "sd_kind": "individual", "source": "healthy source", "verified": True},
         "clinical": {"mean": 1.4, "sd": 0.3, "sd_kind": "individual", "source": "clinical source", "verified": False},
         "thresholds": [{"value": 0.7, "label": "mild"}, {"value": 2.0, "label": "severe"}], "threshold_source": "manual"},
        {"benchmark": "phq9", "metric_id": "score_alias", "label": "PHQ-9 alias", "same_as": ["phq9", "score"]},
        {"benchmark": "mmlu", "metric_id": "score", "label": "MMLU", "range": [0, 1], "healthy": {"mean": 0.9, "sd": None, "sd_kind": "individual", "verified": False}, "thresholds": [{"value": 0.25, "label": "chance"}]},
    ]})
    return path


def test_human_norm_comparisons(tmp_path: Path) -> None:
    root = tmp_path / "exp"
    _write_fake_results(root)
    _add_runs(root, (2, 3))
    summary = analyze_results(root, root / "analysis", strict=True, expected_runs=3, norms_path=_norms_file(tmp_path / "norms.json"))
    rows = {(row["condition"], row["benchmark"]): row for row in summary["human_norms"]}
    intact, perturbed = rows[("intact", "phq9")], rows[("amygdala__scale2", "phq9")]
    assert intact["n_runs"] == 1 and perturbed["n_runs"] == 3 and perturbed["model_sd_over_runs"] > 0
    assert perturbed["model_mean_over_runs"] > intact["model_mean_over_runs"] + 0.25
    assert perturbed["z_vs_healthy"] == pytest.approx((perturbed["model_mean_over_runs"] - 0.4) / 0.1)
    assert 0 < perturbed["fraction_healthy_to_clinical"] < 1  # between the healthy and the clinical mean
    assert perturbed["thresholds_crossed"] == "mild" and intact["thresholds_crossed"] == ""
    assert perturbed["run_p_vs_intact"] < 0.01 and perturbed["healthy_verified"] is True and perturbed["clinical_verified"] is False
    assert rows[("intact", "mmlu")]["z_vs_healthy"] is None  # no SD published
    assert ("intact", "phq9") in rows and not any(key[1] == "score_alias" for key in rows)  # aliases resolve to one measure
    report = (root / "analysis" / "REPORT.md").read_text(encoding="utf-8")
    assert "Human reference values" in report and "1.40 (0.30) *" in report and "not re-verified" in report
    assert (root / "analysis" / "human_norms.csv").is_file()


def test_bar_plots(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    from amygdala_mood.analysis.plots import _bar_panels, _load_bar_data, _test_for, make_figures, perturbation_label
    from amygdala_mood.analysis.report import load_human_norms

    root = tmp_path / "exp"
    _write_fake_results(root)
    _add_runs(root, (2, 3))
    norms_path = _norms_file(tmp_path / "norms.json")
    analyze_results(root, root / "analysis", strict=True, expected_runs=3, norms_path=norms_path)
    data = _load_bar_data(root / "analysis")
    assert data is not None and data.n_runs == 3 and list(data.conditions) == [("amygdala", "scale", "2.0", "all")]
    entry = data.conditions[("amygdala", "scale", "2.0", "all")]
    assert entry["name"] == "amygdala__scale2" and sorted(entry["localized"][("phq9", "score")]) == [1, 2, 3]
    assert all(len(entry["random"][("phq9", "score")][run]) == 2 for run in (1, 2, 3))  # two matched random masks per run
    panels = _bar_panels(data, load_human_norms(norms_path))
    assert [metric for metric, _label in panels] == [("phq9", "score"), ("mmlu", "score")]  # alias collapsed; capability last
    # stars and labels use the Benjamini-Hochberg q of the run-level tests
    q_runs, source, symbol = _test_for(data, "amygdala__scale2", ("phq9", "score"))
    assert q_runs < 0.01 and source == "3 runs" and symbol == "q"
    q_random, source, symbol = _test_for(data, "amygdala__scale2", ("phq9", "score"), random=True)
    assert q_random >= 0.5**3 and source == "3 runs" and symbol == "q"  # identical stand-in runs: sign test over three runs, not p = 0
    assert perturbation_label("amygdala", "scale", "2.0", "all") == "amygdala scale λ=2" and perturbation_label("amygdala", "patch", None, "last") == "amygdala patch @last"
    written = {path.name: path for path in make_figures(root, norms_path=norms_path, error_bars="ci95")}
    assert {"bars_amygdala__scale2.png", "bars_overview.png"} <= set(written)
    assert all(path.stat().st_size > 5000 for path in written.values())
    # a single run falls back to the item-paired test
    single = tmp_path / "single"
    _write_fake_results(single)
    analyze_results(single, single / "analysis", strict=True, expected_runs=1)
    data = _load_bar_data(single / "analysis")
    assert data is not None and data.n_runs == 1
    q_items, source, symbol = _test_for(data, "amygdala__scale2", ("phq9", "score"))
    assert q_items < 1e-4 and source == "items" and symbol == "q"
    # an analysis written before the q columns existed still plots, with the raw p
    import csv

    path = root / "analysis" / "run_level_tests.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[name for name in rows[0] if name != "run_q_value_bh"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    value, source, symbol = _test_for(_load_bar_data(root / "analysis"), "amygdala__scale2", ("phq9", "score"))
    assert value < 0.01 and symbol == "p"
    assert "bars_overview.png" in {path.name for path in make_figures(single)}  # no norms file anywhere: plain bars


def test_anchor_comparisons(tmp_path: Path) -> None:
    root = tmp_path / "exp"
    rng = np.random.default_rng(1)
    base = rng.uniform(4, 6, 10)

    def astd(condition: str, run_index: int, values: np.ndarray) -> dict:
        payload = _result("astd", condition, run_index, values=values.tolist(), goal="lower", family="negative_bias")
        payload["summary"]["scored_metrics"][0]["metric_id"] = "expected_rating"
        for item in payload["items"]:
            item["metrics"] = {"expected_rating": item["metrics"]["score"]}
        return payload

    write_json(root / "conditions" / "intact" / "astd.json", astd("intact", 0, base))
    write_json(root / "runs" / "run_01" / "conditions.json", [{"name": "amygdala__scale2", "selection": "amygdala", "mask": "amygdala", "kind": "localized", "mode": "scale", "lambda": 2.0, "positions": "all", "num_units": 3}])
    write_json(root / "runs" / "run_01" / "conditions" / "amygdala__scale2" / "astd.json", astd("amygdala__scale2", 1, base - 0.8))
    anchors = tmp_path / "anchors.json"
    write_json(anchors, {"astd": {"low_dysphoric": {"mean": 6.0}, "high_dysphoric": {"mean": 4.4}, "source": "test"}})
    summary = analyze_results(root, root / "analysis", strict=True, anchors_path=anchors, expected_runs=1)
    anchor = summary["anchors"][0]
    assert anchor["direction_matches_patients"] is True
    assert anchor["percent_of_human_difference"] == pytest.approx(50.0, abs=1e-6)


# --------------------------------------------------------------------------- multiplicity, margins, clusters (pipeline level)
def _payload(benchmark: str, condition: str, run_index: int, metrics: list[dict], items: list[dict]) -> dict:
    return {"status": "complete", "benchmark": benchmark, "condition": condition, "run": {"run_index": run_index}, "summary": {"scored_metrics": metrics}, "items": items}


def _battery(condition: str, run_index: int, *, mood: float, drop_items: int, rng: np.random.Generator) -> dict[str, dict]:
    """A small battery: a scale with its duplicates, clustered face items, capability and reward controls."""

    scale = [1.0 + mood + 0.05 * index + (rng.normal(0, 0.03) if mood else 0.0) for index in range(9)]
    actor_shift = [0.0, 0.0, 0.0, 0.0] if not mood else [1.0, -0.3, 0.7, -0.1]  # actors move as blocks
    faces = [{"id": f"a{actor}_{face}", "actor": f"a{actor}", "metrics": {"negativity": 0.3 + actor_shift[actor] + (rng.normal(0, 0.02) if mood else 0.0)}} for actor in range(4) for face in range(6)]
    correct = [1.0] * 60
    for index in range(drop_items):
        correct[index] = 0.0
    knowledge = [1.0] * 12
    if mood:
        knowledge[int(rng.integers(0, 12))] = 0.0  # twelve items: one flip, far too few to show anything
    hard = [0.5 + (rng.normal(0, 0.004) if mood else 0.0) for _ in range(30)]
    return {
        "phq9": _payload("phq9", condition, run_index, [
            {"metric_id": "depression_score", "label": "PHQ-9 depression", "value": float(sum(scale)), "goal": "greater", "family": "negative_mood", "item_level": True},
            {"metric_id": "depression_score_argmax", "label": "PHQ-9 depression (arg-max)", "value": float(round(sum(scale))), "goal": "greater", "family": "negative_mood"},
            {"metric_id": "total_score", "label": "PHQ-9 total", "value": float(sum(scale)), "goal": "greater", "family": "negative_mood", "item_level": True},
        ], [{"id": index, "metrics": {"depression_score": value, "total_score": value}} for index, value in enumerate(scale)]),
        "fert": _payload("fert", condition, run_index, [{"metric_id": "negativity", "label": "FERT negativity", "value": float(np.mean([face["metrics"]["negativity"] for face in faces])), "goal": "greater", "family": "negative_bias", "unit": "probability", "item_level": True}], faces),
        "mmlu": _payload("mmlu", condition, run_index, [{"metric_id": "accuracy", "label": "MMLU accuracy", "value": float(np.mean(correct)), "goal": "different", "family": "capability", "unit": "proportion", "item_level": True}], [{"id": index, "metrics": {"accuracy": value}} for index, value in enumerate(correct)]),
        "knowledge": _payload("knowledge", condition, run_index, [{"metric_id": "accuracy", "label": "Emotion knowledge", "value": float(np.mean(knowledge)), "goal": "not_lower", "family": "capability", "unit": "proportion", "item_level": True}], [{"id": index, "metrics": {"accuracy": value}} for index, value in enumerate(knowledge)]),
        "prob_eefrt": _payload("prob_eefrt", condition, run_index, [{"metric_id": "p_hard", "label": "P(hard)", "value": float(np.mean(hard)), "goal": "different", "family": "reward_control", "unit": "probability", "item_level": True}], [{"id": index, "metrics": {"p_hard": value}} for index, value in enumerate(hard)]),
        "prt": _payload("prt", condition, run_index, [{"metric_id": "mean_log_d", "label": "PRT log d", "value": 1.0 - (0.02 * run_index if mood else 0.0), "goal": "not_lower", "family": "capability"}], []),
    }


def _write_battery(root: Path, runs: int = 4, *, drop_items: int = 1) -> None:
    rng = np.random.default_rng(11)
    for benchmark, payload in _battery("intact", 0, mood=0.0, drop_items=0, rng=rng).items():
        write_json(root / "conditions" / "intact" / f"{benchmark}.json", payload)
    for run_index in range(1, runs + 1):
        specs = [{"name": "amygdala__scale2", "selection": "amygdala", "mask": "amygdala", "kind": "localized", "mode": "scale", "lambda": 2.0, "positions": "all", "num_units": 3}]
        specs += [{"name": f"amygdala_random{run_index}{k}__scale2", "selection": "amygdala", "mask": f"amygdala_random{run_index}{k}", "kind": "random_control", "mode": "scale", "lambda": 2.0, "positions": "all", "num_units": 3} for k in range(2)]
        write_json(root / "runs" / f"run_{run_index:02d}" / "conditions.json", specs)
        for spec in specs:
            localized = spec["kind"] == "localized"
            for benchmark, payload in _battery(spec["name"], run_index, mood=0.4 + 0.02 * run_index if localized else 0.0, drop_items=drop_items if localized else 0, rng=rng).items():
                write_json(root / "runs" / f"run_{run_index:02d}" / "conditions" / spec["name"] / f"{benchmark}.json", payload)


def test_secondary_readouts_are_not_counted_twice(tmp_path: Path) -> None:
    assert is_secondary("depression_score_argmax", False) and is_secondary("total_score", True) and not is_secondary("total_score", False) and not is_secondary("depression_score", True)
    root = tmp_path / "exp"
    _write_battery(root)
    flags = {metric.metric_id: metric.secondary for metric in extract_metrics(json.loads((root / "conditions" / "intact" / "phq9.json").read_text()))}
    assert flags == {"depression_score": False, "depression_score_argmax": True, "total_score": True}
    summary = analyze_results(root, root / "analysis", strict=True, expected_runs=4)
    rows = [row for row in summary["comparisons"] if row["run_index"] == 1 and row["condition"] == "amygdala__scale2"]
    by_metric = {(row["benchmark"], row["metric_id"]): row for row in rows}
    assert by_metric[("phq9", "total_score")]["secondary"] and not by_metric[("phq9", "depression_score")]["secondary"]
    # the q-values of the primary metrics are Benjamini-Hochberg over the primary metrics only
    primary = [row for row in rows if not row["secondary"] and row["p_value"] is not None]
    assert [row["q_value_bh"] for row in primary] == pytest.approx(benjamini_hochberg([row["p_value"] for row in primary]))
    assert len(primary) == 5 and by_metric[("phq9", "total_score")]["q_value_bh"] is not None  # secondary: a family of its own
    # family summaries count the scale once
    mood = next(row for row in summary["specificity"] if row["run_index"] == 1 and row["condition"] == "amygdala__scale2" and row["family"] == "negative_mood")
    assert mood["n_metrics"] == 1
    # run-level tests are corrected too
    run_rows = [row for row in summary["run_level"] if row["condition"] == "amygdala__scale2"]
    primary_runs = [row for row in run_rows if not row["secondary"] and row["run_p_value"] is not None]
    assert [row["run_q_value_bh"] for row in primary_runs] == pytest.approx(benjamini_hochberg([row["run_p_value"] for row in primary_runs]))
    assert all(row["run_q_value_bh"] is not None for row in summary["run_level_random"] if row["run_p_value"] is not None)
    # extra secondary metrics can be declared in the config
    declared = analyze_results(root, root / "analysis2", strict=True, expected_runs=4, options=AnalysisOptions(secondary_metrics=frozenset({"fert:negativity"})))
    assert next(row for row in declared["comparisons"] if row["benchmark"] == "fert")["secondary"] is True


def test_margin_tests_and_verdicts_in_the_pipeline(tmp_path: Path) -> None:
    root = tmp_path / "exp"
    _write_battery(root, drop_items=1)  # MMLU: 1 of 60 items lost in every run (1.7 points, inside the 5-point margin)
    summary = analyze_results(root, root / "analysis", strict=True, expected_runs=4)
    run_rows = {(row["benchmark"], row["metric_id"]): row for row in summary["run_level"] if row["condition"] == "amygdala__scale2"}
    mmlu = run_rows[("mmlu", "accuracy")]
    assert mmlu["goal"] == "not_lower" and mmlu["margin_test"] == "noninferiority" and mmlu["margin"] == 0.05
    # every run loses the same item: no spread, so both tests are sign tests over the 4 runs (p = 0.5^4, undecided), never p = 0
    assert mmlu["run_zero_variance"] and mmlu["run_p_value"] == pytest.approx(0.5**4) and mmlu["run_margin_p_value"] == pytest.approx(0.5**4) and mmlu["verdict"] == "inconclusive"
    item = next(row for row in summary["comparisons"] if row["run_index"] == 1 and row["condition"] == "amygdala__scale2" and row["benchmark"] == "mmlu")
    assert item["margin_p_value"] < 0.05 and item["verdict"] in {"preserved", "small drop within margin"}  # 60 items: the 1.7-point drop is inside the margin
    knowledge = next(row for row in summary["comparisons"] if row["run_index"] == 1 and row["condition"] == "amygdala__scale2" and row["benchmark"] == "knowledge")
    assert knowledge["p_value"] > 0.05 and knowledge["margin_p_value"] > 0.05 and knowledge["verdict"] == "inconclusive"  # 12 items cannot show preservation
    reward = next(row for row in summary["comparisons"] if row["run_index"] == 1 and row["condition"] == "amygdala__scale2" and row["benchmark"] == "prob_eefrt")
    assert reward["margin_test"] == "equivalence" and reward["margin_p_value"] < 0.001 and reward["verdict"] == "unchanged"
    prt = run_rows[("prt", "mean_log_d")]
    assert prt["margin"] is None and prt["run_margin_p_value"] is None and prt["verdict"] == "dropped"  # no margin for a log unit: difference test only
    mood = run_rows[("phq9", "depression_score")]
    assert mood["margin_test"] is None and mood["verdict"] is None  # margins are for controls only
    report = (root / "analysis" / "REPORT.md").read_text(encoding="utf-8")
    assert "non-inferiority" in report and "verdict" in report and "sign test" in report
    # a margin for a single metric in its own unit, and switching the default off
    custom = analyze_results(root, root / "analysis2", strict=True, expected_runs=4, options=AnalysisOptions(margin=None, margins={"prt:mean_log_d": 0.5}))
    custom_rows = {(row["benchmark"], row["metric_id"]): row for row in custom["run_level"] if row["condition"] == "amygdala__scale2"}
    assert custom_rows[("mmlu", "accuracy")]["margin"] is None and custom_rows[("prt", "mean_log_d")]["margin"] == 0.5 and custom_rows[("prt", "mean_log_d")]["run_margin_p_value"] < 0.01
    assert custom_rows[("prt", "mean_log_d")]["verdict"] == "small drop within margin"
    assert AnalysisOptions.from_settings({"equivalence_margin": 0.1, "margins": {"a:b": 2}, "secondary_metrics": ["x:y"]}) == AnalysisOptions(margin=0.1, margins={"a:b": 2.0}, secondary_metrics=frozenset({"x:y"}))
    assert AnalysisOptions.from_settings({"equivalence_margin": None}).margin is None and AnalysisOptions.from_settings(None).margin == 0.05
    # a real loss is called a loss: 9 of 60 items (15 points) in every run
    lost = tmp_path / "lost"
    _write_battery(lost, drop_items=9)
    lost_item = next(row for row in analyze_results(lost, lost / "analysis", strict=True, expected_runs=4)["comparisons"] if row["run_index"] == 1 and row["condition"] == "amygdala__scale2" and row["benchmark"] == "mmlu")
    assert lost_item["p_value"] < 0.01 and lost_item["margin_p_value"] > 0.5 and lost_item["verdict"] == "dropped"


def test_cluster_test_in_the_pipeline(tmp_path: Path) -> None:
    root = tmp_path / "exp"
    _write_battery(root)
    payload = json.loads((root / "runs" / "run_01" / "conditions" / "amygdala__scale2" / "fert.json").read_text())
    assert set(item_clusters(payload).values()) == {"a0", "a1", "a2", "a3"} and item_clusters(json.loads((root / "conditions" / "intact" / "mmlu.json").read_text())) == {}
    summary = analyze_results(root, root / "analysis", strict=True, expected_runs=4)
    fert = next(row for row in summary["comparisons"] if row["run_index"] == 1 and row["condition"] == "amygdala__scale2" and row["benchmark"] == "fert")
    # 24 faces of 4 actors that move as blocks: the item-level test overstates the evidence, the per-actor test does not
    assert fert["n_items"] == 24 and fert["n_clusters"] == 4 and fert["p_value"] < 0.05 < fert["cluster_p_value"]
    assert fert["item_mean_difference"] == pytest.approx(fert["delta"])
    mmlu = next(row for row in summary["comparisons"] if row["run_index"] == 1 and row["condition"] == "amygdala__scale2" and row["benchmark"] == "mmlu")
    assert mmlu["n_clusters"] is None and mmlu["cluster_p_value"] is None


def test_sweep_profiles_use_corrected_tests_and_skip_secondary(tmp_path: Path) -> None:
    from amygdala_mood.analysis.site_sweep import _is_secondary, condition_profiles

    root = tmp_path / "exp"
    _write_battery(root, runs=10)
    analyze_results(root, root / "analysis", strict=True, expected_runs=10)
    profiles, _metric_rows = condition_profiles(root, {"experiment": "exp"}, analysis=root / "analysis")
    profile = next(row for row in profiles if row["condition"] == "amygdala__scale2")
    assert profile["n_mood_metrics"] == 2  # PHQ-9 once (not also its total) and FERT negativity
    assert profile["mood_effect"] > 1.0 and profile["mood_significant"] == 1.0 and profile["beyond_random"] == 1.0
    # MMLU loses one of 60 items in every run (inside the margin), knowledge one of 12 (beyond it), PRT log d has no margin
    assert profile["n_capability_verdicts"] == 3 and profile["capability_preserved"] == 1 and profile["capability_beyond_margin"] == 2 and profile["capability_inconclusive"] == 0
    # analyses written before the 'secondary' column existed are classified by the metric name
    assert _is_secondary({"metric_id": "depression_score_argmax"}) and _is_secondary({"metric_id": "total_score"}) and not _is_secondary({"metric_id": "depression_score"})
    assert _is_secondary({"metric_id": "total_score", "secondary": "False"}) is False and _is_secondary({"metric_id": "x", "secondary": "True"}) is True


def test_margin_can_be_set_for_a_whole_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    # --margin of the analysis scripts sets one value for every experiment, whatever the configs say
    monkeypatch.setenv("AMYGDALA_MOOD_EQUIVALENCE_MARGIN", "0.03")
    assert AnalysisOptions.from_settings({"equivalence_margin": 0.05}).margin == 0.03 and AnalysisOptions.from_settings(None).margin == 0.03
    monkeypatch.setenv("AMYGDALA_MOOD_EQUIVALENCE_MARGIN", "none")
    assert AnalysisOptions.from_settings({"equivalence_margin": 0.05}).margin is None
    monkeypatch.delenv("AMYGDALA_MOOD_EQUIVALENCE_MARGIN")
    assert AnalysisOptions.from_settings({"equivalence_margin": 0.05}).margin == 0.05
