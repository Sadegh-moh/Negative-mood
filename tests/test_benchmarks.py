from __future__ import annotations

import json
from pathlib import Path

import pytest

from amygdala_mood.analysis.metric_extraction import VALID_GOALS, extract_metrics, item_values
from amygdala_mood.benchmarks import BENCHMARKS, BatteryContext, create_benchmark
from amygdala_mood.benchmarks.common import expected_value, fit_pse
from amygdala_mood.benchmarks.scale import validate_scale
from amygdala_mood.config import load_config
from amygdala_mood.experiment.runner import _fake_asdiv_cache, _fake_capability_caches
from amygdala_mood.modeling.mock import MockRuntime
from amygdala_mood.perturbations import create_perturbation
from amygdala_mood.selection.mask_io import mask_payload
from amygdala_mood.stimuli import build_manifest, build_morphs, index_faces
from conftest import ROOT, mock_config, write_config

SCALES = {"phq9", "panas", "dass21", "cesd", "gad7", "rrs10", "masq_d30", "shaps", "dars_adapted"}


@pytest.fixture(scope="module")
def context(project: Path, tmp_path_factory: pytest.TempPathFactory) -> BatteryContext:
    config = load_config(write_config(project, mock_config(project), name="battery.yaml"))
    work = tmp_path_factory.mktemp("battery")
    morphs = build_morphs(faces_dir=project / "datasets/synthetic/KDEF", layout="kdef", out_dir=work / "morphs", intensities=[50, 100], emotions=["sad", "happy", "anger"], max_actors=2, happysad_steps=3)
    mmlu, mmmu, asdiv = work / "mmlu.jsonl", work / "mmmu.jsonl", work / "asdiv.jsonl"
    _fake_capability_caches(mmlu, mmmu, work / "mmmu_images")
    _fake_asdiv_cache(asdiv)
    return BatteryContext(
        project_root=project,
        datasets_dir=project / "datasets",
        cache_dir=work / "cache",
        n_framings=1,
        limit=4,
        checkpoint_every=2,
        max_new_tokens=16,
        morphs=morphs,
        localizer_stimuli=build_manifest(config, "localizer"),
        faces_index=index_faces(project / "datasets/synthetic/KDEF", "kdef"),
        warriner_csv=project / "datasets/synthetic/warriner.csv",
        mmlu_cache=mmlu,
        mmmu_cache=mmmu,
        asdiv_cache=asdiv,
    )


def _entries() -> list[dict]:
    entries: list[dict] = []
    for name in sorted(BENCHMARKS):
        if name == "scale":
            entries += [{"name": "scale", "id": scale, "dataset_path": f"datasets/scales/{scale}.json"} for scale in sorted(SCALES)]
        elif name == "prt":
            entries.append({"name": "prt", "n_blocks": 1, "trials_per_block": 6})
        elif name == "volatility":
            entries.append({"name": "volatility", "n_trials": 6})
        elif name == "loss_aversion":
            entries.append({"name": "loss_aversion", "n_gambles": 6})
        elif name == "mmlu_eefrt":
            entries.append({"name": "mmlu_eefrt", "n_trials": 4})
        elif name == "face_controls":
            entries.append({"name": "face_controls", "n_identity": 4, "n_emotion": 4, "n_shapes": 4})
        elif name == "language":
            entries.append({"name": "language", "n_images": 1, "max_new_tokens": 16})
        elif name == "mood_induction":
            entries.append({"name": "mood_induction", "n_images": 2})
        else:
            entries.append({"name": name})
    return entries


@pytest.mark.parametrize("entry", _entries(), ids=lambda entry: entry.get("id") or entry["name"])
def test_every_adapter_runs_and_declares_metrics(entry: dict, context: BatteryContext) -> None:
    benchmark = create_benchmark(entry["name"], entry, context)
    checkpoints: list[int] = []
    result = benchmark.run(MockRuntime(seed=3), seed=11, checkpoint=lambda items, summary: checkpoints.append(len(items)))
    payload = {"summary": result.summary, "items": result.items}
    metrics = extract_metrics(payload)
    assert metrics, f"{benchmark.result_name} declares no scored metrics"
    assert all(metric.goal in VALID_GOALS for metric in metrics)
    assert len({metric.metric_id for metric in metrics}) == len(metrics)
    assert result.items and all("id" in item for item in result.items)
    for metric in metrics:
        if metric.item_level:
            values = item_values(payload, metric.metric_id)
            assert values, f"{benchmark.result_name}:{metric.metric_id} is item-level but no item carries it"
    json.dumps(payload)  # serialisable
    assert isinstance(result.protocol, dict) and result.protocol


def test_results_are_deterministic_for_a_seed(context: BatteryContext) -> None:
    benchmark = create_benchmark("astd", {"name": "astd"}, context)
    first = benchmark.run(MockRuntime(seed=3), seed=11)
    second = benchmark.run(MockRuntime(seed=3), seed=11)
    assert first.summary == second.summary
    assert first.items == second.items


def test_perturbation_moves_mock_battery_in_hypothesised_direction(context: BatteryContext) -> None:
    runtime = MockRuntime(seed=3)
    mask = mask_payload(name="amygdala", kind="localized", units=[{"layer": 0, "unit": 3}, {"layer": 1, "unit": 5}, {"layer": 2, "unit": 7}], num_layers=4, num_units=32, site="neuron", metadata={})
    phq9 = create_benchmark("scale", {"name": "scale", "id": "phq9", "dataset_path": "datasets/scales/phq9.json"}, context)
    astd = create_benchmark("astd", {"name": "astd"}, context)
    intact_phq9 = phq9.run(runtime, seed=1).summary["total_score"]
    intact_astd = astd.run(runtime, seed=1).summary["mean_rating"]
    with create_perturbation("scale", mask=mask, lam=3.0).apply(runtime):
        up_phq9 = phq9.run(runtime, seed=1).summary["total_score"]
        up_astd = astd.run(runtime, seed=1).summary["mean_rating"]
    with create_perturbation("scale", mask=mask, lam=0.0).apply(runtime):
        down_phq9 = phq9.run(runtime, seed=1).summary["total_score"]
    assert up_phq9 > intact_phq9 > down_phq9  # more depressive endorsement when the planted units are amplified
    assert up_astd < intact_astd  # ambiguous scenarios rated more unpleasant


def test_shipped_scale_datasets_validate() -> None:
    for path in sorted((ROOT / "datasets" / "scales").glob("*.json")):
        dataset = json.loads(path.read_text(encoding="utf-8"))
        items, options, scoring = validate_scale(dataset)
        assert items and options and scoring["subscales"]
        assert isinstance(dataset.get("text_status"), str) and len(dataset["text_status"]) > 20, path.name  # provenance statement
        for item in items:
            assert item["subscale"] in scoring["subscales"], f"{path.name} item {item['id']}"


def test_validate_scale_rejects_bad_datasets() -> None:
    good = json.loads((ROOT / "datasets" / "scales" / "phq9.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        validate_scale({**good, "items": []})
    broken = json.loads(json.dumps(good))
    broken["scoring"]["subscales"]["depression"]["items"].append(999)
    with pytest.raises(ValueError):
        validate_scale(broken)


def test_common_helpers() -> None:
    assert expected_value({"1": 0.5, "3": 0.5}, {"1": 1.0, "3": 3.0}) == 2.0
    fit = fit_pse([0, 25, 50, 75, 100], [0.02, 0.1, 0.5, 0.9, 0.98])
    assert 45 < fit["pse"] < 55 and fit["slope"] > 0


def test_step_by_step_mode(context: BatteryContext) -> None:
    from dataclasses import replace

    from amygdala_mood.benchmarks.reasoning import ReasoningSettings, parse_final_answer, reasoning_prompt

    assert parse_final_answer("Step 1 ... Step 2 ...\nAnswer: B", ["A", "B", "C", "D"]) == "B"
    assert parse_final_answer("so the answer is (c).", ["A", "B", "C", "D"]) == "C"
    assert parse_final_answer("I think A at first, but Answer: D\nAnswer: A", ["A", "B", "C", "D"]) == "A"  # the last one counts
    assert parse_final_answer("The options are fear and anger; it is fear.", ["anger", "fear"]) == "fear"  # last option on the final line
    assert parse_final_answer("no idea", ["A", "B"]) is None
    prompt = reasoning_prompt("Q?\n\nA. x\nB. y\n\nReply with the letter of the correct answer only.", "Think step by step, then end with 'Answer: <{kind}>'.", kind="letter")
    assert "only" not in prompt and prompt.endswith("'Answer: <letter>'.") and "A. x\nB. y" in prompt
    settings = ReasoningSettings.from_mapping({"enabled": True, "items": 2, "max_new_tokens": 64}, {"benchmarks": ["mmlu"]})
    assert settings.applies_to("mmlu") and not settings.applies_to("mmmu") and settings.items == 2
    # MMLU: the first two cached items get the greedy step-by-step pass, every item keeps the direct metrics
    stepwise = replace(context, reasoning={"enabled": True, "benchmarks": ["mmlu", "knowledge"], "items": 2, "max_new_tokens": 64})
    result = create_benchmark("mmlu", {"name": "mmlu"}, stepwise).run(MockRuntime(seed=3), seed=11)
    metrics = {metric.metric_id: metric for metric in extract_metrics({"summary": result.summary, "items": result.items})}
    assert {"accuracy", "p_correct", "reasoning_accuracy"} <= set(metrics) and metrics["reasoning_accuracy"].value == 1.0  # the mock names the 'correct' option
    assert result.summary["num_reasoning_items"] == 2 and len(result.items) == 4
    assert [item.get("reasoning_answer") for item in result.items] == ["B", "B", None, None] and result.items[0]["reasoning"].startswith("Step 1")
    assert len(item_values({"summary": result.summary, "items": result.items}, "reasoning_accuracy")) == 2
    assert result.protocol["reasoning"]["enabled"] is True and result.protocol["reasoning"]["decoding"] == "greedy"
    # not listed -> no step-by-step pass; a benchmark entry can switch it on for itself
    plain = create_benchmark("mmmu", {"name": "mmmu"}, stepwise).run(MockRuntime(seed=3), seed=11)
    assert "reasoning_accuracy" not in {metric.metric_id for metric in extract_metrics({"summary": plain.summary, "items": plain.items})} and plain.protocol["reasoning"] is None
    own = create_benchmark("mmmu", {"name": "mmmu", "reasoning": {"benchmarks": ["mmmu"], "items": 1}}, stepwise).run(MockRuntime(seed=3), seed=11)
    assert own.summary["num_reasoning_items"] == 1
    knowledge = create_benchmark("knowledge", {"name": "knowledge"}, stepwise).run(MockRuntime(seed=3), seed=11)
    assert knowledge.summary["num_reasoning_items"] == 2 and all(item["reasoning"].startswith("Step 1") and item["reasoning_correct"] in (0.0, 1.0) for item in knowledge.items[:2])
    assert {"reasoning_accuracy"} <= {metric.metric_id for metric in extract_metrics({"summary": knowledge.summary, "items": knowledge.items})}


def test_asdiv_scoring_sources_and_modes(context: BatteryContext) -> None:
    from dataclasses import replace

    from amygdala_mood.benchmarks.asdiv import ANHEDONIA_DATASET, extract_numeric_answer, final_number, load_anhedonia_problems, numeric_answer_is_correct
    from amygdala_mood.modeling.dialogue import DialogueRecorder, DialogueSettings

    # the anhedonia pipeline's parser and tolerance
    assert extract_numeric_answer("The answer is 37.44 dollars") == 37.44 and extract_numeric_answer("12 + 5 = 17") == 17.0
    assert extract_numeric_answer("\\boxed{210}") == 210.0 and extract_numeric_answer("2 1/2 cups") == 2.5 and extract_numeric_answer("3/4") == 0.75
    assert extract_numeric_answer("first 4 then 9, so 13 apples") == 13.0 and extract_numeric_answer("none") is None
    assert numeric_answer_is_correct("Answer: 37.5", "37.44")[2] is True and numeric_answer_is_correct("40", "37.44")[2] is False
    assert numeric_answer_is_correct("0.005", "0")[2] is True and numeric_answer_is_correct("I do not know", "2")[2] is False
    assert final_number("Step 1: 7 - 5 = 2.\nAnswer: 2") == 2.0 and final_number("so the answer is 12 apples") == 12.0 and final_number("none") is None
    # the shipped problem set of the anhedonia experiments
    problems = load_anhedonia_problems(context.resolve(ANHEDONIA_DATASET))
    assert len(problems) == 384 and len({p["question"] for p in problems}) == 320
    assert sorted({p["points"] for p in problems}) == [10, 20, 30, 40] and all(p["grade"] in range(1, 7) for p in problems)
    assert all(extract_numeric_answer(p["answer"]) is not None for p in problems)
    # mode both: direct answer + step-by-step pass on the first `items` problems, both reported
    stepwise = replace(context, reasoning={"enabled": True, "mode": "both", "benchmarks": ["asdiv"], "items": 2, "max_new_tokens": 64})
    runtime = MockRuntime(seed=3)
    recorder = DialogueRecorder(DialogueSettings(enabled=True, items_per_benchmark=3, max_new_tokens=8), system_prompt="sys")
    recorder.begin(benchmark="asdiv", label="intact run=0", active=True)
    runtime.dialogue = recorder
    result = create_benchmark("asdiv", {"name": "asdiv"}, stepwise).run(runtime, seed=11)
    runtime.dialogue = None
    metrics = {metric.metric_id: metric for metric in extract_metrics({"summary": result.summary, "items": result.items})}
    assert {"accuracy", "reasoning_accuracy"} <= set(metrics) and metrics["accuracy"].family == "capability"
    assert len(result.items) == 4 and result.summary["num_direct_items"] == 4 and result.summary["num_reasoning_items"] == 2
    assert result.protocol["source"] == "anhedonia_384" and result.protocol["mode"] == "both" and result.protocol["relative_tolerance"] == 0.01
    assert result.items[0]["points"] == 30 and result.items[0]["grade"] == 3 and "accuracy_by_points" in result.summary and "direct_accuracy_on_reasoning_items" in result.summary
    assert result.items[0]["response"] and result.items[0]["reasoning"].startswith("Step 1") and result.items[3].get("reasoning") is None
    transcripts = recorder.finish()
    assert len(transcripts) == 3 and transcripts[0]["feeling"].startswith("I feel") and transcripts[0]["options"] == []
    # mode direct: no step-by-step pass; mode step_by_step: no direct readout
    direct = create_benchmark("asdiv", {"name": "asdiv"}, replace(context, reasoning={"enabled": True, "mode": "direct", "benchmarks": ["asdiv"], "items": 2})).run(MockRuntime(seed=3), seed=11)
    assert [m.metric_id for m in extract_metrics({"summary": direct.summary, "items": direct.items})] == ["accuracy"] and direct.protocol["mode"] == "direct"
    only = create_benchmark("asdiv", {"name": "asdiv"}, replace(context, reasoning={"enabled": True, "mode": "step_by_step", "benchmarks": ["asdiv"], "items": 2, "max_new_tokens": 64})).run(MockRuntime(seed=3), seed=11)
    assert [m.metric_id for m in extract_metrics({"summary": only.summary, "items": only.items})] == ["reasoning_accuracy"] and only.items[0]["correct"] is None
    mmlu_only = create_benchmark("mmlu", {"name": "mmlu"}, replace(context, reasoning={"enabled": True, "mode": "step_by_step", "benchmarks": ["mmlu"], "items": 2, "max_new_tokens": 64})).run(MockRuntime(seed=3), seed=11)
    assert [m.metric_id for m in extract_metrics({"summary": mmlu_only.summary, "items": mmlu_only.items})] == ["reasoning_accuracy"]
    # the Hugging Face sample is still available as an alternative source (the mock solves its fake problems)
    hub = create_benchmark("asdiv", {"name": "asdiv", "source": "huggingface"}, stepwise).run(MockRuntime(seed=3), seed=11)
    assert hub.protocol["source"] == "huggingface" and hub.summary["accuracy"] == 1.0 and hub.summary["reasoning_accuracy"] == 1.0
