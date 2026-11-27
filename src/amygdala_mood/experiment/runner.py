"""Orchestrate the whole experiment with the model loaded once.

Stages (every stage is resumable and validated against its inputs):

1. stimuli      build the localizer and held-out manifests (hashed)
2. activations  record pooled MLP responses once per manifest (memmaps)
3. selection    per run: localize every configured selection on the run's stimulus subsample,
                draw size- and layer-matched random masks
4. validation   held-out response profiles, overlap with mirror masks, generalisation matrix
4b. alignment   optional (alignment.enabled): do the masks represent stimuli like human amygdala neurons?
5. calibration  perturbation strengths (unit shift, perplexity, MMLU subset)
6. preparation  FERT / happy-sad morphs, MMLU / MMMU caches, control composites
7. battery      intact baseline once, then every condition (mask x mode x lambda) x benchmark
8. analysis     item-paired and run-level tests, random-control and mirror comparisons, report
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from amygdala_mood.benchmarks import BatteryContext, create_benchmark
from amygdala_mood.benchmarks.asdiv import prepare_asdiv
from amygdala_mood.benchmarks.mmlu import prepare_mmlu, prepare_mmmu
from amygdala_mood.benchmarks.reasoning import ReasoningSettings
from amygdala_mood.config import ExperimentConfig, localization_seeds
from amygdala_mood.io import read_json, write_json, write_jsonl
from amygdala_mood.modeling import DialogueRecorder, DialogueSettings, GenerationSettings, MockRuntime, load_runtime
from amygdala_mood.reproducibility import configure_reproducibility
from amygdala_mood.schemas import RunContext, result_envelope
from amygdala_mood.selection import (
    ActivationStore,
    extract_activations,
    generalization_matrix,
    load_mask,
    prepare_random_masks,
    run_selection,
    validate_mask,
)
from amygdala_mood.selection.localizer import load_condition_means
from amygdala_mood.stimuli import build_morphs, index_faces, prepare_manifest, subsample, write_manifest
from amygdala_mood.stimuli.manifest import Stimulus

from .calibration import calibrate
from .conditions import Condition, build_conditions
from .manifest import Manifest
from .paths import (
    analysis_dir,
    baseline_path,
    cache_dir,
    calibration_dir,
    condition_path,
    experiment_root,
    morphs_dir,
    run_root,
    run_stimuli_path,
    selection_dir,
    stimuli_manifest_path,
)


# --------------------------------------------------------------------------- helpers
def _benchmark_hash(entry: dict[str, Any]) -> str:
    return json.dumps(entry, sort_keys=True, default=str)


def _matches_existing(payload: dict[str, Any], *, context: RunContext, model_path: str, benchmark_config: dict[str, Any], n_framings: int, generation: dict[str, Any] | None = None, dialogue_path: Path | None = None) -> bool:
    selection = payload.get("selection", {})
    perturbation = payload.get("perturbation", {})
    recorded_generation = payload.get("generation") or {}
    return all(
        [
            payload.get("status") == "complete",
            generation is None or recorded_generation.get("system_prompt") == generation.get("system_prompt"),
            generation is None or not (generation.get("reasoning") or {}).get("enabled") or recorded_generation.get("reasoning") == generation.get("reasoning"),
            dialogue_path is None or dialogue_path.is_file(),
            payload.get("benchmark") == context.benchmark,
            payload.get("condition") == context.condition,
            payload.get("model_path") == model_path,
            payload.get("seed") == context.seed,
            payload.get("run", {}).get("run_index") == context.run_index,
            selection.get("mask_sha256") == context.mask_sha256,
            selection.get("kind") == context.selection_kind,
            perturbation.get("mode") == context.perturbation_mode,
            perturbation.get("lambda") == context.perturbation_lambda,
            perturbation.get("positions") == context.perturbation_positions,
            perturbation.get("site") == context.perturbation_site,
            payload.get("benchmark_config") == benchmark_config,
            payload.get("n_framings") == n_framings,
        ]
    )


def _run_benchmark(
    *,
    runtime: Any,
    benchmark: Any,
    benchmark_config: dict[str, Any],
    context: RunContext,
    output_path: Path,
    generation: dict[str, Any],
    n_framings: int,
    overwrite: bool,
    resume: bool,
    dialogue: DialogueRecorder | None = None,
    dialogue_active: bool = False,
) -> dict[str, Any]:
    dialogue_path = output_path.with_suffix(".dialogue.jsonl") if dialogue is not None and dialogue_active else None
    if output_path.is_file() and not overwrite:
        try:
            existing = read_json(output_path)
        except (OSError, ValueError, json.JSONDecodeError):
            existing = {}
        if resume and _matches_existing(existing, context=context, model_path=runtime.model_path, benchmark_config=benchmark_config, n_framings=n_framings, generation=generation, dialogue_path=dialogue_path):
            print(f"[skip] {output_path}")
            return existing
        if existing.get("status") == "complete":
            raise FileExistsError(f"Complete result {output_path} does not match the current configuration. Use a new experiment.id or set experiment.overwrite: true.")

    def checkpoint(items: list[dict[str, Any]], summary: dict[str, Any]) -> None:
        write_json(output_path, result_envelope(context=context, model_path=runtime.model_path, generation=generation, protocol={"checkpoint": True}, summary=summary, items=items, extra={"status": "in_progress", "benchmark_config": benchmark_config, "n_framings": n_framings}))

    configure_reproducibility(context.seed)
    if dialogue is not None:
        dialogue.begin(benchmark=benchmark.result_name, label=f"{context.condition} run={context.run_index}", active=dialogue_active)
    try:
        result = benchmark.run(runtime, seed=context.seed, checkpoint=checkpoint)
    finally:
        transcripts = dialogue.finish() if dialogue is not None else []
    extra = {"status": "complete", "benchmark_config": benchmark_config, "n_framings": n_framings, "forward_calls_total": getattr(runtime, "forward_calls", None)}
    if dialogue_path is not None:
        write_jsonl(dialogue_path, [{"condition": context.condition, "run_index": context.run_index, **entry} for entry in transcripts])
        extra["dialogue"] = {"path": dialogue_path.name, "items": len(transcripts), "agrees_with_argmax": sum(1 for entry in transcripts if entry.get("agrees_with_argmax")), "parsed": sum(1 for entry in transcripts if entry.get("parsed_choice") is not None)}
    payload = result_envelope(
        context=context,
        model_path=runtime.model_path,
        generation=generation,
        protocol=result.protocol | {"fixed_evaluation_seed": context.seed},
        summary=result.summary,
        items=result.items,
        extra=extra | result.extra,
    )
    write_json(output_path, payload)
    print(f"[done] {output_path}")
    return payload


def capability_cache_paths(config: ExperimentConfig, root: Path | None = None, use_mock: bool = False) -> tuple[Path, Path, Path]:
    """MMLU / MMMU caches (named by battery.n_control_items) live under datasets/ for real runs;
    mock runs keep their fakes inside the results directory so they can never shadow real caches."""

    n = int(config.section("battery").get("n_control_items", 500))
    if use_mock:
        if root is None:
            raise ValueError("mock cache paths need the experiment root")
        base = cache_dir(root) / "mock_capability"
        return base / f"mmlu_{n}.jsonl", base / f"mmmu_{n}.jsonl", base / "images"
    return config.path(f"datasets/MMLU_cache/mmlu_{n}.jsonl"), config.path(f"datasets/MMMU_cache/mmmu_{n}.jsonl"), config.path("datasets/MMMU_cache/images")


def asdiv_cache_path(config: ExperimentConfig, root: Path | None = None, use_mock: bool = False) -> Path:
    """ASDiv problems sampled once per battery.n_control_items (mock runs: inside the results directory)."""

    n = int(config.section("battery").get("n_control_items", 500))
    if use_mock:
        if root is None:
            raise ValueError("mock cache paths need the experiment root")
        return cache_dir(root) / "mock_capability" / f"asdiv_{n}.jsonl"
    return config.path(f"datasets/ASDiv_cache/asdiv_{n}.jsonl")


def _fake_asdiv_cache(path: Path) -> None:
    if not path.is_file():
        rows = [{"id": index, "question": f"Tom has {index + 3} apples and gives away {index}. How many apples does Tom keep?", "answer": "3", "solution_type": "Subtraction", "formula": f"{index + 3}-{index}=3"} for index in range(8)]
        write_jsonl(path, rows)


def _fake_capability_caches(mmlu_path: Path, mmmu_path: Path, image_dir: Path) -> None:
    """Tiny stand-in MMLU/MMMU caches for mock runs (no network); never written below datasets/."""

    from PIL import Image

    if not mmlu_path.is_file():
        rows = []
        for index in range(12):
            subject = ["astronomy", "law", "biology"][index % 3]
            rows.append({"id": index, "subject": subject, "question": f"Mock question {index}: which option is labelled correct?", "choices": ["wrong", "correct", "also wrong", "nope"], "answer": 1})
        write_jsonl(mmlu_path, rows)
    if not mmmu_path.is_file():
        image_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for index in range(6):
            path = image_dir / f"mock_{index}.png"
            Image.new("RGB", (16, 16), (index * 30, 100, 150)).save(path)
            rows.append({"id": f"mock_{index}", "subject": "Art", "question": f"Mock image question {index}", "options": ["A thing", "correct thing", "other"], "answer": "B", "image": str(path)})
        write_jsonl(mmmu_path, rows)


def _prepare_battery(config: ExperimentConfig, runtime: Any, root: Path, localizer_stimuli: list[Stimulus], dialogue_settings: DialogueSettings, generation_settings: GenerationSettings, *, seed: int, use_mock: bool) -> tuple[BatteryContext, list[tuple[dict[str, Any], Any]], DialogueRecorder | None]:
    """Morphs, capability caches, the battery context, the adapters and the dialogue recorder (shared by every battery path)."""

    morphs_payload = None
    faces_index = None
    morph_config = config.section("morphs")
    if morph_config.get("faces_set"):
        faces_entry = next(entry for entry in config.stimulus_sets("localizer") if entry["name"] == morph_config["faces_set"])
        sessions = tuple(str(value).upper() for value in faces_entry.get("sessions", ["A"]))
        faces_index = index_faces(config.path(faces_entry["dir"]), str(faces_entry.get("layout", "kdef")), sessions=sessions)
        morphs_payload = build_morphs(
            faces_dir=config.path(faces_entry["dir"]),
            layout=str(faces_entry.get("layout", "kdef")),
            out_dir=morphs_dir(root),
            method=str(morph_config.get("method", "dissolve")),
            intensities=[int(value) for value in morph_config.get("intensities", [])] or None,
            emotions=[str(value) for value in morph_config.get("emotions", [])] or None,
            max_actors=int(morph_config.get("max_actors", 0) or 0),
            happysad_steps=int(morph_config.get("happysad_steps", 10)),
            sessions=sessions,
        )
        print(f"Morphs: {len(morphs_payload['fert']['items'])} FERT trials, {len(morphs_payload['happysad']['items'])} happy-sad trials")
    battery = config.section("battery")
    benchmark_entries = config.benchmarks()
    names = {str(entry["name"]) for entry in benchmark_entries}
    mmlu_cache, mmmu_cache, mmmu_images = capability_cache_paths(config, root, use_mock)
    asdiv_cache = asdiv_cache_path(config, root, use_mock)
    asdiv_from_hub = any(str(entry.get("source", "anhedonia_384")).lower() == "huggingface" for entry in benchmark_entries if str(entry["name"]) == "asdiv")
    if use_mock:
        _fake_capability_caches(mmlu_cache, mmmu_cache, mmmu_images)
        if asdiv_from_hub:
            _fake_asdiv_cache(asdiv_cache)
    else:
        if asdiv_from_hub and not asdiv_cache.is_file():
            prepare_asdiv(asdiv_cache, n=int(battery.get("n_control_items", 500)), seed=seed, cache_dir=str(asdiv_cache.parent))
        # The cache directories double as the Hugging Face `datasets` cache, so copies of
        # datasets/MMLU_cache and datasets/MMMU_cache from the previous project avoid a download.
        if names & {"mmlu", "mmlu_eefrt"} and not mmlu_cache.is_file():
            prepare_mmlu(mmlu_cache, n=int(battery.get("n_control_items", 500)), seed=seed, cache_dir=str(mmlu_cache.parent))
        if "mmmu" in names and not mmmu_cache.is_file():
            prepare_mmmu(mmmu_cache, mmmu_images, n=int(battery.get("n_control_items", 500)), seed=seed, cache_dir=str(mmmu_cache.parent))
    words_entries = [entry for entry in config.stimulus_sets("localizer") if entry.get("kind") == "words"]
    context = BatteryContext(
        project_root=config.project_root,
        datasets_dir=config.path("datasets"),
        cache_dir=cache_dir(root),
        n_framings=int(battery.get("n_framings", 2)),
        limit=int(battery.get("limit", 0)),
        checkpoint_every=int(battery.get("checkpoint_every", 25)),
        max_new_tokens=int(generation_settings.max_new_tokens),
        system_prompt=generation_settings.system_prompt,
        morphs=morphs_payload,
        localizer_stimuli=localizer_stimuli,
        faces_index=faces_index,
        warriner_csv=config.path(words_entries[0]["norms_csv"]) if words_entries else None,
        mmlu_cache=mmlu_cache if mmlu_cache.is_file() else None,
        mmmu_cache=mmmu_cache if mmmu_cache.is_file() else None,
        asdiv_cache=asdiv_cache if asdiv_cache.is_file() else None,
        reasoning=dict(battery.get("reasoning") or {}),
    )
    benchmarks = [(entry, create_benchmark(str(entry["name"]), entry, context)) for entry in benchmark_entries]
    dialogue = DialogueRecorder(dialogue_settings, system_prompt=generation_settings.system_prompt) if dialogue_settings.enabled else None
    runtime.dialogue = dialogue  # three-turn transcripts (choice / why / feeling) next to the scores
    if dialogue is not None:
        print(f"Dialogue transcripts: {dialogue_settings.items_per_benchmark or 'all'} items per benchmark, greedy, random masks {'included' if dialogue_settings.include_random_masks else 'excluded'}")

    return context, benchmarks, dialogue


def _run_intact_battery(runtime: Any, benchmarks: list[tuple[dict[str, Any], Any]], context: BatteryContext, root: Path, manifest: Manifest, generation: dict[str, Any], dialogue: DialogueRecorder | None, *, experiment_id: str, seed: int, overwrite: bool, resume: bool) -> None:
    """The intact model through every benchmark (condition 'intact', run 0)."""

    for entry, benchmark in benchmarks:
        job = f"baseline:{benchmark.result_name}"
        manifest.update(job, status="running")
        context_fields = RunContext(experiment_id=experiment_id, benchmark=benchmark.result_name, condition="intact", seed=seed, run_index=0)
        _run_benchmark(runtime=runtime, benchmark=benchmark, benchmark_config=entry, context=context_fields, output_path=baseline_path(root, benchmark.result_name), generation=generation, n_framings=context.n_framings, overwrite=overwrite, resume=resume, dialogue=dialogue, dialogue_active=dialogue is not None)
        manifest.update(job, status="complete")


def _run_baseline_battery(config: ExperimentConfig, runtime: Any, root: Path, manifest: Manifest, localizer_stimuli: list[Stimulus], generation: dict[str, Any], dialogue_settings: DialogueSettings, generation_settings: GenerationSettings, *, experiment_id: str, seed: int, use_mock: bool, overwrite: bool, resume: bool) -> None:
    """Baseline-only run: the intact battery under the configured system prompt, nothing else."""

    context, benchmarks, dialogue = _prepare_battery(config, runtime, root, localizer_stimuli, dialogue_settings, generation_settings, seed=seed, use_mock=use_mock)
    _run_intact_battery(runtime, benchmarks, context, root, manifest, generation, dialogue, experiment_id=experiment_id, seed=seed, overwrite=overwrite, resume=resume)
    runtime.dialogue = None


def write_baseline_summary(root: Path) -> Path:
    """analysis/baseline_summary.csv + .json: every scored metric of the intact results."""

    from amygdala_mood.analysis.metric_extraction import extract_metrics

    rows = []
    for path in sorted((root / "conditions" / "intact").glob("*.json")):
        payload = read_json(path)
        if payload.get("status") != "complete":
            continue
        for metric in extract_metrics(payload):
            rows.append({"benchmark": path.stem, "metric_id": metric.metric_id, "label": metric.label, "value": metric.value, "family": metric.family, "goal": metric.goal, "unit": metric.unit, "item_level": metric.item_level, "system_prompt": (payload.get("generation") or {}).get("system_prompt")})
    output = analysis_dir(root)
    output.mkdir(parents=True, exist_ok=True)
    import csv

    with (output / "baseline_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["benchmark", "metric_id", "label", "value", "family", "goal", "unit", "item_level", "system_prompt"])
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "baseline_summary.json", {"experiment_root": str(root), "metrics": rows})
    return output / "baseline_summary.csv"


# --------------------------------------------------------------------------- main entry
STAGES = ("stimuli", "localize", "calibrate", "battery", "analysis")


def run_experiment(config: ExperimentConfig, *, mock: bool = False, skip_analysis: bool = False, until: str = "analysis", baseline_only: bool | None = None) -> Path:
    """Run the experiment up to and including stage ``until`` (one of STAGES).

    ``baseline_only`` (or ``experiment.baseline_only: true``) runs the intact model through the
    battery under the configured system prompt and nothing else: no activations, localization,
    calibration or perturbed conditions. The results land in ``conditions/intact/`` and a summary
    table in ``analysis/baseline_summary.csv``; ``scripts/compare_baselines.py`` tests two such runs
    (e.g. two system prompts) against each other.
    """

    if until not in STAGES:
        raise ValueError(f"until must be one of {STAGES}")
    stop_at = STAGES.index(until)
    experiment = config.section("experiment")
    experiment_id = str(experiment["id"])
    if baseline_only is None:
        baseline_only = bool(experiment.get("baseline_only", False))
    seed = int(experiment["seed"])
    overwrite = bool(experiment.get("overwrite", False))
    resume = bool(experiment.get("resume", True))
    results_root = config.path(config.data.get("results_root", "results"))
    root = experiment_root(results_root, experiment_id)
    manifest = Manifest(root / "manifest.json", experiment_id)
    model_config = dict(config.section("model"))
    extraction = config.section("extraction")
    site = str(extraction.get("site", "neuron"))
    readouts = [str(value) for value in extraction.get("readouts", ["img", "last", "stim"])]
    generation_settings = GenerationSettings.from_mapping(config.section("generation"))
    dialogue_settings = DialogueSettings.from_mapping(config.section("generation").get("dialogue"))
    generation = {"max_new_tokens": generation_settings.max_new_tokens, "system_prompt": generation_settings.system_prompt, "decoding": "greedy; option probabilities teacher-forced", "dialogue": dialogue_settings.to_dict(), "reasoning": ReasoningSettings.from_mapping(config.section("battery").get("reasoning")).to_dict()}
    use_mock = mock or str(model_config.get("path", "")).lower() == "mock"

    # ---- 1. stimuli
    manifest.update("stimuli", status="running")
    localizer_stimuli, localizer_summary = prepare_manifest(config, "localizer", stimuli_manifest_path(root, "localizer"), overwrite=overwrite)
    heldout_stimuli: list[Stimulus] = []
    heldout_summary: dict[str, Any] | None = None
    if config.stimulus_sets("heldout"):
        heldout_stimuli, heldout_summary = prepare_manifest(config, "heldout", stimuli_manifest_path(root, "heldout"), overwrite=overwrite)
    write_json(root / "stimuli" / "summary.json", {"localizer": localizer_summary, "heldout": heldout_summary})
    manifest.update("stimuli", status="complete", localizer=localizer_summary["counts"], heldout=(heldout_summary or {}).get("counts"))
    print(f"Stimuli: localizer {localizer_summary['num_stimuli']} ({localizer_summary['counts']}); held-out {len(heldout_stimuli)}")
    if stop_at == 0:
        return root

    run_seeds = localization_seeds(config)
    resampling = config.section("resampling")
    fraction = resampling.get("sample_fraction")

    # ---- 2. runtime
    configure_reproducibility(seed)
    if use_mock:
        runtime: Any = MockRuntime(seed=seed, image_side=int(model_config.get("image_side", 448)))
        print("Using the mock runtime (no model)")
    else:
        model_path = config.path(model_config.pop("path"))
        print(f"Loading model once: {model_path}")
        runtime = load_runtime(model_path, model_config)
    runtime.system_prompt = generation_settings.system_prompt  # every scored item, generation and chat turn
    if baseline_only:
        print(f"Baseline only: intact model, system prompt = {generation_settings.system_prompt!r}")
        try:
            _run_baseline_battery(config, runtime, root, manifest, localizer_stimuli, generation, dialogue_settings, generation_settings, experiment_id=experiment_id, seed=seed, use_mock=use_mock, overwrite=overwrite, resume=resume)
        except BaseException as exc:
            manifest.update("experiment", status="failed", error=repr(exc))
            raise
        finally:
            runtime.close()
        manifest.update("experiment", status="complete_baseline_only")
        write_baseline_summary(root)
        print(f"Baseline summary: {analysis_dir(root) / 'baseline_summary.csv'}")
        return root
    try:
        # ---- 3. activations (once per manifest; runs reuse the extraction)
        manifest.update("activations", status="running")
        localizer_store = extract_activations(runtime, localizer_stimuli, root / "activations" / "localizer", site=site, readouts=readouts, overwrite=overwrite)
        heldout_store: ActivationStore | None = None
        if heldout_stimuli:
            heldout_store = extract_activations(runtime, heldout_stimuli, root / "activations" / "heldout", site=site, readouts=readouts, overwrite=overwrite)
        manifest.update("activations", status="complete", num_layers=localizer_store.num_layers, num_units=localizer_store.num_units, image_tokens=localizer_store.meta.get("num_image_tokens"))
        print(f"Activations: {localizer_store.num_layers} layers x {localizer_store.num_units} units, image tokens per stimulus: {localizer_store.meta.get('num_image_tokens')}")

        # ---- 4. selections, random controls, validation, calibration (per run)
        validation_config = config.section("validation")
        calibration_config = config.section("calibration")
        selection_names = [entry["name"] for entry in config.selections()]
        per_run: dict[int, dict[str, Any]] = {}
        for run_index, localization_seed in enumerate(run_seeds, 1):
            run_stimuli = subsample(localizer_stimuli, seed=localization_seed, fraction=None if fraction is None else float(fraction))
            run_ids = {stimulus.stimulus_id for stimulus in run_stimuli}
            run_manifest_path = run_stimuli_path(root, run_index, "localizer")
            if run_manifest_path.is_file() and not overwrite:
                existing_ids = {json.loads(line)["stimulus_id"] for line in run_manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()}
                if existing_ids != run_ids:
                    raise FileExistsError(f"Existing run stimulus sample differs from the seeded draw: {run_manifest_path}")
            else:
                write_manifest(run_manifest_path, run_stimuli)
            store = localizer_store.restricted_to(run_ids) if fraction is not None else localizer_store
            selection_dirs: dict[str, Path] = {}
            random_paths: dict[str, list[Path]] = {}
            masks: dict[str, dict[str, Any]] = {}
            for spec in config.selections():
                name = str(spec["name"])
                directory = selection_dir(root, run_index, name)
                job = f"select:run={run_index}:{name}"
                manifest.update(job, status="running")
                if (directory / "mask.json").is_file() and not overwrite:
                    mask = load_mask(directory / "mask.json")
                    if (
                        mask["metadata"].get("activations_content_sha256") != localizer_store.meta.get("content_sha256")
                        or mask["metadata"].get("model_path") != localizer_store.meta.get("model_path")
                        or mask["metadata"].get("seed") != localization_seed
                    ):
                        raise FileExistsError(f"Existing mask does not match the current activations/model/seed: {directory / 'mask.json'}")
                    print(f"[skip] selection {name} run {run_index}: {mask['num_selected']} units")
                else:
                    print(f"Localizing {name} (run {run_index}, seed {localization_seed}) on {spec['sets']} ...")
                    mask = run_selection(store, spec, out_dir=directory, seed=localization_seed, site=site)
                    print(f"  -> {mask['num_selected']} units; {mask['metadata']['rule']['text']}")
                if mask["num_selected"] < 1:
                    raise RuntimeError(f"Selection {name} chose zero units; loosen its rule")
                controls = spec.get("random_controls", {"count": 2, "match_layers": True})
                alive = np.load(directory / "unit_stats.npz")["alive"]
                random_paths[name] = prepare_random_masks(directory, count=int(controls.get("count", 2)), match_layers=bool(controls.get("match_layers", True)), seed_offset=1_000_000 + run_index * 1_000 + 100 * selection_names.index(name), alive=alive, overwrite=overwrite)
                selection_dirs[name] = directory
                masks[name] = mask
                manifest.update(job, status="complete", num_units=mask["num_selected"], random_masks=len(random_paths[name]))

            validation_report: dict[str, Any] = {}
            if bool(validation_config.get("enabled", True)):
                target_store = heldout_store if str(validation_config.get("heldout_manifest", "heldout")) == "heldout" else store
                if target_store is not None:
                    to_validate = validation_config.get("masks") or selection_names
                    others = validation_config.get("other_masks") or []
                    for name in to_validate:
                        path = selection_dirs[name] / "validation.json"
                        if path.is_file() and not overwrite:
                            validation_report[name] = read_json(path)
                            continue
                        report = validate_mask(
                            target_store,
                            masks[name],
                            random_masks=[load_mask(p) for p in random_paths[name]],
                            other_masks={other: masks[other] for other in others if other != name},
                        )
                        write_json(path, report)
                        validation_report[name] = report
                        for set_name, entry in report["sets"].items():
                            if "effect_size_d" in entry and entry["effect_size_d"] is not None:
                                random_d = entry.get("random_effect_size_d_mean")
                                print(f"  validation {name} on {set_name}: d={entry['effect_size_d']:+.2f} SI={entry['selectivity_index']:+.3f}" + (f" (random d {random_d:+.2f}, beats random: {entry.get('beats_random')})" if random_d is not None else ""))
                    matrix_config = validation_config.get("generalization_matrix", {})
                    matrix_path = run_root(root, run_index) / "selection" / "generalization_matrix.json"
                    if bool(matrix_config.get("enabled", True)) and not (matrix_path.is_file() and not overwrite):
                        rows = generalization_matrix(store, target_store, topk_pct=float(matrix_config.get("topk_pct", 0.5)), n_random=int(matrix_config.get("n_random", 20)), seed=localization_seed)
                        write_json(matrix_path, {"rows": rows, "topk_pct": float(matrix_config.get("topk_pct", 0.5))})

            calibration_result: dict[str, Any] | None = None
            if bool(calibration_config.get("enabled", True)) and stop_at >= 2:
                mask_name = str(calibration_config.get("mask") or selection_names[0])
                neutral = read_json(config.path("datasets/text/neutral_text.json"))["sentences"] if config.path("datasets/text/neutral_text.json").is_file() else []
                mmlu_cache, mmmu_cache, mmmu_images = capability_cache_paths(config, root, use_mock)
                if use_mock:
                    _fake_capability_caches(mmlu_cache, mmmu_cache, mmmu_images)
                elif not mmlu_cache.is_file():
                    prepare_mmlu(mmlu_cache, n=int(config.section("battery").get("n_control_items", 500)), seed=seed, cache_dir=str(mmlu_cache.parent))
                calibration_result = calibrate(
                    runtime,
                    mask=masks[mask_name],
                    condition_means=load_condition_means(selection_dirs[mask_name]),
                    stimuli=run_stimuli,
                    out_dir=calibration_dir(root, run_index),
                    modes=[str(value) for value in calibration_config.get("modes", ["scale", "shift"])],
                    lambdas=[float(value) for value in calibration_config.get("lambdas", [0.0, 2.0, 4.0])],
                    n_stimuli=int(calibration_config.get("n_stimuli", 20)),
                    n_mmlu=int(calibration_config.get("n_mmlu", 50)),
                    mmlu_cache=mmlu_cache,
                    neutral_sentences=neutral,
                    site=site,
                    readouts=readouts,
                    positions=str(config.section("perturbations").get("positions", "all")),
                    max_perplexity_ratio=float(calibration_config.get("max_perplexity_ratio", 1.1)),
                    max_mmlu_drop=float(calibration_config.get("max_mmlu_drop", 0.03)),
                    overwrite=overwrite,
                )
                print(f"Calibration run {run_index}: recommended {calibration_result['recommended']}")
            per_run[run_index] = {"seed": localization_seed, "stimuli": run_stimuli, "selection_dirs": selection_dirs, "random_paths": random_paths, "masks": masks, "calibration": calibration_result}
        # ---- 5b. neural alignment of the localized masks (no perturbation; activations cached per model and site)
        if bool(config.section("alignment").get("enabled", False)):
            from amygdala_mood.alignment import align_experiment

            manifest.update("alignment", status="running")
            alignment = align_experiment(config, root, runtime=runtime, use_mock=use_mock, overwrite=overwrite)
            manifest.update("alignment", status="complete", tests=alignment["tests"])
            print(f"Alignment: {', '.join(alignment['tests'])} -> {alignment.get('analysis')}")
        if stop_at <= 2:
            manifest.update("experiment", status=f"stopped_after_{until}")
            return root

        # ---- 6. preparation for the battery
        context, benchmarks, dialogue = _prepare_battery(config, runtime, root, localizer_stimuli, dialogue_settings, generation_settings, seed=seed, use_mock=use_mock)

        # ---- 7. battery: intact baseline once
        _run_intact_battery(runtime, benchmarks, context, root, manifest, generation, dialogue, experiment_id=experiment_id, seed=seed, overwrite=overwrite, resume=resume)
        # ---- 7b. conditions per run
        for run_index, run_state in per_run.items():
            conditions: list[Condition] = build_conditions(
                perturbation_config=config.section("perturbations"),
                selection_dirs=run_state["selection_dirs"],
                random_mask_paths=run_state["random_paths"],
                site=site,
                calibration=run_state["calibration"],
            )
            write_json(root / "runs" / f"run_{run_index:02d}" / "conditions.json", [{"name": c.name, "selection": c.selection_name, "mask": c.mask_name, "kind": c.kind, "num_units": c.num_units, "mask_sha256": c.mask_sha256, **c.perturbation.metadata()} for c in conditions])
            print(f"Run {run_index}: {len(conditions)} perturbed conditions x {len(benchmarks)} benchmarks")
            for condition in conditions:
                with condition.perturbation.apply(runtime):
                    for entry, benchmark in benchmarks:
                        job = f"condition:run={run_index}:{condition.name}:{benchmark.result_name}"
                        manifest.update(job, status="running")
                        run_context = RunContext(experiment_id=experiment_id, benchmark=benchmark.result_name, condition=condition.name, seed=seed, run_index=run_index, localization_seed=run_state["seed"], **condition.context_fields())
                        record = dialogue is not None and (condition.kind != "random_control" or dialogue_settings.include_random_masks)
                        _run_benchmark(runtime=runtime, benchmark=benchmark, benchmark_config=entry, context=run_context, output_path=condition_path(root, run_index, condition.name, benchmark.result_name), generation=generation, n_framings=context.n_framings, overwrite=overwrite, resume=resume, dialogue=dialogue, dialogue_active=record)
                        manifest.update(job, status="complete")
        runtime.dialogue = None
    except BaseException as exc:
        manifest.update("experiment", status="failed", error=repr(exc))
        raise
    finally:
        runtime.close()
    manifest.update("experiment", status="complete")

    # ---- 8. analysis
    analysis_config = config.section("analysis")
    if bool(analysis_config.get("run_after_experiment", True)) and not skip_analysis and stop_at >= 4:
        from amygdala_mood.analysis import AnalysisOptions, analyze_results

        anchors = config.path(str(analysis_config.get("anchors_path", "datasets/human_anchors.json")))
        norms = config.path(str(analysis_config.get("norms_path", "datasets/human_norms.json")))
        analyze_results(root, analysis_dir(root), alpha=float(analysis_config.get("alpha", 0.05)), strict=bool(analysis_config.get("strict", True)), anchors_path=anchors if anchors.is_file() else None, expected_runs=len(run_seeds), norms_path=norms if norms.is_file() else None, options=AnalysisOptions.from_settings(analysis_config))
    return root
