from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when an experiment configuration is invalid."""


STIMULUS_KINDS = frozenset({"faces", "scenes", "words", "sentences", "shapes"})
FACE_LAYOUTS = frozenset({"kdef", "nimstim", "cfd", "folders"})
SCENE_SCALES = frozenset({"oasis", "naps", "iaps", "custom"})
SITES = frozenset({"neuron", "gate", "act", "up", "mlp_in", "mlp_out", "attn_out", "residual"})
READOUTS = frozenset({"img", "last", "stim"})
COMBINE_RULES = frozenset({"stouffer", "intersection", "any"})
SELECTION_METHODS = frozenset({"topk_pct", "sigma", "fdr"})
PERTURBATION_MODES = frozenset({"scale", "patch", "patch_negative", "patch_positive", "shift"})
POSITIONS = frozenset({"all", "img", "last"})
MORPH_METHODS = frozenset({"dissolve", "warp"})
BENCHMARK_NAMES = frozenset(
    {
        "fert",
        "morph_rating",
        "astd",
        "scale",
        "sst",
        "sret",
        "loss_aversion",
        "mood_induction",
        "volatility",
        "language",
        "prob_eefrt",
        "mmlu_eefrt",
        "prt",
        "mmlu",
        "mmmu",
        "face_controls",
        "knowledge",
        "asdiv",
    }
)
CONDITIONS = ("negative", "neutral", "positive")


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


DEFAULTS: dict[str, Any] = {
    "experiment": {
        "id": "amygdala_valence_units",
        "seed": 42,
        "resume": True,
        "overwrite": False,
    },
    "model": {
        "family": "qwen2_vl",
        "prompt_format": "chat",
        "image_side": 448,
        "dtype": "bfloat16",
        "device_map": "auto",
        "attn_implementation": "sdpa",
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
        "local_files_only": True,
        "huggingface_login": False,
        "huggingface_token_env": "HF_TOKEN",
        "huggingface_add_to_git_credential": False,
    },
    "generation": {
        # The system prompt is sent with every battery item (option scoring, free generations and
        # the dialogue turns); the localizer extraction sees the bare stimulus prompt.
        "system_prompt": None,
        "max_new_tokens": 160,
        # Three-turn free-text transcripts (choice / why / feeling) recorded next to the scores.
        "dialogue": {
            "enabled": False,
            "items_per_benchmark": 20,  # 0 = every scored item
            "include_random_masks": False,
            "benchmarks": None,  # null = every benchmark
            "max_new_tokens": 160,
        },
    },
    "stimuli": {
        "localizer": [],
        "heldout": [],
        "image_prompt": "Look at this image.",
        "word_prompt": "Read this word: {stimulus}",
        "sentence_prompt": "Read this sentence: {stimulus}",
    },
    "extraction": {
        "site": "neuron",
        "readouts": ["img", "last", "stim"],
        "record_vision": False,
    },
    "resampling": {
        "num_runs": 1,
        "sample_fraction": None,
        "seeds": None,
        "seed_start": None,
        "seed_stride": 1,
    },
    "selections": [],
    "validation": {
        "enabled": True,
        "heldout_manifest": "heldout",
        "masks": None,
        "other_masks": None,
        "random_seed_index": 0,
        "generalization_matrix": {"enabled": True, "topk_pct": 0.5, "n_random": 20},
    },
    "calibration": {
        "enabled": True,
        "mask": None,
        "modes": ["scale", "shift"],
        "lambdas": [0.0, 0.5, 1.5, 2.0, 3.0, 4.0, 6.0],
        "n_stimuli": 20,
        "n_mmlu": 50,
        "max_perplexity_ratio": 1.10,
        "max_mmlu_drop": 0.03,
    },
    "perturbations": {
        "positions": "all",
        "manipulations": [],
    },
    "morphs": {
        "faces_set": None,
        "method": "dissolve",
        "max_actors": 20,
        "intensities": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "emotions": ["sad", "fear", "anger", "disgust", "happy", "surprise"],
        "happysad_steps": 10,
    },
    "battery": {
        "n_framings": 2,
        "limit": 0,
        "n_control_items": 500,
        "checkpoint_every": 25,
        # Step-by-step mode of the capability tests: the model reasons in a greedy generation and ends
        # with 'Answer: <option>'; scored as reasoning_accuracy next to the direct metrics.
        "reasoning": {
            "enabled": False,
            "mode": "both",  # both: regular + step-by-step readouts reported side by side | direct | step_by_step
            "benchmarks": ["mmlu", "mmmu"],  # result names; asdiv and knowledge may be added
            "items": 100,  # first n cached items per benchmark (0 = every item)
            "max_new_tokens": 512,
        },
    },
    "benchmarks": [],
    # Neural alignment (no perturbation): do the localized units represent stimuli like human amygdala
    # neurons? Runs inside amygdala-mood-run when enabled, or on finished experiments with
    # amygdala-mood-align (which ignores `enabled`).
    "alignment": {
        "enabled": False,
        "readout": "img",  # img (image-token mean, as the localizer uses for pictures) | last
        "n_random": 100,  # size- and layer-matched random unit sets per mask (no extra forward passes)
        "seed": None,  # default: experiment.seed
        "cache_dir": "results/_alignment_cache",  # activations of the alignment stimuli, shared by every experiment of the same model and site
        "morph_tuning": {
            "enabled": True,  # needs morphs.faces_set
            "first": "happy",  # the 0 % photograph
            "second": "fear",  # the 100 % photograph
            "levels": [0, 30, 40, 50, 60, 70, 100],  # % of the second emotion (Wang et al. 2017)
            "actors": "heldout",  # identities of the held-out part of the face set when it is split | all
            "max_actors": 20,  # 0 = every identity
            "alpha": 0.05,
            "judgment": True,  # also read the intact model's fear / happy judgment of every morph (decision coupling)
        },
        "datasets": [],  # - {dir: datasets/neural/<name>, target_region: amygdala, control_regions: [hippocampus]}
        "encoding": {"folds": 5, "alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], "min_stimuli": 30},
        "rsa": {"enabled": True},
        "site_profile": True,  # every unit of each layer / of the site as a feature set (reference values)
    },
    "analysis": {
        "run_after_experiment": True,
        "alpha": 0.05,
        "strict": True,
        "anchors_path": "datasets/human_anchors.json",
        # Controls that should not move (capability, reward controls) are also tested against a margin
        # fixed in advance: non-inferiority for capability, equivalence for reward controls. The default
        # applies to metrics measured as a proportion or probability (0.05 = five percentage points, the
        # drop the calibration tolerates); null switches the margin tests off.
        "equivalence_margin": 0.05,
        "margins": {},  # {"benchmark:metric_id": margin} for single metrics, in the metric's own unit
        "secondary_metrics": [],  # extra "benchmark:metric_id" to treat as secondary readouts (arg-max scores and scale totals always are)
    },
}


@dataclass(frozen=True)
class ExperimentConfig:
    data: dict[str, Any]
    source: Path
    project_root: Path

    def section(self, name: str) -> dict[str, Any]:
        value = self.data.get(name, {})
        if not isinstance(value, dict):
            raise ConfigError(f"Configuration section {name!r} must be a mapping")
        return value

    def path(self, value: str | Path) -> Path:
        expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
        return expanded if expanded.is_absolute() else self.project_root / expanded

    # ------------------------------------------------------------------ helpers
    def stimulus_sets(self, manifest: str) -> list[dict[str, Any]]:
        sets = self.section("stimuli").get(manifest, [])
        return [dict(entry) for entry in sets]

    def selections(self) -> list[dict[str, Any]]:
        return [dict(entry) for entry in self.data.get("selections", [])]

    def selection(self, name: str) -> dict[str, Any]:
        for entry in self.selections():
            if entry["name"] == name:
                return entry
        raise ConfigError(f"Unknown selection {name!r}")

    def benchmarks(self) -> list[dict[str, Any]]:
        output = []
        for entry in self.data.get("benchmarks", []):
            if isinstance(entry, str):
                entry = {"name": entry}
            if not entry.get("enabled", True):
                continue
            output.append(dict(entry))
        return output


def localization_seeds(config: ExperimentConfig) -> list[int]:
    """Return one localization seed per resampling run, in run order."""

    experiment = config.section("experiment")
    resampling = config.section("resampling")
    num_runs = int(resampling.get("num_runs", 1))
    configured = resampling.get("seeds")
    if configured is not None:
        seeds = [int(value) for value in configured]
    else:
        start_raw = resampling.get("seed_start")
        start = int(experiment["seed"] if start_raw is None else start_raw)
        stride = int(resampling.get("seed_stride", 1))
        seeds = [start + index * stride for index in range(num_runs)]
    if len(seeds) != num_runs:
        raise ConfigError(f"resampling.seeds contains {len(seeds)} values but num_runs={num_runs}")
    if any(seed < 0 for seed in seeds):
        raise ConfigError("Localization seeds must be non-negative integers")
    if len(set(seeds)) != len(seeds):
        raise ConfigError("Every localization run must use a distinct seed")
    return seeds


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _number(value: Any, message: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(message) from exc
    if not math.isfinite(number):
        raise ConfigError(message)
    return number


def _validate_stimulus_sets(sets: Any, manifest: str) -> list[str]:
    _require(isinstance(sets, list), f"stimuli.{manifest} must be a list")
    names: list[str] = []
    for position, entry in enumerate(sets):
        _require(isinstance(entry, Mapping), f"stimuli.{manifest}[{position}] must be a mapping")
        name = str(entry.get("name", "")).strip()
        _require(bool(name), f"stimuli.{manifest}[{position}] needs a name")
        _require(name not in names, f"stimuli.{manifest} set name {name!r} is duplicated")
        kind = str(entry.get("kind", "")).lower()
        _require(kind in STIMULUS_KINDS, f"stimuli.{manifest}[{name}].kind must be one of {sorted(STIMULUS_KINDS)}")
        if kind == "faces":
            _require(bool(entry.get("dir")), f"faces set {name!r} needs dir")
            layout = str(entry.get("layout", "kdef")).lower()
            _require(layout in FACE_LAYOUTS, f"faces set {name!r} layout must be one of {sorted(FACE_LAYOUTS)}")
        elif kind == "scenes":
            _require(bool(entry.get("norms_csv")) and bool(entry.get("image_dir")), f"scenes set {name!r} needs norms_csv and image_dir")
            scale = str(entry.get("scale", "oasis")).lower()
            _require(scale in SCENE_SCALES, f"scenes set {name!r} scale must be one of {sorted(SCENE_SCALES)}")
            if scale == "custom":
                for key in ("negative_max", "neutral_min", "neutral_max", "positive_min"):
                    _require(key in entry, f"scenes set {name!r} with scale custom needs {key}")
        elif kind == "words":
            _require(bool(entry.get("norms_csv")), f"words set {name!r} needs norms_csv")
            count = int(entry.get("n_per_condition", 150))
            _require(count >= 5, f"words set {name!r} n_per_condition must be at least 5")
        elif kind == "sentences":
            _require(bool(entry.get("csv")), f"sentences set {name!r} needs csv")
        elif kind == "shapes":
            _require(int(entry.get("n", 60)) >= 2, f"shapes set {name!r} n must be at least 2")
        split = entry.get("split")
        if split is not None:
            _require(isinstance(split, Mapping), f"stimuli.{manifest}[{name}].split must be a mapping with part/of")
            of = int(split.get("of", 2))
            part = int(split.get("part", 0))
            _require(of >= 2 and 0 <= part < of, f"stimuli.{manifest}[{name}].split needs of >= 2 and 0 <= part < of")
            _require(str(split.get("by", "item")) in {"item", "actor"}, f"stimuli.{manifest}[{name}].split.by must be item or actor")
        names.append(name)
    return names


def _validate_selection(entry: Mapping[str, Any], position: int, set_names: set[str]) -> str:
    name = str(entry.get("name", "")).strip()
    _require(bool(name), f"selections[{position}] needs a name")
    _require(name != "intact", "A selection cannot be called 'intact'")
    sets = entry.get("sets")
    _require(isinstance(sets, list) and sets, f"selection {name!r} needs a non-empty sets list")
    unknown = sorted(set(map(str, sets)) - set_names)
    _require(not unknown, f"selection {name!r} references unknown stimulus sets {unknown}")
    by = str(entry.get("by", "condition"))
    _require(by in {"condition", "subcondition"}, f"selection {name!r} by must be condition or subcondition")
    condition_a = str(entry.get("condition_a", "negative"))
    condition_b = str(entry.get("condition_b", "neutral"))
    _require(condition_a != condition_b, f"selection {name!r} condition_a and condition_b must differ")
    if by == "condition":
        _require(condition_a in CONDITIONS and condition_b in CONDITIONS, f"selection {name!r} condition_a/condition_b must be one of {list(CONDITIONS)} (use by: subcondition for emotions)")
    _require("contrast" not in entry, f"selection {name!r}: use condition_a / condition_b instead of contrast")
    combine = str(entry.get("combine", "stouffer"))
    _require(combine in COMBINE_RULES, f"selection {name!r} combine must be one of {sorted(COMBINE_RULES)}")
    rule = entry.get("rule", {"method": "topk_pct", "value": 0.5})
    _require(isinstance(rule, Mapping), f"selection {name!r} rule must be a mapping")
    method = str(rule.get("method", "topk_pct"))
    _require(method in SELECTION_METHODS, f"selection {name!r} rule.method must be one of {sorted(SELECTION_METHODS)}")
    value = _number(rule.get("value", 0.5), f"selection {name!r} rule.value must be a number")
    if method == "topk_pct":
        _require(0 < value <= 100, f"selection {name!r} topk_pct must be in (0, 100]")
    elif method == "sigma":
        _require(value > 0, f"selection {name!r} sigma must be positive")
    else:
        _require(0 < value < 1, f"selection {name!r} fdr q must be in (0, 1)")
    random_controls = entry.get("random_controls", {"count": 2, "match_layers": True})
    _require(isinstance(random_controls, Mapping), f"selection {name!r} random_controls must be a mapping")
    _require(int(random_controls.get("count", 2)) >= 0, f"selection {name!r} random_controls.count must be >= 0")
    layers = entry.get("layers")
    if layers is not None:
        _require(isinstance(layers, list) and layers and all(int(v) >= 0 for v in layers), f"selection {name!r} layers must be a non-empty list of layer indices")
    _require(_number(entry.get("min_sd", 1e-4), "min_sd must be a number") >= 0, f"selection {name!r} min_sd must be >= 0")
    return name


def load_config(path: str | Path) -> ExperimentConfig:
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    _require(isinstance(raw, dict), "The top-level YAML value must be a mapping")
    data = _deep_merge(copy.deepcopy(DEFAULTS), raw)
    configured_root = os.getenv("AMYGDALA_MOOD_PROJECT_ROOT") or data.get("project_root")
    project_root = (
        Path(configured_root).expanduser().resolve()
        if configured_root
        else source.parent.parent.parent.resolve()
    )
    config = ExperimentConfig(data=data, source=source, project_root=project_root)

    # ---- experiment / model / generation
    experiment = config.section("experiment")
    _require(bool(str(experiment.get("id", "")).strip()), "experiment.id is required")
    _require(int(experiment.get("seed", 0)) >= 0, "experiment.seed must be non-negative")
    _require(isinstance(experiment.get("baseline_only", False), bool), "experiment.baseline_only must be true or false")
    model = config.section("model")
    _require(bool(model.get("path")), "model.path is required")
    side = int(model.get("image_side", 448))
    _require(side >= 56 and side % 28 == 0, "model.image_side must be a positive multiple of 28 (Qwen2-VL patch 14 x merge 2)")
    _require(str(model.get("prompt_format", "chat")).lower() in {"chat", "base"}, "model.prompt_format must be chat or base")
    generation = config.section("generation")
    system_prompt = generation.get("system_prompt")
    _require(system_prompt is None or isinstance(system_prompt, str), "generation.system_prompt must be text or null")
    _require(int(generation.get("max_new_tokens", 160)) > 0, "generation.max_new_tokens must be positive")
    dialogue = generation.get("dialogue") or {}
    _require(isinstance(dialogue, dict), "generation.dialogue must be a mapping")
    _require(int(dialogue.get("items_per_benchmark", 20) or 0) >= 0, "generation.dialogue.items_per_benchmark must be >= 0 (0 = every item)")
    _require(int(dialogue.get("max_new_tokens", 160)) > 0, "generation.dialogue.max_new_tokens must be positive")
    _require(dialogue.get("benchmarks") is None or isinstance(dialogue.get("benchmarks"), list), "generation.dialogue.benchmarks must be a list or null")

    # ---- stimuli
    stimuli = config.section("stimuli")
    localizer_names = _validate_stimulus_sets(stimuli.get("localizer", []), "localizer")
    heldout_names = _validate_stimulus_sets(stimuli.get("heldout", []), "heldout")
    _require(bool(localizer_names), "stimuli.localizer must list at least one stimulus set")
    for key in ("image_prompt", "word_prompt", "sentence_prompt"):
        _require(isinstance(stimuli.get(key), str) and stimuli[key].strip(), f"stimuli.{key} must be text")
    _require("{stimulus}" in stimuli["word_prompt"], "stimuli.word_prompt must contain {stimulus}")
    _require("{stimulus}" in stimuli["sentence_prompt"], "stimuli.sentence_prompt must contain {stimulus}")

    # ---- extraction
    extraction = config.section("extraction")
    _require(str(extraction.get("site", "neuron")) in SITES, f"extraction.site must be one of {sorted(SITES)}")
    readouts = extraction.get("readouts", ["img", "last", "stim"])
    _require(isinstance(readouts, list) and readouts and set(map(str, readouts)) <= READOUTS, f"extraction.readouts must be a non-empty subset of {sorted(READOUTS)}")

    # ---- resampling
    resampling = config.section("resampling")
    num_runs = int(resampling.get("num_runs", 1))
    _require(num_runs >= 1, "resampling.num_runs must be at least 1")
    fraction = resampling.get("sample_fraction")
    if num_runs > 1:
        _require(fraction is not None, "resampling.sample_fraction is required when num_runs > 1")
    if fraction is not None:
        value = _number(fraction, "resampling.sample_fraction must be a number in (0, 1]")
        _require(0 < value <= 1, "resampling.sample_fraction must be in (0, 1]")
    localization_seeds(config)

    # ---- selections
    selections = data.get("selections", [])
    _require(isinstance(selections, list) and selections, "selections must be a non-empty list")
    selection_names: list[str] = []
    for position, entry in enumerate(selections):
        _require(isinstance(entry, Mapping), f"selections[{position}] must be a mapping")
        name = _validate_selection(entry, position, set(localizer_names))
        _require(name not in selection_names, f"selection name {name!r} is duplicated")
        selection_names.append(name)

    # ---- validation
    validation = config.section("validation")
    if bool(validation.get("enabled", True)):
        manifest = str(validation.get("heldout_manifest", "heldout"))
        _require(manifest in {"localizer", "heldout"}, "validation.heldout_manifest must be localizer or heldout")
        if manifest == "heldout":
            _require(bool(heldout_names), "validation.enabled with heldout_manifest: heldout needs stimuli.heldout sets")
        for key in ("masks", "other_masks"):
            masks = validation.get(key)
            if masks is not None:
                _require(isinstance(masks, list), f"validation.{key} must be a list or null")
                unknown = sorted(set(map(str, masks)) - set(selection_names))
                _require(not unknown, f"validation.{key} references unknown selections {unknown}")
        matrix = validation.get("generalization_matrix", {})
        _require(isinstance(matrix, Mapping), "validation.generalization_matrix must be a mapping")
        if bool(matrix.get("enabled", True)):
            _require(0 < _number(matrix.get("topk_pct", 0.5), "topk_pct must be a number") <= 100, "validation.generalization_matrix.topk_pct must be in (0, 100]")
            _require(int(matrix.get("n_random", 20)) >= 1, "validation.generalization_matrix.n_random must be >= 1")

    # ---- calibration
    calibration = config.section("calibration")
    if bool(calibration.get("enabled", True)):
        mask = calibration.get("mask") or selection_names[0]
        _require(mask in selection_names, f"calibration.mask {mask!r} is not a selection")
        modes = calibration.get("modes", ["scale", "shift"])
        _require(isinstance(modes, list) and modes and set(map(str, modes)) <= PERTURBATION_MODES, "calibration.modes must be a non-empty list of perturbation modes")
        lambdas = calibration.get("lambdas", [])
        _require(isinstance(lambdas, list) and lambdas, "calibration.lambdas must be a non-empty list")
        for value in lambdas:
            _number(value, "calibration.lambdas must contain numbers")
        _require(_number(calibration.get("max_perplexity_ratio", 1.1), "max_perplexity_ratio") >= 1, "calibration.max_perplexity_ratio must be >= 1")
        _require(0 <= _number(calibration.get("max_mmlu_drop", 0.03), "max_mmlu_drop") <= 1, "calibration.max_mmlu_drop must be in [0, 1]")

    # ---- perturbations
    perturbations = config.section("perturbations")
    _require(str(perturbations.get("positions", "all")) in POSITIONS, f"perturbations.positions must be one of {sorted(POSITIONS)}")
    manipulations = perturbations.get("manipulations", [])
    _require(isinstance(manipulations, list), "perturbations.manipulations must be a list")
    for position, manipulation in enumerate(manipulations):
        _require(isinstance(manipulation, Mapping), f"perturbations.manipulations[{position}] must be a mapping")
        mode = str(manipulation.get("mode", ""))
        _require(mode in PERTURBATION_MODES, f"perturbations.manipulations[{position}].mode must be one of {sorted(PERTURBATION_MODES)}")
        if mode in {"scale", "shift"}:
            lambdas = manipulation.get("lambdas")
            _require(
                lambdas == "calibrated" or (isinstance(lambdas, list) and lambdas),
                f"perturbations.manipulations[{position}] ({mode}) needs lambdas (a list or 'calibrated')",
            )
            if isinstance(lambdas, list):
                for value in lambdas:
                    _number(value, f"perturbations.manipulations[{position}].lambdas must contain numbers")
            if lambdas == "calibrated":
                _require(bool(calibration.get("enabled", True)) and mode in calibration.get("modes", []), f"lambdas: calibrated for {mode} requires calibration.enabled with {mode} in calibration.modes")
        apply_to = manipulation.get("apply_to", selection_names)
        _require(isinstance(apply_to, list) and apply_to, f"perturbations.manipulations[{position}].apply_to must be a non-empty list")
        unknown = sorted(set(map(str, apply_to)) - set(selection_names))
        _require(not unknown, f"perturbations.manipulations[{position}].apply_to references unknown selections {unknown}")
        _require(isinstance(manipulation.get("include_random_controls", True), bool), f"perturbations.manipulations[{position}].include_random_controls must be true or false")
        if "positions" in manipulation:
            _require(str(manipulation["positions"]) in POSITIONS, f"perturbations.manipulations[{position}].positions must be one of {sorted(POSITIONS)}")

    # ---- morphs
    morphs = config.section("morphs")
    faces_set = morphs.get("faces_set")
    if faces_set is not None:
        faces = [entry for entry in stimuli.get("localizer", []) if entry.get("name") == faces_set]
        _require(bool(faces) and str(faces[0].get("kind")) == "faces", f"morphs.faces_set {faces_set!r} must name a faces set in stimuli.localizer")
        _require(str(faces[0].get("layout", "kdef")) in {"kdef", "nimstim", "folders"}, "morphs need a kdef, nimstim or folders faces set (actor identities must pair across emotions)")
        _require(str(morphs.get("method", "dissolve")) in MORPH_METHODS, f"morphs.method must be one of {sorted(MORPH_METHODS)}")
        intensities = morphs.get("intensities", [])
        _require(isinstance(intensities, list) and intensities and all(1 <= int(v) <= 100 for v in intensities), "morphs.intensities must be integers in [1, 100]")
        _require(int(morphs.get("happysad_steps", 10)) >= 2, "morphs.happysad_steps must be >= 2")

    # ---- battery / benchmarks
    battery = config.section("battery")
    _require(int(battery.get("n_framings", 2)) >= 1, "battery.n_framings must be >= 1")
    _require(int(battery.get("limit", 0)) >= 0, "battery.limit must be >= 0")
    _require(int(battery.get("n_control_items", 500)) >= 1, "battery.n_control_items must be >= 1")
    reasoning = battery.get("reasoning") or {}
    _require(isinstance(reasoning, dict), "battery.reasoning must be a mapping")
    _require(str(reasoning.get("mode", "both")).lower() in {"both", "direct", "step_by_step"}, "battery.reasoning.mode must be both, direct or step_by_step")
    _require(int(reasoning.get("items", 100) or 0) >= 0, "battery.reasoning.items must be >= 0 (0 = every item)")
    _require(int(reasoning.get("max_new_tokens", 512)) > 0, "battery.reasoning.max_new_tokens must be positive")
    _require(reasoning.get("benchmarks") is None or isinstance(reasoning.get("benchmarks"), list), "battery.reasoning.benchmarks must be a list")
    benchmarks = data.get("benchmarks", [])
    _require(isinstance(benchmarks, list) and benchmarks, "benchmarks must be a non-empty list")
    seen_benchmarks: set[str] = set()
    for position, entry in enumerate(benchmarks):
        if isinstance(entry, str):
            entry = {"name": entry}
        _require(isinstance(entry, Mapping), f"benchmarks[{position}] must be a name or mapping")
        name = str(entry.get("name", "")).lower()
        _require(name in BENCHMARK_NAMES, f"benchmarks[{position}].name {name!r} must be one of {sorted(BENCHMARK_NAMES)}")
        key = f"{name}:{entry.get('id', '')}" if name == "scale" else name
        _require(key not in seen_benchmarks, f"benchmark {key!r} is listed twice (give scale entries distinct ids)")
        seen_benchmarks.add(key)
        if name == "scale":
            _require(bool(entry.get("dataset_path")), f"benchmarks[{position}] (scale) needs dataset_path")
            _require(bool(str(entry.get("id", "")).strip()), f"benchmarks[{position}] (scale) needs an id (e.g. phq9)")
        if name in {"fert", "morph_rating", "face_controls"}:
            _require(faces_set is not None, f"benchmark {name} needs morphs.faces_set")
        if name == "mood_induction":
            scenes = [entry for entry in stimuli.get("localizer", []) if entry.get("kind") == "scenes"]
            _require(bool(scenes), "benchmark mood_induction needs a scenes set in stimuli.localizer")

    # ---- alignment
    alignment = config.section("alignment")
    _require(isinstance(alignment.get("enabled", False), bool), "alignment.enabled must be true or false")
    _require(str(alignment.get("readout", "img")) in READOUTS, f"alignment.readout must be one of {sorted(READOUTS)}")
    _require(int(alignment.get("n_random", 100)) >= 2, "alignment.n_random must be at least 2")
    morph_tuning = alignment.get("morph_tuning") or {}
    _require(isinstance(morph_tuning, dict), "alignment.morph_tuning must be a mapping")
    morph_levels = morph_tuning.get("levels", [0, 30, 40, 50, 60, 70, 100])
    _require(isinstance(morph_levels, list) and len(set(map(int, morph_levels))) >= 4 and all(0 <= int(value) <= 100 for value in morph_levels), "alignment.morph_tuning.levels must list at least four percentages in [0, 100]")
    _require(min(map(int, morph_levels)) < 50 < max(map(int, morph_levels)), "alignment.morph_tuning.levels must span both sides of 50 %")
    _require(str(morph_tuning.get("first", "happy")) != str(morph_tuning.get("second", "fear")), "alignment.morph_tuning.first and .second must be two different emotions")
    _require(str(morph_tuning.get("actors", "heldout")) in {"heldout", "all"}, "alignment.morph_tuning.actors must be heldout or all")
    _require(0 < _number(morph_tuning.get("alpha", 0.05), "alignment.morph_tuning.alpha must be a number") < 1, "alignment.morph_tuning.alpha must be in (0, 1)")
    alignment_datasets = alignment.get("datasets") or []
    _require(isinstance(alignment_datasets, list), "alignment.datasets must be a list")
    for position, entry in enumerate(alignment_datasets):
        _require(isinstance(entry, (str, Mapping)) and (isinstance(entry, str) or bool(entry.get("dir"))), f"alignment.datasets[{position}] must be a folder or a mapping with dir")
    encoding = alignment.get("encoding") or {}
    _require(isinstance(encoding, dict) and int(encoding.get("folds", 5)) >= 2, "alignment.encoding.folds must be at least 2")
    encoding_alphas = encoding.get("alphas", [1.0])
    _require(isinstance(encoding_alphas, list) and encoding_alphas and all(_number(value, "alignment.encoding.alphas must contain numbers") > 0 for value in encoding_alphas), "alignment.encoding.alphas must be positive numbers")
    if bool(alignment.get("enabled", False)):
        _require(bool(alignment_datasets) or (bool(morph_tuning.get("enabled", True)) and faces_set is not None), "alignment.enabled needs morphs.faces_set (morph tuning) or alignment.datasets")

    # ---- analysis
    analysis = config.section("analysis")
    _require(0 < _number(analysis.get("alpha", 0.05), "analysis.alpha must be a number") < 1, "analysis.alpha must be in (0, 1)")
    if analysis.get("equivalence_margin") is not None:
        _require(_number(analysis["equivalence_margin"], "analysis.equivalence_margin must be a number or null") >= 0, "analysis.equivalence_margin must not be negative")
    _require(isinstance(analysis.get("margins") or {}, dict), "analysis.margins must be a mapping of 'benchmark:metric_id' to a margin")
    for key, value in (analysis.get("margins") or {}).items():
        _require(":" in str(key) and _number(value, f"analysis.margins[{key!r}] must be a number") >= 0, f"analysis.margins: {key!r} must be 'benchmark:metric_id' with a non-negative margin")
    _require(isinstance(analysis.get("secondary_metrics") or [], (list, tuple)), "analysis.secondary_metrics must be a list of 'benchmark:metric_id'")
    return config
