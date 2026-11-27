"""Neural-alignment stage: are the localized units amygdala-like in what they represent?

The battery asks whether perturbing the localized units changes the model's *behaviour*; this stage
asks whether the same units *represent* stimuli the way human amygdala neurons do. It needs no
perturbation and no new localization: it reads the masks of a finished (or running) experiment.

Two kinds of test, both comparing the localized mask with ``n_random`` size- and layer-matched
random unit sets (the activations of every unit are recorded once, so random sets cost nothing):

``morph_tuning``     fear-happy morph continuum rendered from the experiment's faces (held-out
                     identities when the face set is split): signed and unsigned tuning to the amount
                     of fear, ambiguity coding, linear versus step tuning, and whether the unit set's
                     fear-happy axis follows the model's own judgment of the ambiguous morphs
                     (morph_tuning.py; human reference: Wang et al. 2017, datasets/neural_anchors.json).
``<neural dataset>`` recordings in the folder format of datasets.py: cross-validated ridge encoding
                     of every recorded unit from the unit set, and representational similarity, per
                     brain region; plus the target-minus-control-region contrast (metrics.py).

Activations of the alignment stimuli depend only on the model, the site and the stimuli, so they
are cached under ``alignment.cache_dir`` and shared by every experiment of a sweep; the model is
loaded only when a cache is missing. Results: ``runs/run_XX/alignment/<test>.json`` and the
across-run summary in ``analysis/alignment/`` (analysis/alignment.py).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from amygdala_mood.config import ExperimentConfig
from amygdala_mood.io import read_json, sha256_file, write_json
from amygdala_mood.selection.activations import ActivationStore, extract_activations
from amygdala_mood.selection.mask_io import flat_indices, load_mask
from amygdala_mood.stimuli.manifest import Stimulus, manifest_content_sha256

from . import morph_tuning
from .datasets import NeuralDataset, load_neural_dataset
from .metrics import DEFAULT_ALPHAS, EncodingTargets, RsaTarget, combine_grams, draw_random_masks, gram, neural_rdm, null_summary, rdm_from_gram, standardize_columns

ALIGNMENT_VERSION = 1


def _digest(value: Any, length: int = 12) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:length]


# --------------------------------------------------------------------------- settings
@dataclass
class AlignmentSettings:
    readout: str = "img"
    n_random: int = 100
    seed: int = 0
    cache_dir: str = "results/_alignment_cache"
    morph: dict[str, Any] = field(default_factory=dict)
    datasets: list[dict[str, Any]] = field(default_factory=list)
    folds: int = 5
    alphas: tuple[float, ...] = DEFAULT_ALPHAS
    min_stimuli: int = 30
    rsa: bool = True
    site_profile: bool = True

    @classmethod
    def from_config(cls, config: ExperimentConfig, *, extra_datasets: list[str | Path] | None = None, n_random: int | None = None, judgment: bool | None = None) -> "AlignmentSettings":
        section = config.section("alignment")
        encoding = section.get("encoding") or {}
        morph = dict(section.get("morph_tuning") or {})
        if judgment is not None:
            morph["judgment"] = bool(judgment)
        datasets = [dict(entry) if isinstance(entry, dict) else {"dir": str(entry)} for entry in (section.get("datasets") or [])]
        known = {str(config.path(entry["dir"]).resolve()) for entry in datasets}
        for extra in extra_datasets or []:
            if str(config.path(extra).resolve()) not in known:
                datasets.append({"dir": str(extra)})
        seed = section.get("seed")
        return cls(
            readout=str(section.get("readout", "img")),
            n_random=int(n_random if n_random is not None else section.get("n_random", 100)),
            seed=int(config.section("experiment")["seed"] if seed is None else seed),
            cache_dir=str(section.get("cache_dir", "results/_alignment_cache")),
            morph=morph,
            datasets=datasets,
            folds=int(encoding.get("folds", 5)),
            alphas=tuple(float(value) for value in encoding.get("alphas", DEFAULT_ALPHAS)),
            min_stimuli=int(encoding.get("min_stimuli", 30)),
            rsa=bool((section.get("rsa") or {}).get("enabled", True)),
            site_profile=bool(section.get("site_profile", True)),
        )


class AlignmentSession:
    """State shared by the experiments aligned in one process.

    The runtime is created on first use (never when every cache is present), the responses of the
    current site stay in memory, and finished evaluations are remembered: experiments that differ
    only in the perturbation (scale / shift / patch at the same K, site and seeds) have identical
    masks and reuse them.
    """

    def __init__(self, runtime: Any = None, runtime_factory: Callable[[], Any] | None = None) -> None:
        self._runtime = runtime
        self._factory = runtime_factory
        self.owns_runtime = runtime is None
        self.site_key: str | None = None
        self.prepared: dict[str, dict[str, Any]] = {}
        self.memo: dict[str, dict[str, Any]] = {}
        self.forward_passes = 0

    @property
    def runtime_loaded(self) -> bool:
        return self._runtime is not None

    def runtime(self) -> Any:
        if self._runtime is None:
            if self._factory is None:
                raise RuntimeError("Alignment needs the model (activations of the alignment stimuli are not cached) but no runtime is available")
            self._runtime = self._factory()
        return self._runtime

    def use_site(self, site_key: str) -> None:
        if site_key != self.site_key:  # one site's responses in memory at a time
            self.prepared = {}
            self.site_key = site_key

    def close(self) -> None:
        if self._runtime is not None and self.owns_runtime:
            self._runtime.close()
            self._runtime = None


# --------------------------------------------------------------------------- cached activations
def cached_extraction(session: AlignmentSession, stimuli: list[Stimulus], base_dir: Path, name: str, *, site: str, readout: str) -> ActivationStore:
    """Responses of every unit to ``stimuli``: read from the shared cache, or recorded once and published atomically."""

    content = manifest_content_sha256(stimuli)
    directory = base_dir / f"{name}__{content[:12]}"
    store = ActivationStore(directory)
    if store.complete and store.meta.get("content_sha256") == content and store.meta.get("site") == site and readout in store.meta.get("readouts", []):
        return store
    runtime = session.runtime()
    temporary = directory.with_name(f"{directory.name}.tmp{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    extract_activations(runtime, stimuli, temporary, site=site, readouts=[readout], overwrite=True)  # bare stimulus prompt, as in the localizer
    session.forward_passes += len(stimuli)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():  # another job finished the same extraction meanwhile, or an unusable folder is in the way
        existing = ActivationStore(directory)
        if existing.complete and existing.meta.get("content_sha256") == content and readout in existing.meta.get("readouts", []):
            shutil.rmtree(temporary)
            return existing
        shutil.rmtree(directory)
    os.replace(temporary, directory)
    return ActivationStore(directory)


def _flat_responses(store: ActivationStore, readout: str, order: list[int] | None = None) -> np.ndarray:
    array = store.array(readout)
    data = np.ascontiguousarray(array if order is None else array[order])
    if not np.isfinite(data[0]).any():
        raise ValueError(f"Readout {readout!r} is empty for the alignment stimuli in {store.directory} (use alignment.readout: last for text)")
    return data.reshape(data.shape[0], -1)


# --------------------------------------------------------------------------- preparing the tests of one site
def _morph_actors(config: ExperimentConfig, faces_entry: dict[str, Any], preference: str) -> tuple[list[str] | None, str]:
    """Identities for the morphs: the held-out part of the face set when there is one (not used for unit selection)."""

    if preference == "heldout":
        from amygdala_mood.stimuli.builder import build_set

        for entry in config.stimulus_sets("heldout"):
            if str(entry.get("kind")) == "faces" and str(entry.get("dir")) == str(faces_entry.get("dir")):
                return sorted({str(stimulus.actor) for stimulus in build_set(entry, config) if stimulus.actor}), "heldout"
    return None, "all"


def prepare_morph_test(config: ExperimentConfig, settings: AlignmentSettings, session: AlignmentSession, *, site: str, site_dir: Path, model_dir: Path, cache_root: Path) -> dict[str, Any] | None:
    options = settings.morph
    morph_config = config.section("morphs")
    faces_set = options.get("faces_set") or morph_config.get("faces_set")
    if not bool(options.get("enabled", True)) or not faces_set:
        return None
    faces_entry = next((entry for entry in config.stimulus_sets("localizer") if entry["name"] == faces_set), None)
    if faces_entry is None:
        raise ValueError(f"alignment.morph_tuning: faces set {faces_set!r} is not a set of stimuli.localizer")
    first, second = str(options.get("first", "happy")), str(options.get("second", "fear"))
    layout = str(faces_entry.get("layout", "kdef"))
    sessions = tuple(str(value).upper() for value in faces_entry.get("sessions", ["A"]))
    method = str(options.get("method") or morph_config.get("method", "dissolve"))
    faces_dir = config.path(faces_entry["dir"])
    actors, source = _morph_actors(config, faces_entry, str(options.get("actors", "heldout")))
    from amygdala_mood.stimuli.morphs import build_continuum

    stimuli_dir = cache_root / "stimuli" / f"morphs_{first}_{second}__{_digest([str(faces_dir.resolve()), layout, sessions, method], 8)}"
    manifest = build_continuum(faces_dir=faces_dir, layout=layout, out_dir=stimuli_dir, first=first, second=second, levels=[int(value) for value in options.get("levels", [0, 30, 40, 50, 60, 70, 100])], actors=actors, max_actors=int(options.get("max_actors", 20) or 0), method=method, sessions=sessions)
    stimuli = morph_tuning.morph_stimuli(manifest, image_prompt=str(config.section("stimuli")["image_prompt"]))
    store = cached_extraction(session, stimuli, site_dir, f"morphs_{first}_{second}", site=site, readout=settings.readout)
    actor_labels, levels = morph_tuning.stimulus_design(store.records)
    flat = _flat_responses(store, settings.readout)
    tuning_path = store.directory / f"unit_tuning_{settings.readout}.npz"
    if tuning_path.is_file():
        with np.load(tuning_path) as archive:
            tuning = {key: archive[key] for key in archive.files}
        tuning.update({key: int(tuning[key]) for key in ("dof", "n_stimuli", "n_actors")})
    else:
        tuning = morph_tuning.unit_tuning(store.array(settings.readout), actor_labels, levels)
        temporary = tuning_path.with_name(f".{tuning_path.stem}.{os.getpid()}.npz")
        np.savez(temporary, **tuning)
        os.replace(temporary, tuning_path)
    judgment: list[float] | None = None
    psychometric = None
    system_prompt = config.section("generation").get("system_prompt")
    if bool(options.get("judgment", True)):
        prompt, choices = morph_tuning.judgment_prompt(first, second)
        content = store.meta["content_sha256"]
        path = model_dir / f"judgment_{first}_{second}__{content[:12]}__{_digest([system_prompt, prompt, choices], 8)}.json"
        if path.is_file():
            cached = read_json(path)
            by_id = dict(zip(cached["stimulus_ids"], cached["p_second"]))
        else:
            runtime = session.runtime()
            previous = getattr(runtime, "system_prompt", None)
            runtime.system_prompt = system_prompt
            try:
                values = morph_tuning.collect_judgments(runtime, stimuli, first=first, second=second)
            finally:
                runtime.system_prompt = previous
            session.forward_passes += len(stimuli)
            by_id = {stimulus.stimulus_id: value for stimulus, value in zip(stimuli, values)}
            write_json(path, {"prompt": prompt, "options": choices, "system_prompt": system_prompt, "stimulus_ids": list(by_id), "p_second": list(by_id.values())})
        judgment = [float(by_id[str(record["stimulus_id"])]) for record in store.records]
        psychometric = morph_tuning.psychometric(levels, judgment)
    alpha = float(options.get("alpha", 0.05))
    info = {
        "first": first,
        "second": second,
        "levels": [float(value) for value in tuning["levels"]],
        "n_actors": int(tuning["n_actors"]),
        "n_stimuli": int(tuning["n_stimuli"]),
        "actors_source": source,
        "method": manifest["method"],
        "alpha": alpha,
        "dof": int(tuning["dof"]),
        "site_units": {key: value for key, value in morph_tuning.summarize_units(tuning, None, alpha).items()},
        "judgment": psychometric,
    }
    return {
        "kind": "morph",
        "name": "morph_tuning",
        "store": store,
        "flat": flat,
        "actors": actor_labels,
        "levels": levels,
        "tuning": tuning,
        "judgment_logit": morph_tuning.logit(judgment) if judgment is not None else None,
        "alpha": alpha,
        "info": info,
        "fingerprint": _digest([ALIGNMENT_VERSION, "morph", store.meta["content_sha256"], site, settings.readout, alpha, first, second, bool(judgment is not None), system_prompt if judgment is not None else None]),
    }


def _region_values(test: dict[str, Any], kernel: np.ndarray, row_mean: np.ndarray, settings: AlignmentSettings) -> dict[str, dict[str, float | None]]:
    targets: EncodingTargets = test["targets"]
    regions = targets.region_scores(targets.scores(kernel, settings.alphas), test["reliability"])
    rdm = rdm_from_gram(kernel, row_mean) if settings.rsa else None
    output: dict[str, dict[str, float | None]] = {}
    for region, entry in regions.items():
        values: dict[str, float | None] = {"encoding": entry["median_r"], "encoding_mean": entry["mean_r"]}
        if "normalized_median_r" in entry:
            values["encoding_normalized"] = entry["normalized_median_r"]
        if rdm is not None:
            values["rsa"] = test["rsa_targets"][region].score(rdm)
        output[region] = values
    return output


def prepare_dataset_test(config: ExperimentConfig, settings: AlignmentSettings, session: AlignmentSession, entry: dict[str, Any], *, site: str, site_dir: Path) -> dict[str, Any]:
    dataset: NeuralDataset = load_neural_dataset(config.path(entry["dir"]), name=entry.get("name"), image_prompt=str(config.section("stimuli")["image_prompt"]))
    store = cached_extraction(session, dataset.stimuli, site_dir, f"dataset_{dataset.name}", site=site, readout=settings.readout)
    row_of = {str(record["stimulus_id"]): index for index, record in enumerate(store.records)}
    flat = _flat_responses(store, settings.readout, [row_of[stimulus.stimulus_id] for stimulus in dataset.stimuli])
    use_groups = dataset.groups if bool(entry.get("group_folds", True)) else None
    targets = EncodingTargets(dataset.responses, dataset.regions, folds=settings.folds, seed=settings.seed, groups=use_groups, min_stimuli=settings.min_stimuli)
    regions = targets.region_names
    target_region = str(entry.get("target_region") or ("amygdala" if "amygdala" in regions else regions[0]))
    if target_region not in regions:
        raise ValueError(f"Neural dataset {dataset.name!r}: target_region {target_region!r} is not among its regions {regions}")
    controls = [str(region) for region in (entry.get("control_regions") or [region for region in regions if region != target_region])]
    unknown = sorted(set(controls) - set(regions))
    if unknown:
        raise ValueError(f"Neural dataset {dataset.name!r}: control_regions {unknown} are not among its regions {regions}")
    rsa_targets = {region: RsaTarget(neural_rdm(dataset.responses[:, targets.regions == region])) for region in regions} if settings.rsa else {}
    response_hash = sha256_file(dataset.directory / "responses.npy")
    fingerprint = _digest([ALIGNMENT_VERSION, "dataset", store.meta["content_sha256"], response_hash, dataset.regions, site, settings.readout, settings.folds, settings.alphas, settings.min_stimuli, settings.seed, settings.rsa, bool(use_groups), target_region, controls])
    test: dict[str, Any] = {
        "kind": "dataset",
        "name": dataset.name,
        "store": store,
        "flat": flat,
        "targets": targets,
        "rsa_targets": rsa_targets,
        "reliability": dataset.reliability,
        "target_region": target_region,
        "control_regions": controls,
        "fingerprint": fingerprint,
    }
    info: dict[str, Any] = {
        "n_stimuli": len(dataset.stimuli),
        "regions": dataset.region_counts,
        "usable_units": {region: int((targets.usable & (targets.regions == region)).sum()) for region in regions},
        "target_region": target_region,
        "control_regions": controls,
        "noise_ceiling": dataset.reliability is not None,
        "folds_grouped_by": "group" if use_groups else None,
        "meta": dataset.meta,
    }
    if settings.site_profile:  # every unit of each layer, and of the whole site: where the region is predicted from, and the upper reference
        path = store.directory / f"site_profile__{fingerprint}.json"
        if path.is_file():
            info["site_profile"] = read_json(path)
        else:
            num_layers, num_units = store.num_layers, store.num_units
            parts, layers = [], []
            for layer in range(num_layers):
                standardized = standardize_columns(flat[:, layer * num_units:(layer + 1) * num_units])
                kernel, row_mean = gram(standardized)
                parts.append((kernel, row_mean, standardized.shape[1]))
                layers.append(_region_values(test, kernel, row_mean, settings) if standardized.shape[1] else {})
            kernel, row_mean = combine_grams([part for part in parts if part[2]])
            info["site_profile"] = {"full_site": _region_values(test, kernel, row_mean, settings), "layers": layers, "num_units_per_layer": num_units}
            write_json(path, info["site_profile"])
    test["info"] = info
    return test


# --------------------------------------------------------------------------- evaluating a unit set
def evaluate_dataset(test: dict[str, Any], indices: np.ndarray, random_sets: list[np.ndarray], settings: AlignmentSettings) -> dict[str, Any]:
    def values_of(unit_indices: np.ndarray) -> dict[str, dict[str, float | None]]:
        standardized = standardize_columns(test["flat"][:, np.sort(unit_indices)])
        kernel, row_mean = gram(standardized)
        return _region_values(test, kernel, row_mean, settings)

    mask_values = values_of(indices)
    random_values = [values_of(random_indices) for random_indices in random_sets]
    regions: dict[str, Any] = {}
    for region, entry in mask_values.items():
        regions[region] = {metric: null_summary(value, [values[region].get(metric) for values in random_values]) for metric, value in entry.items()}
    contrasts: dict[str, Any] = {}
    target = test["target_region"]

    def difference(values: dict[str, dict[str, float | None]], control: str, metric: str) -> float | None:
        a, b = values[target].get(metric), values[control].get(metric)
        return None if a is None or b is None else a - b

    for control in test["control_regions"]:
        contrasts[f"{target}_minus_{control}"] = {
            metric: null_summary(difference(mask_values, control, metric), [difference(values, control, metric) for values in random_values])
            for metric in ("encoding", "rsa")
            if metric in mask_values[target]
        }
    return {"n_units": int(indices.size), "regions": regions, "contrasts": contrasts}


def evaluate_morph(test: dict[str, Any], indices: np.ndarray, random_sets: list[np.ndarray]) -> dict[str, Any]:
    return morph_tuning.evaluate_unit_set(test["tuning"], test["flat"], indices, random_sets, actors=test["actors"], levels=test["levels"], judgment_logit=test["judgment_logit"], alpha=test["alpha"])


# --------------------------------------------------------------------------- one experiment
def align_experiment(
    config: ExperimentConfig,
    root: Path,
    *,
    session: AlignmentSession | None = None,
    runtime: Any = None,
    runtime_factory: Callable[[], Any] | None = None,
    use_mock: bool = False,
    overwrite: bool = False,
    extra_datasets: list[str | Path] | None = None,
    n_random: int | None = None,
    judgment: bool | None = None,
    summarize: bool = True,
    figures: bool = True,
) -> dict[str, Any]:
    """Run every configured alignment test on the masks of every run below ``root``.

    ``session`` shares the model, the cached responses and finished evaluations between experiments;
    without one, ``runtime`` (an already loaded model) or ``runtime_factory`` (called only when a
    cache is missing) is used for this experiment alone.
    """

    own_session = session is None
    session = session or AlignmentSession(runtime=runtime, runtime_factory=runtime_factory)
    settings = AlignmentSettings.from_config(config, extra_datasets=extra_datasets, n_random=n_random, judgment=judgment)
    experiment = config.section("experiment")
    site = str(config.section("extraction").get("site", "neuron"))
    model = config.section("model")
    model_id = f"mock://seed{int(experiment['seed'])}" if use_mock else str(Path(config.path(model["path"])).expanduser())
    key = _digest([model_id, int(model.get("image_side", 448)), str(config.section("stimuli")["image_prompt"]), settings.readout], 10)
    cache_root = config.path(settings.cache_dir)
    site_dir = cache_root / f"{site}__{key}"
    model_dir = cache_root / f"model__{key}"
    run_dirs = [run_dir for run_dir in sorted((root / "runs").glob("run_*")) if any((run_dir / "selection" / str(spec["name"]) / "mask.json").is_file() for spec in config.selections())]
    if not run_dirs:
        raise RuntimeError(f"No localized masks below {root / 'runs'}: run the localization first (amygdala-mood-localize or amygdala-mood-run)")
    try:
        session.use_site(str(site_dir))
        tests: list[dict[str, Any]] = []
        if "morph_tuning" not in session.prepared:
            session.prepared["morph_tuning"] = prepare_morph_test(config, settings, session, site=site, site_dir=site_dir, model_dir=model_dir, cache_root=cache_root) or {}
        if session.prepared["morph_tuning"]:
            tests.append(session.prepared["morph_tuning"])
        for entry in settings.datasets:
            slot = f"dataset:{config.path(entry['dir']).resolve()}:{_digest(entry, 8)}"
            if slot not in session.prepared:
                session.prepared[slot] = prepare_dataset_test(config, settings, session, entry, site=site, site_dir=site_dir)
            tests.append(session.prepared[slot])
        if not tests:
            raise RuntimeError("No alignment test is configured: set morphs.faces_set (fear-happy morph tuning) or list alignment.datasets / pass --datasets")
        names = [test["name"] for test in tests]
        if len(set(names)) != len(names):
            raise ValueError(f"Alignment test names must be unique: {names}")
        written = 0
        for run_dir in run_dirs:
            run_index = int(run_dir.name.split("_")[1])
            selections: list[tuple[str, np.ndarray, list[np.ndarray], str, int]] = []
            for position, spec in enumerate(config.selections()):
                name = str(spec["name"])
                mask_path = run_dir / "selection" / name / "mask.json"
                if not mask_path.is_file():
                    continue
                mask = load_mask(mask_path)
                store: ActivationStore = tests[0]["store"]
                if int(mask["num_units"]) != store.num_units or int(mask["num_layers"]) != store.num_layers or str(mask.get("site", site)) != site:
                    raise ValueError(f"Mask {mask_path} ({mask.get('site')}, {mask['num_layers']} x {mask['num_units']}) does not fit the alignment activations ({site}, {store.num_layers} x {store.num_units})")
                stats_path = mask_path.parent / "unit_stats.npz"
                alive = np.load(stats_path)["alive"] if stats_path.is_file() else None
                indices = flat_indices(mask, store.num_units)
                seed = settings.seed + 1000 * run_index + position
                random_sets = draw_random_masks(indices, num_layers=store.num_layers, num_units=store.num_units, alive=alive, count=settings.n_random, seed=seed)
                selections.append((name, indices, random_sets, sha256_file(mask_path), seed))
            for test in tests:
                path = run_dir / "alignment" / f"{test['name']}.json"
                fingerprint = _digest([test["fingerprint"], settings.n_random, [(name, sha, seed) for name, _i, _r, sha, seed in selections]])
                if path.is_file() and not overwrite:
                    try:
                        existing = read_json(path)
                    except (OSError, ValueError):
                        existing = {}
                    if existing.get("status") == "complete" and existing.get("fingerprint") == fingerprint:
                        print(f"[skip] {path}")
                        continue
                results: dict[str, Any] = {}
                for name, indices, random_sets, sha, seed in selections:
                    memo_key = _digest([session.site_key, test["fingerprint"], sha, seed, settings.n_random], 24)
                    if memo_key not in session.memo:
                        session.memo[memo_key] = evaluate_morph(test, indices, random_sets) if test["kind"] == "morph" else evaluate_dataset(test, indices, random_sets, settings)
                    results[name] = session.memo[memo_key]
                    print(f"  alignment run {run_index} {test['name']} / {name}: " + _headline(test, results[name]), flush=True)
                write_json(path, {
                    "schema_version": 1,
                    "status": "complete",
                    "test": test["name"],
                    "kind": test["kind"],
                    "experiment_id": str(experiment["id"]),
                    "run_index": run_index,
                    "site": site,
                    "readout": settings.readout,
                    "n_random": settings.n_random,
                    "fingerprint": fingerprint,
                    "info": test["info"],
                    "selection_specs": {str(spec["name"]): {"condition_a": spec.get("condition_a"), "condition_b": spec.get("condition_b")} for spec in config.selections()},
                    "selections": results,
                })
                written += 1
    finally:
        if own_session:
            session.close()
    summary: dict[str, Any] = {"root": str(root), "tests": names, "runs": len(run_dirs), "written": written, "model_used": session.runtime_loaded}
    if summarize:
        from amygdala_mood.analysis.alignment import summarize_alignment

        summary["analysis"] = str(summarize_alignment(root, alpha=float(config.section("analysis").get("alpha", 0.05)), figures=figures, anchors_path=config.path("datasets/neural_anchors.json"))["output"])
    return summary


def _number(value: Any, digits: int = 3) -> str:
    return "NA" if value is None else f"{value:+.{digits}f}"


def _headline(test: dict[str, Any], result: dict[str, Any]) -> str:
    if test["kind"] == "morph":
        tracking, strength = result["fear_tracking_index"], result["tuning_strength"]
        return f"fear-tracking r {_number(tracking['mask'])} (random {_number(tracking['random_mean'])}, z {_number(tracking['z'], 1)}), |r| {_number(strength['mask'])} (random {_number(strength['random_mean'])})"
    target = test["target_region"]
    encoding = result["regions"][target]["encoding"]
    text = f"{target} encoding r {_number(encoding['mask'])} (random {_number(encoding['random_mean'])}, z {_number(encoding['z'], 1)}, p {_number(encoding['p_greater']).lstrip('+')})"
    for name, contrast in result["contrasts"].items():
        if "encoding" in contrast:
            text += f"; {name} {_number(contrast['encoding']['mask'])} (random {_number(contrast['encoding']['random_mean'])})"
    return text
