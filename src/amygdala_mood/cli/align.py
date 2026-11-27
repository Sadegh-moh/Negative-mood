"""Neural alignment of the localized units of finished experiments (no perturbation, no battery).

    amygdala-mood-align --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_neuron.yaml
    amygdala-mood-align --configs configs/experiments/sweep_sites/*_neuron.yaml          # one site, model loaded once
    amygdala-mood-align --configs configs/experiments/sweep_sites/*.yaml                 # every experiment, one job
    amygdala-mood-align --configs ... --datasets datasets/neural/cao2022_faces           # add a recorded dataset
    python -m amygdala_mood.cli.align --config ... --mock                                # dry run on the mock runtime

For every experiment it reads the masks of every seeded run and writes
``results/<id>/runs/run_XX/alignment/<test>.json`` and ``results/<id>/analysis/alignment/``
(ALIGNMENT.md, CSV tables, figures). The alignment stimuli are shown to the intact model once per
site (cached under ``alignment.cache_dir``); experiments that share a model and site reuse the
activations, so the model is loaded only when a cache is missing, and a second call needs no GPU.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from amygdala_mood.alignment import AlignmentSession, align_experiment
from amygdala_mood.config import ExperimentConfig, load_config
from amygdala_mood.experiment.paths import experiment_root
from amygdala_mood.modeling import MockRuntime, load_runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="One experiment YAML")
    parser.add_argument("--configs", type=Path, nargs="+", default=None, help="Several experiment YAMLs (processed site by site with one model load)")
    parser.add_argument("--datasets", type=Path, nargs="+", default=None, help="Neural dataset folders to add to alignment.datasets of every config (stimuli.csv, responses.npy, units.csv)")
    parser.add_argument("--project-root", type=Path, default=None, help="Override project_root (also AMYGDALA_MOOD_PROJECT_ROOT)")
    parser.add_argument("--mock", action="store_true", help="Use the mock runtime")
    parser.add_argument("--overwrite", action="store_true", help="Recompute results that already exist (the activation cache is kept)")
    parser.add_argument("--n-random", type=int, default=None, help="Matched random unit sets per mask (default: alignment.n_random = 100)")
    parser.add_argument("--no-judgment", action="store_true", help="Skip the model's own fear / happy judgments (no decision-coupling test)")
    parser.add_argument("--skip-figures", action="store_true", help="Tables and ALIGNMENT.md only")
    return parser.parse_args()


def _runtime_factory(config: ExperimentConfig, use_mock: bool):
    def create() -> Any:
        model = dict(config.section("model"))
        if use_mock:
            print("Using the mock runtime (no model)")
            return MockRuntime(seed=int(config.section("experiment")["seed"]), image_side=int(model.get("image_side", 448)))
        model_path = config.path(model.pop("path"))
        print(f"Loading model: {model_path}", flush=True)
        return load_runtime(model_path, model)

    return create


def main() -> None:
    args = parse_args()
    paths = ([args.config] if args.config else []) + list(args.configs or [])
    paths = [path for path in paths if path.suffix in {".yaml", ".yml"}]
    if not paths:
        raise SystemExit("Give --config <yaml> or --configs <yaml> [<yaml> ...]")
    if args.project_root:
        os.environ["AMYGDALA_MOOD_PROJECT_ROOT"] = str(args.project_root.expanduser().resolve())
    datasets = [str(path.expanduser().resolve()) for path in (args.datasets or [])]
    configs = [load_config(path) for path in paths]

    def model_signature(config: ExperimentConfig) -> str:
        model = config.section("model")
        use_mock = args.mock or str(model.get("path", "")).lower() == "mock"
        return repr(sorted((key, str(value)) for key, value in model.items())) + (f"|mock{config.section('experiment')['seed']}" if use_mock else "")

    # same model together, then same site together: one model load, one site's responses in memory at a time
    order = sorted(range(len(configs)), key=lambda index: (model_signature(configs[index]), str(configs[index].section("extraction").get("site", "neuron")), str(paths[index])))
    session: AlignmentSession | None = None
    signature: str | None = None
    done, skipped, failed = 0, [], []
    try:
        for index in order:
            config = configs[index]
            use_mock = args.mock or str(config.section("model").get("path", "")).lower() == "mock"
            experiment_id = str(config.section("experiment")["id"])
            root = experiment_root(config.path(config.data.get("results_root", "results")), experiment_id)
            if not (root / "runs").is_dir():
                print(f"[   no masks] {experiment_id}: no runs below {root}")
                skipped.append(experiment_id)
                continue
            if session is None or model_signature(config) != signature:
                if session is not None:
                    session.close()
                signature = model_signature(config)
                session = AlignmentSession(runtime_factory=_runtime_factory(config, use_mock))
            print(f"=== alignment: {experiment_id} (site {config.section('extraction').get('site', 'neuron')})", flush=True)
            try:
                summary = align_experiment(config, root, session=session, use_mock=use_mock, overwrite=args.overwrite, extra_datasets=datasets, n_random=args.n_random, judgment=False if args.no_judgment else None, figures=not args.skip_figures)
            except Exception as exc:  # one experiment must not stop the others
                if len(order) == 1:
                    raise
                print(f"[     FAILED] {experiment_id}: {exc!r}", flush=True)
                failed.append(experiment_id)
                continue
            done += 1
            print(f"[       done] {experiment_id}: {', '.join(summary['tests'])} on {summary['runs']} run(s); {summary['written']} result file(s) written -> {summary.get('analysis')}", flush=True)
    finally:
        if session is not None:
            used_model = session.runtime_loaded
            session.close()
        else:
            used_model = False
    print(f"{done}/{len(order)} experiments aligned" + (f"; without masks: {', '.join(skipped)}" if skipped else "") + (f"; FAILED: {', '.join(failed)}" if failed else "") + ("" if used_model else "; every activation came from the cache (no model loaded)"))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
