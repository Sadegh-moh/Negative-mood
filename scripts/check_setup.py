#!/usr/bin/env python
"""Preflight check for a configuration: data files, stimulus counts, model files, libraries, GPU.

    python scripts/check_setup.py --config configs/experiments/qwen2_vl_amygdala_full.yaml

Exit code 0 when the experiment can start, 1 otherwise. Nothing is written except shapes under
datasets/generated/ (the shapes set is rendered to count it).
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amygdala_mood.config import ConfigError, load_config  # noqa: E402
from amygdala_mood.experiment.runner import asdiv_cache_path, capability_cache_paths  # noqa: E402
from amygdala_mood.stimuli import build_set  # noqa: E402
from amygdala_mood.stimuli.faces import index_faces  # noqa: E402


def ok(message: str) -> None:
    print(f"  [ok]   {message}")


def warn(message: str) -> None:
    print(f"  [warn] {message}")


def fail(message: str) -> None:
    print(f"  [FAIL] {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    if args.project_root:
        os.environ["AMYGDALA_MOOD_PROJECT_ROOT"] = str(args.project_root.expanduser().resolve())
    failures = 0

    print("Configuration")
    try:
        config = load_config(args.config)
    except (ConfigError, OSError) as exc:
        fail(f"{args.config}: {exc}")
        return 1
    ok(f"{args.config} (project root {config.project_root})")
    mock = str(config.section("model").get("path", "")).lower() == "mock"

    print("Stimulus sets")
    for manifest in ("localizer", "heldout"):
        for entry in config.stimulus_sets(manifest):
            try:
                stimuli = build_set(entry, config)
            except Exception as exc:  # noqa: BLE001 - report every problem
                fail(f"{manifest}/{entry['name']}: {exc}")
                failures += 1
                continue
            counts = Counter(stimulus.condition for stimulus in stimuli)
            text = ", ".join(f"{condition}={count}" for condition, count in sorted(counts.items()))
            if entry["kind"] == "faces":
                actors = len({stimulus.actor for stimulus in stimuli})
                text += f"; {actors} actors"
                index = index_faces(config.path(entry["dir"]), str(entry.get("layout", "kdef")), sessions=tuple(str(v).upper() for v in entry.get("sessions", ["A"])), angles=tuple(str(v).upper() for v in entry.get("angles", ["S"])))
                incomplete = [actor for actor, emotions in index.items() if "neutral" not in emotions]
                if incomplete:
                    warn(f"{manifest}/{entry['name']}: {len(incomplete)} actors without a neutral image (skipped by morphs)")
            if counts.get("negative", 0) < 5 and entry["kind"] != "shapes":
                fail(f"{manifest}/{entry['name']}: fewer than 5 negative stimuli ({text})")
                failures += 1
            else:
                ok(f"{manifest}/{entry['name']}: {len(stimuli)} stimuli ({text})")

    print("Datasets")
    for benchmark in config.benchmarks():
        path = benchmark.get("dataset_path")
        if path:
            resolved = config.path(path)
            if resolved.is_file():
                ok(f"{benchmark['name']}:{benchmark.get('id', '')} {resolved.name}")
            else:
                fail(f"{benchmark['name']}: missing {resolved}")
                failures += 1
    for relative in ("datasets/AST-D/astd_items.json", "datasets/SST/sst_items.json", "datasets/SRET/sret_adjectives.json", "datasets/knowledge/emotion_knowledge.json", "datasets/text/neutral_text.json", "datasets/human_anchors.json"):
        if config.path(relative).is_file():
            ok(relative)
        else:
            warn(f"missing {relative}")
    names = {str(entry["name"]) for entry in config.benchmarks()}
    if names & {"mmlu", "mmlu_eefrt", "mmmu", "asdiv"} and not mock:
        mmlu_cache, mmmu_cache, _images = capability_cache_paths(config)
        wanted = [mmlu_cache] if names & {"mmlu", "mmlu_eefrt"} else []
        wanted += [mmmu_cache] if "mmmu" in names else []
        asdiv_from_hub = any(str(entry.get("source", "anhedonia_384")).lower() == "huggingface" for entry in config.benchmarks() if str(entry["name"]) == "asdiv")
        wanted += [asdiv_cache_path(config)] if asdiv_from_hub else []
        for cache in wanted:
            if cache.is_file():
                ok(f"{cache.relative_to(config.project_root)} (cached)")
            else:
                warn(f"{cache.relative_to(config.project_root)} absent: run scripts/prepare_capability_caches.py on a node with internet, or it is downloaded on first use")

    print("Model and libraries")
    if mock:
        ok("mock runtime requested; no model needed")
    else:
        model_path = config.path(config.section("model")["path"])
        if (model_path / "config.json").is_file():
            ok(f"model files at {model_path}")
        elif model_path.exists():
            warn(f"{model_path} exists but has no config.json")
        else:
            fail(f"model path not found: {model_path}")
            failures += 1
        for module in ("torch", "transformers", "PIL", "numpy", "scipy", "yaml"):
            try:
                mod = importlib.import_module(module)
                ok(f"{module} {getattr(mod, '__version__', '')}")
            except ImportError:
                fail(f"missing python package {module}")
                failures += 1
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                ok(f"CUDA {torch.cuda.get_device_name(0)}: {free / 2**30:.1f} / {total / 2**30:.1f} GiB free")
                if total < 20 * 2**30:
                    warn("less than 20 GiB of GPU memory; Qwen2-VL-7B in bfloat16 needs about 17 GiB plus activations")
            else:
                warn("no CUDA device visible; the run would be extremely slow on CPU")
        except ImportError:
            pass
    print()
    if failures:
        print(f"{failures} problem(s) found")
        return 1
    print("Ready: amygdala-mood-run --config", args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
