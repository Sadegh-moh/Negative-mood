#!/usr/bin/env python
"""Download and cache the MMLU / MMMU control items for a configuration (run where internet works).

    python scripts/prepare_capability_caches.py --config configs/experiments/qwen2_vl_amygdala_full.yaml

Samples ``battery.n_control_items`` MMLU test questions and single-image MMMU validation questions
with the experiment seed (exactly what the runner would sample on first use) into
``datasets/MMLU_cache/mmlu_<n>.jsonl`` and ``datasets/MMMU_cache/mmmu_<n>.jsonl`` (+ images/).
Compute nodes without network then find the caches and never try to download. Needs the
``datasets`` package; set HF_HOME if the Hugging Face cache should live somewhere specific.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amygdala_mood.benchmarks.asdiv import prepare_asdiv  # noqa: E402
from amygdala_mood.benchmarks.mmlu import prepare_mmlu, prepare_mmmu  # noqa: E402
from amygdala_mood.config import load_config  # noqa: E402
from amygdala_mood.experiment.runner import asdiv_cache_path, capability_cache_paths  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--only", choices=["mmlu", "mmmu", "asdiv"], default=None, help="Prepare just one of the caches")
    args = parser.parse_args()
    if args.project_root:
        os.environ["AMYGDALA_MOOD_PROJECT_ROOT"] = str(args.project_root.expanduser().resolve())
    config = load_config(args.config)
    n = int(config.section("battery").get("n_control_items", 500))
    seed = int(config.section("experiment")["seed"])
    names = {str(entry["name"]) for entry in config.benchmarks()}
    mmlu_cache, mmmu_cache, mmmu_images = capability_cache_paths(config)
    if args.only in (None, "mmlu") and names & {"mmlu", "mmlu_eefrt"}:
        path = prepare_mmlu(mmlu_cache, n=n, seed=seed, cache_dir=str(mmlu_cache.parent))
        print(f"MMLU: {path} ({sum(1 for _ in path.open()) } items)")
    if args.only in (None, "mmmu") and "mmmu" in names:
        path = prepare_mmmu(mmmu_cache, mmmu_images, n=n, seed=seed, cache_dir=str(mmmu_cache.parent))
        print(f"MMMU: {path} ({sum(1 for _ in path.open())} items, images in {mmmu_images})")
    asdiv_from_hub = any(str(entry.get("source", "anhedonia_384")).lower() == "huggingface" for entry in config.benchmarks() if str(entry["name"]) == "asdiv")
    if args.only in (None, "asdiv") and asdiv_from_hub:  # the default asdiv source (the 384 anhedonia problems) ships with the code
        asdiv_cache = asdiv_cache_path(config)
        path = prepare_asdiv(asdiv_cache, n=n, seed=seed, cache_dir=str(asdiv_cache.parent))
        print(f"ASDiv: {path} ({sum(1 for _ in path.open())} problems)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
