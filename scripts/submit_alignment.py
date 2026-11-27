"""Launch the neural-alignment stage for the finished site sweep: one job per perturbation site.

    python scripts/submit_alignment.py --list                       # print the 8 commands
    python scripts/submit_alignment.py --all                        # the 8 sites at once (one model load each)
    python scripts/submit_alignment.py --all --parallel 4 --gpus 0,1,2,3
    python scripts/submit_alignment.py --all --datasets datasets/neural/cao2022_faces
    python scripts/submit_alignment.py --site neuron                # one site only

Each job runs `python -m amygdala_mood.cli.align --configs <the 12 configs of that site>`: it shows
the alignment stimuli to the intact model once for that site (cached under
results/_alignment_cache), then evaluates the masks of every sweep point and run on the CPU. A job
that is started again skips what is finished and needs no GPU when the cache is complete. Without
recorded datasets the whole sweep is small enough for one job instead:

    python -m amygdala_mood.cli.align --configs configs/experiments/sweep_sites/*.yaml

Run from the repository root. Afterwards `python scripts/analyze_all.py ...` (or
analyze_site_sweep.py) adds the alignment table and heat-map to the sweep summary.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SITES = ["neuron", "gate", "act", "up", "mlp_in", "mlp_out", "attn_out", "residual"]
CONFIG_DIR = Path("configs/experiments/sweep_sites")


def build_commands(sites: list[str], datasets: list[str], extra: list[str], config_dir: Path = CONFIG_DIR) -> list[list[str]]:
    commands = []
    for site in sites:
        configs = sorted(str(path) for path in config_dir.glob(f"*_{site}.yaml"))
        if not configs:
            print(f"[skip] no configs for site {site} below {config_dir}")
            continue
        command = [sys.executable, "-m", "amygdala_mood.cli.align", "--configs", *configs]
        if datasets:
            command += ["--datasets", *datasets]
        commands.append(command + extra)
    return commands


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="every site")
    parser.add_argument("--site", choices=SITES, action="append", default=None, help="one site (repeatable)")
    parser.add_argument("--datasets", nargs="+", default=[], help="neural dataset folders passed to every job")
    parser.add_argument("--parallel", type=int, default=len(SITES), help="jobs running at the same time (default 8)")
    parser.add_argument("--gpus", default=None, help="comma-separated GPU ids assigned round-robin (default: leave CUDA_VISIBLE_DEVICES as is)")
    parser.add_argument("--overwrite", action="store_true", help="recompute finished alignment results (the activation cache is kept)")
    parser.add_argument("--n-random", type=int, default=None, help="matched random unit sets per mask (default 100)")
    parser.add_argument("--list", action="store_true", help="print the commands and exit")
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR, help="folder with the <sweep point>_<site>.yaml configs (default configs/experiments/sweep_sites)")
    args = parser.parse_args()
    sites = SITES if args.all or (args.list and not args.site) else (args.site or [])
    if not sites:
        parser.error("choose --all, --site <name> or --list")
    extra = (["--overwrite"] if args.overwrite else []) + (["--n-random", str(args.n_random)] if args.n_random else [])
    commands = build_commands(sites, args.datasets, extra, args.config_dir)
    if args.list:
        for command in commands:
            print(" ".join(command))
        return 0
    gpus = args.gpus.split(",") if args.gpus else None
    queue = list(commands)
    running: list[tuple[list[str], subprocess.Popen]] = []
    failed: list[list[str]] = []
    slot = 0
    while queue or running:
        while queue and len(running) < max(1, args.parallel):
            command = queue.pop(0)
            environment = dict(os.environ)
            if gpus:
                environment["CUDA_VISIBLE_DEVICES"] = gpus[slot % len(gpus)]
            print(f"[start] {' '.join(command[:5])} ... ({len(command) - 4} arguments)" + (f"  (GPU {environment['CUDA_VISIBLE_DEVICES']})" if gpus else ""), flush=True)
            running.append((command, subprocess.Popen(command, env=environment)))
            slot += 1
        time.sleep(10)
        still = []
        for command, process in running:
            if process.poll() is None:
                still.append((command, process))
            elif process.returncode != 0:
                failed.append(command)
                print(f"[FAILED {process.returncode}] {' '.join(command[:6])} ...", flush=True)
            else:
                print(f"[done] {' '.join(command[:6])} ...", flush=True)
        running = still
    print(f"All {len(commands)} alignment jobs finished; {len(failed)} failed.")
    for command in failed:
        print("  resubmit: " + " ".join(command))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
