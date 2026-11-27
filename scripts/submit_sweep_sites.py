"""Launch the site sweep: 12 sweep points x 8 perturbation sites = 96 independent experiments.

    python scripts/submit_sweep_sites.py --group 0          # the 8 site variants of the first sweep point, one per GPU
    python scripts/submit_sweep_sites.py --group 0 --gpus 0,1,2,3,4,5,6,7
    python scripts/submit_sweep_sites.py --all --parallel 8  # every command, at most 8 at a time
    python scripts/submit_sweep_sites.py --list              # print the commands only

Run from the repository root (the config paths are relative to it). Each experiment resumes where
it stopped when resubmitted, so a killed job is simply started again with the same command.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

commands = [
    # qwen2_vl_amygdala_k0p25_patch: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_patch_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_patch_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_patch_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_patch_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_patch_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_patch_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_patch_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_patch_residual.yaml",
    # qwen2_vl_amygdala_k0p25_scale: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_scale_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_scale_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_scale_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_scale_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_scale_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_scale_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_scale_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_scale_residual.yaml",
    # qwen2_vl_amygdala_k0p25_shift: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_shift_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_shift_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_shift_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_shift_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_shift_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_shift_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_shift_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p25_shift_residual.yaml",
    # qwen2_vl_amygdala_k0p5_patch: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_patch_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_patch_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_patch_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_patch_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_patch_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_patch_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_patch_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_patch_residual.yaml",
    # qwen2_vl_amygdala_k0p5_scale: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_scale_residual.yaml",
    # qwen2_vl_amygdala_k0p5_shift: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_shift_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_shift_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_shift_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_shift_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_shift_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_shift_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_shift_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k0p5_shift_residual.yaml",
    # qwen2_vl_amygdala_k1_patch: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_patch_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_patch_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_patch_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_patch_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_patch_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_patch_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_patch_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_patch_residual.yaml",
    # qwen2_vl_amygdala_k1_scale: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_scale_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_scale_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_scale_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_scale_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_scale_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_scale_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_scale_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_scale_residual.yaml",
    # qwen2_vl_amygdala_k1_shift: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_shift_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_shift_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_shift_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_shift_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_shift_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_shift_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_shift_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k1_shift_residual.yaml",
    # qwen2_vl_amygdala_k2_patch: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_patch_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_patch_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_patch_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_patch_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_patch_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_patch_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_patch_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_patch_residual.yaml",
    # qwen2_vl_amygdala_k2_scale: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_scale_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_scale_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_scale_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_scale_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_scale_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_scale_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_scale_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_scale_residual.yaml",
    # qwen2_vl_amygdala_k2_shift: the 8 perturbation sites
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_shift_neuron.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_shift_gate.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_shift_act.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_shift_up.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_shift_mlp_in.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_shift_mlp_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_shift_attn_out.yaml",
    "python -m amygdala_mood.cli.run --config configs/experiments/sweep_sites/qwen2_vl_amygdala_k2_shift_residual.yaml",
]

GROUP_SIZE = 8  # one group = the 8 site variants of one sweep point


def launch(command: str, gpu: str | None) -> subprocess.Popen:
    environment = dict(os.environ)
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = gpu
    print(f"[start] {command}" + (f"  (GPU {gpu})" if gpu is not None else ""), flush=True)
    return subprocess.Popen(command.split(), env=environment)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", type=int, default=None, help=f"index 0-{len(commands) // GROUP_SIZE - 1}: run the {GROUP_SIZE} site variants of one sweep point simultaneously")
    parser.add_argument("--all", action="store_true", help="run every command")
    parser.add_argument("--parallel", type=int, default=GROUP_SIZE, help="with --all: how many commands run at the same time (default 8)")
    parser.add_argument("--gpus", default=None, help="comma-separated GPU ids assigned round-robin to the simultaneous commands (default: leave CUDA_VISIBLE_DEVICES as is)")
    parser.add_argument("--list", action="store_true", help="print the selected commands and exit")
    args = parser.parse_args()
    if args.group is not None:
        selected = commands[args.group * GROUP_SIZE:(args.group + 1) * GROUP_SIZE]
    elif args.all:
        selected = list(commands)
    else:
        parser.error("choose --group <n>, --all or --list")
    if args.list:
        print("\n".join(selected))
        return 0
    gpus = args.gpus.split(",") if args.gpus else None
    running: list[tuple[str, subprocess.Popen]] = []
    failed: list[str] = []
    limit = GROUP_SIZE if args.group is not None else max(1, args.parallel)
    queue = list(selected)
    slot = 0
    while queue or running:
        while queue and len(running) < limit:
            gpu = gpus[slot % len(gpus)] if gpus else None
            running.append((queue[0], launch(queue.pop(0), gpu)))
            slot += 1
        time.sleep(10)
        still = []
        for command, process in running:
            if process.poll() is None:
                still.append((command, process))
            elif process.returncode != 0:
                failed.append(command)
                print(f"[FAILED {process.returncode}] {command}", flush=True)
            else:
                print(f"[done] {command}", flush=True)
        running = still
    print(f"All {len(selected)} commands finished; {len(failed)} failed.")
    for command in failed:
        print("  resubmit: " + command)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
