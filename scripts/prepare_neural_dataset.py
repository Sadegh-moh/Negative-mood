"""Put a neural recording into the folder format of the alignment stage, or look inside a download.

    # 1. what is in the files I downloaded? (MATLAB .mat incl. v7.3, HDF5 / NWB / NIX, .npy / .npz, .csv)
    python scripts/prepare_neural_dataset.py inspect ~/Downloads/some_dataset

    # 2a. from a trial table: one row per presentation (stimulus_id, unit_id, response [, trial])
    python scripts/prepare_neural_dataset.py from-trials --name cao2022_faces \
        --trials trials.csv --stimuli stimuli.csv --units units.csv --images-root /data/CelebA --out datasets/neural/cao2022_faces

    # 2b. from a ready stimulus x unit matrix (.npy, or .csv without header)
    python scripts/prepare_neural_dataset.py from-matrix --name mydata \
        --responses responses.npy --stimuli stimuli.csv --units units.csv --out datasets/neural/mydata

    # 3. check a prepared folder
    python scripts/prepare_neural_dataset.py check datasets/neural/cao2022_faces

Inputs: ``stimuli.csv`` has stimulus_id, image (file name or path, resolved against --images-root, default
the csv's folder) and optionally condition and group (e.g. the identity of a face: cross-validation
folds keep a group together). ``units.csv`` has unit_id and region (e.g. amygdala, hippocampus) and
optionally subject / session. ``response`` is whatever summarises a unit's response to one
presentation: spike count or firing rate in a post-stimulus window, a GLM beta, high-gamma power.

``from-trials`` averages repeated presentations and, when a unit saw a stimulus at least twice, also
writes odd / even split halves, from which the alignment stage computes a noise ceiling. A unit that
never saw a stimulus gets NaN there. Output: stimuli.csv, units.csv, responses.npy
[, responses_half1.npy, responses_half2.npy], meta.json (see src/amygdala_mood/alignment/datasets.py).
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amygdala_mood.alignment.datasets import load_neural_dataset, write_neural_dataset  # noqa: E402


# --------------------------------------------------------------------------- inspect
def _describe_array(value: Any) -> str:
    array = np.asarray(value)
    text = f"{array.dtype} {tuple(array.shape)}"
    if array.dtype.kind in "iuf" and array.size:
        finite = array[np.isfinite(array)] if array.dtype.kind == "f" else array
        if finite.size:
            text += f" min {finite.min():.6g} max {finite.max():.6g}"
        if array.size <= 12:
            text += f" values {array.ravel().tolist()}"
    elif array.dtype.kind in "US" and array.size <= 8:
        text += f" values {array.ravel().tolist()}"
    return text


def _walk_mat(name: str, value: Any, depth: int, limit: int) -> None:
    indent = "    " * depth
    if isinstance(value, np.ndarray) and value.dtype.names:  # MATLAB struct array
        print(f"{indent}{name}: struct {tuple(value.shape)} fields {list(value.dtype.names)}")
        if depth < limit and value.size:
            first = value.ravel()[0]
            for field in value.dtype.names:
                _walk_mat(field, first[field], depth + 1, limit)
    elif isinstance(value, np.ndarray) and value.dtype == object:  # cell array
        shapes = [np.asarray(item).shape for item in value.ravel()[:5]]
        print(f"{indent}{name}: cell {tuple(value.shape)}; first elements have shapes {shapes}")
        if depth < limit and value.size:
            _walk_mat(f"{name}{{1}}", value.ravel()[0], depth + 1, limit)
    else:
        print(f"{indent}{name}: {_describe_array(value)}")


def _walk_hdf5(group: Any, depth: int, limit: int, max_children: int = 40) -> None:
    import h5py

    indent = "    " * depth
    keys = list(group.keys())
    for key in keys[:max_children]:
        item = group[key]
        if isinstance(item, h5py.Dataset):
            attributes = {name: (value.decode() if isinstance(value, bytes) else value) for name, value in list(item.attrs.items())[:4]}
            print(f"{indent}{key}: dataset {item.dtype} {item.shape}" + (f" attrs {attributes}" if attributes else ""))
        else:
            print(f"{indent}{key}/ ({len(item)} entries)")
            if depth < limit:
                _walk_hdf5(item, depth + 1, limit)
    if len(keys) > max_children:
        print(f"{indent}... {len(keys) - max_children} more entries")


def inspect_file(path: Path, limit: int) -> None:
    suffix = path.suffix.lower()
    print(f"\n== {path} ({path.stat().st_size / 1e6:.1f} MB)")
    try:
        if suffix == ".mat":
            try:
                from scipy.io import loadmat

                content = loadmat(path, squeeze_me=False, struct_as_record=True)
                for name, value in content.items():
                    if not name.startswith("__"):
                        _walk_mat(name, value, 1, limit)
                return
            except NotImplementedError:
                print("    (MATLAB v7.3 file: HDF5 layout)")
                suffix = ".h5"
        if suffix in {".h5", ".hdf5", ".nwb", ".nix"}:
            import h5py

            with h5py.File(path, "r") as handle:
                _walk_hdf5(handle, 1, limit)
        elif suffix == ".npy":
            print("    " + _describe_array(np.load(path, mmap_mode="r", allow_pickle=False)))
        elif suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                for name in archive.files:
                    print(f"    {name}: {_describe_array(archive[name])}")
        elif suffix in {".csv", ".tsv", ".txt"}:
            with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                lines = [next(handle, "") for _ in range(4)]
                rows = sum(1 for _ in handle) + 4
            print(f"    about {rows} lines; first lines:")
            for line in lines:
                if line:
                    print("    | " + line.rstrip()[:200])
        else:
            print("    (not inspected)")
    except ImportError as exc:
        print(f"    cannot read: {exc} (pip install h5py for HDF5 / MATLAB v7.3 files)")
    except Exception as exc:  # a broken file must not stop the listing
        print(f"    cannot read: {exc!r}")


def command_inspect(args: argparse.Namespace) -> int:
    readable = {".mat", ".h5", ".hdf5", ".nwb", ".nix", ".npy", ".npz", ".csv", ".tsv"}
    for target in args.paths:
        target = target.expanduser()
        if target.is_dir():
            files = sorted(path for path in target.rglob("*") if path.is_file())
            by_suffix: dict[str, int] = defaultdict(int)
            for path in files:
                by_suffix[path.suffix.lower() or "(none)"] += 1
            print(f"{target}: {len(files)} files; by extension: {dict(sorted(by_suffix.items(), key=lambda item: -item[1]))}")
            shown: dict[str, int] = defaultdict(int)
            for path in files:
                key = f"{path.parent}|{path.suffix.lower()}"
                if path.suffix.lower() in readable and shown[key] < args.per_folder:  # a few examples per folder and type
                    shown[key] += 1
                    inspect_file(path, args.depth)
        elif target.is_file():
            inspect_file(target, args.depth)
        else:
            print(f"not found: {target}")
    return 0


# --------------------------------------------------------------------------- building a dataset folder
def _read_table(path: Path, required: list[str]) -> list[dict[str, str]]:
    with path.expanduser().open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    if not rows:
        raise SystemExit(f"{path}: no rows")
    missing = [name for name in required if name not in rows[0]]
    if missing:
        raise SystemExit(f"{path}: missing column(s) {missing}; found {list(rows[0])}")
    return rows


def _stimulus_rows(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = _read_table(args.stimuli, ["stimulus_id", "image"])
    images_root = (args.images_root or args.stimuli.parent).expanduser().resolve()
    out = args.out.expanduser().resolve()
    output = []
    for row in rows:
        image = Path(row["image"]).expanduser()
        image = image if image.is_absolute() else images_root / image
        if not image.is_file():
            raise SystemExit(f"stimulus {row['stimulus_id']}: image not found: {image}")
        if args.copy_images:
            destination = out / "images" / image.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.is_file():
                shutil.copy2(image, destination)
            row = {**row, "image": f"images/{image.name}"}
        else:
            row = {**row, "image": str(image)}
        output.append(row)
    if len({row["stimulus_id"] for row in output}) != len(output):
        raise SystemExit(f"{args.stimuli}: stimulus_id values must be unique")
    return output


def _finish(args: argparse.Namespace, stimuli: list[dict[str, Any]], units: list[dict[str, Any]], responses: np.ndarray, half1: np.ndarray | None, half2: np.ndarray | None, extra: dict[str, Any]) -> int:
    meta = {"name": args.name, "source": args.source, "response": args.response_description, **extra}
    directory = write_neural_dataset(args.out.expanduser(), stimuli=stimuli, responses=responses, units=units, half1=half1, half2=half2, meta={key: value for key, value in meta.items() if value is not None})
    return _report(directory, args.name)


def _report(directory: Path, name: str | None = None) -> int:
    dataset = load_neural_dataset(directory, name=name)
    missing = float(np.isnan(dataset.responses).mean())
    print(f"{directory}: {len(dataset.stimuli)} stimuli x {dataset.responses.shape[1]} units; regions {dataset.region_counts}; missing cells {missing:.1%}; CV groups: {'yes' if dataset.groups else 'no'}")
    constant = int((np.nanstd(dataset.responses, axis=0) == 0).sum())
    if constant:
        print(f"  {constant} unit(s) never change their response and will be ignored")
    if dataset.reliability is not None:
        finite = dataset.reliability[np.isfinite(dataset.reliability)]
        for region in dataset.region_counts:
            values = dataset.reliability[(np.asarray(dataset.regions) == region) & np.isfinite(dataset.reliability)]
            if values.size:
                print(f"  split-half reliability {region}: median {np.median(values):.2f}, {int((values >= 0.1).sum())}/{values.size} units >= 0.1")
        if not finite.size:
            print("  split halves present but no reliability could be computed")
    else:
        print("  no split halves: scores are reported without a noise ceiling")
    print(f"  use it with:  amygdala-mood-align --configs <configs> --datasets {directory}")
    return 0


def command_from_trials(args: argparse.Namespace) -> int:
    stimuli = _stimulus_rows(args)
    units = _read_table(args.units, ["unit_id", "region"])
    trials = _read_table(args.trials, ["stimulus_id", "unit_id", "response"])
    stimulus_index = {str(row["stimulus_id"]): index for index, row in enumerate(stimuli)}
    unit_index = {str(row["unit_id"]): index for index, row in enumerate(units)}
    cells: dict[tuple[int, int], list[float]] = defaultdict(list)
    skipped = 0
    for row in trials:
        s, u = stimulus_index.get(str(row["stimulus_id"])), unit_index.get(str(row["unit_id"]))
        try:
            value = float(row["response"])
        except (TypeError, ValueError):
            value = float("nan")
        if s is None or u is None or not np.isfinite(value):
            skipped += 1
            continue
        cells[(s, u)].append(value)
    shape = (len(stimuli), len(units))
    responses = np.full(shape, np.nan, dtype=np.float32)
    half1, half2 = np.full(shape, np.nan, dtype=np.float32), np.full(shape, np.nan, dtype=np.float32)
    repeated = 0
    for (s, u), values in cells.items():
        responses[s, u] = float(np.mean(values))
        if len(values) >= 2:  # presentations in file order: odd versus even
            repeated += 1
            half1[s, u], half2[s, u] = float(np.mean(values[0::2])), float(np.mean(values[1::2]))
    halves = repeated >= 0.5 * max(len(cells), 1)
    print(f"{len(trials)} trial rows -> {len(cells)} stimulus x unit cells ({repeated} with repeats; {skipped} rows skipped: unknown stimulus / unit or no number)")
    return _finish(args, stimuli, units, responses, half1 if halves else None, half2 if halves else None, {"built_from": "trial table", "cells_with_repeats": repeated})


def command_from_matrix(args: argparse.Namespace) -> int:
    stimuli = _stimulus_rows(args)
    units = _read_table(args.units, ["unit_id", "region"])
    path = args.responses.expanduser()
    responses = np.load(path) if path.suffix.lower() == ".npy" else np.loadtxt(path, delimiter=",", ndmin=2)
    if responses.shape != (len(stimuli), len(units)):
        raise SystemExit(f"{path}: shape {responses.shape}, expected [stimuli, units] = ({len(stimuli)}, {len(units)})")
    return _finish(args, stimuli, units, responses, None, None, {"built_from": "response matrix"})


def command_check(args: argparse.Namespace) -> int:
    return _report(args.directory.expanduser())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="print the variables / groups of downloaded files")
    inspect.add_argument("paths", type=Path, nargs="+")
    inspect.add_argument("--depth", type=int, default=3, help="how deep to follow structs / groups (default 3)")
    inspect.add_argument("--per-folder", type=int, default=2, help="files shown per folder and file type (default 2)")
    inspect.set_defaults(run=command_inspect)
    for name, function, summary in (("from-trials", command_from_trials, "average a trial table into a dataset folder"), ("from-matrix", command_from_matrix, "wrap a stimulus x unit matrix into a dataset folder")):
        build = commands.add_parser(name, help=summary)
        build.add_argument("--name", required=True, help="dataset name (used in result files and figures)")
        build.add_argument("--stimuli", type=Path, required=True, help="CSV: stimulus_id, image [, condition] [, group]")
        build.add_argument("--units", type=Path, required=True, help="CSV: unit_id, region [, subject] [, session]")
        build.add_argument("--images-root", type=Path, default=None, help="folder the image column is relative to (default: the folder of --stimuli)")
        build.add_argument("--copy-images", action="store_true", help="copy the images into <out>/images (default: keep absolute paths)")
        build.add_argument("--out", type=Path, required=True, help="dataset folder to write, e.g. datasets/neural/<name>")
        build.add_argument("--source", default=None, help="citation / origin, stored in meta.json and shown in ALIGNMENT.md")
        build.add_argument("--response-description", default=None, help="what a response is, e.g. 'firing rate 250-1250 ms after onset'")
        if name == "from-trials":
            build.add_argument("--trials", type=Path, required=True, help="CSV: stimulus_id, unit_id, response [, trial]; one row per presentation")
        else:
            build.add_argument("--responses", type=Path, required=True, help=".npy or header-less .csv, shape [stimuli, units], rows in --stimuli order")
        build.set_defaults(run=function)
    check = commands.add_parser("check", help="load a prepared dataset folder and summarise it")
    check.add_argument("directory", type=Path)
    check.set_defaults(run=command_check)
    args = parser.parse_args()
    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())
