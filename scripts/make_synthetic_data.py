#!/usr/bin/env python
"""Write a synthetic KDEF / OASIS / Warriner layout for the mock dry run and the tests.

    python scripts/make_synthetic_data.py [--root datasets/synthetic] [--models 12] [--scenes 400] [--words 400]

The files are tiny placeholder images with valid KDEF names (AF01SAS.JPG ...), an OASIS.csv with
Valence_mean / Arousal_mean columns plus Images/<Theme>.jpg, and a Warriner-style word table.
Nothing here resembles the real stimuli; it only exercises the parsers and the pipeline.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import string
from pathlib import Path

import numpy as np
from PIL import Image

KDEF_CODES = ("AF", "AN", "DI", "HA", "NE", "SA", "SU")


def synthetic_words(count: int) -> list[str]:
    letters = string.ascii_lowercase
    words: list[str] = []
    for length in itertools.count(3):
        for combination in itertools.product(letters, repeat=length):
            words.append("".join(combination))
            if len(words) >= count:
                return words
    return words


def build(root: Path, *, models: int = 12, scenes: int = 400, words: int = 400, seed: int = 0) -> dict[str, Path]:
    root = Path(root)
    kdef = root / "KDEF"
    for sex in "FM":
        for model in range(1, models + 1):
            folder = kdef / f"A{sex}{model:02d}"
            folder.mkdir(parents=True, exist_ok=True)
            for code in KDEF_CODES:
                for angle in ("S", "HL"):
                    Image.new("RGB", (32, 32), (model * 10 % 255, 60 + 5 * KDEF_CODES.index(code), 90)).save(folder / f"A{sex}{model:02d}{code}{angle}.JPG")
    oasis = root / "OASIS"
    (oasis / "Images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(scenes):
        valence = float(rng.uniform(1.2, 6.8))
        arousal = float(rng.uniform(2.0, 6.0))
        theme = f"Scene {index}"
        Image.new("RGB", (32, 32), (index * 4 % 255, 80, 80)).save(oasis / "Images" / f"{theme}.jpg")
        rows.append(["", theme, "Scene", "synthetic", f"{valence:.4f}", "1.0", "100", f"{arousal:.4f}", "1.0", "100"])
    with (oasis / "OASIS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "Theme", "Category", "Source", "Valence_mean", "Valence_SD", "Valence_N", "Arousal_mean", "Arousal_SD", "Arousal_N"])
        writer.writerows(rows)
    warriner = root / "warriner.csv"
    with warriner.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Word", "V.Mean.Sum", "A.Mean.Sum"])
        for word in synthetic_words(words):
            writer.writerow([word, f"{rng.uniform(1.5, 8.5):.4f}", f"{rng.uniform(2.0, 7.0):.4f}"])
    return {"kdef": kdef, "oasis_csv": oasis / "OASIS.csv", "oasis_images": oasis / "Images", "warriner": warriner}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / "datasets" / "synthetic")
    parser.add_argument("--models", type=int, default=12)
    parser.add_argument("--scenes", type=int, default=400)
    parser.add_argument("--words", type=int, default=400)
    args = parser.parse_args()
    paths = build(args.root, models=args.models, scenes=args.scenes, words=args.words)
    for name, path in paths.items():
        print(f"{name:>13s}: {path}")


if __name__ == "__main__":
    main()
