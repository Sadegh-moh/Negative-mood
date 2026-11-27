"""Hariri-style geometric control images (rendered once, deterministic)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .manifest import Stimulus

KINDS = ("ellipse", "rectangle", "polygon")


def render_shape(kind: str, rng: random.Random, side: int = 448) -> Image.Image:
    image = Image.new("RGB", (side, side), (128, 128, 128))
    draw = ImageDraw.Draw(image)
    x0, y0 = rng.randint(40, side // 3), rng.randint(40, side // 3)
    x1, y1 = rng.randint(side - side // 3, side - 40), rng.randint(side - side // 3, side - 40)
    fill = tuple(rng.randint(30, 225) for _ in range(3))
    if kind == "ellipse":
        draw.ellipse([x0, y0, x1, y1], fill=fill)
    elif kind == "rectangle":
        draw.rectangle([x0, y0, x1, y1], fill=fill)
    else:
        points = [(rng.randint(x0, x1), rng.randint(y0, y1)) for _ in range(rng.randint(3, 7))]
        draw.polygon(points, fill=fill)
    return image


def build_shapes(entry: dict[str, Any], *, image_prompt: str, resolve, image_side: int) -> list[Stimulus]:
    """entry keys: name, n (default 60), out_dir (default datasets/generated/<name>), seed, prompt."""

    name = str(entry["name"])
    count = int(entry.get("n", 60))
    out_dir = Path(resolve(entry.get("out_dir", f"datasets/generated/{name}")))
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(entry.get("seed", 0)))
    prompt = str(entry.get("prompt", image_prompt))
    stimuli: list[Stimulus] = []
    for index in range(count):
        kind = rng.choice(KINDS)
        path = out_dir / f"shape_{index:03d}_{kind}.png"
        if not path.is_file():
            render_shape(kind, rng, side=image_side).save(path)
        else:
            render_shape(kind, rng, side=image_side)  # keep the RNG sequence identical on reruns
        stimuli.append(
            Stimulus(
                stimulus_id=f"{name}_{index:03d}",
                set_name=name,
                modality="image",
                condition="shapes",
                subcondition=kind,
                path=str(path.resolve()),
                prompt=prompt,
            )
        )
    return stimuli
