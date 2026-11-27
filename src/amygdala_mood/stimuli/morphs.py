"""FERT intensity morphs and happy-sad continua from a face set.

Two morphing methods: ``dissolve`` (pixel cross-dissolve; KDEF was shot with
eyes and mouth on a fixed grid, so a dissolve between two expressions of the
same actor is a usable morph) and ``warp`` (landmark Delaunay morph with
mediapipe + OpenCV; falls back to dissolve when unavailable).

Outputs ``<out_dir>/fert/<actor>_<emotion>_<intensity>.png`` with
``fert_manifest.json`` and ``<out_dir>/happysad/<actor>_sad<pct>.png`` with
``happysad_manifest.json``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from amygdala_mood.io import read_json, write_json

from .faces import index_faces

FERT_EMOTIONS = ("sad", "fear", "anger", "disgust", "happy", "surprise")


def load_rgb(path: str | Path, size: tuple[int, int] | None = None) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.LANCZOS)
    return image


def morph_dissolve(first: Image.Image, second: Image.Image, fraction: float) -> Image.Image:
    return Image.blend(first, second, float(fraction))


class Warper:
    """Landmark morph with mediapipe FaceMesh and OpenCV Delaunay triangulation."""

    def __init__(self) -> None:
        import cv2  # type: ignore
        import mediapipe as mp  # type: ignore

        self.cv2 = cv2
        self.mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)

    def landmarks(self, image: Image.Image) -> np.ndarray | None:
        array = np.asarray(image)
        result = self.mesh.process(array[..., ::-1])
        if not result.multi_face_landmarks:
            return None
        height, width = array.shape[:2]
        points = np.array([[mark.x * width, mark.y * height] for mark in result.multi_face_landmarks[0].landmark], dtype=np.float32)
        border = np.array(
            [[0, 0], [width / 2, 0], [width - 1, 0], [0, height / 2], [width - 1, height / 2], [0, height - 1], [width / 2, height - 1], [width - 1, height - 1]],
            dtype=np.float32,
        )
        return np.vstack([points, border])

    def morph(self, first: Image.Image, second: Image.Image, fraction: float) -> Image.Image:
        cv2 = self.cv2
        source_a = np.asarray(first).astype(np.float32)
        source_b = np.asarray(second).astype(np.float32)
        points_a, points_b = self.landmarks(first), self.landmarks(second)
        if points_a is None or points_b is None:
            return morph_dissolve(first, second, fraction)
        points_m = (1 - fraction) * points_a + fraction * points_b
        height, width = source_a.shape[:2]
        subdiv = cv2.Subdiv2D((0, 0, width, height))
        for x, y in points_m:
            subdiv.insert((float(min(max(x, 0), width - 1)), float(min(max(y, 0), height - 1))))
        output = np.zeros_like(source_a)

        def index_of(point: np.ndarray) -> int:
            return int(np.argmin(np.sum((points_m - point) ** 2, axis=1)))

        for triangle in subdiv.getTriangleList():
            ids = [index_of(np.array(triangle[0:2])), index_of(np.array(triangle[2:4])), index_of(np.array(triangle[4:6]))]
            if len(set(ids)) < 3:
                continue
            tri_a, tri_b, tri_m = points_a[ids], points_b[ids], points_m[ids]
            x, y, box_w, box_h = cv2.boundingRect(np.float32([tri_m]))
            if box_w <= 0 or box_h <= 0:
                continue
            tri_m_offset = tri_m - [x, y]
            mask = np.zeros((box_h, box_w), np.float32)
            cv2.fillConvexPoly(mask, np.int32(tri_m_offset), 1.0, 16, 0)

            def warp_patch(source: np.ndarray, tri_source: np.ndarray) -> np.ndarray:
                sx, sy, sw, sh = cv2.boundingRect(np.float32([tri_source]))
                patch = source[sy : sy + sh, sx : sx + sw]
                matrix = cv2.getAffineTransform(np.float32(tri_source - [sx, sy]), np.float32(tri_m_offset))
                return cv2.warpAffine(patch, matrix, (box_w, box_h), None, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

            blended = (1 - fraction) * warp_patch(source_a, tri_a) + fraction * warp_patch(source_b, tri_b)
            region = output[y : y + box_h, x : x + box_w]
            region[:] = region * (1 - mask[..., None]) + blended * mask[..., None]
        return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8))


def build_morphs(
    *,
    faces_dir: str | Path,
    layout: str,
    out_dir: str | Path,
    method: str = "dissolve",
    intensities: list[int] | None = None,
    emotions: list[str] | None = None,
    max_actors: int = 0,
    happysad_steps: int = 10,
    sessions: tuple[str, ...] = ("A",),
) -> dict[str, Any]:
    """Render the FERT and happy-sad stimuli (skipped per file when present) and write both manifests."""

    out = Path(out_dir)
    fert_manifest = out / "fert_manifest.json"
    happysad_manifest = out / "happysad_manifest.json"
    if fert_manifest.is_file() and happysad_manifest.is_file():
        return {"fert": read_json(fert_manifest), "happysad": read_json(happysad_manifest)}
    intensities = [int(value) for value in (intensities or list(range(10, 101, 10)))]
    emotions = [str(value) for value in (emotions or FERT_EMOTIONS)]
    index = index_faces(faces_dir, layout, sessions=sessions)
    actors = [actor for actor in sorted(index) if "neutral" in index[actor]]
    if max_actors:
        actors = actors[: int(max_actors)]
    if not actors:
        raise ValueError(f"No actors with a neutral face found below {faces_dir}")
    warper = None
    if method == "warp":
        try:
            warper = Warper()
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[morphs] landmark warp unavailable ({exc}); using cross-dissolve")
    morph = (lambda a, b, p: warper.morph(a, b, p)) if warper is not None else morph_dissolve
    fert_dir, happysad_dir = out / "fert", out / "happysad"
    fert_dir.mkdir(parents=True, exist_ok=True)
    happysad_dir.mkdir(parents=True, exist_ok=True)
    fert_rows: list[dict[str, Any]] = []
    happysad_rows: list[dict[str, Any]] = []
    for actor in actors:
        neutral_path = index[actor]["neutral"]
        neutral = load_rgb(neutral_path)
        target = fert_dir / f"{actor}_neutral_0.png"
        if not target.is_file():
            neutral.save(target)
        fert_rows.append({"path": str(target.resolve()), "actor": actor, "emotion": "neutral", "intensity": 0, "source": str(neutral_path)})
        for emotion in emotions:
            if emotion not in index[actor]:
                continue
            full = load_rgb(index[actor][emotion], size=neutral.size)
            for intensity in intensities:
                target = fert_dir / f"{actor}_{emotion}_{intensity}.png"
                if not target.is_file():
                    morph(neutral, full, intensity / 100.0).save(target)
                fert_rows.append({"path": str(target.resolve()), "actor": actor, "emotion": emotion, "intensity": intensity, "source": str(index[actor][emotion])})
        if "happy" in index[actor] and "sad" in index[actor]:
            happy = load_rgb(index[actor]["happy"])
            sad = load_rgb(index[actor]["sad"], size=happy.size)
            for step in range(int(happysad_steps) + 1):
                pct = int(round(100 * step / int(happysad_steps)))
                target = happysad_dir / f"{actor}_sad{pct:03d}.png"
                if not target.is_file():
                    morph(happy, sad, pct / 100.0).save(target)
                happysad_rows.append({"path": str(target.resolve()), "actor": actor, "pct_sad": pct})
    payload = {
        "fert": {"method": method if warper is not None else "dissolve", "intensities": intensities, "emotions": emotions, "actors": actors, "items": fert_rows},
        "happysad": {"method": method if warper is not None else "dissolve", "steps": int(happysad_steps), "actors": actors, "items": happysad_rows},
    }
    write_json(fert_manifest, payload["fert"])
    write_json(happysad_manifest, payload["happysad"])
    return payload


def build_continuum(
    *,
    faces_dir: str | Path,
    layout: str,
    out_dir: str | Path,
    first: str = "happy",
    second: str = "fear",
    levels: list[int] | None = None,
    actors: list[str] | None = None,
    max_actors: int = 0,
    method: str = "dissolve",
    sessions: tuple[str, ...] = ("A",),
) -> dict[str, Any]:
    """Morph continua between two expressions of the same actor (the fear-happy task of Wang et al. 2017).

    ``levels`` are percentages of ``second`` (0 = the ``first`` photograph, 100 = the ``second`` one);
    the default 0 / 30 / 40 / 50 / 60 / 70 / 100 is the published design (two anchors, five morphs).
    Files are ``<out_dir>/<actor>_<second><pct:03d>.png`` and are written atomically, so several jobs
    may build the same folder at once. ``actors`` restricts the identities (e.g. to the held-out part).
    """

    import os

    levels = sorted({int(value) for value in (levels or [0, 30, 40, 50, 60, 70, 100])})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = index_faces(faces_dir, layout, sessions=sessions)
    chosen = [actor for actor in sorted(index) if first in index[actor] and second in index[actor] and (actors is None or actor in set(actors))]
    if max_actors:
        chosen = chosen[: int(max_actors)]
    if not chosen:
        raise ValueError(f"No actors with both a {first} and a {second} face below {faces_dir}")
    warper = None
    if method == "warp":
        try:
            warper = Warper()
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[morphs] landmark warp unavailable ({exc}); using cross-dissolve")
    morph = (lambda a, b, p: warper.morph(a, b, p)) if warper is not None else morph_dissolve
    items: list[dict[str, Any]] = []
    for actor in chosen:
        start = load_rgb(index[actor][first])
        end = load_rgb(index[actor][second], size=start.size)
        for level in levels:
            target = out / f"{actor}_{second}{level:03d}.png"
            if not target.is_file():
                image = start if level == 0 else end if level == 100 else morph(start, end, level / 100.0)
                temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
                image.save(temporary, format="PNG")
                os.replace(temporary, target)
            items.append({"path": str(target.resolve()), "actor": actor, "level": level})
    return {"first": first, "second": second, "levels": levels, "actors": chosen, "method": method if warper is not None else "dissolve", "items": items}
