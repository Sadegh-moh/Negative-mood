"""Record and read pooled per-unit MLP responses for a stimulus manifest.

Layout of one activation store (``acts_dir``)::

    meta.json           records in row order, shapes, site, readouts, model path, content hash
    resp_img.npy        [N, L, U] float16 image-token means (NaN for text stimuli)
    resp_stim.npy       [N, L, U] float16 stimulus-span means (NaN for images)
    resp_last.npy       [N, L, U] float16 last-prompt-token response (every stimulus)

The store is resumable: extraction is skipped when ``meta.json`` reports the
same manifest content hash, model path and site.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from amygdala_mood.io import read_json, write_json
from amygdala_mood.progress import progress
from amygdala_mood.stimuli.manifest import Stimulus, manifest_content_sha256

READOUT_FOR_MODALITY = {"image": "img", "text": "stim"}
ALL_READOUTS = ("img", "last", "stim")


class ActivationStore:
    def __init__(self, directory: str | Path, *, keep_ids: set[str] | None = None) -> None:
        self.directory = Path(directory)
        self.meta: dict[str, Any] = read_json(self.directory / "meta.json") if (self.directory / "meta.json").is_file() else {}
        self._arrays: dict[str, np.memmap] = {}
        self.keep_ids = None if keep_ids is None else set(keep_ids)

    def restricted_to(self, stimulus_ids: set[str]) -> "ActivationStore":
        """A view of this store limited to a stimulus subset (seeded resampling runs reuse one extraction)."""

        view = ActivationStore(self.directory, keep_ids=stimulus_ids)
        view.meta = self.meta
        return view

    # ------------------------------------------------------------------ status
    @property
    def complete(self) -> bool:
        return bool(self.meta.get("complete", False))

    def matches(self, *, content_sha256: str, model_path: str, site: str, readouts: Sequence[str]) -> bool:
        return (
            self.complete
            and self.meta.get("content_sha256") == content_sha256
            and self.meta.get("model_path") == model_path
            and self.meta.get("site") == site
            and set(self.meta.get("readouts", [])) >= set(readouts)
        )

    @property
    def records(self) -> list[dict[str, Any]]:
        return list(self.meta.get("records", []))

    @property
    def num_layers(self) -> int:
        return int(self.meta["num_layers"])

    @property
    def num_units(self) -> int:
        return int(self.meta["num_units"])

    @property
    def set_names(self) -> list[str]:
        return sorted({str(record["set_name"]) for record in self.active_records})

    # ------------------------------------------------------------------ arrays
    def array(self, readout: str) -> np.memmap:
        if readout not in self._arrays:
            self._arrays[readout] = np.load(self.directory / f"resp_{readout}.npy", mmap_mode="r")
        return self._arrays[readout]

    def readout_for(self, modality: str) -> str:
        preferred = READOUT_FOR_MODALITY.get(modality, "last")
        if preferred in self.meta.get("readouts", []):
            return preferred
        return "last"

    def indices(self, set_name: str, *, by: str = "condition", label: str | None = None) -> list[int]:
        output = []
        for index, record in enumerate(self.records):
            if record["set_name"] != set_name:
                continue
            if self.keep_ids is not None and record["stimulus_id"] not in self.keep_ids:
                continue
            if label is not None and str(record.get(by)) != label:
                continue
            output.append(index)
        return output

    @property
    def active_records(self) -> list[dict[str, Any]]:
        if self.keep_ids is None:
            return self.records
        return [record for record in self.records if record["stimulus_id"] in self.keep_ids]

    def responses(self, set_name: str, *, by: str = "condition", label: str | None = None) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Float32 ``[n, L, U]`` responses of one set (and label) using the modality's readout, with their records."""

        rows = self.indices(set_name, by=by, label=label)
        if not rows:
            raise ValueError(f"No stimuli for set {set_name!r} with {by}={label!r}")
        modality = str(self.records[rows[0]]["modality"])
        readout = self.readout_for(modality)
        array = self.array(readout)
        values = np.asarray(array[rows], dtype=np.float32)
        if np.isnan(values[0]).all() and readout != "last":
            values = np.asarray(self.array("last")[rows], dtype=np.float32)
        return values, [self.records[index] for index in rows]

    def condition_means(self, set_names: Sequence[str], conditions: Sequence[str] = ("negative", "neutral", "positive"), *, by: str = "condition") -> dict[str, np.ndarray]:
        """Mean response per condition over the given sets, ``[L, U]`` float32 (missing conditions skipped)."""

        output: dict[str, np.ndarray] = {}
        for condition in conditions:
            chunks = []
            for set_name in set_names:
                if self.indices(set_name, by=by, label=condition):
                    values, _ = self.responses(set_name, by=by, label=condition)
                    chunks.append(values)
            if chunks:
                output[condition] = np.concatenate(chunks, axis=0).mean(axis=0).astype(np.float32)
        return output


def extract_activations(
    runtime: Any,
    stimuli: list[Stimulus],
    directory: str | Path,
    *,
    site: str,
    readouts: Sequence[str],
    overwrite: bool = False,
    log_every: int = 25,
) -> ActivationStore:
    """Run every stimulus through the runtime once and store the pooled responses."""

    store = ActivationStore(directory)
    content_sha256 = manifest_content_sha256(stimuli)
    if not overwrite and store.matches(content_sha256=content_sha256, model_path=runtime.model_path, site=site, readouts=readouts):
        return store
    if not overwrite and store.complete:
        raise FileExistsError(
            f"Complete activations in {store.directory} were recorded for different stimuli, model, site or readouts. "
            "Use a new experiment.id or set experiment.overwrite: true."
        )
    store.directory.mkdir(parents=True, exist_ok=True)
    num_layers, num_units = int(runtime.num_layers), int(runtime.units(site))
    count = len(stimuli)
    readouts = [readout for readout in ALL_READOUTS if readout in set(readouts)]
    memmaps: dict[str, np.memmap] = {}
    for readout in readouts:
        memmap = np.lib.format.open_memmap(store.directory / f"resp_{readout}.npy", mode="w+", dtype=np.float16, shape=(count, num_layers, num_units))
        memmap[:] = np.nan
        memmaps[readout] = memmap
    started = time.time()
    image_tokens: int | None = None
    for position, stimulus in enumerate(progress(stimuli, desc=f"extract {store.directory.name}")):
        images = stimulus.load_image() if stimulus.modality == "image" else None
        pooled = runtime.pooled_activations(
            images,
            stimulus.prompt,
            site=site,
            readouts=readouts,
            stimulus_text=stimulus.stimulus_text,
            metadata=stimulus.metadata(),
        ) if _accepts_metadata(runtime) else runtime.pooled_activations(
            images, stimulus.prompt, site=site, readouts=readouts, stimulus_text=stimulus.stimulus_text
        )
        for readout, values in pooled.items():
            if readout in memmaps:
                memmaps[readout][position] = values
        if images is not None and getattr(runtime, "current_spans", None) and "img" in runtime.current_spans:
            image_tokens = int(runtime.current_spans["img"].sum())
        if log_every and ((position + 1) % log_every == 0 or position == count - 1):
            elapsed = time.time() - started
            print(f"[extract {store.directory.name}] {position + 1}/{count} {elapsed / (position + 1):.2f}s per stimulus", flush=True)
    for memmap in memmaps.values():
        memmap.flush()
    store.meta = {
        "schema_version": 1,
        "complete": True,
        "records": [stimulus.to_record() for stimulus in stimuli],
        "num_stimuli": count,
        "num_layers": num_layers,
        "num_units": num_units,
        "site": site,
        "readouts": readouts,
        "model_path": runtime.model_path,
        "image_side": getattr(runtime, "image_side", None),
        "num_image_tokens": image_tokens,
        "content_sha256": content_sha256,
    }
    write_json(store.directory / "meta.json", store.meta)
    store._arrays = {}
    return store


def _accepts_metadata(runtime: Any) -> bool:
    import inspect

    try:
        return "metadata" in inspect.signature(runtime.pooled_activations).parameters
    except (TypeError, ValueError):
        return False
