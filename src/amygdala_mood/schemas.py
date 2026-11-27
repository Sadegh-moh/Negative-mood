from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


RESULT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RunContext:
    """Everything a result file needs to be matched exactly on resume."""

    experiment_id: str
    benchmark: str
    condition: str
    seed: int
    run_index: int = 1
    localization_seed: int | None = None
    # Unit selection behind this condition (None for the intact baseline).
    selection_name: str | None = None
    selection_kind: str | None = None  # localized | random_control | external
    mask_path: str | None = None
    mask_sha256: str | None = None
    num_units: int | None = None
    reference_mask_sha256: str | None = None
    random_seed: int | None = None
    # Perturbation.
    perturbation_mode: str = "none"
    perturbation_lambda: float | None = None
    perturbation_positions: str | None = None
    perturbation_site: str | None = None
    perturbation_parameters: dict[str, Any] = field(default_factory=dict)


def result_envelope(
    *,
    context: RunContext,
    model_path: str,
    generation: dict[str, Any],
    protocol: dict[str, Any],
    summary: dict[str, Any],
    items: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_id": context.experiment_id,
        "benchmark": context.benchmark,
        "condition": context.condition,
        "model_path": model_path,
        "seed": context.seed,
        "run": {
            "run_index": context.run_index,
            "localization_seed": context.localization_seed,
        },
        "selection": {
            "name": context.selection_name,
            "kind": context.selection_kind,
            "mask_path": context.mask_path,
            "mask_sha256": context.mask_sha256,
            "num_units": context.num_units,
            "reference_mask_sha256": context.reference_mask_sha256,
            "random_seed": context.random_seed,
        },
        "perturbation": {
            "mode": context.perturbation_mode,
            "lambda": context.perturbation_lambda,
            "positions": context.perturbation_positions,
            "site": context.perturbation_site,
            "parameters": context.perturbation_parameters,
        },
        "generation": generation,
        "evaluation_protocol": protocol,
        "summary": summary,
        "items": items,
    }
    if extra:
        payload.update(extra)
    return payload
