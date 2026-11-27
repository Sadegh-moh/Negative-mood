from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from amygdala_mood.stimuli.manifest import Stimulus

Checkpoint = Callable[[list[dict[str, Any]], dict[str, Any]], None]


@dataclass
class BenchmarkResult:
    summary: dict[str, Any]
    items: list[dict[str, Any]]
    protocol: dict[str, Any]
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BatteryContext:
    """Shared inputs every adapter may need (built once by the runner)."""

    project_root: Path
    datasets_dir: Path
    cache_dir: Path
    n_framings: int = 2
    limit: int = 0
    checkpoint_every: int = 25
    max_new_tokens: int = 160
    system_prompt: str | None = None
    morphs: dict[str, Any] | None = None  # {"fert": {...}, "happysad": {...}}
    localizer_stimuli: list[Stimulus] = field(default_factory=list)
    faces_index: dict[str, dict[str, Path]] | None = None
    warriner_csv: Path | None = None
    mmlu_cache: Path | None = None
    mmmu_cache: Path | None = None
    asdiv_cache: Path | None = None
    reasoning: dict[str, Any] = field(default_factory=dict)  # battery.reasoning (step-by-step mode of the capability tests)

    def resolve(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.project_root / path


class Benchmark(ABC):
    name: str

    def __init__(self, config: dict[str, Any], context: BatteryContext):
        self.config = dict(config)
        self.context = context

    @property
    def result_name(self) -> str:
        """File stem of the result; scales use their configured id."""

        return str(self.config.get("id") or self.name)

    @abstractmethod
    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        """Run one fixed protocol under the current model condition."""
