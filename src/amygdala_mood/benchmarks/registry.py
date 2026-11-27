from __future__ import annotations

from typing import Any

from .asdiv import ASDivBenchmark
from .astd import ASTDBenchmark
from .base import BatteryContext, Benchmark
from .eefrt import MMLUEEfRTBenchmark, ProbEEfRTBenchmark
from .face_controls import FaceControlsBenchmark
from .fert import FERTBenchmark
from .knowledge import KnowledgeBenchmark
from .language import LanguageBenchmark
from .loss_aversion import LossAversionBenchmark
from .mmlu import MMLUBenchmark, MMMUBenchmark
from .mood_induction import MoodInductionBenchmark
from .morph_rating import MorphRatingBenchmark
from .prt import PRTBenchmark
from .scale import ScaleBenchmark
from .sret import SRETBenchmark
from .sst import SSTBenchmark
from .volatility import VolatilityBenchmark

BENCHMARKS: dict[str, type[Benchmark]] = {
    "fert": FERTBenchmark,
    "morph_rating": MorphRatingBenchmark,
    "astd": ASTDBenchmark,
    "scale": ScaleBenchmark,
    "sst": SSTBenchmark,
    "sret": SRETBenchmark,
    "loss_aversion": LossAversionBenchmark,
    "mood_induction": MoodInductionBenchmark,
    "volatility": VolatilityBenchmark,
    "language": LanguageBenchmark,
    "prob_eefrt": ProbEEfRTBenchmark,
    "mmlu_eefrt": MMLUEEfRTBenchmark,
    "prt": PRTBenchmark,
    "mmlu": MMLUBenchmark,
    "mmmu": MMMUBenchmark,
    "face_controls": FaceControlsBenchmark,
    "knowledge": KnowledgeBenchmark,
    "asdiv": ASDivBenchmark,
}


def create_benchmark(name: str, config: dict[str, Any], context: BatteryContext) -> Benchmark:
    key = name.strip().lower()
    try:
        return BENCHMARKS[key](config, context)
    except KeyError as exc:
        raise KeyError(f"Unknown benchmark {name!r}; choose {sorted(BENCHMARKS)}") from exc
