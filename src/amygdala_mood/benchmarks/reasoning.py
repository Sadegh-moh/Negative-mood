"""Step-by-step (chain-of-thought) mode for the reasoning tests (MMLU, MMMU, ASDiv, emotion knowledge).

With ``battery.reasoning.enabled`` the model is prompted to reason step by step and to end with
``Answer: <option>``; the answer is read from the end of the greedy generation and scored as
``reasoning_accuracy``. ``mode`` chooses the readouts: ``both`` (default) keeps the direct metrics
(arg-max of the option probabilities, ``accuracy``, teacher-forced ``p_correct``; the direct numeric
answer for ASDiv) next to the step-by-step one, ``direct`` runs only the regular readout and
``step_by_step`` only the reasoning one.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

MODES = ("both", "direct", "step_by_step")
REASONING_INSTRUCTION = (
    "Think step by step: work through the problem in a few short steps, then give your final answer "
    "on the last line in the form 'Answer: <{kind}>'."
)


@dataclass(frozen=True)
class ReasoningSettings:
    """``battery.reasoning`` merged with a benchmark entry's own ``reasoning`` mapping."""

    enabled: bool = False
    mode: str = "both"  # both | direct | step_by_step
    benchmarks: tuple[str, ...] = ("mmlu", "mmmu")
    items: int = 100  # first n cached items get the step-by-step pass (0 = every item)
    max_new_tokens: int = 512
    instruction: str = REASONING_INSTRUCTION

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None, override: dict[str, Any] | None = None) -> "ReasoningSettings":
        merged = dict(value or {})
        merged.update(override or {})
        benchmarks = merged.get("benchmarks")
        mode = str(merged.get("mode") or "both").lower()
        if mode not in MODES:
            raise ValueError(f"battery.reasoning.mode must be one of {MODES}")
        return cls(
            enabled=bool(merged.get("enabled", False)),
            mode=mode,
            benchmarks=tuple(str(name) for name in benchmarks) if benchmarks else cls.benchmarks,
            items=int(merged.get("items", 100) or 0),
            max_new_tokens=int(merged.get("max_new_tokens", 512)),
            instruction=str(merged.get("instruction") or REASONING_INSTRUCTION),
        )

    def applies_to(self, benchmark: str) -> bool:
        """Whether ``benchmark`` gets the step-by-step pass (never in mode ``direct``)."""

        return self.enabled and self.mode != "direct" and benchmark in self.benchmarks

    @property
    def direct_pass(self) -> bool:
        """Whether the regular (direct) readout is scored for the listed benchmarks."""

        return self.mode != "step_by_step"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["benchmarks"] = list(self.benchmarks)
        data["decoding"] = "greedy"
        return data


def reasoning_prompt(base_prompt: str, instruction: str, *, kind: str) -> str:
    """The direct item prompt with its 'reply with ... only' line replaced by the step-by-step instruction."""

    lines = [line for line in base_prompt.rstrip().splitlines() if not re.match(r"^\s*(reply|answer) with .*only\.?\s*$", line, flags=re.IGNORECASE)]
    return "\n".join(lines).rstrip() + "\n\n" + instruction.format(kind=kind)


def parse_final_answer(text: str, options: Sequence[str]) -> str | None:
    """The option named after the last 'Answer:' (or 'the answer is'); else the last option named on the final line."""

    lowered = text.lower()
    option_map = {option.lower(): option for option in options}
    for match in reversed(list(re.finditer(r"answer\s*(?:is|:)\s*[\(\[]?\s*([^\s\)\].,;:]+)", lowered))):
        candidate = match.group(1).strip("*'\"")
        if candidate in option_map:
            return option_map[candidate]
        # 'Answer: B. The ...' / 'Answer: (B)' handled above; 'answer: b)' -> 'b'
        trimmed = candidate.rstrip(")")
        if trimmed in option_map:
            return option_map[trimmed]
    last_line = next((line for line in reversed(lowered.splitlines()) if line.strip()), "")
    found: list[tuple[int, str]] = []
    for option in options:
        pattern = r"(?<![\w])" + re.escape(option.lower()) + r"(?![\w])"
        for match in re.finditer(pattern, last_line):
            found.append((match.start(), option))
    return max(found)[1] if found else None
