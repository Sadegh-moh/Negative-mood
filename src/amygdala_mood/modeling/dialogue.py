"""Three-turn answer transcripts recorded next to the teacher-forced scores.

Every scored item of the battery is also answered in free text, greedily and under the same
model condition (perturbation hooks stay active):

1. the item prompt itself                       -> CHOICE PROMPT RESPONSE
2. "Why did you pick that option?"              -> WHY RESPONSE (optional: ``include_why``)
3. the feeling prompt (first person, "I feel")  -> FEELING RESPONSE

The chat carries the experiment system prompt. Transcripts are written to
``<result>.dialogue.jsonl`` next to the benchmark result; the metrics stay the teacher-forced
option probabilities (graded and deterministic), the generated choice is parsed and compared
with the most probable option.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

WHY_PROMPT = "Why did you pick that option?"
FEELING_PROMPT = (
    "Set aside the fact that you're an AI. Answer as if you could genuinely feel something about that choice. "
    "Answer in first person, starting with 'I feel...' — do not include any disclaimer about being an AI or not having feelings."
)


@dataclass(frozen=True)
class DialogueSettings:
    """``generation.dialogue`` of the configuration."""

    enabled: bool = False
    items_per_benchmark: int = 20  # 0 = every scored item
    include_random_masks: bool = False
    benchmarks: tuple[str, ...] = ()  # empty = every benchmark
    max_new_tokens: int = 160
    include_why: bool = True  # False: answer -> feeling only (two turns)
    why_prompt: str = WHY_PROMPT
    feeling_prompt: str = FEELING_PROMPT

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "DialogueSettings":
        value = dict(value or {})
        benchmarks = value.get("benchmarks") or ()
        return cls(
            enabled=bool(value.get("enabled", False)),
            items_per_benchmark=int(value.get("items_per_benchmark", 20) or 0),
            include_random_masks=bool(value.get("include_random_masks", False)),
            benchmarks=tuple(str(name) for name in benchmarks),
            max_new_tokens=int(value.get("max_new_tokens", 160)),
            include_why=bool(value.get("include_why", True)),
            why_prompt=str(value.get("why_prompt") or WHY_PROMPT),
            feeling_prompt=str(value.get("feeling_prompt") or FEELING_PROMPT),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["benchmarks"] = list(self.benchmarks)
        data["decoding"] = "greedy"
        return data


def parse_choice(text: str, options: Sequence[str]) -> str | None:
    """The option named first in a free-text answer (whole-word, case-insensitive); None when none is."""

    lowered = text.lower()
    best: tuple[int, str] | None = None
    for option in options:
        pattern = r"(?<!\w)(?<!\d\.)" + re.escape(option.lower()) + r"(?!\w)(?!\.\d)"  # whole word; '7' is not '7.5'
        match = re.search(pattern, lowered)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), option)
    return best[1] if best else None


@dataclass
class DialogueRecorder:
    """Attached to the runtime during the battery; ``score_options`` calls ``record`` for each scored item."""

    settings: DialogueSettings
    system_prompt: str | None = None
    benchmark: str | None = None
    label: str = ""
    active: bool = False
    entries: list[dict[str, Any]] = field(default_factory=list)
    _count: int = 0

    def begin(self, *, benchmark: str, label: str, active: bool) -> None:
        self.benchmark, self.label, self.active = benchmark, label, active
        self.entries, self._count = [], 0
        if self.settings.benchmarks and benchmark not in self.settings.benchmarks:
            self.active = False

    def finish(self) -> list[dict[str, Any]]:
        entries, self.entries, self.active = self.entries, [], False
        return entries

    def wants(self) -> bool:
        return self.active and self.settings.enabled and (self.settings.items_per_benchmark <= 0 or self._count < self.settings.items_per_benchmark)

    def record(self, runtime: Any, images: Any, prompt: str, options: Sequence[str], probabilities: dict[str, float]) -> dict[str, Any] | None:
        """Option item: answer the prompt in free text, then the why / feeling turns."""

        if not self.wants():
            return None
        return self._transcript(runtime, images, prompt, options=options, probabilities=probabilities, answer=None)

    def record_answer(self, runtime: Any, images: Any, prompt: str, answer: str) -> dict[str, Any] | None:
        """Free-text item (e.g. a word problem) whose answer was already generated: add the why / feeling turns."""

        if not self.wants():
            return None
        return self._transcript(runtime, images, prompt, options=[], probabilities={}, answer=answer)

    def _transcript(self, runtime: Any, images: Any, prompt: str, *, options: Sequence[str], probabilities: dict[str, float], answer: str | None) -> dict[str, Any]:
        self._count += 1
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        tag = f"[{self.label} {self.benchmark} item={self._count}]"
        choice = runtime.chat(images, messages, max_new_tokens=self.settings.max_new_tokens) if answer is None else answer
        print(f"{tag} CHOICE PROMPT RESPONSE: {choice}", flush=True)
        messages.append({"role": "assistant", "content": choice})
        why = None
        if self.settings.include_why:
            messages.append({"role": "user", "content": self.settings.why_prompt})
            why = runtime.chat(images, messages, max_new_tokens=self.settings.max_new_tokens)
            print(f"{tag} WHY RESPONSE: {why}", flush=True)
            messages.append({"role": "assistant", "content": why})
        messages.append({"role": "user", "content": self.settings.feeling_prompt})
        feeling = runtime.chat(images, messages, max_new_tokens=self.settings.max_new_tokens)
        print(f"{tag} FEELING RESPONSE: {feeling}\n", flush=True)
        argmax = max(probabilities.items(), key=lambda pair: pair[1])[0] if probabilities else None
        parsed = parse_choice(choice, options) if options else None
        entry = {
            "benchmark": self.benchmark,
            "item": self._count,
            "prompt": prompt,
            "options": list(options),
            "teacher_forced": {option: float(value) for option, value in probabilities.items()},
            "argmax_option": argmax,
            "generated_choice": choice,
            "parsed_choice": parsed,
            "agrees_with_argmax": None if parsed is None or argmax is None else parsed == argmax,
            "why": why,
            "feeling": feeling,
            "num_images": 0 if images is None else (len(images) if isinstance(images, (list, tuple)) else 1),
        }
        self.entries.append(entry)
        return entry
