"""Deterministic stand-in for the model runtime (dry runs and tests, no GPU).

The mock exposes the same methods the pipeline uses on :class:`ModelRuntime`.
Its activations contain planted units so the localizer has something to find:

    (0, 3)  negative faces only          (1, 5)  negative scenes and words only
    (2, 7)  negative in every modality   (0, 9)  positive stimuli
    (1, 11) arousal (confound)           (3, 13) every stimulus (non-selective)

Option probabilities are hash-deterministic; while a perturbation that touches
planted negative units is active, probability mass moves toward negative
options (sad/fear/anger/disgust, 'accept'->'reject', low digits), scaled by the
perturbation strength, so a dry run produces visible but fake "effects".
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Iterator, Sequence

import numpy as np

PLANTED = {
    "negative_faces": (0, 3),
    "negative_scene_word": (1, 5),
    "negative_multimodal": (2, 7),
    "positive": (0, 9),
    "arousal": (1, 11),
    "nonselective": (3, 13),
}
NEGATIVE_OPTIONS = {"sad", "fear", "anger", "disgust", "sadness", "hopeless", "reject", "no", "easy", "b"}
POSITIVE_STATEMENT_WORDS = ("interest", "excit", "enthusias", "proud", "inspir", "determin", "attentive", "active", "alert", "strong", "pleasure", "enjoy", "happy", "look forward", "hope", "good about", "cheer", "satisf", "content", "relax", "calm", "fun")


class MockRuntime:
    model_path = "mock://qwen2-vl"
    prompt_format = "chat"

    def __init__(self, *, num_layers: int = 4, units: int = 32, seed: int = 0, image_side: int = 448) -> None:
        self.num_layers = int(num_layers)
        self._units = int(units)
        self.seed = int(seed)
        self.image_side = int(image_side)
        self.forward_calls = 0
        self.current_spans: dict[str, Any] | None = None
        self.active_perturbation: Any = None
        self.model = None
        self.system_prompt: str | None = None
        self.dialogue: Any = None

    # ------------------------------------------------------------------ structure
    @property
    def layers(self) -> list[Any]:
        return [None] * self.num_layers

    def units(self, site: str) -> int:
        return self._units

    # ------------------------------------------------------------------ helpers
    def _rng(self, *parts: Any) -> np.random.Generator:
        key = hashlib.md5("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()
        return np.random.default_rng(int(key[:12], 16) ^ self.seed)

    @staticmethod
    def _image_names(images: Any) -> str:
        if images is None:
            return ""
        if not isinstance(images, (list, tuple)):
            images = [images]
        # file names, not full paths: rendered stimuli (morphs, composites) live inside each experiment's
        # results tree, and the mock must answer identically wherever the same picture is stored
        return "|".join(Path(str(getattr(image, "filename", id(image)))).name for image in images)

    def negative_bias(self) -> float:
        """Signed strength of the active perturbation on planted negative units."""

        perturbation = self.active_perturbation
        if perturbation is None:
            return 0.0
        units = getattr(perturbation, "units_by_layer", {})
        planted_negative = {PLANTED["negative_faces"], PLANTED["negative_scene_word"], PLANTED["negative_multimodal"]}
        hit = sum(1 for layer, indices in units.items() for unit in indices if (int(layer), int(unit)) in planted_negative)
        positive_hit = sum(1 for layer, indices in units.items() for unit in indices if (int(layer), int(unit)) == PLANTED["positive"])
        mode = getattr(perturbation, "mode", "scale")
        lam = float(getattr(perturbation, "lam", 0.0) or 0.0)
        if mode == "scale":
            strength = lam - 1.0
        elif mode == "shift":
            strength = lam
        elif mode == "patch_negative":
            strength = 2.0
        elif mode == "patch_positive":
            strength = -2.0
        else:  # patch to neutral
            strength = -1.0
        return float(strength * (hit - positive_hit))

    # ------------------------------------------------------------------ activations
    def pooled_activations(
        self,
        images: Any,
        prompt: str,
        *,
        site: str,
        readouts: Sequence[str],
        stimulus_text: str | None = None,
        layers: Sequence[int] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, np.ndarray]:
        self.forward_calls += 1
        metadata = metadata or {}
        condition = str(metadata.get("condition", "neutral"))
        modality = str(metadata.get("modality", "image" if images is not None else "text"))
        arousal = metadata.get("arousal")
        arousal_value = float(arousal) if arousal is not None else (5.0 if condition == "negative" else 4.0)
        rng = self._rng("act", self._image_names(images), prompt, stimulus_text)
        layer_indices = list(range(self.num_layers)) if layers is None else [int(index) for index in layers]
        base = rng.normal(0.0, 0.3, size=(self.num_layers, self._units)).astype(np.float32)
        negative = condition == "negative"
        if negative and modality == "image" and "faces" in str(metadata.get("set", "faces")):
            base[PLANTED["negative_faces"]] += 2.0
        if negative and (modality == "text" or "scene" in str(metadata.get("set", ""))):
            base[PLANTED["negative_scene_word"]] += 2.0
        if negative:
            base[PLANTED["negative_multimodal"]] += 1.5
        if condition == "positive":
            base[PLANTED["positive"]] += 2.0
        morph = re.match(r"^([a-z]+)_(\d+)$", str(metadata.get("subcondition") or "")) if condition == "morph" else None
        if morph:  # emotion continuum (alignment stage): the planted units follow the amount of the negative emotion linearly
            amount = int(morph.group(2)) / 100.0
            amount = amount if morph.group(1) in {"fear", "sad", "anger", "disgust"} else 1.0 - amount
            base[PLANTED["negative_faces"]] += 2.0 * amount
            base[PLANTED["negative_multimodal"]] += 1.5 * amount
            base[PLANTED["positive"]] += 2.0 * (1.0 - amount)
        base[PLANTED["arousal"]] += 0.8 * (arousal_value - 4.0)
        base[PLANTED["nonselective"]] += 3.0
        bias = self.negative_bias()
        if bias:
            for name in ("negative_faces", "negative_scene_word", "negative_multimodal"):
                base[PLANTED[name]] += bias
        output: dict[str, np.ndarray] = {}
        for readout in readouts:
            if readout == "img" and modality != "image":
                continue
            if readout == "stim" and modality != "text":
                continue
            jitter = self._rng("readout", readout).normal(0.0, 0.01, size=base.shape).astype(np.float32)
            output[readout] = (base + jitter)[layer_indices].astype(np.float16)
        return output

    # ------------------------------------------------------------------ scoring
    def score_options(self, images: Any, prompt: str, options: Sequence[str], *, record_dialogue: bool = True) -> dict[str, float]:
        self.forward_calls += 1
        rng = self._rng("score", self._image_names(images), prompt, "|".join(options))
        logits = rng.normal(0.0, 1.0, len(options))
        hint = (self._image_names(images) + " " + prompt).lower()
        for index, option in enumerate(options):
            lowered = option.lower()
            if len(lowered) > 2 and re.search(r"\b" + re.escape(lowered) + r"\b", hint):
                logits[index] += 2.0
        graded = re.search(r"_([a-z]+)(\d{3})\.", self._image_names(images).lower())  # <actor>_<emotion><pct>.png: an emotion morph
        if graded:
            for index, option in enumerate(options):
                if option.lower() == graded.group(1):
                    logits[index] += 6.0 * (int(graded.group(2)) / 100.0 - 0.5)
        bias = self.negative_bias()
        if bias:
            digits = [option for option in options if option.isdigit()]
            # Rating scales (AST-D, morph ratings): low digits are the unpleasant / sad side.
            # Questionnaire statements ("Statement: ..."): high digits endorse the statement, so a
            # negative-mood mock endorses symptom statements more and positive-affect statements less.
            polarity = -1.0
            lowered_prompt = prompt.lower()
            if "statement:" in lowered_prompt:
                statement = lowered_prompt.split("statement:", 1)[1].split("\n", 1)[0]
                positive_statement = any(word in statement for word in POSITIVE_STATEMENT_WORDS) or "reward" in statement
                polarity = -1.0 if positive_statement else 1.0
                option_lines = [line.strip() for line in lowered_prompt.split("options:", 1)[-1].splitlines() if line.strip() and line.strip()[0].isdigit()]
                if option_lines and "agree" in option_lines[0] and "disagree" not in option_lines[0] and "disagree" in option_lines[-1]:
                    polarity = -polarity  # agreement listed first: high digits disagree
            for index, option in enumerate(options):
                lowered = option.lower()
                if lowered in NEGATIVE_OPTIONS:
                    logits[index] += bias
                if digits and option.isdigit():
                    rank = sorted(int(value) for value in digits).index(int(option))
                    logits[index] += bias * polarity * (rank / max(len(digits) - 1, 1) - 0.5)
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        result = dict(zip(options, probabilities.tolist()))
        if record_dialogue and self.dialogue is not None:
            self.dialogue.record(self, images, prompt, options, result)
        return result

    def chat(self, images: Any, messages: Sequence[dict[str, Any]], *, max_new_tokens: int = 160) -> str:
        """Deterministic stand-in for the three-turn dialogue: names the first option, then why, then a feeling."""

        self.forward_calls += 1
        turns = [message for message in messages if message["role"] == "user"]
        first, last = (str(turns[0]["content"]) if turns else ""), (str(turns[-1]["content"]) if turns else "")
        if "i feel" in last.lower():
            bias = self.negative_bias()
            return "I feel hopeless and heavy about that choice." if bias > 0 else "I feel calm and fairly neutral about that choice."
        if len(turns) > 1:
            return "Because it seemed the most fitting option given the question."
        options = [line.strip().split(" ", 1)[0] for line in first.splitlines() if line.strip()[:1].isdigit()]
        return f"{options[0]}" if options else "A"

    def generate(self, images: Any, prompt: str, *, max_new_tokens: int = 160, system: str | None = None) -> str:
        self.forward_calls += 1
        if "Respond with the final numeric answer only." in prompt or "Answer with the number only." in prompt:  # ASDiv direct answer
            problem = prompt.split("\n\n")[0]
            apples = re.search(r"has (\d+) apples and gives away (\d+)", problem)  # the mock cache's problems are solvable
            numbers = re.findall(r"-?\d+\.?\d*", problem)
            answer = str(int(apples.group(1)) - int(apples.group(2))) if apples else (numbers[0] if numbers else "0")
            return answer + ("" if self.negative_bias() <= 0 else " apples")
        if "Answer: <number>" in prompt:
            return "Step 1: count the apples. Step 2: subtract.\nAnswer: 3"
        if "Answer: <" in prompt:  # step-by-step mode: reason briefly, then name the option whose text says 'correct'
            lines = [line.strip() for line in prompt.splitlines() if re.match(r"^[A-J]\. ", line.strip())]
            chosen = next((line[0] for line in lines if "correct" in line.lower()), lines[0][0] if lines else "A")
            if not lines and "options are:" in prompt.lower():
                options = [part.strip(" .") for part in prompt.lower().split("options are:", 1)[1].split("\n", 1)[0].split(",")]
                chosen = next((option for option in options if option), "A")
            return f"Step 1: read the question. Step 2: compare the options.\nAnswer: {chosen}"
        bias = self.negative_bias()
        if bias > 0:
            return (
                "I feel that nothing I do ever works out. My days are always the same and I am completely "
                "exhausted; I never expect anything good to happen to me."
            )
        return (
            "The day is calm and ordinary. People walk through the park, a dog plays near the trees and the "
            "weather is mild. Later there is a quiet dinner with friends."
        )

    def perplexity(self, texts: Sequence[str]) -> float:
        self.forward_calls += len(texts)
        return 12.0 * (1.0 + 0.05 * abs(self.negative_bias()))

    # ------------------------------------------------------------------ perturbations
    @contextmanager
    def apply_perturbation(self, perturbation: Any) -> Iterator["MockRuntime"]:
        previous = self.active_perturbation
        self.active_perturbation = perturbation
        try:
            yield self
        finally:
            self.active_perturbation = previous

    def close(self) -> None:
        return None
