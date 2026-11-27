"""One loaded Qwen2-VL model behind a small, test-friendly interface.

The runtime owns the model and processor and offers exactly what the pipeline
needs: chat-formatted inputs with a fixed image resolution, token-position
spans (image tokens, last prompt token, stimulus span), teacher-forced option
probabilities, greedy generation, perplexity, and pooled per-unit MLP
activations for the localizer. Perturbation hooks read ``current_spans`` to
restrict their edits to image or last-token positions.
"""

from __future__ import annotations

import gc
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Iterator, Sequence

import numpy as np

IMAGE_TOKEN = "<|image_pad|>"
# Where in a decoder layer the units live (the same site is used for the localizer readout and the
# perturbation hook). Width = number of units per layer for Qwen2-VL-7B (intermediate 18944, hidden 3584).
#   neuron    input of mlp.down_proj = act(gate_proj(x)) * up_proj(x)   SwiGLU neuron, intermediate   [default]
#   gate      output of mlp.gate_proj (pre-activation)                 intermediate (dyslexia-paper choice)
#   act       act_fn(gate_proj(x))                                      intermediate
#   up        output of mlp.up_proj                                     intermediate
#   mlp_in    input of the MLP (post-attention LayerNorm output)        hidden
#   mlp_out   output of mlp.down_proj (the MLP's write to the residual) hidden
#   attn_out  output of self_attn.o_proj (the attention write)         hidden
#   residual  output of the decoder layer (residual stream)             hidden
SITES = ("neuron", "gate", "act", "up", "mlp_in", "mlp_out", "attn_out", "residual")
SITE_DESCRIPTIONS = {
    "neuron": "input of mlp.down_proj = act(gate_proj(x)) * up_proj(x) (SwiGLU neuron)",
    "gate": "output of mlp.gate_proj (pre-activation)",
    "act": "act_fn(gate_proj(x))",
    "up": "output of mlp.up_proj",
    "mlp_in": "input of the MLP (post-attention LayerNorm output)",
    "mlp_out": "output of mlp.down_proj (MLP write to the residual stream)",
    "attn_out": "output of self_attn.o_proj (attention write to the residual stream)",
    "residual": "output of the decoder layer (residual stream after the layer)",
}


@dataclass(frozen=True)
class GenerationSettings:
    max_new_tokens: int = 160
    system_prompt: str | None = None

    @classmethod
    def from_mapping(cls, value: dict[str, Any], **overrides: Any) -> "GenerationSettings":
        supported = {key: value.get(key) for key in asdict(cls()).keys() if key in value}
        supported.update({key: val for key, val in overrides.items() if val is not None})
        return cls(**supported)


def resolve_decoder_layers(model: Any) -> list[Any]:
    """Return the decoder layers across transformers versions (>=4.52 nests them under language_model)."""

    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        return list(inner.language_model.layers)
    if hasattr(inner, "layers"):
        return list(inner.layers)
    raise AttributeError("Could not find decoder layers on the model")


def site_module(layer: Any, site: str) -> tuple[Any, str]:
    """Return (module, hook_kind) for one site: ``pre`` edits/reads the module input, ``forward`` its output."""

    mlp = layer.mlp
    if site == "neuron":
        return mlp.down_proj, "pre"
    if site == "gate":
        return mlp.gate_proj, "forward"
    if site == "act":
        return mlp.act_fn, "forward"
    if site == "up":
        return mlp.up_proj, "forward"
    if site == "mlp_in":
        return mlp.gate_proj, "pre"
    if site == "mlp_out":
        return mlp.down_proj, "forward"
    if site == "attn_out":
        return layer.self_attn.o_proj, "forward"
    if site == "residual":
        return layer, "forward"
    raise ValueError(f"Unknown site {site!r}; choose {SITES}")


def unit_count(layer: Any, site: str) -> int:
    """Units per layer at ``site``: the intermediate width for the MLP-internal sites, the hidden width otherwise."""

    mlp = layer.mlp
    if site == "neuron":
        return int(mlp.down_proj.in_features)
    if site in {"gate", "act", "up"}:
        return int(mlp.gate_proj.out_features)
    if site in {"mlp_in", "mlp_out", "attn_out", "residual"}:
        return int(mlp.down_proj.out_features)
    raise ValueError(f"Unknown site {site!r}; choose {SITES}")


def extend_inputs(inputs: dict[str, Any], token_ids: Sequence[int]) -> dict[str, Any]:
    """Append text tokens to processor inputs, extending every per-token tensor consistently.

    Besides ``input_ids`` and ``attention_mask`` (ones), Qwen2-VL processors in
    transformers >= 5 return ``mm_token_type_ids`` (0 = text, 1 = image, 2 = video)
    that M-RoPE indexes with the attention mask, so every ``[batch, T]`` tensor is
    padded with zeros (text) to the new length; image features are left untouched.
    """

    import torch

    input_ids = inputs["input_ids"]
    extra = torch.tensor([list(token_ids)], dtype=input_ids.dtype, device=input_ids.device)
    extended: dict[str, Any] = dict(inputs)
    extended["input_ids"] = torch.cat([input_ids, extra], dim=1)
    for key, value in inputs.items():
        if key == "input_ids" or not hasattr(value, "shape") or value.ndim != 2 or tuple(value.shape) != tuple(input_ids.shape):
            continue
        fill = torch.ones_like(extra) if key == "attention_mask" else torch.zeros_like(extra)
        extended[key] = torch.cat([value, fill.to(dtype=value.dtype, device=value.device)], dim=1)
    return extended


class ModelRuntime:
    """Owns one model/processor pair; reused across every stage and condition."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        model_path: str,
        input_device: Any,
        prompt_format: str = "chat",
        image_side: int = 448,
    ) -> None:
        prompt_format = str(prompt_format).lower()
        if prompt_format not in {"chat", "base"}:
            raise ValueError("prompt_format must be either 'chat' or 'base'")
        self.model = model
        self.processor = processor
        self.model_path = str(model_path)
        self.input_device = input_device
        self.prompt_format = prompt_format
        self.image_side = int(image_side)
        self.tokenizer = processor.tokenizer
        self.current_spans: dict[str, Any] | None = None
        self.forward_calls = 0
        self.system_prompt: str | None = None  # sent with every scored item, generation and chat turn
        self.dialogue: Any = None  # DialogueRecorder attached by the runner during the battery
        self._layers = resolve_decoder_layers(model)
        self._image_token_id = self._resolve_image_token_id()

    # ------------------------------------------------------------------ structure
    @property
    def layers(self) -> list[Any]:
        return self._layers

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def units(self, site: str) -> int:
        return unit_count(self._layers[0], site)

    @property
    def image_token_id(self) -> int | None:
        return self._image_token_id

    def _resolve_image_token_id(self) -> int | None:
        try:
            identifier = self.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
        except Exception:  # pragma: no cover - tokenizer specific
            return None
        unknown = getattr(self.tokenizer, "unk_token_id", None)
        if not isinstance(identifier, int) or identifier < 0 or identifier == unknown:
            return None
        return identifier

    # ------------------------------------------------------------------ prompts
    def build_inputs(
        self,
        images: Sequence[Any] | Any | None,
        text: str,
        *,
        system: str | None = None,
        add_generation_prompt: bool = True,
    ) -> tuple[dict[str, Any], str]:
        """Chat-formatted inputs; ``images`` may be None, one PIL image or a list."""

        if images is None:
            image_list: list[Any] = []
        elif isinstance(images, (list, tuple)):
            image_list = list(images)
        else:
            image_list = [images]
        content = [{"type": "image"} for _ in image_list] + [{"type": "text", "text": text}]
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        if self.prompt_format == "chat":
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt
            )
        else:
            flat: list[dict[str, Any]] = []
            if system:
                flat.append({"type": "text", "text": system + "\n\n"})
            flat.extend(content)
            prompt = self.processor.apply_chat_template(flat, tokenize=False, add_generation_prompt=False)
        if not isinstance(prompt, str) or not prompt.strip():
            raise RuntimeError("The processor rendered an empty prompt; check model.prompt_format")
        if image_list:
            inputs = self.processor(
                text=[prompt],
                images=[image.convert("RGB") for image in image_list],
                return_tensors="pt",
            )
        else:
            inputs = self.processor(text=[prompt], return_tensors="pt")
        if inputs["input_ids"].ndim != 2 or inputs["input_ids"].shape[-1] == 0:
            raise RuntimeError("Prompt tokenization produced no input tokens")
        return inputs, prompt

    def build_chat_inputs(self, images: Sequence[Any] | Any | None, messages: Sequence[dict[str, Any]], *, add_generation_prompt: bool = True) -> tuple[dict[str, Any], str]:
        """Inputs for a multi-turn chat (``{"role", "content": str}`` turns); images go with the first user turn."""

        if images is None:
            image_list: list[Any] = []
        elif isinstance(images, (list, tuple)):
            image_list = list(images)
        else:
            image_list = [images]
        rendered: list[dict[str, Any]] = []
        images_pending = bool(image_list)
        for message in messages:
            role, text = str(message["role"]), str(message["content"])
            if role == "user" and images_pending:
                rendered.append({"role": role, "content": [{"type": "image"} for _ in image_list] + [{"type": "text", "text": text}]})
                images_pending = False
            else:
                rendered.append({"role": role, "content": [{"type": "text", "text": text}]})
        if self.prompt_format == "chat":
            prompt = self.processor.apply_chat_template(rendered, tokenize=False, add_generation_prompt=add_generation_prompt)
        else:
            flat: list[dict[str, Any]] = []
            for message in rendered:
                prefix = {"system": "", "user": "User: ", "assistant": "Assistant: "}.get(message["role"], "")
                blocks = list(message["content"])
                if prefix:
                    blocks = [{"type": "text", "text": prefix}] + blocks
                flat.extend(blocks + [{"type": "text", "text": "\n\n"}])
            flat.append({"type": "text", "text": "Assistant:"})
            prompt = self.processor.apply_chat_template(flat, tokenize=False, add_generation_prompt=False)
        if not isinstance(prompt, str) or not prompt.strip():
            raise RuntimeError("The processor rendered an empty chat prompt; check model.prompt_format")
        if image_list:
            inputs = self.processor(text=[prompt], images=[image.convert("RGB") for image in image_list], return_tensors="pt")
        else:
            inputs = self.processor(text=[prompt], return_tensors="pt")
        return inputs, prompt

    def token_spans(self, input_ids: Any, prompt: str, stimulus_text: str | None = None) -> dict[str, Any]:
        """Boolean position masks: img (image tokens), last (final prompt token), stim (stimulus text span)."""

        import torch

        ids = input_ids[0]
        length = int(ids.shape[0])
        spans: dict[str, Any] = {}
        if self._image_token_id is not None:
            image_mask = ids == self._image_token_id
            if bool(image_mask.any()):
                spans["img"] = image_mask
        last = torch.zeros(length, dtype=torch.bool)
        last[-1] = True
        spans["last"] = last
        if stimulus_text:
            start = prompt.find(stimulus_text)
            if start >= 0:
                try:
                    encoded = self.tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
                    offsets = encoded["offset_mapping"]
                except Exception:  # pragma: no cover - slow tokenizers lack offsets
                    offsets = None
                if offsets is not None:
                    end = start + len(stimulus_text)
                    mask = torch.zeros(length, dtype=torch.bool)
                    for index, (begin, finish) in enumerate(offsets[:length]):
                        if finish > start and begin < end:
                            mask[index] = True
                    if bool(mask.any()):
                        spans["stim"] = mask
        return spans

    # ------------------------------------------------------------------ forwards
    def _to_device(self, inputs: dict[str, Any]) -> dict[str, Any]:
        return {key: (value.to(self.input_device) if hasattr(value, "to") else value) for key, value in inputs.items()}

    def forward(self, inputs: dict[str, Any], spans: dict[str, Any] | None = None) -> Any:
        import torch

        self.current_spans = spans
        self.forward_calls += 1
        with torch.inference_mode():
            return self.model(**self._to_device(inputs), use_cache=False)

    def pooled_activations(
        self,
        images: Sequence[Any] | Any | None,
        prompt: str,
        *,
        site: str,
        readouts: Sequence[str],
        stimulus_text: str | None = None,
        layers: Sequence[int] | None = None,
    ) -> dict[str, np.ndarray]:
        """One forward pass; returns {readout: float16 array [num_layers, units]} for the requested readouts.

        ``img`` averages the image-token positions, ``stim`` the stimulus-text
        span and ``last`` takes the final prompt token. Readouts whose span is
        absent for this stimulus are omitted.
        """

        import torch

        inputs, prompt_text = self.build_inputs(images, prompt)
        spans = self.token_spans(inputs["input_ids"], prompt_text, stimulus_text)
        wanted = [name for name in readouts if name in spans]
        layer_indices = list(range(self.num_layers)) if layers is None else [int(index) for index in layers]
        with _Recorder(self, site, layer_indices) as recorder:
            self.forward(inputs, spans)
            captured = recorder.captured  # {layer_index: tensor [T, U]}
        output: dict[str, np.ndarray] = {}
        for name in wanted:
            mask = spans[name]
            pooled = []
            for index in layer_indices:
                hidden = captured[index]
                pooled.append(hidden[mask.to(hidden.device)].float().mean(dim=0))
            output[name] = torch.stack(pooled).cpu().numpy().astype(np.float16)
        return output

    def score_options(self, images: Sequence[Any] | Any | None, prompt: str, options: Sequence[str], *, record_dialogue: bool = True) -> dict[str, float]:
        """Renormalised probability of each option string under teacher forcing.

        One forward pass gives the first-token distribution; options spanning
        more than one token get a full forward pass with the option appended,
        so Qwen2-VL's multimodal rotary positions are always exact. Active
        perturbation hooks apply to every one of these forwards. The system
        prompt of the experiment is part of the chat. When a dialogue recorder
        is attached (battery stage) the item is also answered in free text
        (``record_dialogue=False`` for repeated framings of the same item).
        """

        import torch

        inputs, prompt_text = self.build_inputs(images, prompt, system=self.system_prompt)
        spans = self.token_spans(inputs["input_ids"], prompt_text)
        n_prompt = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            outputs = self.forward(inputs, spans)
            first = outputs.logits[0, -1].float().log_softmax(-1)
            scores: list[float] = []
            for option in options:
                ids = self.tokenizer(option, add_special_tokens=False)["input_ids"]
                if not ids:
                    raise ValueError(f"Option {option!r} tokenizes to nothing")
                log_prob = float(first[ids[0]].item())
                if len(ids) > 1:
                    extended = extend_inputs(inputs, ids)
                    full = self.forward(extended, self.token_spans(extended["input_ids"], prompt_text))
                    log_probs = full.logits[0, n_prompt - 1 : -1].float().log_softmax(-1)
                    log_prob = float(sum(log_probs[position, token].item() for position, token in enumerate(ids)))
                scores.append(log_prob)
        array = np.asarray(scores, dtype=np.float64)
        probabilities = np.exp(array - array.max())
        probabilities /= probabilities.sum()
        result = dict(zip(options, probabilities.tolist()))
        if record_dialogue and self.dialogue is not None:
            self.dialogue.record(self, images, prompt, options, result)
        return result

    def generate(
        self,
        images: Sequence[Any] | Any | None,
        prompt: str,
        *,
        max_new_tokens: int = 160,
        system: str | None = None,
    ) -> str:
        """Greedy free generation; the experiment system prompt is used unless ``system`` is given."""

        import torch

        inputs, prompt_text = self.build_inputs(images, prompt, system=self.system_prompt if system is None else system)
        self.current_spans = self.token_spans(inputs["input_ids"], prompt_text)
        self.forward_calls += 1
        with torch.inference_mode():
            generated = self.model.generate(
                **self._to_device(inputs), max_new_tokens=int(max_new_tokens), do_sample=False
            )
        trimmed = generated[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def chat(self, images: Sequence[Any] | Any | None, messages: Sequence[dict[str, Any]], *, max_new_tokens: int = 160) -> str:
        """Greedy continuation of a multi-turn chat (system / user / assistant turns), no sampling."""

        import torch

        inputs, prompt_text = self.build_chat_inputs(images, messages)
        self.current_spans = self.token_spans(inputs["input_ids"], prompt_text)
        self.forward_calls += 1
        with torch.inference_mode():
            generated = self.model.generate(**self._to_device(inputs), max_new_tokens=int(max_new_tokens), do_sample=False)
        trimmed = generated[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def perplexity(self, texts: Sequence[str]) -> float:
        import torch

        total_nll, total_tokens = 0.0, 0
        for text in texts:
            ids = self.tokenizer(text, return_tensors="pt")["input_ids"]
            inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
            with torch.inference_mode():
                outputs = self.forward(inputs, None)
                log_probs = outputs.logits[0, :-1].float().log_softmax(-1)
                targets = ids[0, 1:].to(log_probs.device)
                total_nll += float(-log_probs[torch.arange(len(targets)), targets].sum().item())
                total_tokens += int(len(targets))
        return math.exp(total_nll / max(total_tokens, 1))

    def close(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass


class _Recorder:
    """Forward hooks that keep the per-layer activation tensor of one forward pass."""

    def __init__(self, runtime: ModelRuntime, site: str, layer_indices: Sequence[int]) -> None:
        self.runtime = runtime
        self.site = site
        self.layer_indices = list(layer_indices)
        self.captured: dict[int, Any] = {}
        self._handles: list[Any] = []

    def __enter__(self) -> "_Recorder":
        for index in self.layer_indices:
            module, kind = site_module(self.runtime.layers[index], self.site)
            if kind == "pre":
                self._handles.append(module.register_forward_pre_hook(self._pre_hook(index)))
            else:
                self._handles.append(module.register_forward_hook(self._forward_hook(index)))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles = []

    def _store(self, index: int, tensor: Any) -> None:
        hidden = tensor[0] if tensor.ndim == 3 else tensor
        self.captured[index] = hidden.detach()

    def _pre_hook(self, index: int):
        def hook(_module: Any, args: tuple[Any, ...]) -> None:
            self._store(index, args[0])

        return hook

    def _forward_hook(self, index: int):
        def hook(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
            tensor = output[0] if isinstance(output, (tuple, list)) else output
            self._store(index, tensor)

        return hook


@contextmanager
def no_perturbation(runtime: Any) -> Iterator[Any]:
    yield runtime
