"""ModelRuntime on a tiny fake Qwen2-VL-like model: token spans, pooled readouts, option scoring."""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from amygdala_mood.modeling.runtime import GenerationSettings, ModelRuntime, extend_inputs, resolve_decoder_layers, site_module, unit_count  # noqa: E402
from amygdala_mood.perturbations import create_perturbation  # noqa: E402
from amygdala_mood.selection.mask_io import mask_payload  # noqa: E402

VOCAB = ["<pad>", "<|image_pad|>", "<|im_start|>", "<|im_end|>", "user", "assistant", "Look", "at", "this", "image", ".", "Read", "word", ":", "yes", "no", "sad", "happy", "1", "2", "3", "A", "B", "gloom", "##y", "The", "day", "is", "calm"]
HIDDEN, INTERMEDIATE, LAYERS, IMAGE_TOKENS = 8, 12, 3, 4


class FakeTokenizer:
    unk_token_id = 0

    def __init__(self) -> None:
        self.vocab = {token: index for index, token in enumerate(VOCAB)}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self.vocab.get(token, 0)

    def _pieces(self, text: str) -> list[tuple[str, int, int]]:
        pieces: list[tuple[str, int, int]] = []
        for match in re.finditer(r"<\|[a-z_]+\|>|\w+|[^\w\s]", text):
            token = match.group(0)
            if token in self.vocab:
                pieces.append((token, match.start(), match.end()))
            elif token == "gloomy":  # a two-piece word
                pieces.append(("gloom", match.start(), match.start() + 5))
                pieces.append(("##y", match.start() + 5, match.end()))
            else:
                pieces.append(("<pad>", match.start(), match.end()))
        return pieces

    def __call__(self, text, return_offsets_mapping: bool = False, add_special_tokens: bool = True, return_tensors=None):
        pieces = self._pieces(text)
        ids = [self.vocab[token] for token, _, _ in pieces]
        output = {"input_ids": torch.tensor([ids]) if return_tensors == "pt" else ids}
        if return_offsets_mapping:
            output["offset_mapping"] = [(start, end) for _, start, end in pieces]
        return output


class FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        parts = []
        for message in messages:
            content = message["content"]
            text = ""
            if isinstance(content, str):
                text = content
            else:
                for block in content:
                    text += "<|image_pad|> " * IMAGE_TOKENS if block["type"] == "image" else block["text"]
            parts.append(f"<|im_start|> {message['role']} {text} <|im_end|>")
        prompt = " ".join(parts)
        if add_generation_prompt:
            prompt += " <|im_start|> assistant"
        return prompt

    def __call__(self, text, images=None, return_tensors="pt"):
        ids = self.tokenizer(text[0], return_tensors="pt")["input_ids"]
        # transformers >= 5 processors return per-token modality types (0 text, 1 image) used by M-RoPE
        mm_token_type_ids = (ids == VOCAB.index("<|image_pad|>")).to(torch.int64)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "mm_token_type_ids": mm_token_type_ids}

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(VOCAB[int(index)] for index in ids[0] if VOCAB[int(index)] not in {"<pad>", "<|im_end|>"})]


class MLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = torch.nn.Linear(INTERMEDIATE, HIDDEN, bias=False)
        self.act_fn = torch.nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Attention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.o_proj = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)

    def forward(self, x):
        return self.o_proj(x)


class Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = Attention()
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.self_attn(x)
        return x + self.mlp(x)


class FakeModel(torch.nn.Module):
    """Embedding -> causal-free decoder layers (position mixing by cumulative mean) -> LM head."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.model = SimpleNamespace(language_model=SimpleNamespace(layers=torch.nn.ModuleList([Layer() for _ in range(LAYERS)])))
        self.embed = torch.nn.Embedding(len(VOCAB), HIDDEN)
        self.lm_head = torch.nn.Linear(HIDDEN, len(VOCAB))

    def forward(self, input_ids, attention_mask=None, mm_token_type_ids=None, use_cache=False, **_):
        # Qwen2-VL's get_rope_index indexes mm_token_type_ids with the attention mask: mismatched lengths crash.
        for name, tensor in (("attention_mask", attention_mask), ("mm_token_type_ids", mm_token_type_ids)):
            if tensor is not None and tuple(tensor.shape) != tuple(input_ids.shape):
                raise IndexError(f"The shape of {name} {tuple(tensor.shape)} does not match input_ids {tuple(input_ids.shape)}")
        hidden = self.embed(input_ids)
        hidden = torch.cumsum(hidden, dim=1) / torch.arange(1, hidden.shape[1] + 1).view(1, -1, 1)
        for layer in self.model.language_model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))

    def generate(self, input_ids, attention_mask=None, mm_token_type_ids=None, max_new_tokens=4, do_sample=False, **_):
        ids = input_ids
        for _ in range(int(max_new_tokens)):
            logits = self.forward(ids).logits[:, -1]
            ids = torch.cat([ids, logits.argmax(-1, keepdim=True)], dim=1)
        return ids


@pytest.fixture
def runtime() -> ModelRuntime:
    return ModelRuntime(FakeModel(), FakeProcessor(), model_path="fake", input_device="cpu", prompt_format="chat", image_side=448)


def test_structure_helpers(runtime: ModelRuntime) -> None:
    assert runtime.num_layers == LAYERS and runtime.units("neuron") == INTERMEDIATE and runtime.units("gate") == INTERMEDIATE
    assert len(resolve_decoder_layers(runtime.model)) == LAYERS
    module, kind = site_module(runtime.layers[0], "neuron")
    assert module is runtime.layers[0].mlp.down_proj and kind == "pre"
    assert site_module(runtime.layers[0], "gate")[1] == "forward" and unit_count(runtime.layers[0], "act") == INTERMEDIATE
    assert runtime.image_token_id == VOCAB.index("<|image_pad|>")
    settings = GenerationSettings.from_mapping({"max_new_tokens": 12, "system_prompt": None, "ignored": 1})
    assert settings.max_new_tokens == 12 and settings.system_prompt is None


def test_token_spans(runtime: ModelRuntime) -> None:
    image = Image.new("RGB", (16, 16))
    inputs, prompt = runtime.build_inputs(image, "Look at this image.")
    spans = runtime.token_spans(inputs["input_ids"], prompt)
    assert int(spans["img"].sum()) == IMAGE_TOKENS
    assert spans["last"].sum() == 1 and bool(spans["last"][-1])
    assert "stim" not in spans
    inputs, prompt = runtime.build_inputs(None, "Read this word: gloomy")
    spans = runtime.token_spans(inputs["input_ids"], prompt, stimulus_text="gloomy")
    assert "img" not in spans
    stim_positions = torch.nonzero(spans["stim"]).flatten().tolist()
    ids = inputs["input_ids"][0].tolist()
    assert [VOCAB[ids[position]] for position in stim_positions] == ["gloom", "##y"]


def test_pooled_activations_match_manual_means(runtime: ModelRuntime) -> None:
    image = Image.new("RGB", (16, 16))
    pooled = runtime.pooled_activations(image, "Look at this image.", site="neuron", readouts=["img", "last", "stim"])
    assert set(pooled) == {"img", "last"} and pooled["img"].shape == (LAYERS, INTERMEDIATE) and pooled["img"].dtype == np.float16
    inputs, prompt = runtime.build_inputs(image, "Look at this image.")
    spans = runtime.token_spans(inputs["input_ids"], prompt)
    captured: list[torch.Tensor] = []
    handle = runtime.layers[1].mlp.down_proj.register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach()[0]))
    runtime.forward(inputs, spans)
    handle.remove()
    manual_img = captured[0][spans["img"]].mean(dim=0).numpy()
    manual_last = captured[0][-1].numpy()
    assert np.allclose(pooled["img"][1], manual_img, atol=2e-3)
    assert np.allclose(pooled["last"][1], manual_last, atol=2e-3)
    text = runtime.pooled_activations(None, "Read this word: gloomy", site="neuron", readouts=["img", "last", "stim"], stimulus_text="gloomy")
    assert set(text) == {"last", "stim"}
    gate = runtime.pooled_activations(image, "Look at this image.", site="gate", readouts=["img"], layers=[0, 2])
    assert gate["img"].shape == (2, INTERMEDIATE)


def test_score_options_and_perturbation(runtime: ModelRuntime) -> None:
    probabilities = runtime.score_options(None, "Read this word: sad", ["yes", "no", "gloomy"])
    assert set(probabilities) == {"yes", "no", "gloomy"} and abs(sum(probabilities.values()) - 1) < 1e-9
    assert all(0 < value < 1 for value in probabilities.values())
    # manual check of the single-token options
    inputs, prompt = runtime.build_inputs(None, "Read this word: sad")
    with torch.no_grad():
        logits = runtime.model(**inputs).logits[0, -1].log_softmax(-1)
    yes, no = float(logits[VOCAB.index("yes")]), float(logits[VOCAB.index("no")])
    assert probabilities["yes"] / probabilities["no"] == pytest.approx(np.exp(yes - no), rel=1e-4)
    # the two-token option multiplies both conditional probabilities
    extended = torch.cat([inputs["input_ids"], torch.tensor([[VOCAB.index("gloom"), VOCAB.index("##y")]])], dim=1)
    with torch.no_grad():
        full = runtime.model(input_ids=extended).logits[0].log_softmax(-1)
    n = inputs["input_ids"].shape[1]
    manual = float(full[n - 1, VOCAB.index("gloom")] + full[n, VOCAB.index("##y")])
    assert probabilities["gloomy"] / probabilities["yes"] == pytest.approx(np.exp(manual - yes), rel=1e-4)
    with pytest.raises(ValueError):
        runtime.score_options(None, "Read this word: sad", [""])
    mask = mask_payload(name="m", kind="localized", units=[{"layer": 0, "unit": index} for index in range(INTERMEDIATE)], num_layers=LAYERS, num_units=INTERMEDIATE, site="neuron", metadata={})
    with create_perturbation("scale", mask=mask, lam=0.0).apply(runtime):
        perturbed = runtime.score_options(None, "Read this word: sad", ["yes", "no", "gloomy"])
    assert perturbed != probabilities
    assert runtime.score_options(None, "Read this word: sad", ["yes", "no", "gloomy"]) == probabilities  # hooks removed


def test_generate_and_perplexity(runtime: ModelRuntime) -> None:
    text = runtime.generate(None, "Read this word: sad", max_new_tokens=3)
    assert isinstance(text, str)
    perplexity = runtime.perplexity(["The day is calm .", "Look at this image ."])
    assert perplexity > 1.0 and np.isfinite(perplexity)
    calls = runtime.forward_calls
    runtime.perplexity(["The day is calm ."])
    assert runtime.forward_calls == calls + 1


def test_extend_inputs_pads_every_per_token_tensor(runtime: ModelRuntime) -> None:
    image = Image.new("RGB", (16, 16))
    inputs, _prompt = runtime.build_inputs(image, "Look at this image.")
    inputs["pixel_values"] = torch.zeros(IMAGE_TOKENS * 4, 3)  # a non per-token tensor must pass through untouched
    extended = extend_inputs(inputs, [VOCAB.index("gloom"), VOCAB.index("##y")])
    length = inputs["input_ids"].shape[1] + 2
    assert extended["input_ids"].shape == (1, length)
    assert extended["attention_mask"].shape == (1, length) and bool(extended["attention_mask"].all())
    assert extended["mm_token_type_ids"].shape == (1, length) and extended["mm_token_type_ids"][0, -2:].tolist() == [0, 0]
    assert extended["mm_token_type_ids"][0, : inputs["input_ids"].shape[1]].equal(inputs["mm_token_type_ids"][0])
    assert extended["pixel_values"] is inputs["pixel_values"]
    # the scoring path itself exercises the fake model's alignment check with a two-token option
    probabilities = runtime.score_options(image, "Look at this image.", ["yes", "gloomy"])
    assert abs(sum(probabilities.values()) - 1) < 1e-9


def test_system_prompt_and_multi_turn_chat(runtime: ModelRuntime) -> None:
    from amygdala_mood.modeling.dialogue import DialogueRecorder, DialogueSettings, parse_choice

    runtime.system_prompt = "You are a participant in this experiment."
    inputs, prompt = runtime.build_inputs(None, "Read this word: sad", system=runtime.system_prompt)
    assert "system You are a participant" in prompt and prompt.index("system") < prompt.index("user")
    with_system = runtime.score_options(None, "Read this word: sad", ["yes", "no"])
    runtime.system_prompt = None
    assert runtime.score_options(None, "Read this word: sad", ["yes", "no"]) != with_system  # the system prompt is part of the scored chat
    # multi-turn chat: every turn is rendered in order, images go with the first user turn, generation is greedy
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Read this word: sad"}, {"role": "assistant", "content": "yes"}, {"role": "user", "content": "Why ?"}]
    chat_inputs, chat_prompt = runtime.build_chat_inputs(Image.new("RGB", (16, 16)), messages)
    assert chat_prompt.index("system") < chat_prompt.index("user") < chat_prompt.index("assistant yes") < chat_prompt.index("Why")
    assert chat_prompt.count("<|image_pad|>") == IMAGE_TOKENS and chat_prompt.index("<|image_pad|>") < chat_prompt.index("Read")
    assert int(chat_inputs["mm_token_type_ids"].sum()) == IMAGE_TOKENS
    first = runtime.chat(None, messages, max_new_tokens=3)
    assert isinstance(first, str) and runtime.chat(None, messages, max_new_tokens=3) == first  # greedy = deterministic
    # the recorder answers each scored item in three turns (choice, why, feeling), once per item
    recorder = DialogueRecorder(DialogueSettings(enabled=True, items_per_benchmark=1, max_new_tokens=3), system_prompt="sys")
    recorder.begin(benchmark="phq9", label="intact run=0", active=True)
    runtime.dialogue = recorder
    calls = runtime.forward_calls
    runtime.score_options(None, "Read this word: sad", ["yes", "no"], record_dialogue=False)
    assert runtime.forward_calls == calls + 1 and recorder.entries == []
    runtime.score_options(None, "Read this word: sad", ["yes", "no"])
    runtime.score_options(None, "Read this word: happy", ["yes", "no"])  # beyond items_per_benchmark: scored only
    entries = recorder.finish()
    runtime.dialogue = None
    assert len(entries) == 1 and set(entries[0]) >= {"prompt", "options", "teacher_forced", "argmax_option", "generated_choice", "parsed_choice", "agrees_with_argmax", "why", "feeling"}
    assert entries[0]["options"] == ["yes", "no"] and entries[0]["item"] == 1
    assert parse_choice("I pick 2 because 1 and 3 are worse", ["1", "2", "3"]) == "2"
    assert parse_choice("Option B.", ["A", "B"]) == "B" and parse_choice("neither", ["A", "B"]) is None
    assert parse_choice("I would rate it 7.5", ["7", "8"]) is None  # 7.5 is not the option 7


def test_every_site_is_readable_and_editable(runtime: ModelRuntime) -> None:
    from amygdala_mood.modeling.runtime import SITES, SITE_DESCRIPTIONS

    widths = {"neuron": INTERMEDIATE, "gate": INTERMEDIATE, "act": INTERMEDIATE, "up": INTERMEDIATE, "mlp_in": HIDDEN, "mlp_out": HIDDEN, "attn_out": HIDDEN, "residual": HIDDEN}
    assert set(SITES) == set(widths) == set(SITE_DESCRIPTIONS)
    baseline = runtime.score_options(None, "Read this word: sad", ["yes", "no"])
    for site in SITES:
        assert runtime.units(site) == widths[site], site
        pooled = runtime.pooled_activations(None, "Read this word: sad", site=site, readouts=["last"])
        assert pooled["last"].shape == (LAYERS, widths[site]), site
        mask = mask_payload(name="m", kind="localized", units=[{"layer": 1, "unit": index} for index in range(widths[site])], num_layers=LAYERS, num_units=widths[site], site=site, metadata={})
        with create_perturbation("scale", mask=mask, lam=0.0).apply(runtime):
            perturbed = runtime.score_options(None, "Read this word: sad", ["yes", "no"])
        assert perturbed != baseline, site  # zeroing every unit of the site in layer 1 changes the answer
        assert runtime.score_options(None, "Read this word: sad", ["yes", "no"]) == baseline, site  # hooks removed
