from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from amygdala_mood.modeling.mock import MockRuntime  # noqa: E402
from amygdala_mood.perturbations import UnitPerturbation, create_perturbation, intact  # noqa: E402
from amygdala_mood.selection.mask_io import mask_payload  # noqa: E402

HIDDEN, INTERMEDIATE, LAYERS = 8, 16, 3


class _MLP(torch.nn.Module):
    """Qwen2-style SwiGLU block: down_proj(act(gate_proj(x)) * up_proj(x))."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = torch.nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = torch.nn.Linear(INTERMEDIATE, HIDDEN, bias=False)
        self.act_fn = torch.nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = _MLP()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _Runtime:
    """Minimal stand-in for ModelRuntime: a list of decoder layers plus current token spans."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        self.layers = [_Layer() for _ in range(LAYERS)]
        self.current_spans: dict | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def _neuron_inputs(runtime: _Runtime, x: torch.Tensor) -> list[torch.Tensor]:
    """Capture the down_proj inputs (the 'neuron' site) of every layer."""

    captured: list[torch.Tensor] = []
    handles = [layer.mlp.down_proj.register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach().clone())) for layer in runtime.layers]
    runtime.forward(x)
    for handle in handles:
        handle.remove()
    return captured


def _mask(units: dict[int, list[int]], name: str = "test") -> dict:
    rows = [{"layer": layer, "unit": unit} for layer, indices in units.items() for unit in indices]
    return mask_payload(name=name, kind="localized", units=rows, num_layers=LAYERS, num_units=INTERMEDIATE, site="neuron", metadata={})


def _means(seed: int = 1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    neutral = rng.normal(0, 0.5, size=(LAYERS, INTERMEDIATE)).astype(np.float32)
    negative = neutral + rng.uniform(0.5, 1.5, size=(LAYERS, INTERMEDIATE)).astype(np.float32)
    positive = neutral - 0.3
    return {"negative": negative, "neutral": neutral, "positive": positive}


@pytest.fixture
def runtime() -> _Runtime:
    return _Runtime()


@pytest.fixture
def tokens() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(1, 5, HIDDEN)


def test_scale_edits_only_selected_units(runtime: _Runtime, tokens: torch.Tensor) -> None:
    units = {0: [1, 4], 2: [7]}
    before = _neuron_inputs(runtime, tokens)
    perturbation = create_perturbation("scale", mask=_mask(units), lam=0.0)
    with perturbation.apply(runtime):
        during = _neuron_inputs(runtime, tokens)
    after = _neuron_inputs(runtime, tokens)
    assert torch.allclose(during[0][..., [1, 4]], torch.zeros(1, 5, 2))
    untouched = [i for i in range(INTERMEDIATE) if i not in (1, 4)]
    assert torch.allclose(during[0][..., untouched], before[0][..., untouched])
    assert not torch.allclose(during[1], before[1])  # downstream layers change through the residual stream
    assert torch.allclose(during[2][..., 7], torch.zeros(1, 5))
    for a, b in zip(after, before):  # hooks removed
        assert torch.allclose(a, b)
    assert perturbation.metadata()["num_units"] == 3 and perturbation.name == "scale0"


def test_scale_lambda_two_doubles(runtime: _Runtime, tokens: torch.Tensor) -> None:
    before = _neuron_inputs(runtime, tokens)
    with create_perturbation("scale", mask=_mask({1: [3]}), lam=2.0).apply(runtime):
        during = _neuron_inputs(runtime, tokens)
    assert torch.allclose(during[1][..., 3], 2.0 * before[1][..., 3], atol=1e-6)


def test_patch_and_shift_use_condition_means(runtime: _Runtime, tokens: torch.Tensor) -> None:
    means = _means()
    units = {0: [2, 5], 1: [0]}
    before = _neuron_inputs(runtime, tokens)
    with create_perturbation("patch", mask=_mask(units), condition_means=means).apply(runtime):
        patched = _neuron_inputs(runtime, tokens)
    assert torch.allclose(patched[0][..., [2, 5]], torch.tensor(means["neutral"][0, [2, 5]]).expand(1, 5, 2), atol=1e-6)
    assert torch.allclose(patched[1][..., 0], torch.tensor(means["neutral"][1, 0]).expand(1, 5), atol=1e-6)
    with create_perturbation("patch_negative", mask=_mask(units), condition_means=means).apply(runtime):
        negative = _neuron_inputs(runtime, tokens)
    assert torch.allclose(negative[0][..., [2, 5]], torch.tensor(means["negative"][0, [2, 5]]).expand(1, 5, 2), atol=1e-6)
    with create_perturbation("shift", mask=_mask(units), condition_means=means, lam=1.5).apply(runtime):
        shifted = _neuron_inputs(runtime, tokens)
    delta = torch.tensor(means["negative"][0, [2, 5]] - means["neutral"][0, [2, 5]])
    assert torch.allclose(shifted[0][..., [2, 5]], before[0][..., [2, 5]] + 1.5 * delta, atol=1e-6)
    with create_perturbation("patch_positive", mask=_mask(units), condition_means=means).apply(runtime):
        positive = _neuron_inputs(runtime, tokens)
    assert torch.allclose(positive[1][..., 0], torch.tensor(means["positive"][1, 0]).expand(1, 5), atol=1e-6)


def test_contrast_labels_override_default_means(runtime: _Runtime, tokens: torch.Tensor) -> None:
    means = _means()
    means["a__sad"] = means["negative"] + 10.0
    means["b__neutral"] = means["neutral"] + 5.0
    with create_perturbation("patch", mask=_mask({0: [1]}), condition_means=means).apply(runtime):
        patched = _neuron_inputs(runtime, tokens)
    assert torch.allclose(patched[0][..., 1], torch.tensor(means["b__neutral"][0, 1]).expand(1, 5), atol=1e-6)


def test_positions_restrict_edits_to_spans(runtime: _Runtime, tokens: torch.Tensor) -> None:
    before = _neuron_inputs(runtime, tokens)
    image_mask = torch.tensor([False, True, True, False, False])
    last_mask = torch.tensor([False, False, False, False, True])
    runtime.current_spans = {"img": image_mask, "last": last_mask}
    with create_perturbation("scale", mask=_mask({0: [6]}), lam=0.0, positions="img").apply(runtime):
        during = _neuron_inputs(runtime, tokens)
    assert torch.allclose(during[0][0, image_mask, 6], torch.zeros(2))
    assert torch.allclose(during[0][0, ~image_mask, 6], before[0][0, ~image_mask, 6])
    with create_perturbation("scale", mask=_mask({0: [6]}), lam=0.0, positions="last").apply(runtime):
        during = _neuron_inputs(runtime, tokens)
    assert during[0][0, 4, 6].abs().item() < 1e-7 and torch.allclose(during[0][0, :4, 6], before[0][0, :4, 6])
    # generation step: a single new token with positions=img leaves the activations untouched
    runtime.current_spans = {"img": image_mask, "last": last_mask}
    single = tokens[:, :1]
    plain = _neuron_inputs(runtime, single)
    with create_perturbation("scale", mask=_mask({0: [6]}), lam=0.0, positions="img").apply(runtime):
        edited = _neuron_inputs(runtime, single)
    assert torch.allclose(plain[0], edited[0])
    # ... while positions=last edits the single new token
    with create_perturbation("scale", mask=_mask({0: [6]}), lam=0.0, positions="last").apply(runtime):
        edited = _neuron_inputs(runtime, single)
    assert edited[0][0, 0, 6].abs().item() < 1e-7


def test_gate_site_hook(runtime: _Runtime, tokens: torch.Tensor) -> None:
    captured: list[torch.Tensor] = []
    handle = runtime.layers[1].mlp.act_fn.register_forward_pre_hook(lambda _m, args: captured.append(args[0].detach().clone()))
    runtime.forward(tokens)
    before = captured[-1]
    with UnitPerturbation({1: [2]}, mode="scale", lam=0.0, site="gate").apply(runtime):
        runtime.forward(tokens)
    handle.remove()
    assert torch.allclose(captured[-1][..., 2], torch.zeros(1, 5)) and torch.allclose(captured[-1][..., 3], before[..., 3])


def test_validation_of_arguments() -> None:
    with pytest.raises(ValueError):
        UnitPerturbation({0: [1]}, mode="scale")  # lambda missing
    with pytest.raises(ValueError):
        UnitPerturbation({0: [1]}, mode="patch")  # means missing
    with pytest.raises(ValueError):
        create_perturbation("explode", mask=_mask({0: [1]}))
    assert intact().metadata() == {"mode": "none"}


def test_mock_runtime_dispatch() -> None:
    runtime = MockRuntime()
    perturbation = create_perturbation("scale", mask=_mask({0: [3]}), lam=2.0)
    with perturbation.apply(runtime):
        assert runtime.active_perturbation is perturbation
        assert runtime.negative_bias() > 0
    assert runtime.active_perturbation is None and runtime.negative_bias() == 0.0
