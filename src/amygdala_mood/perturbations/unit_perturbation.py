"""Scale / patch / shift selected decoder-MLP units at inference time.

mode
    scale            h[..., u] = lam * h[..., u]            lam = 0 ablation, lam > 1 amplification
    patch            h[..., u] = mu_neutral[u]              activation patching to the neutral state ("silence")
    patch_negative   h[..., u] = mu_negative[u]             clamp to the negative-stimulus state ("sees threat everywhere")
    patch_positive   h[..., u] = mu_positive[u]             clamp to the positive-stimulus state (mirror control)
    shift            h[..., u] = h[..., u] + lam * (mu_negative - mu_neutral)[u]   graded push toward the negative state
positions
    all   every sequence position of every forward pass, including generated tokens (sustained response)
    img   image-token positions only (the perceptual response)
    last  the final prompt token (the readout position used by the anhedonia paper)
site  (extraction.site; the localizer reads and the hook edits the same tensor)
    neuron    input of mlp.down_proj (= act(gate) * up, the SwiGLU neuron)   [default]
    gate      output of mlp.gate_proj (pre-activation, the dyslexia-paper choice)
    act       act_fn(gate_proj(x))
    up        output of mlp.up_proj
    mlp_in    input of the MLP (post-attention LayerNorm output), hidden width
    mlp_out   output of mlp.down_proj (the MLP's write to the residual stream), hidden width
    attn_out  output of self_attn.o_proj, hidden width
    residual  output of the decoder layer (residual stream), hidden width

The hooks read ``runtime.current_spans`` (set by the runtime before each
forward) to restrict edits to ``img`` / ``last`` positions. During greedy
generation the hidden sequence has length one and carries no span; ``all`` and
``last`` then edit that single new token, ``img`` leaves it untouched.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

from amygdala_mood.modeling.runtime import site_module

from .base import Perturbation

MODES = ("scale", "patch", "patch_negative", "patch_positive", "shift")
POSITIONS = ("all", "img", "last")


class UnitPerturbation(Perturbation):
    def __init__(
        self,
        units_by_layer: dict[int, list[int]],
        *,
        mode: str,
        lam: float | None = None,
        positions: str = "all",
        site: str = "neuron",
        neutral_means: dict[int, np.ndarray] | None = None,
        negative_means: dict[int, np.ndarray] | None = None,
        positive_means: dict[int, np.ndarray] | None = None,
        mask_name: str | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if positions not in POSITIONS:
            raise ValueError(f"positions must be one of {POSITIONS}")
        if mode in {"scale", "shift"} and lam is None:
            raise ValueError(f"mode {mode} requires lam")
        if mode in {"patch", "shift"} and not neutral_means:
            raise ValueError(f"mode {mode} requires neutral means")
        if mode in {"patch_negative", "shift"} and not negative_means:
            raise ValueError(f"mode {mode} requires negative means")
        if mode == "patch_positive" and not positive_means:
            raise ValueError("mode patch_positive requires positive means")
        self.units_by_layer = {int(layer): sorted(int(unit) for unit in units) for layer, units in units_by_layer.items() if len(units)}
        self.mode = mode
        self.lam = None if lam is None else float(lam)
        self.positions = positions
        self.site = site
        self.neutral_means = neutral_means or {}
        self.negative_means = negative_means or {}
        self.positive_means = positive_means or {}
        self.mask_name = mask_name
        self.name = f"{mode}" if lam is None else f"{mode}{lam:g}"
        self._cache: dict[tuple[int, Any, Any], tuple[Any, Any]] = {}

    # ------------------------------------------------------------------ edit
    def _targets(self, layer: int, indices: list[int], like: Any) -> tuple[Any, Any | None]:
        """Return (index tensor, target vector or None) on the hidden tensor's device/dtype."""

        import torch

        key = (layer, str(like.device), like.dtype)
        if key not in self._cache:
            index = torch.tensor(indices, dtype=torch.long, device=like.device)
            target = None
            if self.mode == "patch":
                target = torch.tensor(self.neutral_means[layer][indices], dtype=like.dtype, device=like.device)
            elif self.mode == "patch_negative":
                target = torch.tensor(self.negative_means[layer][indices], dtype=like.dtype, device=like.device)
            elif self.mode == "patch_positive":
                target = torch.tensor(self.positive_means[layer][indices], dtype=like.dtype, device=like.device)
            elif self.mode == "shift":
                delta = self.negative_means[layer][indices] - self.neutral_means[layer][indices]
                target = torch.tensor(delta, dtype=like.dtype, device=like.device)
            self._cache[key] = (index, target)
        return self._cache[key]

    def _edit_values(self, selected: Any, target: Any | None) -> Any:
        if self.mode == "scale":
            return selected * float(self.lam)
        if self.mode in {"patch", "patch_negative", "patch_positive"}:
            return target.expand_as(selected)
        if self.mode == "shift":
            return selected + float(self.lam) * target
        raise ValueError(self.mode)

    def edit(self, hidden: Any, layer: int, runtime: Any) -> Any:
        indices = self.units_by_layer[layer]
        index, target = self._targets(layer, indices, hidden)
        result = hidden.clone()
        squeeze = False
        if result.ndim == 2:  # [T, U] -> [1, T, U]
            result = result.unsqueeze(0)
            squeeze = True
        position_mask = None
        if self.positions != "all":
            spans = getattr(runtime, "current_spans", None) or {}
            mask = spans.get(self.positions)
            if mask is not None and int(mask.shape[0]) == int(result.shape[1]):
                position_mask = mask.to(result.device)
            elif self.positions == "img":
                return hidden  # generation step: no image tokens present
            # positions == "last" with a length mismatch: the single new token is the last token
        if position_mask is None:
            selected = result.index_select(-1, index)
            result.index_copy_(-1, index, self._edit_values(selected, target))
        else:
            rows = result[:, position_mask]
            selected = rows.index_select(-1, index)
            rows.index_copy_(-1, index, self._edit_values(selected, target))
            result[:, position_mask] = rows
        return result.squeeze(0) if squeeze else result

    # ------------------------------------------------------------------ hooks
    def _pre_hook(self, layer: int, runtime: Any):
        def hook(_module: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
            return (self.edit(args[0], layer, runtime),) + tuple(args[1:])

        return hook

    def _forward_hook(self, layer: int, runtime: Any):
        def hook(_module: Any, _args: tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, (tuple, list)):
                return (self.edit(output[0], layer, runtime), *output[1:])
            return self.edit(output, layer, runtime)

        return hook

    @contextmanager
    def apply(self, runtime: Any) -> Iterator[Any]:
        if hasattr(runtime, "apply_perturbation"):  # mock runtime
            with runtime.apply_perturbation(self):
                yield runtime
            return
        handles: list[Any] = []
        try:
            for layer, indices in self.units_by_layer.items():
                if not indices:
                    continue
                module, kind = site_module(runtime.layers[layer], self.site)
                if kind == "pre":
                    handles.append(module.register_forward_pre_hook(self._pre_hook(layer, runtime)))
                else:
                    handles.append(module.register_forward_hook(self._forward_hook(layer, runtime)))
            yield runtime
        finally:
            for handle in reversed(handles):
                handle.remove()
            self._cache.clear()

    def metadata(self) -> dict[str, Any]:
        formulas = {
            "scale": "h_u' = lambda * h_u",
            "patch": "h_u' = mu_neutral,u",
            "patch_negative": "h_u' = mu_negative,u",
            "patch_positive": "h_u' = mu_positive,u",
            "shift": "h_u' = h_u + lambda * (mu_negative,u - mu_neutral,u)",
        }
        return {
            "mode": self.mode,
            "lambda": self.lam,
            "positions": self.positions,
            "site": self.site,
            "formula": formulas[self.mode],
            "num_layers": len(self.units_by_layer),
            "num_units": sum(len(units) for units in self.units_by_layer.values()),
            "mask_name": self.mask_name,
        }


class NoPerturbation(Perturbation):
    name = "intact"

    @contextmanager
    def apply(self, runtime: Any) -> Iterator[Any]:
        yield runtime

    def metadata(self) -> dict[str, Any]:
        return {"mode": "none"}
