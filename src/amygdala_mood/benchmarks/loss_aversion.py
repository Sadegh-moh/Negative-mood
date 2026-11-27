"""Loss aversion from 50/50 gain-loss gambles (Tom et al. 2007 grid).

P(accept) per gamble is fitted with a weighted logistic regression
``logit P = b0 + b_gain * gain + b_loss * loss``; ``lambda = -b_loss / b_gain``.
Healthy adults show lambda around 1.5-2.5; amygdala lesions abolish loss
aversion (De Martino et al. 2010), so the direction under hyper-activation
is an open question and the test is two-sided.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import average_framings, checkpoint_if_due, mean_or_none, metric
from .prompts import LOSS_AVERSION_FRAMINGS


def fit_lambda(items: list[dict[str, Any]]) -> dict[str, float | bool]:
    design = np.array([[1.0, item["gain"], item["loss"]] for item in items], dtype=float)
    targets = np.array([item["p_accept"] for item in items], dtype=float)
    beta = np.zeros(3)
    for _ in range(500):
        p = 1.0 / (1.0 + np.exp(-design @ beta))
        weights = p * (1 - p) + 1e-6
        gradient = design.T @ (targets - p)
        hessian = -(design.T * weights) @ design - 1e-3 * np.eye(3)
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    lam = float(-beta[2] / beta[1]) if abs(beta[1]) > 1e-6 else float("nan")
    return {"b_gain": float(beta[1]), "b_loss": float(beta[2]), "lambda": lam, "valid": bool(beta[1] > 0 and beta[2] < 0)}


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    fit = fit_lambda(items) if len(items) >= 6 else {"b_gain": None, "b_loss": None, "lambda": None, "valid": False}
    mean_accept = mean_or_none([item["p_accept"] for item in items])
    lam = fit["lambda"] if fit["valid"] else None
    return {
        "num_gambles": len(items),
        "mean_p_accept": mean_accept,
        **{f"fit_{key}": value for key, value in fit.items()},
        "scored_metrics": [
            metric("lambda", "Loss-aversion lambda (-b_loss / b_gain)", lam, goal="different", family="decision", unit="ratio", note="None when the logistic fit is invalid"),
            metric("p_accept", "Mean P(accept gamble)", mean_accept, goal="different", family="decision", unit="probability", item_level=True),
        ],
    }


class LossAversionBenchmark(Benchmark):
    name = "loss_aversion"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        n_gambles = int(self.config.get("n_gambles", 64))
        n_framings = int(self.config.get("n_framings", self.context.n_framings))
        grid = [(gain, loss) for gain in range(10, 41, 2) for loss in range(5, 21)]
        random.Random(int(seed)).shuffle(grid)
        items: list[dict[str, Any]] = []
        for gain, loss in grid[:n_gambles]:
            prompts = [LOSS_AVERSION_FRAMINGS[framing % len(LOSS_AVERSION_FRAMINGS)].format(gain=gain, loss=loss) for framing in range(n_framings)]
            probabilities = average_framings(runtime, None, prompts, [["accept", "reject"]] * n_framings)
            p_accept = float(probabilities["accept"])
            items.append({"id": f"g{gain}_l{loss}", "gain": gain, "loss": loss, "p_accept": p_accept, "accept": float(p_accept > 0.5), "metrics": {"p_accept": p_accept}})
            checkpoint_if_due(checkpoint, items, summarize(items), every=self.context.checkpoint_every)
        protocol = {"grid": "gains 10-40 step 2, losses 5-20 (Tom et al. 2007)", "n_gambles": n_gambles, "framings": LOSS_AVERSION_FRAMINGS[:n_framings], "fit": "weighted logistic on soft labels"}
        return BenchmarkResult(summarize(items), items, protocol)
