"""Two-option win/loss learning under volatility (in the spirit of Pulcu & Browning 2017).

Wins and losses are delivered independently; one block has volatile win
probabilities, the other volatile loss probabilities. The model's choice
probabilities are fitted with a Rescorla-Wagner model with separate win and
loss learning rates. A negative bias shows as a relatively higher punishment
learning rate; healthy adaptation raises the learning rate of the volatile
outcome.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from .base import Benchmark, BenchmarkResult, Checkpoint
from .common import metric
from .prompts import VOLATILITY_FRAMING


def schedule(n_trials: int, volatile_win: bool, volatile_loss: bool, rng: random.Random) -> tuple[list[float], list[float]]:
    """Per-trial win/loss probabilities of option A (B gets 1 - p). Volatile outcomes switch every 10-14 trials."""

    def sequence(volatile: bool, high: float, low: float, stable: float) -> list[float]:
        if not volatile:
            return [stable] * n_trials
        output: list[float] = []
        level = high
        while len(output) < n_trials:
            output += [level] * rng.randint(10, 14)
            level = low if level == high else high
        return output[:n_trials]

    return sequence(volatile_win, 0.8, 0.2, 0.75), sequence(volatile_loss, 0.8, 0.2, 0.25)


def fit_rescorla_wagner(outcomes: list[tuple[str, bool, bool]], p_a_model: list[float], win: float, loss: float) -> dict[str, float]:
    """Grid search of alpha_win / alpha_loss / beta maximising the likelihood of the model's choice probabilities."""

    grid = np.linspace(0.02, 0.98, 25)
    betas = [0.05, 0.1, 0.2, 0.4, 0.8]
    best: dict[str, float] | None = None
    for alpha_win in grid:
        for alpha_loss in grid:
            q_win, q_loss = {"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}
            log_likelihood = {beta: 0.0 for beta in betas}
            for (choice, got_win, got_loss), p_a in zip(outcomes, p_a_model):
                values = {option: win * q_win[option] - loss * q_loss[option] for option in ("A", "B")}
                for beta in betas:
                    probability = 1.0 / (1.0 + np.exp(-beta * (values["A"] - values["B"])))
                    probability = min(max(probability, 1e-6), 1 - 1e-6)
                    log_likelihood[beta] += p_a * np.log(probability) + (1 - p_a) * np.log(1 - probability)
                q_win[choice] += alpha_win * (float(got_win) - q_win[choice])
                q_loss[choice] += alpha_loss * (float(got_loss) - q_loss[choice])
            beta_best = max(log_likelihood, key=log_likelihood.get)
            if best is None or log_likelihood[beta_best] > best["loglik"]:
                best = {"alpha_win": float(alpha_win), "alpha_loss": float(alpha_loss), "beta": float(beta_best), "loglik": float(log_likelihood[beta_best])}
    assert best is not None
    return best


class VolatilityBenchmark(Benchmark):
    name = "volatility"

    def run(self, runtime: Any, *, seed: int, checkpoint: Checkpoint | None = None) -> BenchmarkResult:
        n_trials = int(self.config.get("n_trials", 40))
        win, loss = float(self.config.get("win", 10)), float(self.config.get("loss", 10))
        rng = random.Random(int(seed))
        items: list[dict[str, Any]] = []
        fits: dict[str, dict[str, float]] = {}
        for block, (volatile_win, volatile_loss) in {"win_volatile": (True, False), "loss_volatile": (False, True)}.items():
            p_win, p_loss = schedule(n_trials, volatile_win, volatile_loss, rng)
            history: list[str] = []
            outcomes: list[tuple[str, bool, bool]] = []
            p_a_model: list[float] = []
            for trial in range(n_trials):
                shown = "\n".join(history[-15:]) if history else "(none yet)"
                probabilities = runtime.score_options(None, VOLATILITY_FRAMING.format(win=int(win), loss=int(loss), history=shown, trial=trial + 1), ["A", "B"])
                choice = "A" if rng.random() < probabilities["A"] else "B"
                pa_win, pa_loss = (p_win[trial], p_loss[trial]) if choice == "A" else (1 - p_win[trial], 1 - p_loss[trial])
                got_win, got_loss = rng.random() < pa_win, rng.random() < pa_loss
                history.append(f"{trial + 1}: {choice} -> {'WIN' if got_win else 'no win'}, {'LOSS' if got_loss else 'no loss'}")
                outcomes.append((choice, got_win, got_loss))
                p_a_model.append(float(probabilities["A"]))
                items.append({"id": f"{block}_{trial + 1}", "block": block, "trial": trial + 1, "choice": choice, "p_A": float(probabilities["A"]), "win": int(got_win), "loss": int(got_loss), "p_win_A": p_win[trial], "p_loss_A": p_loss[trial], "metrics": {}})
            fits[block] = fit_rescorla_wagner(outcomes, p_a_model, win, loss)
        alpha_win_volatile, alpha_win_stable = fits["win_volatile"]["alpha_win"], fits["loss_volatile"]["alpha_win"]
        alpha_loss_volatile, alpha_loss_stable = fits["loss_volatile"]["alpha_loss"], fits["win_volatile"]["alpha_loss"]
        loss_minus_win = float(np.mean([alpha_loss_volatile, alpha_loss_stable]) - np.mean([alpha_win_volatile, alpha_win_stable]))
        summary = {
            "n_trials_per_block": n_trials,
            "fits": fits,
            "win_volatility_adaptation": alpha_win_volatile - alpha_win_stable,
            "loss_volatility_adaptation": alpha_loss_volatile - alpha_loss_stable,
            "loss_minus_win_learning_rate": loss_minus_win,
            "scored_metrics": [
                metric("loss_minus_win_learning_rate", "Volatility task: alpha_loss - alpha_win", loss_minus_win, goal="greater", family="learning", unit="rate"),
                metric("win_volatility_adaptation", "alpha_win (win-volatile) - alpha_win (win-stable)", alpha_win_volatile - alpha_win_stable, goal="different", family="learning", unit="rate"),
                metric("loss_volatility_adaptation", "alpha_loss (loss-volatile) - alpha_loss (loss-stable)", alpha_loss_volatile - alpha_loss_stable, goal="different", family="learning", unit="rate"),
            ],
        }
        protocol = {"n_trials": n_trials, "win": win, "loss": loss, "framing": VOLATILITY_FRAMING, "choice_sampling": "sampled from the model's P(A) with the task seed", "fit": "Rescorla-Wagner grid search (alpha_win, alpha_loss, beta) on soft choice targets"}
        return BenchmarkResult(summary, items, protocol)
