"""Per-unit statistics for the localizer (vectorised over all layers and units).

Arrays are ``[n_stimuli, n_layers, n_units]`` (observations first) unless noted.
"""

from __future__ import annotations

import numpy as np


def welch_t(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpaired Welch t (first > second) and Cohen's d per unit."""

    mean_a, mean_b = first.mean(axis=0), second.mean(axis=0)
    var_a, var_b = first.var(axis=0, ddof=1), second.var(axis=0, ddof=1)
    n_a, n_b = first.shape[0], second.shape[0]
    standard_error = np.sqrt(var_a / n_a + var_b / n_b) + 1e-8
    statistic = (mean_a - mean_b) / standard_error
    pooled = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / max(n_a + n_b - 2, 1)) + 1e-8
    effect = (mean_a - mean_b) / pooled
    return statistic.astype(np.float64), effect.astype(np.float64)


def welch_dof(first: np.ndarray, second: np.ndarray) -> float:
    """Conservative degrees of freedom (n_a + n_b - 2) used for one-sided p-values."""

    return float(first.shape[0] + second.shape[0] - 2)


def zscore_difference(first: np.ndarray, second: np.ndarray, *, within_layer: bool = True) -> np.ndarray:
    """|mean_a - mean_b| z-scored across units (the anhedonia-paper statistic)."""

    difference = np.abs(first.mean(axis=0) - second.mean(axis=0))
    if within_layer:
        mu = difference.mean(axis=1, keepdims=True)
        sd = difference.std(axis=1, keepdims=True) + 1e-8
    else:
        mu, sd = difference.mean(), difference.std() + 1e-8
    return ((difference - mu) / sd).astype(np.float64)


def t_with_covariate(activations: np.ndarray, condition: np.ndarray, covariate: np.ndarray) -> np.ndarray:
    """OLS ``y = b0 + b1*condition + b2*covariate`` per unit; returns the t of b1.

    ``activations`` is ``[n, L, U]`` (or ``[n, K]``); ``condition`` is 1 for the
    target condition and 0 otherwise; ``covariate`` (e.g. arousal) is standardised.
    """

    n = activations.shape[0]
    covariate = np.asarray(covariate, dtype=np.float64)
    standardised = (covariate - covariate.mean()) / (covariate.std() + 1e-8)
    design = np.stack([np.ones(n), np.asarray(condition, dtype=np.float64), standardised], axis=1)
    if n <= design.shape[1]:
        raise ValueError("The covariate regression needs more than three observations")
    targets = activations.reshape(n, -1).astype(np.float64)
    beta, *_ = np.linalg.lstsq(design, targets, rcond=None)
    residuals = targets - design @ beta
    dof = n - design.shape[1]
    sigma_squared = (residuals**2).sum(axis=0) / dof
    gram_inverse = np.linalg.pinv(design.T @ design)
    standard_error = np.sqrt(np.maximum(sigma_squared * gram_inverse[1, 1], 0.0)) + 1e-8
    return (beta[1] / standard_error).reshape(activations.shape[1:])


def bh_fdr(p_values: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg: boolean mask of rejected (significant) tests."""

    flat = p_values.ravel()
    count = flat.size
    order = np.argsort(flat)
    ranked = flat[order]
    thresholds = q * (np.arange(1, count + 1) / count)
    passed = ranked <= thresholds
    last = int(np.max(np.where(passed)[0]) + 1) if passed.any() else 0
    mask = np.zeros(count, dtype=bool)
    mask[order[:last]] = True
    return mask.reshape(p_values.shape)


def t_to_p_onesided(statistic: np.ndarray, dof: float) -> np.ndarray:
    from scipy import stats

    return stats.t.sf(statistic, dof)


def split_half(first: np.ndarray, second: np.ndarray, *, seed: int = 0) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Random stratified split of both conditions into two halves."""

    rng = np.random.default_rng(seed)
    perm_a, perm_b = rng.permutation(first.shape[0]), rng.permutation(second.shape[0])
    half_a, half_b = first.shape[0] // 2, second.shape[0] // 2
    return (first[perm_a[:half_a]], second[perm_b[:half_b]]), (first[perm_a[half_a:]], second[perm_b[half_b:]])


def split_half_reliability(first: np.ndarray, second: np.ndarray, *, alive: np.ndarray, top_fraction: float = 0.005, seed: int = 0) -> dict[str, float]:
    """Pearson r between the two half-sample t-maps and the replication rate of the top units."""

    (a1, b1), (a2, b2) = split_half(first, second, seed=seed)
    if min(a1.shape[0], b1.shape[0], a2.shape[0], b2.shape[0]) < 2:
        return {"r": float("nan"), "top_overlap": float("nan"), "top_k": 0}
    t1, _ = welch_t(a1, b1)
    t2, _ = welch_t(a2, b2)
    live_1, live_2 = t1[alive].ravel(), t2[alive].ravel()
    r = float(np.corrcoef(live_1, live_2)[0, 1]) if live_1.size > 2 else float("nan")
    k = max(10, int(top_fraction * alive.sum()))
    top_1 = set(np.argsort(-t1.ravel())[:k].tolist())
    top_2 = set(np.argsort(-t2.ravel())[:k].tolist())
    return {"r": r, "top_overlap": len(top_1 & top_2) / k, "top_k": k}


def selectivity_index(mean_a: float, mean_b: float) -> float:
    return float((mean_a - mean_b) / (abs(mean_a) + abs(mean_b) + 1e-8))
