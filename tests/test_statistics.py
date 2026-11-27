from __future__ import annotations

import numpy as np
from scipy import stats

from amygdala_mood.selection.statistics import bh_fdr, selectivity_index, split_half_reliability, t_to_p_onesided, t_with_covariate, welch_t, zscore_difference


def test_welch_t_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0.3, 1.0, size=(40, 2, 5))
    b = rng.normal(0.0, 1.5, size=(25, 2, 5))
    t, d = welch_t(a, b)
    reference = stats.ttest_ind(a, b, axis=0, equal_var=False).statistic
    assert np.allclose(t, reference, atol=1e-5)
    pooled = np.sqrt((39 * a.var(axis=0, ddof=1) + 24 * b.var(axis=0, ddof=1)) / 63)
    assert np.allclose(d, (a.mean(axis=0) - b.mean(axis=0)) / pooled, atol=1e-5)
    assert np.isfinite(t_to_p_onesided(t, 63.0)).all()


def test_t_with_covariate_matches_ols_and_removes_confound() -> None:
    rng = np.random.default_rng(1)
    n = 60
    condition = np.r_[np.ones(n // 2), np.zeros(n // 2)]
    arousal = 3.0 + 2.0 * condition + rng.normal(0, 0.3, n)  # confounded with condition
    confounded_unit = 1.5 * (arousal - arousal.mean()) + rng.normal(0, 0.2, n)
    genuine_unit = 1.0 * condition + rng.normal(0, 0.3, n)
    y = np.stack([confounded_unit, genuine_unit], axis=1).reshape(n, 1, 2)
    t = t_with_covariate(y, condition, arousal)
    # reference: statsmodels-free OLS t for the condition coefficient
    design = np.stack([np.ones(n), condition, (arousal - arousal.mean()) / arousal.std()], axis=1)
    beta, *_ = np.linalg.lstsq(design, y.reshape(n, -1), rcond=None)
    residual = y.reshape(n, -1) - design @ beta
    sigma2 = (residual**2).sum(axis=0) / (n - 3)
    se = np.sqrt(sigma2 * np.linalg.inv(design.T @ design)[1, 1])
    assert np.allclose(t.ravel(), beta[1] / se, atol=1e-3)
    raw_t, _ = welch_t(y[: n // 2], y[n // 2 :])
    assert raw_t[0, 0] > 8  # the confounded unit looks selective without the covariate
    assert abs(t[0, 0]) < 3  # ... and not with it
    assert t[0, 1] > 2.5  # the genuine unit survives (attenuated by the collinearity of the design)
    assert t[0, 1] > t[0, 0]


def test_bh_fdr_known_case() -> None:
    p = np.array([0.001, 0.009, 0.04, 0.2, 0.9])
    rejected = bh_fdr(p, 0.05)
    assert rejected.tolist() == [True, True, False, False, False]
    assert not bh_fdr(np.array([0.5, 0.6]), 0.05).any()


def test_zscore_and_selectivity_index() -> None:
    a = np.zeros((10, 2, 4))
    b = np.zeros((10, 2, 4))
    a[:, 0, 1] = 3.0
    z = zscore_difference(a, b)
    assert z[0, 1] == z[0].max() and z[1].std() < 1e-6
    assert selectivity_index(2.0, 0.0) > 0.99
    assert selectivity_index(1.0, 1.0) == 0.0
    assert selectivity_index(0.0, 2.0) < -0.99


def test_split_half_reliability_detects_stable_units() -> None:
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, size=(60, 1, 200))
    b = rng.normal(0, 1, size=(60, 1, 200))
    a[:, 0, :5] += 3.0  # five reliably selective units
    result = split_half_reliability(a, b, alive=np.ones((1, 200), dtype=bool), top_fraction=0.025)
    assert result["top_k"] == 10
    assert result["r"] > 0.3
    assert result["top_overlap"] >= 0.5
