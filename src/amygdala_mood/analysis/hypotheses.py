"""Statistical tests on differences (perturbed minus intact), item-paired or run-level.

Three kinds of question are asked of a set of differences:

* a *difference* test (``one_sample_test`` / ``paired_test``): is the mean difference away from zero,
  in the direction the metric's goal declares?
* a *margin* test (``margin_test``): is the mean difference demonstrably *inside* a pre-set margin?
  Non-inferiority for outcomes that must not drop (capability), equivalence (two one-sided tests) for
  outcomes that must not move at all (reward controls). "Not significant" in a difference test is
  not evidence of "no change"; a significant margin test is.
* a *cluster* test (``cluster_test``): the difference test on per-cluster means, for items that are
  not independent (several faces of the same actor).

Differences without any spread (every run or item gives exactly the same value) have no t
statistic. They are tested with the exact sign test instead of being reported as p = 0.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Mapping, Sequence

import numpy as np

# Differences that agree to this relative precision are treated as identical (floating-point noise
# must not be turned into a t statistic).
ZERO_TOLERANCE = 1e-12

ALTERNATIVES = {"greater": "greater", "lower": "less", "different": "two-sided", "not_lower": "less"}

MARGIN_KINDS = frozenset({"noninferiority", "equivalence"})


@dataclass(frozen=True)
class TestResult:
    test: str
    n: int
    mean_difference: float | None
    sd_difference: float | None
    sem: float | None
    t_statistic: float | None
    degrees_of_freedom: int
    p_value: float | None
    ci_low: float | None
    ci_high: float | None
    cohens_dz: float | None
    alternative: str
    p_two_sided: float | None = None  # the same differences tested two-sided (to detect a reversal)
    zero_variance: bool = False  # no spread: p comes from the exact sign test, t is undefined

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(differences: Sequence[float]) -> np.ndarray:
    values = np.asarray([float(value) for value in differences], dtype=float)
    return values[np.isfinite(values)]


def _is_constant(values: np.ndarray) -> bool:
    scale = max(1.0, float(np.max(np.abs(values))))
    return float(np.ptp(values)) <= ZERO_TOLERANCE * scale


def _confidence_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float | None, float | None]:
    """Two-sided confidence interval of the mean (also shown next to one-sided tests)."""

    from scipy import stats

    if values.size < 2:
        return None, None
    if _is_constant(values):
        return float(values.mean()), float(values.mean())
    sem = float(values.std(ddof=1) / math.sqrt(values.size))
    critical = float(stats.t.ppf((1 + confidence) / 2, values.size - 1))
    return float(values.mean() - critical * sem), float(values.mean() + critical * sem)


def _sign_test_p(n: int, mean: float, alternative: str) -> float:
    """Exact sign test for ``n`` differences that all have the sign of ``mean``."""

    one_sided = 0.5**n
    if alternative == "two-sided":
        return float(min(1.0, 2.0 * one_sided))
    favourable = mean > 0 if alternative == "greater" else mean < 0
    return float(one_sided) if favourable else 1.0


def _t_and_p(values: np.ndarray, alternative: str) -> tuple[float | None, float | None, bool]:
    """(t, p, zero_variance) of H0: mean = 0 against ``alternative`` (needs at least two values)."""

    from scipy import stats

    if values.size < 2:
        return None, None, False
    if _is_constant(values):
        mean = float(values.mean())
        if abs(mean) <= ZERO_TOLERANCE:
            return 0.0, 1.0, True  # nothing changed at all
        return None, _sign_test_p(int(values.size), mean, alternative), True
    result = stats.ttest_1samp(values, 0.0, alternative=alternative)
    return float(result.statistic), float(result.pvalue), False


def one_sample_test(differences: Sequence[float], goal: str) -> TestResult:
    """One-sample Student t on differences, with the alternative set by the metric's goal.

    ``greater`` / ``lower``: one-sided in the hypothesised direction. ``different``: two-sided
    (controls that should stay flat). ``not_lower``: one-sided test of a *decrease* (H1: difference
    < 0) for capabilities that must not drop -- a small p means a significant loss, an increase is
    never significant.

    ``p_two_sided`` is always the two-sided p of the same differences, so that an effect in the
    opposite direction (a one-sided p near 1) can be recognised. When the differences have no spread
    the t statistic is undefined; the p-values are then those of the exact sign test
    (``zero_variance`` is set and ``test`` says so).
    """

    values = _clean(differences)
    alternative = ALTERNATIVES[goal]
    n = int(values.size)
    if n == 0:
        return TestResult("one-sample t", 0, None, None, None, None, 0, None, None, None, None, alternative)
    mean = float(values.mean())
    constant = n > 1 and _is_constant(values)
    sd = (0.0 if constant else float(values.std(ddof=1))) if n > 1 else None
    sem = (sd / math.sqrt(n)) if sd is not None else None
    dz = (mean / sd) if sd not in (None, 0.0) else None
    if n < 2:
        return TestResult("one-sample t", n, mean, sd, sem, None, 0, None, None, None, dz, alternative)
    statistic, p_value, zero_variance = _t_and_p(values, alternative)
    _, p_two_sided, _ = _t_and_p(values, "two-sided")
    low, high = _confidence_interval(values)
    name = "sign test (zero variance)" if zero_variance else "one-sample t"
    return TestResult(name, n, mean, sd, sem, statistic, n - 1, p_value, low, high, dz, alternative, p_two_sided, zero_variance)


def paired_test(target: Mapping[str, float], reference: Mapping[str, float], goal: str) -> TestResult:
    """Item-paired test of target minus reference over the common item ids."""

    common = sorted(set(target) & set(reference))
    differences = [target[key] - reference[key] for key in common]
    result = one_sample_test(differences, goal)
    return replace(result, test="paired sign test (zero variance)" if result.zero_variance else "paired t (items)")


def cluster_test(differences: Mapping[str, float], clusters: Mapping[str, str], goal: str, *, minimum_clusters: int = 3) -> TestResult | None:
    """The difference test on per-cluster mean differences (e.g. one value per actor).

    Items of the same cluster are not independent, so an item-level test overstates the evidence.
    Returns ``None`` when an item has no cluster or there are fewer than ``minimum_clusters``.
    """

    grouped: dict[str, list[float]] = {}
    for key, value in differences.items():
        cluster = clusters.get(key)
        if cluster is None:
            return None
        grouped.setdefault(str(cluster), []).append(float(value))
    if len(grouped) < int(minimum_clusters):
        return None
    result = one_sample_test([float(np.mean(values)) for _, values in sorted(grouped.items())], goal)
    return replace(result, test="sign test over clusters (zero variance)" if result.zero_variance else "one-sample t over clusters")


def margin_test(differences: Sequence[float], margin: float, kind: str) -> dict[str, float | int | str | bool | None]:
    """Is the mean difference demonstrably inside a margin that was fixed in advance?

    ``noninferiority``  H0: mean <= -margin   H1: mean > -margin   (a drop of ``margin`` or more is ruled out)
    ``equivalence``     H0: |mean| >= margin  H1: |mean| < margin  (two one-sided tests; p = the larger one)

    A small p is the desired outcome here: it shows that the outcome was preserved, which a
    non-significant difference test cannot show.
    """

    if kind not in MARGIN_KINDS:
        raise ValueError(f"kind must be one of {sorted(MARGIN_KINDS)}")
    margin = float(margin)
    if not margin > 0:
        raise ValueError("margin must be positive")
    values = _clean(differences)
    n = int(values.size)
    output: dict[str, float | int | str | bool | None] = {"kind": kind, "margin": margin, "n": n, "t_lower": None, "t_upper": None, "p_value": None, "zero_variance": False}
    if n < 2:
        return output
    t_lower, p_lower, zero_lower = _t_and_p(values + margin, "greater")
    output.update({"t_lower": t_lower, "p_value": p_lower, "zero_variance": zero_lower})
    if kind == "equivalence":
        t_upper, p_upper, zero_upper = _t_and_p(values - margin, "less")
        output.update({"t_upper": t_upper, "p_value": None if p_lower is None or p_upper is None else float(max(p_lower, p_upper)), "zero_variance": bool(zero_lower or zero_upper)})
    return output


def cohens_d_independent(first: Sequence[float], second: Sequence[float]) -> float | None:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.size < 2 or b.size < 2:
        return None
    pooled = math.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else None


def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float | None]:
    """BH-adjusted q-values (None preserved)."""

    indexed = [(index, float(p)) for index, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    adjusted: list[float | None] = [None] * len(p_values)
    if not indexed:
        return adjusted
    count = len(indexed)
    ordered = sorted(indexed, key=lambda pair: pair[1])
    running = 1.0
    for rank in range(count, 0, -1):
        index, p = ordered[rank - 1]
        running = min(running, p * count / rank)
        adjusted[index] = float(min(running, 1.0))
    return adjusted


def direction_matches(mean_difference: float | None, goal: str) -> bool | None:
    """Did the change go the way we want? ``not_lower``: yes unless the metric dropped."""

    if mean_difference is None or goal == "different":
        return None
    if goal == "not_lower":
        return bool(mean_difference >= 0)
    return bool(mean_difference > 0) if goal == "greater" else bool(mean_difference < 0)


def control_verdict(family: str, *, difference_p: float | None, margin_p: float | None, alpha: float, has_margin: bool) -> str | None:
    """Plain-language outcome for the controls that should not move.

    capability (difference test = one-sided for a decrease, margin test = non-inferiority):
        preserved                        the drop is shown to be smaller than the margin, and no decrease is detected
        small drop within margin         a decrease is detected, and it is shown to be smaller than the margin
        dropped                          a decrease is detected and a drop of the margin or more cannot be ruled out
        inconclusive                     neither test is significant (too few items or runs to tell)
    reward_control (difference test = two-sided, margin test = equivalence):
        unchanged / small change within margin / changed / inconclusive, in the same way
    Without a margin for the metric: ``dropped`` / ``changed`` when the difference test is
    significant, else ``no significant drop`` / ``no significant change`` (which is not evidence of
    preservation). Other families get ``None``.
    """

    if family not in {"capability", "reward_control"}:
        return None
    moved = difference_p is not None and difference_p < alpha
    words = ("dropped", "no significant drop", "preserved", "small drop within margin") if family == "capability" else ("changed", "no significant change", "unchanged", "small change within margin")
    if not has_margin:
        return words[0] if moved else words[1]
    inside = margin_p is not None and margin_p < alpha
    if inside:
        return words[3] if moved else words[2]
    return words[0] if moved else "inconclusive"
