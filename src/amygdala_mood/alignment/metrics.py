"""Numerical core of the neural-alignment tests (no model, no files).

A *feature set* is a group of model units (the localized mask, one matched random mask, one layer,
or the whole site) evaluated on N stimuli. Everything is computed from its N x N Gram matrix
``K = Z Z^T / p`` (Z = unit responses, z-scored per unit over the stimuli), so the cost does not
depend on how many units the set has:

* encoding   cross-validated kernel ridge regression from the feature set to every recorded
             neuron / voxel; the score of a neuron is the Pearson r between its held-out
             predictions and its responses, computed inside every test fold and averaged over the
             folds (pooling the folds would give a feature set that predicts nothing a *negative*
             r, because each fold is predicted by the mean of the others); the score of a region is
             the median over its units (the Brain-Score recipe). The ridge penalty is chosen per
             training fold and region by closed-form leave-one-out error.
* RSA        Spearman correlation between the stimulus x stimulus distance matrix of the feature
             set and that of the region's population. Distances are mean squared differences of
             the z-scored units (Euclidean), not correlation distances: a population whose units
             rise together for negative stimuli differs in *level*, which a correlation distance
             removes.
* null       the same statistic for size- and layer-matched random unit sets; ``null_summary``
             reports mask minus random mean, z and the one-sided permutation p.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

DEFAULT_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


# --------------------------------------------------------------------------- feature sets
def standardize_columns(values: np.ndarray, *, min_sd: float = 1e-6) -> np.ndarray:
    """Float32 copy with every column z-scored over the rows; constant columns are dropped."""

    data = np.asarray(values, dtype=np.float32)
    data = data - data.mean(axis=0, keepdims=True)
    sd = data.std(axis=0)
    keep = np.isfinite(sd) & (sd > min_sd)
    return data[:, keep] / sd[keep]


def gram(standardized: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(K, row_mean)`` of a standardized feature matrix: K = Z Z^T / p (float64) and the mean of every row."""

    count = max(standardized.shape[1], 1)
    features = standardized.astype(np.float64, copy=False)
    return features @ features.T / count, features.mean(axis=1) if standardized.shape[1] else np.zeros(standardized.shape[0])


def combine_grams(parts: Sequence[tuple[np.ndarray, np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Gram matrix and row means of the union of disjoint feature sets, given ``(K, row_mean, n_features)`` of each."""

    total = sum(count for _k, _m, count in parts)
    if total == 0:
        raise ValueError("No features to combine")
    kernel = sum(k * count for k, _m, count in parts) / total
    row_mean = sum(m * count for _k, m, count in parts) / total
    return kernel, row_mean


# --------------------------------------------------------------------------- cross-validation
def make_folds(n: int, k: int, seed: int, groups: Sequence[Any] | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled K folds over ``n`` stimuli; with ``groups`` every group stays in one fold."""

    rng = np.random.default_rng(int(seed))
    if groups is not None:
        labels = np.asarray([str(value) for value in groups])
        unique = np.unique(labels)
        k = max(2, min(int(k), unique.size))
        order = rng.permutation(unique.size)
        fold_of_group = {unique[index]: position % k for position, index in enumerate(order)}
        assignment = np.asarray([fold_of_group[label] for label in labels])
    else:
        k = max(2, min(int(k), n))
        assignment = np.empty(n, dtype=int)
        assignment[rng.permutation(n)] = np.arange(n) % k
    folds = []
    for fold in range(k):
        test = np.flatnonzero(assignment == fold)
        train = np.flatnonzero(assignment != fold)
        if test.size and train.size >= 3:
            folds.append((train, test))
    if len(folds) < 2:
        raise ValueError(f"Cannot build cross-validation folds from {n} stimuli")
    return folds


def kernel_ridge_cv(kernel: np.ndarray, targets: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]], alphas: Sequence[float] = DEFAULT_ALPHAS, column_groups: np.ndarray | None = None) -> np.ndarray:
    """Held-out predictions of every target column from a Gram matrix (kernel ridge with an intercept).

    Per training fold the penalty is chosen separately for every column group (e.g. brain region) by
    the closed-form leave-one-out error of the training set, so the test stimuli never influence it.
    """

    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.full(targets.shape, np.nan)
    groups = np.zeros(targets.shape[1], dtype=int) if column_groups is None else np.asarray(column_groups)
    group_ids = np.unique(groups)
    for train, test in folds:
        k_tt = kernel[np.ix_(train, train)]
        k_et = kernel[np.ix_(test, train)]
        column_mean = k_tt.mean(axis=0)
        grand_mean = column_mean.mean()
        centered = k_tt - column_mean[None, :] - column_mean[:, None] + grand_mean
        centered_test = k_et - column_mean[None, :] - k_et.mean(axis=1, keepdims=True) + grand_mean
        target_mean = targets[train].mean(axis=0)
        y = targets[train] - target_mean
        eigenvalues, eigenvectors = np.linalg.eigh(centered)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        projected = eigenvectors.T @ y
        squared = eigenvectors**2
        errors = np.empty((len(alphas), group_ids.size))
        for position, alpha in enumerate(alphas):
            shrink = eigenvalues / (eigenvalues + float(alpha))
            fitted = eigenvectors @ (shrink[:, None] * projected)
            leverage = np.clip(1.0 - squared @ shrink, 1e-6, None)
            loo = ((y - fitted) / leverage[:, None]) ** 2
            for index, group in enumerate(group_ids):
                errors[position, index] = float(loo[:, groups == group].mean())
        for index, group in enumerate(group_ids):
            alpha = float(alphas[int(np.argmin(errors[:, index]))])
            columns = groups == group
            dual = eigenvectors @ (projected[:, columns] / (eigenvalues + alpha)[:, None])
            predictions[np.ix_(test, np.flatnonzero(columns))] = centered_test @ dual + target_mean[columns]
    return predictions


def columnwise_pearson(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pearson r between matching columns (NaN where a column is constant)."""

    a = first - first.mean(axis=0, keepdims=True)
    b = second - second.mean(axis=0, keepdims=True)
    denominator = np.sqrt((a**2).sum(axis=0) * (b**2).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, (a * b).sum(axis=0) / denominator, np.nan)


class EncodingTargets:
    """Neural responses prepared once per dataset: z-scored columns grouped by their missing-data pattern."""

    def __init__(self, responses: np.ndarray, regions: Sequence[str], *, folds: int, seed: int, groups: Sequence[Any] | None = None, min_stimuli: int = 30) -> None:
        values = np.asarray(responses, dtype=np.float64)
        self.regions = np.asarray([str(region) for region in regions])
        self.region_names = sorted(set(self.regions.tolist()))
        region_index = np.asarray([self.region_names.index(region) for region in self.regions])
        valid = np.isfinite(values)
        self.blocks: list[dict[str, Any]] = []
        patterns: dict[bytes, list[int]] = {}
        for column in range(values.shape[1]):
            patterns.setdefault(valid[:, column].tobytes(), []).append(column)
        self.usable = np.zeros(values.shape[1], dtype=bool)
        for columns in patterns.values():
            rows = np.flatnonzero(valid[:, columns[0]])
            if rows.size < int(min_stimuli):
                continue
            block = values[np.ix_(rows, columns)]
            sd = block.std(axis=0)
            keep = sd > 0
            if not keep.any():
                continue
            kept = np.asarray(columns)[keep]
            block = (block[:, keep] - block[:, keep].mean(axis=0)) / sd[keep]
            row_groups = None if groups is None else [groups[row] for row in rows]
            self.blocks.append({"rows": rows, "columns": kept, "targets": block, "folds": make_folds(rows.size, folds, seed, row_groups), "groups": region_index[kept]})
            self.usable[kept] = True
        if not self.blocks:
            raise ValueError("No recorded unit has enough stimuli with a varying response")
        self.n_units = values.shape[1]

    def scores(self, kernel: np.ndarray, alphas: Sequence[float] = DEFAULT_ALPHAS) -> np.ndarray:
        """Cross-validated Pearson r per recorded unit (NaN for unusable units)."""

        output = np.full(self.n_units, np.nan)
        for block in self.blocks:
            rows = block["rows"]
            sub = kernel if rows.size == kernel.shape[0] else kernel[np.ix_(rows, rows)]
            predicted = kernel_ridge_cv(sub, block["targets"], block["folds"], alphas, block["groups"])
            per_fold = np.stack([columnwise_pearson(predicted[test], block["targets"][test]) for _train, test in block["folds"] if test.size >= 3])
            finite = np.isfinite(per_fold)
            counts = finite.sum(axis=0)
            output[block["columns"]] = np.where(counts > 0, np.where(finite, per_fold, 0.0).sum(axis=0) / np.maximum(counts, 1), np.nan)
        return output

    def region_scores(self, unit_scores: np.ndarray, reliability: np.ndarray | None = None, min_reliability: float = 0.1) -> dict[str, dict[str, float | None]]:
        """Median / mean r per region and, with split-half reliabilities, the noise-ceiling-normalized median."""

        output: dict[str, dict[str, float | None]] = {}
        for region in self.region_names:
            values = unit_scores[(self.regions == region) & np.isfinite(unit_scores)]
            entry: dict[str, float | None] = {"median_r": float(np.median(values)) if values.size else None, "mean_r": float(values.mean()) if values.size else None, "n_units": int(values.size)}
            if reliability is not None:
                select = (self.regions == region) & np.isfinite(unit_scores) & np.isfinite(reliability) & (reliability >= min_reliability)
                entry["normalized_median_r"] = float(np.median(unit_scores[select] / np.sqrt(reliability[select]))) if select.any() else None
                entry["n_reliable_units"] = int(select.sum())
            output[region] = entry
        return output


# --------------------------------------------------------------------------- representational similarity
def upper_triangle(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def rdm_from_gram(kernel: np.ndarray, row_mean: np.ndarray | None = None) -> np.ndarray:
    """Mean squared difference between the z-scored unit patterns of two stimuli, from the Gram matrix.

    ``K = Z Z^T / p`` gives ``d_ij = K_ii + K_jj - 2 K_ij`` (``row_mean`` is not needed; it is accepted
    so callers can pass what ``gram`` returns).
    """

    diagonal = np.diag(kernel)
    return np.clip(diagonal[:, None] + diagonal[None, :] - 2.0 * kernel, 0.0, None)


def neural_rdm(responses: np.ndarray, *, min_units: int = 5) -> np.ndarray:
    """Mean squared difference between the population patterns of two stimuli over the units recorded for both.

    Units are z-scored over their stimuli first; pairs with fewer than ``min_units`` shared units are NaN.
    """

    values = np.asarray(responses, dtype=np.float64)
    valid = np.isfinite(values)
    filled = np.where(valid, values, 0.0)
    recorded = np.maximum(valid.sum(axis=0, keepdims=True), 1)
    mean = filled.sum(axis=0, keepdims=True) / recorded
    sd = np.sqrt(np.where(valid, (filled - mean) ** 2, 0.0).sum(axis=0, keepdims=True) / recorded)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(valid & (sd > 0), (filled - mean) / sd, 0.0)
    usable = (valid & (sd > 0)).astype(np.float64)
    count = usable @ usable.T
    squares = (z**2) @ usable.T  # sum of stimulus i's squared values over the units shared with j
    with np.errstate(invalid="ignore", divide="ignore"):
        distance = (squares + squares.T - 2.0 * (z @ z.T)) / count
    distance[count < min_units] = np.nan
    return distance


def _ranks(values: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(values)


class RsaTarget:
    """Ranked upper triangle of a neural RDM, ready for repeated Spearman comparisons."""

    def __init__(self, rdm: np.ndarray) -> None:
        vector = upper_triangle(rdm)
        self.valid = np.isfinite(vector)
        self.usable = int(self.valid.sum()) >= 10
        if self.usable:
            ranks = _ranks(vector[self.valid])
            self.ranks = (ranks - ranks.mean()) / (ranks.std() or 1.0)

    def score(self, model_rdm: np.ndarray) -> float | None:
        if not self.usable:
            return None
        vector = upper_triangle(model_rdm)[self.valid]
        if not np.isfinite(vector).all():
            return None
        ranks = _ranks(vector)
        sd = ranks.std()
        if sd == 0:
            return None
        return float(np.mean((ranks - ranks.mean()) / sd * self.ranks))


def spearman_brown_reliability(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Split-half reliability per unit (columns), Spearman-Brown corrected; NaN where undefined."""

    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    output = np.full(a.shape[1], np.nan)
    for column in range(a.shape[1]):
        valid = np.isfinite(a[:, column]) & np.isfinite(b[:, column])
        if valid.sum() < 5:
            continue
        x, y = a[valid, column], b[valid, column]
        if x.std() == 0 or y.std() == 0:
            continue
        r = float(np.corrcoef(x, y)[0, 1])
        output[column] = 2 * r / (1 + r) if r > -1 else np.nan
    return output


# --------------------------------------------------------------------------- random unit sets and the null
def draw_random_masks(reference_flat: np.ndarray, *, num_layers: int, num_units: int, alive: np.ndarray | None, count: int, seed: int) -> list[np.ndarray]:
    """``count`` unit sets with the reference's size in every layer, drawn from the alive units outside the reference."""

    rng = np.random.default_rng(int(seed))
    reference_flat = np.asarray(reference_flat, dtype=np.int64)
    eligible = np.ones((num_layers, num_units), dtype=bool) if alive is None else np.asarray(alive, dtype=bool).reshape(num_layers, num_units).copy()
    eligible.reshape(-1)[reference_flat] = False
    per_layer = np.bincount(reference_flat // num_units, minlength=num_layers)
    pools = {layer: np.flatnonzero(eligible[layer]) for layer in range(num_layers) if per_layer[layer]}
    for layer, pool in pools.items():
        if pool.size < per_layer[layer]:
            raise ValueError(f"Layer {layer} has only {pool.size} eligible units for {per_layer[layer]} random units")
    masks = []
    for _ in range(int(count)):
        parts = [layer * num_units + np.sort(rng.choice(pool, int(per_layer[layer]), replace=False)) for layer, pool in pools.items()]
        masks.append(np.concatenate(parts).astype(np.int64))
    return masks


def null_summary(value: float | None, null: Sequence[float | None]) -> dict[str, Any]:
    """Mask statistic against its random-mask distribution: difference, z and one-sided permutation p-values."""

    finite = np.asarray([x for x in null if x is not None and math.isfinite(x)], dtype=np.float64)
    if value is None or not math.isfinite(value):
        return {"mask": None, "random_mean": float(finite.mean()) if finite.size else None, "random_sd": None, "delta": None, "z": None, "p_greater": None, "p_less": None, "n_random": int(finite.size)}
    if not finite.size:
        return {"mask": float(value), "random_mean": None, "random_sd": None, "delta": None, "z": None, "p_greater": None, "p_less": None, "n_random": 0}
    sd = float(finite.std(ddof=1)) if finite.size > 1 else None
    mean = float(finite.mean())
    return {
        "mask": float(value),
        "random_mean": mean,
        "random_sd": sd,
        "delta": float(value - mean),
        "z": float((value - mean) / sd) if sd else None,
        "p_greater": float((1 + int((finite >= value).sum())) / (1 + finite.size)),
        "p_less": float((1 + int((finite <= value).sum())) / (1 + finite.size)),
        "n_random": int(finite.size),
    }
