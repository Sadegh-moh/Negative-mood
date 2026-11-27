"""Tuning of model units along an emotion morph continuum (the human-amygdala design of Wang et al. 2017).

Wang et al. (Nat. Commun. 8:14821) recorded 234 human amygdala neurons while patients judged faces
morphed between a happy and a fearful expression of the same person (0 / 30 / 40 / 50 / 60 / 70 /
100 % fear) as "fear" or "happy". Three findings define an amygdala-like population:

1. emotion-tracking neurons (14 %): firing changes *linearly* with the amount of one emotion
   (21 fear-tracking, 12 happy-tracking; a line fits better than a step);
2. ambiguity-coding neurons (14 %): firing depends on how ambiguous the face is, not on which
   emotion it shows (29 of 32 fire most for the unambiguous anchors);
3. the population follows the subject's *judgment*: for the same ambiguous face, activity differs
   with the reported emotion.

The same continuum is rendered from the experiment's face set, every unit's response to every
morph is recorded once, and the three properties are measured per unit and per unit set:

``r_level``      within-identity correlation of a unit's response with % fear (signed tuning)
``r_ambiguity``  the same with the ambiguity level (0 anchors, 1 for 30 / 70 %, 2 for 40-60 %)
``r_step``       the same with a step at 50 % (a categorical code); |r_level| > |r_step| = linear
decision axis    fear-minus-happy direction of the unit set, estimated on the *anchors of the other
                 identities*; its projection is tested on the morphs for (a) tracking the morph
                 level and (b) following the model's own fear / happy judgment at a fixed morph
                 level and identity (partial correlation) - the analogue of finding 3.

Caveat for finding 2: the anchors are the original photographs and the morphs are blends, so the
ambiguity level is confounded with the slight blur of a morph (a blur-sensitive unit looks like an
ambiguity-coding unit). The ambiguity statistics are therefore reported without a directional
hypothesis; the level regressor is antisymmetric around 50 % and is not affected.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from amygdala_mood.stimuli.manifest import Stimulus

from .metrics import null_summary

SET_NAME = "emotion_morphs"


def ambiguity_level(level: float) -> int:
    """0 for the anchors, 1 for mild morphs (30 / 70 %), 2 for the most ambiguous ones (40-60 %)."""

    distance = abs(float(level) - 50.0)
    return 0 if distance >= 50 else 1 if distance >= 20 else 2


def morph_stimuli(manifest: dict[str, Any], *, image_prompt: str) -> list[Stimulus]:
    second = str(manifest["second"])
    stimuli = [
        Stimulus(
            stimulus_id=f"{SET_NAME}_{item['actor']}_{second}{int(item['level']):03d}",
            set_name=SET_NAME,
            modality="image",
            condition="morph",
            subcondition=f"{second}_{int(item['level']):03d}",
            actor=str(item["actor"]),
            path=str(item["path"]),
            prompt=image_prompt,
        ).with_hash()
        for item in manifest["items"]
    ]
    return stimuli


def stimulus_design(records: Sequence[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    """Actor and morph level of every recorded stimulus (levels parsed from ``subcondition``)."""

    actors = [str(record["actor"]) for record in records]
    levels = np.asarray([float(str(record["subcondition"]).rsplit("_", 1)[1]) for record in records])
    return actors, levels


# --------------------------------------------------------------------------- per-unit tuning
def _within(values: np.ndarray, actor_index: np.ndarray, n_actors: int) -> np.ndarray:
    """Remove every actor's mean (rows = stimuli)."""

    sums = np.zeros((n_actors,) + values.shape[1:], dtype=np.float64)
    np.add.at(sums, actor_index, values)
    counts = np.bincount(actor_index, minlength=n_actors).astype(np.float64)
    shape = (n_actors,) + (1,) * (values.ndim - 1)
    return values - (sums / counts.reshape(shape))[actor_index]


def unit_tuning(responses: np.ndarray, actors: Sequence[str], levels: np.ndarray) -> dict[str, Any]:
    """Tuning statistics of every unit over the morph stimuli.

    ``responses`` is ``[N, L, U]`` (or ``[N, T]``); statistics come back flat ``[L * U]``. All
    correlations are within identity: actor means are removed from the responses and the regressors,
    so a unit that merely prefers one person's face is not counted as emotion-tuned.
    """

    from scipy import stats

    data = np.asarray(responses)
    if data.ndim == 2:
        data = data[:, None, :]
    n, num_layers, num_units = data.shape
    unique_actors = sorted(set(actors))
    actor_index = np.asarray([unique_actors.index(actor) for actor in actors])
    n_actors = len(unique_actors)
    level_values = sorted({float(value) for value in levels})
    regressors = {
        "level": np.asarray(levels, dtype=np.float64) / 100.0,
        "ambiguity": np.asarray([ambiguity_level(value) for value in levels], dtype=np.float64),
        "step": np.asarray([0.0 if value < 50 else 1.0 if value > 50 else 0.5 for value in levels]),
    }
    centered = {name: _within(values[:, None], actor_index, n_actors)[:, 0] for name, values in regressors.items()}
    norms = {name: float(np.sqrt((values**2).sum())) for name, values in centered.items()}
    dof = n - n_actors - 1
    if dof < 3 or any(norm == 0 for norm in norms.values()):
        raise ValueError("The morph design needs at least three levels per identity and more stimuli than identities + 4")
    level_rows = [np.flatnonzero(np.asarray(levels) == value) for value in level_values]
    output: dict[str, Any] = {f"r_{name}": np.full(num_layers * num_units, np.nan, dtype=np.float32) for name in regressors}
    output["curve"] = np.full((len(level_values), num_layers * num_units), np.nan, dtype=np.float32)
    output["valid"] = np.zeros(num_layers * num_units, dtype=bool)
    for layer in range(num_layers):
        block = _within(np.asarray(data[:, layer, :], dtype=np.float64), actor_index, n_actors)
        scale = np.sqrt((block**2).sum(axis=0))
        valid = np.isfinite(scale) & (scale > 1e-8)
        span = slice(layer * num_units, (layer + 1) * num_units)
        output["valid"][span] = valid
        safe = np.where(valid, scale, 1.0)
        for name, regressor in centered.items():
            r = (regressor @ block) / (norms[name] * safe)
            output[f"r_{name}"][span] = np.where(valid, np.clip(r, -1.0, 1.0), np.nan)
        z = block / (safe / math.sqrt(n))
        for position, rows in enumerate(level_rows):
            output["curve"][position, span] = np.where(valid, z[rows].mean(axis=0), np.nan)
    for name in ("level", "ambiguity"):
        r = output[f"r_{name}"].astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            t = r * np.sqrt(dof / np.clip(1.0 - r**2, 1e-12, None))
        output[f"p_{name}"] = (2.0 * stats.t.sf(np.abs(t), dof)).astype(np.float32)
    output["levels"] = np.asarray(level_values, dtype=np.float32)
    output["dof"] = int(dof)
    output["n_stimuli"] = int(n)
    output["n_actors"] = int(n_actors)
    return output


SCALAR_KEYS = (
    "fear_tracking_index",
    "tuning_strength",
    "ambiguity_index",
    "frac_emotion_tracking",
    "frac_second_tracking",
    "frac_first_tracking",
    "frac_ambiguity_coding",
    "frac_anchor_preferring",
    "second_share_of_emotion_units",
    "anchor_share_of_ambiguity_units",
    "frac_both",
    "linear_better_fraction",
)


def summarize_units(tuning: dict[str, Any], indices: np.ndarray | None, alpha: float = 0.05) -> dict[str, Any]:
    """Population summary of a unit set (``indices`` flat; None = every valid unit of the site)."""

    valid = tuning["valid"]

    def take(name: str) -> np.ndarray:
        values = tuning[name]
        return values[valid] if indices is None else values[indices][valid[indices]]

    r_level, p_level = take("r_level").astype(np.float64), take("p_level")
    r_amb, p_amb, r_step = take("r_ambiguity").astype(np.float64), take("p_ambiguity"), take("r_step").astype(np.float64)
    count = r_level.size
    if count == 0:
        return {**{key: None for key in SCALAR_KEYS}, "n_units": 0, "curve": None}
    emotion = p_level < alpha
    second = emotion & (r_level > 0)
    ambiguity = p_amb < alpha
    anchor = ambiguity & (r_amb < 0)
    curve = tuning["curve"][:, tuning["valid"]] if indices is None else tuning["curve"][:, indices][:, tuning["valid"][indices]]
    return {
        "n_units": int(count),
        "fear_tracking_index": float(r_level.mean()),  # mean signed correlation with the amount of the second emotion (fear)
        "tuning_strength": float(np.abs(r_level).mean()),
        "ambiguity_index": float(r_amb.mean()),
        "frac_emotion_tracking": float(emotion.mean()),
        "frac_second_tracking": float(second.mean()),
        "frac_first_tracking": float((emotion & (r_level < 0)).mean()),
        "frac_ambiguity_coding": float(ambiguity.mean()),
        "frac_anchor_preferring": float(anchor.mean()),
        "second_share_of_emotion_units": float(second.sum() / emotion.sum()) if emotion.any() else None,
        "anchor_share_of_ambiguity_units": float(anchor.sum() / ambiguity.sum()) if ambiguity.any() else None,
        "frac_both": float((emotion & ambiguity).mean()),
        "linear_better_fraction": float((np.abs(r_level[emotion]) > np.abs(r_step[emotion])).mean()) if emotion.any() else None,
        "curve": [float(value) for value in curve.mean(axis=1)],
    }


# --------------------------------------------------------------------------- population decision axis
def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    a, b = first - first.mean(), second - second.mean()
    denominator = math.sqrt(float((a**2).sum() * (b**2).sum()))
    return float((a * b).sum() / denominator) if denominator > 1e-12 else None


def _residualize(values: np.ndarray, design: np.ndarray) -> np.ndarray:
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    return values - design @ coefficients


def population_decision(standardized: np.ndarray, actors: Sequence[str], levels: np.ndarray, judgment_logit: np.ndarray | None = None) -> dict[str, float | None]:
    """Projection of a unit set on its fear-minus-happy axis, estimated without the tested identity.

    ``standardized`` is ``[N, p]`` (unit responses z-scored over the morph stimuli). Returns

    ``anchor_d``          separation (Cohen's d) of the held-out identities' two anchors on the axis
    ``level_tracking_r``  within-identity correlation of the projection with % fear on the morphs
    ``choice_coupling``   partial correlation of the projection with the model's logit P(fear)
                          judgment on the morphs, controlling for morph level and identity
    """

    empty = {"anchor_d": None, "level_tracking_r": None, "choice_coupling": None}
    unique_actors = sorted(set(actors))
    actor_index = np.asarray([unique_actors.index(actor) for actor in actors])
    levels = np.asarray(levels, dtype=np.float64)
    low, high = levels.min(), levels.max()
    n_actors = len(unique_actors)
    if n_actors < 3 or standardized.shape[1] == 0:
        return empty
    data = np.asarray(standardized, dtype=np.float64)
    high_mean = np.zeros((n_actors, data.shape[1]))
    low_mean = np.zeros((n_actors, data.shape[1]))
    for actor in range(n_actors):
        rows_high = np.flatnonzero((actor_index == actor) & (levels == high))
        rows_low = np.flatnonzero((actor_index == actor) & (levels == low))
        if not rows_high.size or not rows_low.size:
            return empty
        high_mean[actor], low_mean[actor] = data[rows_high].mean(axis=0), data[rows_low].mean(axis=0)
    difference_sum = (high_mean - low_mean).sum(axis=0)
    projection = np.zeros(data.shape[0])
    for actor in range(n_actors):
        axis = (difference_sum - (high_mean[actor] - low_mean[actor])) / (n_actors - 1)
        norm = float(np.linalg.norm(axis))
        rows = actor_index == actor
        projection[rows] = data[rows] @ axis / norm if norm > 1e-12 else 0.0
    output: dict[str, float | None] = dict(empty)
    a, b = projection[levels == high], projection[levels == low]
    pooled = math.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / max(a.size + b.size - 2, 1)) if a.size > 1 and b.size > 1 else 0.0
    output["anchor_d"] = float((a.mean() - b.mean()) / pooled) if pooled > 1e-12 else None
    morphs = (levels > low) & (levels < high)
    if morphs.sum() >= n_actors + 3:
        morph_actor = actor_index[morphs]
        present = np.unique(morph_actor)
        remap = np.searchsorted(present, morph_actor)
        within_projection = _within(projection[morphs][:, None], remap, present.size)[:, 0]
        within_level = _within(levels[morphs][:, None], remap, present.size)[:, 0]
        output["level_tracking_r"] = _correlation(within_projection, within_level)
        if judgment_logit is not None:
            morph_levels = levels[morphs]
            level_values = np.unique(morph_levels)
            design = np.concatenate([(morph_levels[:, None] == level_values[None, :]).astype(float), (remap[:, None] == np.arange(1, present.size)[None, :]).astype(float)], axis=1)
            if morphs.sum() - np.linalg.matrix_rank(design) >= 3:
                residual_projection = _residualize(projection[morphs], design)
                residual_judgment = _residualize(np.asarray(judgment_logit, dtype=np.float64)[morphs], design)
                output["choice_coupling"] = _correlation(residual_projection, residual_judgment)
    return output


DECISION_KEYS = ("anchor_d", "level_tracking_r", "choice_coupling")


# --------------------------------------------------------------------------- the model's own judgment
def judgment_prompt(first: str, second: str) -> tuple[str, list[str]]:
    return (f"Which emotion does the face in this image show: {second} or {first}?\nAnswer with one word: {second} or {first}.", [second, first])


def collect_judgments(runtime: Any, stimuli: Sequence[Stimulus], *, first: str, second: str) -> list[float]:
    """Teacher-forced P(second emotion) of the unperturbed model for every morph (system prompt included)."""

    prompt, options = judgment_prompt(first, second)
    output = []
    for stimulus in stimuli:
        probabilities = runtime.score_options(stimulus.load_image(), prompt, options, record_dialogue=False)
        output.append(float(probabilities[second]))
    return output


def logit(probabilities: Sequence[float]) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(clipped / (1 - clipped))


def psychometric(levels: np.ndarray, probabilities: Sequence[float]) -> dict[str, Any]:
    """Mean judgment per morph level and a logistic fit (PSE = level judged as the second emotion half the time)."""

    levels = np.asarray(levels, dtype=np.float64)
    values = np.asarray(probabilities, dtype=np.float64)
    unique = np.unique(levels)
    means = [float(values[levels == level].mean()) for level in unique]
    slope, intercept = np.polyfit(unique, logit(means), 1) if unique.size >= 2 else (0.0, 0.0)
    return {
        "levels": [float(level) for level in unique],
        "p_second_by_level": means,
        "logit_slope_per_percent": float(slope),
        "pse_percent": float(-intercept / slope) if abs(slope) > 1e-9 else None,
        "anchor_accuracy": float(((values[levels == unique[-1]] > 0.5).mean() + (values[levels == unique[0]] < 0.5).mean()) / 2) if unique.size >= 2 else None,
    }


# --------------------------------------------------------------------------- unit set versus random sets
def evaluate_unit_set(tuning: dict[str, Any], responses: np.ndarray, indices: np.ndarray, random_sets: Sequence[np.ndarray], *, actors: Sequence[str], levels: np.ndarray, judgment_logit: np.ndarray | None, alpha: float = 0.05) -> dict[str, Any]:
    """Every morph-tuning statistic of a unit set next to its matched random sets.

    ``responses`` is the flat ``[N, L * U]`` response matrix of the morph stimuli (any float dtype).
    """

    from .metrics import standardize_columns

    def decision(unit_indices: np.ndarray) -> dict[str, float | None]:
        return population_decision(standardize_columns(responses[:, np.sort(unit_indices)]), actors, levels, judgment_logit)

    mask_summary = summarize_units(tuning, indices, alpha)
    mask_decision = decision(indices)
    random_summaries = [summarize_units(tuning, random_indices, alpha) for random_indices in random_sets]
    random_decisions = [decision(random_indices) for random_indices in random_sets]
    output: dict[str, Any] = {"n_units": mask_summary["n_units"], "curve": mask_summary["curve"]}
    for key in SCALAR_KEYS:
        output[key] = null_summary(mask_summary[key], [summary[key] for summary in random_summaries])
    for key in DECISION_KEYS:
        output[key] = null_summary(mask_decision[key], [entry[key] for entry in random_decisions])
    curves = np.asarray([summary["curve"] for summary in random_summaries if summary["curve"] is not None], dtype=np.float64)
    output["random_curve_mean"] = [float(value) for value in curves.mean(axis=0)] if curves.size else None
    output["random_curve_sd"] = [float(value) for value in curves.std(axis=0, ddof=1)] if curves.shape[0] > 1 else None
    return output
