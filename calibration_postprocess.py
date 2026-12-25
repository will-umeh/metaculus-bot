"""Mean ensemble aggregation, extreme probability capping, and numeric/discrete CDF widening.

Prevents catastrophic log-score penalties from overconfident misses while
preserving well-calibrated central estimates across a cross-family ensemble.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from forecasting_tools import (
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DateQuestion,
    DiscreteQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)

logger = logging.getLogger(__name__)

# Binary probability safety bounds.
BINARY_MIN_PROB = 0.03
BINARY_MAX_PROB = 0.97

# Multiple choice safety bounds.
MC_MIN_PROB = 0.01
MC_MAX_PROB = 0.97

# Numeric / discrete CDF widening parameters.
UNIFORM_MIX_ALPHA_CONTINUOUS = 0.06
UNIFORM_MIX_ALPHA_DISCRETE = 0.05
TIGHT_IQR_THRESHOLD = 0.16
MAX_WIDEN_FACTOR = 1.30
OPEN_BOUND_MIN_TAIL_MASS = 0.01


def clamp_binary_probability(
    prob: float,
    low: float = BINARY_MIN_PROB,
    high: float = BINARY_MAX_PROB,
) -> float:
    return float(max(low, min(high, prob)))


def aggregate_binary_mean(
    predictions: Sequence[float],
    low: float = BINARY_MIN_PROB,
    high: float = BINARY_MAX_PROB,
) -> float:
    if not predictions:
        raise ValueError("Cannot aggregate empty binary predictions")
    mean_p = float(sum(predictions) / len(predictions))
    return clamp_binary_probability(mean_p, low=low, high=high)


def aggregate_multiple_choice_mean(
    predictions: Sequence[PredictedOptionList],
    min_prob: float = MC_MIN_PROB,
    max_prob: float = MC_MAX_PROB,
) -> PredictedOptionList:
    if not predictions:
        raise ValueError("Cannot aggregate empty multiple choice predictions")

    option_names = [opt.option_name for opt in predictions[0].predicted_options]
    n_opts = len(option_names)
    if n_opts == 0:
        raise ValueError("PredictedOptionList has no options")

    # Compute arithmetic mean per option.
    means: list[float] = []
    for name in option_names:
        vals = [
            opt.probability
            for pred in predictions
            for opt in pred.predicted_options
            if opt.option_name == name
        ]
        if len(vals) != len(predictions):
            raise ValueError(f"Inconsistent option '{name}' across predictions")
        means.append(sum(vals) / len(vals))

    # Floor and cap extreme probabilities, then renormalize to sum to 1.0.
    eff_min = min(min_prob, 0.5 / n_opts)
    eff_max = max(max_prob, 1.0 - (n_opts - 1) * eff_min)
    clamped = [max(eff_min, min(eff_max, p)) for p in means]
    total = sum(clamped)
    if total <= 0:
        normalized = [1.0 / n_opts] * n_opts
    else:
        normalized = [p / total for p in clamped]

    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=name, probability=prob)
            for name, prob in zip(option_names, normalized)
        ]
    )


def _widen_cdf_values(
    cdf_probs: np.ndarray,
    open_lower: bool,
    open_upper: bool,
    is_discrete: bool = False,
) -> np.ndarray:
    """Widen overly tight CDFs and mix a small uniform tail cushion."""
    n = len(cdf_probs)
    if n < 3:
        return cdf_probs

    grid = np.linspace(0.0, 1.0, n)
    probs = np.clip(cdf_probs.astype(float), 0.0, 1.0)
    probs = np.maximum.accumulate(probs)

    # 1. Measure IQR in normalized CDF-grid space; stretch around median if too tight.
    p25_pos = float(np.interp(0.25, probs, grid))
    p50_pos = float(np.interp(0.50, probs, grid))
    p75_pos = float(np.interp(0.75, probs, grid))
    iqr = max(0.0, p75_pos - p25_pos)

    if iqr < TIGHT_IQR_THRESHOLD:
        # Smoothly scale widening factor from 1.0 (at threshold) up to MAX_WIDEN_FACTOR (very tight).
        tightness = (TIGHT_IQR_THRESHOLD - iqr) / TIGHT_IQR_THRESHOLD
        widen_factor = 1.0 + (MAX_WIDEN_FACTOR - 1.0) * tightness
        # Evaluate original CDF at compressed coordinates around the median -> wider distribution.
        src_grid = p50_pos + (grid - p50_pos) / widen_factor
        probs = np.interp(src_grid, grid, probs, left=probs[0], right=probs[-1])

    # 2. Mix with a small uniform distribution across the domain to prevent zero-density traps.
    alpha = UNIFORM_MIX_ALPHA_DISCRETE if is_discrete else UNIFORM_MIX_ALPHA_CONTINUOUS
    uniform_cdf = grid.copy()
    if open_lower:
        uniform_cdf = OPEN_BOUND_MIN_TAIL_MASS + (1.0 - OPEN_BOUND_MIN_TAIL_MASS) * uniform_cdf
    if open_upper:
        uniform_cdf = uniform_cdf * (1.0 - OPEN_BOUND_MIN_TAIL_MASS)

    widened = (1.0 - alpha) * probs + alpha * uniform_cdf

    # 3. Respect open vs closed boundary mass rules.
    if open_lower:
        widened = np.maximum(widened, OPEN_BOUND_MIN_TAIL_MASS)
    else:
        widened[0] = 0.0

    if open_upper:
        widened = np.minimum(widened, 1.0 - OPEN_BOUND_MIN_TAIL_MASS)
    else:
        widened[-1] = 1.0

    # Ensure non-decreasing before Metaculus standardization.
    widened = np.maximum.accumulate(widened)
    return widened


def aggregate_numeric_mean_and_widen(
    predictions: Sequence[NumericDistribution],
    question: NumericQuestion | DateQuestion,
) -> NumericDistribution:
    """Aggregate numeric/discrete/date CDFs by arithmetic mean, then widen & standardize."""
    if not predictions:
        raise ValueError("Cannot aggregate empty numeric predictions")

    cdfs = [pred.get_cdf() for pred in predictions]
    x_axis = [p.value for p in cdfs[0]]
    all_probs = []
    for cdf in cdfs:
        if len(cdf) != len(x_axis):
            raise ValueError("CDF lengths do not match across predictions")
        all_probs.append([p.percentile for p in cdf])

    mean_probs = np.mean(np.array(all_probs, dtype=float), axis=0)
    is_discrete = isinstance(question, DiscreteQuestion)

    widened_probs = _widen_cdf_values(
        mean_probs,
        open_lower=bool(question.open_lower_bound),
        open_upper=bool(question.open_upper_bound),
        is_discrete=is_discrete,
    )

    # Sample representative percentiles across the widened CDF so NumericDistribution
    # builds a clean, strictly valid Metaculus CDF via standardize_cdf=True.
    # For discrete questions with small cdf_size, pass all interior points;
    # for 201-point continuous CDFs, passing ~21 well-spaced points avoids strict step issues
    # while faithfully preserving the widened shape.
    n = len(x_axis)
    if n <= 35:
        indices = list(range(n))
    else:
        indices = sorted(set(np.linspace(0, n - 1, 25, dtype=int).tolist()))

    # Exclude exact 0.0 / 1.0 boundary endpoints if closed bounds (NumericDistribution adds them).
    percentiles: list[Percentile] = []
    for idx in indices:
        val = float(x_axis[idx])
        prob = float(widened_probs[idx])
        if prob <= 0.0005 or prob >= 0.9995:
            continue
        if percentiles and val <= percentiles[-1].value:
            continue
        if percentiles and prob <= percentiles[-1].percentile:
            prob = min(0.999, percentiles[-1].percentile + 0.0005)
        percentiles.append(Percentile(value=val, percentile=prob))

    if len(percentiles) < 2:
        # Fallback to raw mean CDF if filtering stripped too many points.
        percentiles = [
            Percentile(value=float(v), percentile=float(p))
            for v, p in zip(x_axis, mean_probs)
        ]

    return NumericDistribution.from_question(
        percentiles,
        question,
        standardize_cdf=True,
    )


def aggregate_conditional_mean(
    predictions: Sequence[ConditionalPrediction],
    question: ConditionalQuestion,
) -> ConditionalPrediction:
    parent_agg = aggregate_any_prediction(
        [p.parent for p in predictions], question.parent
    )
    child_agg = aggregate_any_prediction(
        [p.child for p in predictions], question.child
    )
    yes_agg = aggregate_any_prediction(
        [p.prediction_yes for p in predictions], question.question_yes
    )
    no_agg = aggregate_any_prediction(
        [p.prediction_no for p in predictions], question.question_no
    )
    return ConditionalPrediction(
        parent=parent_agg,
        child=child_agg,
        prediction_yes=yes_agg,
        prediction_no=no_agg,
    )


def aggregate_any_prediction(predictions: Sequence, question):
    """Dispatch mean aggregation + capping/widening by question type."""
    if isinstance(question, BinaryQuestion):
        return aggregate_binary_mean(predictions)
    if isinstance(question, MultipleChoiceQuestion):
        return aggregate_multiple_choice_mean(predictions)
    if isinstance(question, (NumericQuestion, DateQuestion)):
        return aggregate_numeric_mean_and_widen(predictions, question)
    if isinstance(question, ConditionalQuestion):
        return aggregate_conditional_mean(predictions, question)
    raise ValueError(f"Unsupported question type: {type(question)}")
