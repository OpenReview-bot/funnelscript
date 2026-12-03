"""Decision-Twin psychographic fusion, AAARRR propensity, and calibration stdlib.

Provides parsimonious, deterministic, LLM-free numeric micro-foundations
inspired by Decision-Twin (OCEAN, CSI, Bayesian multi-source signal fusion,
trust-adjusted logit utility, AAARRR propensities, and proper scoring rules).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass(frozen=True)
class SourceEstimate:
    """Single source estimate for confidence-weighted Bayesian signal fusion."""

    source_type: str
    feature_name: str
    value: float
    weight: float
    confidence: float


@dataclass(frozen=True)
class FusionResult:
    """Output of fusing multiple source estimates for one feature."""

    feature_name: str
    fused_value: float
    n_sources: int
    contributing_sources: list[str]
    has_disagreement: bool
    disagreement_magnitude: float
    dominant_source: str


def fuse_signals(
    estimates: Sequence[SourceEstimate],
    value_range: tuple[float, float] = (0.0, 1.0),
    disagreement_threshold: float = 0.30,
) -> FusionResult:
    """Fuse multiple source estimates via confidence-weighted Bayesian pooling."""
    if not estimates:
        raise ValueError("estimates must be non-empty")
    lo, hi = value_range
    span = hi - lo
    if span <= 0.0 or not math.isfinite(span):
        raise ValueError(f"value_range must have positive finite span, got {value_range}")

    weighted_sum = 0.0
    normalizer = 0.0
    best_source = estimates[0].source_type
    best_eff = -1.0

    for est in estimates:
        if not (math.isfinite(est.value) and math.isfinite(est.weight) and math.isfinite(est.confidence)):
            raise ValueError(f"Non-finite estimate from {est.source_type}")
        if est.confidence < 0.0:
            raise ValueError(f"confidence must be >= 0, got {est.confidence}")
        eff = est.weight * est.confidence
        weighted_sum += eff * est.value
        abs_eff = abs(est.weight) * est.confidence
        normalizer += abs_eff
        if abs_eff > best_eff:
            best_eff = abs_eff
            best_source = est.source_type

    fused = weighted_sum / normalizer if normalizer > 1e-10 else sum(e.value for e in estimates) / len(estimates)

    max_diff = 0.0
    if len(estimates) >= 2:
        norm_vals = [(e.value - lo) / span for e in estimates]
        for i in range(len(norm_vals)):
            for j in range(i + 1, len(norm_vals)):
                max_diff = max(max_diff, abs(norm_vals[i] - norm_vals[j]))

    return FusionResult(
        feature_name=estimates[0].feature_name,
        fused_value=fused,
        n_sources=len(estimates),
        contributing_sources=[e.source_type for e in estimates],
        has_disagreement=max_diff > disagreement_threshold,
        disagreement_magnitude=max_diff,
        dominant_source=best_source,
    )


@dataclass(frozen=True)
class OceanProfile:
    """Big Five personality dimensions on [1.0, 5.0]."""

    openness: float = 3.0
    conscientiousness: float = 3.0
    extraversion: float = 3.0
    agreeableness: float = 3.0
    neuroticism: float = 3.0


@dataclass(frozen=True)
class CsiProfile:
    """Consumer Styles Inventory (Sproles & Kendall, 1986) on [0.0, 1.0]."""

    perfectionism: float = 0.5
    brand_consciousness: float = 0.5
    novelty_seeking: float = 0.5
    recreational: float = 0.5
    price_consciousness: float = 0.5
    impulsiveness: float = 0.5
    confusion_by_overchoice: float = 0.5
    habitual: float = 0.5


@dataclass(frozen=True)
class InhibitingPressures:
    """Purchase barriers on [0.0, 1.0]."""

    financial_risk: float = 0.3
    functional_risk: float = 0.3
    cognitive_load: float = 0.2
    social_risk: float = 0.2


@dataclass(frozen=True)
class MotivationProfile:
    """Purchase drivers on [0.0, 1.0]."""

    functional_goal: float = 0.6
    epistemic_goal: float = 0.4
    social_goal: float = 0.4
    hedonic_goal: float = 0.4


@dataclass(frozen=True)
class TwinDecisionContext:
    """Dynamic context for a single evaluation episode."""

    budget_mode: Literal["strict_cap", "value_seeking", "quality_first"] = "value_seeking"
    urgency: Literal["low", "medium", "high"] = "medium"
    emotional_state: Literal["neutral", "stressed", "excited", "anxious", "bored"] = "neutral"
    risk_tolerance: float = 0.5
    price_sensitivity: float = 3.0


@dataclass(frozen=True)
class ProductSignal:
    """Observable product attributes and trust signals."""

    price: float
    reference_price: float
    functional_fit: float = 0.7
    trust_score: float = 0.7
    brand_affinity: float = 0.5
    novelty_score: float = 0.5


@dataclass(frozen=True)
class AAARRRPropensities:
    """Calibrated probabilities across the 6-stage AAARRR customer lifecycle."""

    awareness: float
    acquisition: float
    activation: float
    revenue: float
    retention: float
    referral: float
    utility_logit: float
    dominant_driver: str
    dominant_barrier: str


def _economic_utility(product: ProductSignal, csi: CsiProfile, context: TwinDecisionContext) -> float:
    ref = max(product.reference_price, 1e-6)
    rel_discount = (ref - product.price) / ref
    sens = (context.price_sensitivity / 3.0) * (0.5 + csi.price_consciousness)
    if context.budget_mode == "strict_cap" and product.price > ref * 1.2:
        return -3.0 * sens
    if context.budget_mode == "quality_first":
        return 0.4 * rel_discount + 0.8 * (product.functional_fit - 0.5)
    return 1.6 * rel_discount * sens


def _trust_risk_utility(
    product: ProductSignal,
    ocean: OceanProfile,
    pressures: InhibitingPressures,
    context: TwinDecisionContext,
) -> float:
    emotion_risk_mult = 1.4 if context.emotional_state in ("stressed", "anxious") else 1.0
    neuro_mult = 0.7 + (ocean.neuroticism / 5.0) * 0.6
    risk_aversion = (1.0 - _clamp01(context.risk_tolerance)) * emotion_risk_mult * neuro_mult
    trust_gain = 2.2 * (product.trust_score - 0.5)
    risk_drag = 2.0 * pressures.financial_risk * risk_aversion + 1.2 * pressures.functional_risk
    return trust_gain - risk_drag


def predict_aaarrr_propensities(
    ocean: OceanProfile,
    csi: CsiProfile,
    motivations: MotivationProfile,
    pressures: InhibitingPressures,
    context: TwinDecisionContext,
    product: ProductSignal,
) -> AAARRRPropensities:
    """Compute calibrated AAARRR funnel propensities from psychographic & product signals."""
    econ_u = _economic_utility(product, csi, context)
    trust_u = _trust_risk_utility(product, ocean, pressures, context)
    urgency_boost = {"low": -0.2, "medium": 0.0, "high": 0.55}[context.urgency]
    novelty_mult = 1.35 if context.emotional_state in ("excited", "bored") else 1.0

    awareness_u = (
        1.4 * motivations.epistemic_goal
        + 1.2 * product.novelty_score * csi.novelty_seeking * novelty_mult
        + 0.6 * ((ocean.openness - 3.0) / 2.0)
        - 0.3
    )
    acquisition_u = (
        1.5 * product.functional_fit
        + 0.9 * product.brand_affinity * csi.brand_consciousness
        - 1.4 * pressures.cognitive_load * (0.5 + csi.confusion_by_overchoice)
        + urgency_boost
    )
    activation_u = 2.2 * (product.functional_fit - 0.45) - 1.3 * pressures.functional_risk + 0.4 * csi.perfectionism
    revenue_u = econ_u + trust_u + 0.8 * activation_u + 0.5 * csi.impulsiveness + urgency_boost
    retention_u = 1.4 * csi.habitual + 1.2 * product.trust_score + 0.9 * product.functional_fit - 0.8 * csi.novelty_seeking - 0.8
    referral_u = 1.5 * motivations.social_goal + 1.2 * product.trust_score - 1.4 * pressures.social_risk + 0.5 * ((ocean.extraversion - 3.0) / 2.0) - 0.7

    drivers = {
        "functional_goal": motivations.functional_goal * product.functional_fit,
        "epistemic_goal": motivations.epistemic_goal * product.novelty_score,
        "social_goal": motivations.social_goal,
        "hedonic_goal": motivations.hedonic_goal * csi.recreational,
    }
    barriers = {
        "financial_risk": pressures.financial_risk,
        "functional_risk": pressures.functional_risk,
        "cognitive_load": pressures.cognitive_load,
        "social_risk": pressures.social_risk,
    }

    return AAARRRPropensities(
        awareness=_sigmoid(awareness_u),
        acquisition=_sigmoid(acquisition_u),
        activation=_sigmoid(activation_u),
        revenue=_sigmoid(revenue_u),
        retention=_sigmoid(retention_u),
        referral=_sigmoid(referral_u),
        utility_logit=revenue_u,
        dominant_driver=max(drivers, key=lambda k: drivers[k]),
        dominant_barrier=max(barriers, key=lambda k: barriers[k]),
    )


@dataclass(frozen=True)
class TwinEvaluationMetrics:
    """Hold-out falsification metrics for synthetic Decision-Twin predictions."""

    mae: float
    rmse: float
    binary_accuracy: float
    brier_score: float
    ece: float
    ndcg_at_k: float


def compute_brier_score(probs: Sequence[float], outcomes: Sequence[float]) -> float:
    """Compute mean squared error of probabilistic predictions."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if p.size == 0 or p.shape != y.shape:
        raise ValueError("probs and outcomes must be non-empty and have matching shapes")
    return float(np.mean((p - y) ** 2))


def compute_ece(probs: Sequence[float], outcomes: Sequence[float], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if p.size == 0 or p.shape != y.shape:
        raise ValueError("probs and outcomes must be non-empty and have matching shapes")
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def compute_ndcg_at_k(predicted_scores: Sequence[float], relevance_grades: Sequence[float], k: int = 5) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank K."""
    scores = np.asarray(predicted_scores, dtype=float)
    rel = np.asarray(relevance_grades, dtype=float)
    if scores.size == 0 or scores.shape != rel.shape:
        raise ValueError("predicted_scores and relevance_grades must be non-empty and match")
    top_k = min(k, scores.size)
    order = np.argsort(-scores, kind="mergesort")[:top_k]
    ideal_order = np.argsort(-rel, kind="mergesort")[:top_k]
    discounts = np.log2(np.arange(2, top_k + 2, dtype=float))
    dcg = float(np.sum(rel[order] / discounts))
    idcg = float(np.sum(rel[ideal_order] / discounts))
    return dcg / idcg if idcg > 0.0 else 0.0


def evaluate_twin_predictions(
    predicted_probs: Sequence[float],
    actual_outcomes: Sequence[float],
    predicted_scores: Sequence[float] | None = None,
    relevance_grades: Sequence[float] | None = None,
    k: int = 5,
) -> TwinEvaluationMetrics:
    """Evaluate twin predictions against binary/graded holdout ground truth."""
    p = np.asarray(predicted_probs, dtype=float)
    y = np.asarray(actual_outcomes, dtype=float)
    if p.size == 0 or p.shape != y.shape:
        raise ValueError("predicted_probs and actual_outcomes must be non-empty and match")
    mae = float(np.mean(np.abs(p - y)))
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    acc = float(np.mean((p >= 0.5) == (y >= 0.5)))
    brier = compute_brier_score(p, y)
    ece = compute_ece(p, y)
    scores_arg = predicted_scores if predicted_scores is not None else p
    rel_arg = relevance_grades if relevance_grades is not None else y
    ndcg = compute_ndcg_at_k(scores_arg, rel_arg, k=k)
    return TwinEvaluationMetrics(
        mae=mae,
        rmse=rmse,
        binary_accuracy=acc,
        brier_score=brier,
        ece=ece,
        ndcg_at_k=ndcg,
    )
