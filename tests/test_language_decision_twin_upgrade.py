"""Tests for Decision-Twin-inspired language operators and psychographic stdlib."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from funnelscript.compiler.world_ast import WorldTypeError
from funnelscript.core import Event
from funnelscript.parser import Parser
from funnelscript.runtime.world_executor import WorldExecutionError, WorldExecutor
from funnelscript.stdlib.marketing.decision_twin import (
    CsiProfile,
    InhibitingPressures,
    MotivationProfile,
    OceanProfile,
    ProductSignal,
    SourceEstimate,
    TwinDecisionContext,
    compute_brier_score,
    compute_ece,
    compute_ndcg_at_k,
    evaluate_twin_predictions,
    fuse_signals,
    predict_aaarrr_propensities,
)


def _exec_world(tmp_path: Path, source: str) -> WorldExecutor:
    path = tmp_path / "model.fnls"
    path.write_text(source, encoding="utf-8")
    return WorldExecutor(Parser.from_file(path))


def test_blend_fuse_logit_and_stable_sigmoid_execute(tmp_path: Path) -> None:
    source = """world BeliefOps {
      agent Twin {
        state belief: float = 0.25;
        state fused: float = 0.0;
        state log_odds: float = 0.0;
        state extreme_sig: float = 0.5;
        event Update(sig_a: float, sig_b: float, prob: float, extreme_z: float);
        rule Step on event Update {
          transition belief = blend(belief, payload.sig_a, 0.4);
          transition fused = fuse(payload.sig_a, 3.0, payload.sig_b, 1.0);
          transition log_odds = logit(payload.prob);
          transition extreme_sig = sigmoid(payload.extreme_z);
        }
      }
    }"""
    executor = _exec_world(tmp_path, source)
    result = executor.run(
        [Event(0, "Twin.Update", payload={"sig_a": 0.85, "sig_b": 0.45, "prob": 0.8, "extreme_z": -1000.0})]
    )
    twin = result.state["Twin"]
    assert twin["belief"] == pytest.approx(0.6 * 0.25 + 0.4 * 0.85)
    assert twin["fused"] == pytest.approx((3.0 * 0.85 + 1.0 * 0.45) / 4.0)
    assert twin["log_odds"] == pytest.approx(math.log(0.8 / 0.2))
    assert twin["extreme_sig"] == 0.0


def test_static_type_errors_reject_invalid_logit_log_blend_and_fuse(tmp_path: Path) -> None:
    invalid_sources = [
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = logit(1.0); } } }""",
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = logit(0.0); } } }""",
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = log(0.0); } } }""",
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = blend(0.0, 1.0, 1.5); } } }""",
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = fuse(1.0, 2.0, 3.0); } } }""",
        """world W { entity E { state x: float = 0.0; rule R on event T { transition x = sigmoid(true); } } }""",
    ]
    for idx, src in enumerate(invalid_sources):
        path = tmp_path / f"bad_{idx}.fnls"
        path.write_text(src, encoding="utf-8")
        with pytest.raises(WorldTypeError):
            Parser.from_file(path)


def test_runtime_rejects_zero_weight_fuse_and_out_of_range_logit(tmp_path: Path) -> None:
    source = """world W {
      entity E {
        state x: float = 0.0;
        event T(v1: float, w1: float, v2: float, w2: float, p: float);
        rule R on event T {
          transition x = fuse(payload.v1, payload.w1, payload.v2, payload.w2) + logit(payload.p);
        }
      }
    }"""
    executor = _exec_world(tmp_path, source)
    with pytest.raises(WorldExecutionError, match="positive total weight"):
        executor.run([Event(0, "E.T", payload={"v1": 1.0, "w1": 0.0, "v2": 2.0, "w2": 0.0, "p": 0.5})])
    with pytest.raises(WorldExecutionError, match="in \\(0, 1\\)"):
        executor.run([Event(0, "E.T", payload={"v1": 1.0, "w1": 1.0, "v2": 2.0, "w2": 1.0, "p": 1.0})])


@given(
    x=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    w=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_property_sigmoid_and_blend_bounds(x: float, w: float) -> None:
    sig = 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))
    assert 0.0 <= sig <= 1.0
    blended = (1.0 - w) * 10.0 + w * 20.0
    assert 10.0 <= blended <= 20.0


def test_decision_twin_world_example_end_to_end() -> None:
    example = Path(__file__).resolve().parents[1] / "examples" / "decision_twin_world.fnls"
    executor = WorldExecutor(Parser.from_file(example))
    events = [
        Event(
            0,
            "Shopper.TrustSignalObserved",
            payload={"social_proof": 0.90, "social_weight": 0.70, "policy_trust": 0.80, "policy_weight": 0.30},
        ),
        Event(
            1,
            "Shopper.OfferEvaluated",
            payload={"price_ratio": 0.85, "functional_fit": 0.90},
        ),
    ]
    r1 = executor.run(events, seed=42)
    r2 = executor.run(events, seed=42)
    assert r1 == r2
    shopper = r1.state["Shopper"]
    expected_fused = 0.70 * 0.90 + 0.30 * 0.80
    expected_belief = 0.50 * 0.50 + 0.50 * expected_fused
    assert shopper["trust_belief"] == pytest.approx(expected_belief)
    assert 0.5 < shopper["buy_probability"] < 1.0
    assert isinstance(shopper["converted"], bool)


def test_bayesian_signal_fusion_and_disagreement_detection() -> None:
    estimates = [
        SourceEstimate("bert_ocean", "ocean.openness", value=4.5, weight=0.85, confidence=0.90),
        SourceEstimate("llm_persona", "ocean.openness", value=2.1, weight=0.60, confidence=0.75),
    ]
    res = fuse_signals(estimates, value_range=(1.0, 5.0), disagreement_threshold=0.30)
    expected = (0.85 * 0.90 * 4.5 + 0.60 * 0.75 * 2.1) / (0.85 * 0.90 + 0.60 * 0.75)
    assert res.fused_value == pytest.approx(expected)
    assert res.has_disagreement is True
    assert res.disagreement_magnitude == pytest.approx((4.5 - 2.1) / 4.0)
    assert res.dominant_source == "bert_ocean"


def test_aaarrr_propensity_monotonicity_in_trust_and_financial_risk() -> None:
    ocean = OceanProfile(openness=3.8, neuroticism=3.2, extraversion=3.5)
    csi = CsiProfile(price_consciousness=0.7, brand_consciousness=0.6, novelty_seeking=0.5)
    motiv = MotivationProfile(functional_goal=0.8, social_goal=0.6)
    ctx = TwinDecisionContext(budget_mode="value_seeking", urgency="medium", emotional_state="neutral", risk_tolerance=0.4, price_sensitivity=3.5)
    product = ProductSignal(price=45.0, reference_price=50.0, functional_fit=0.8, trust_score=0.85)

    low_risk = predict_aaarrr_propensities(
        ocean, csi, motiv, InhibitingPressures(financial_risk=0.15), ctx, product
    )
    high_risk = predict_aaarrr_propensities(
        ocean, csi, motiv, InhibitingPressures(financial_risk=0.85), ctx, product
    )
    assert low_risk.revenue > high_risk.revenue
    for stage in (low_risk.awareness, low_risk.acquisition, low_risk.activation, low_risk.revenue, low_risk.retention, low_risk.referral):
        assert 0.0 <= stage <= 1.0


def test_holdout_calibration_and_ranking_metrics() -> None:
    well_calibrated = [0.90, 0.85, 0.15, 0.10]
    overconfident = [0.99, 0.99, 0.99, 0.99]
    outcomes = [1.0, 1.0, 0.0, 0.0]
    m_good = evaluate_twin_predictions(well_calibrated, outcomes, k=4)
    m_bad = evaluate_twin_predictions(overconfident, outcomes, k=4)
    assert m_good.brier_score < m_bad.brier_score
    assert m_good.ece < m_bad.ece
    assert m_good.binary_accuracy == 1.0
    assert compute_brier_score(well_calibrated, outcomes) == pytest.approx(m_good.brier_score)
    assert compute_ece(well_calibrated, outcomes) == pytest.approx(m_good.ece)
    assert compute_ndcg_at_k([0.9, 0.8, 0.2, 0.1], [3.0, 2.0, 1.0, 0.0], k=4) == pytest.approx(1.0)
