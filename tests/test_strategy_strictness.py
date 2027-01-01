"""The strategy parser never skips source text or falls back to a silent default (issue #48)."""

from __future__ import annotations

from pathlib import Path

import pytest

from funnelscript.parser import Parser, ParserError

AUDIENCE = "audience a { size = 100; }"
TOUCHPOINTS = (
    'touchpoint t { type = "paid_traffic"; base_cpc = 1; } '
    'touchpoint l { type = "conversion_surface"; conversion_rate = 0.5; } '
    'touchpoint mail { type = "retargeting_channel"; medium = "Email"; }'
)
TRIGGER = "trigger T from a via t to l;"


def _strategy(budget: str = "budget b { total = 500; }", extra_entities: str = "",
              flow: str = TRIGGER, tail: str = "") -> str:
    return (f"strategy S {{ entities {{ {budget} {AUDIENCE} {extra_entities} {TOUCHPOINTS} }} "
            f"flow {{ {flow} }} {tail} }}")


def _parse(tmp_path: Path, source: str):
    path = tmp_path / "s.fnls"
    path.write_text(source, encoding="utf-8")
    return Parser.from_file(path)


def _error(tmp_path: Path, source: str) -> str:
    with pytest.raises(ParserError) as exc_info:
        _parse(tmp_path, source)
    return str(exc_info.value)


def test_typo_in_budget_key_is_an_error_with_a_suggestion(tmp_path: Path) -> None:
    message = _error(tmp_path, _strategy(budget="budget b { totl = 50000; }"))
    assert "Unknown key 'totl' in budget block; did you mean 'total'?" in message


def test_budget_total_is_required(tmp_path: Path) -> None:
    message = _error(tmp_path, _strategy(budget="budget b { max_cpc = 1; }"))
    assert "budget 'b' is missing required key 'total'" in message


def test_strategy_without_budget_is_rejected(tmp_path: Path) -> None:
    message = _error(tmp_path, f"strategy S {{ entities {{ {AUDIENCE} {TOUCHPOINTS} }} }}")
    assert "Strategy needs an entities block with a budget" in message


def test_grammar_key_names_are_read(tmp_path: Path) -> None:
    source = _strategy(
        budget="budget b { total = 500; initial_cash = 900; settlement_delay = 2w; }",
        extra_entities="audience hot { type = \"warm\"; size = 5; brand_affinity = 0.9; fomo_index = 0.2; }",
    ).replace("conversion_rate = 0.5", "base_conversion_rate = 0.5")
    ast = _parse(tmp_path, source)
    assert ast.entities.budgets.initial_cash == 900
    assert ast.entities.budgets.settlement_delay_days == 14
    hot = ast.entities.audiences[1]
    assert (hot.type, hot.attributes.brand_affinity, hot.attributes.fomo_index) == ("warm", 0.9, 0.2)
    assert ast.entities.touchpoints[1].base_conversion_rate == 0.5
    assert ast.entities.touchpoints[2].medium == "Email"


def test_legacy_aliases_still_work_but_cannot_be_combined(tmp_path: Path) -> None:
    legacy = _strategy(extra_entities="audience x { size = 5; affinity = 0.7; fomo = 0.1; }")
    assert _parse(tmp_path, legacy).entities.audiences[1].attributes.brand_affinity == 0.7
    both = _strategy(extra_entities="audience x { size = 5; affinity = 0.7; brand_affinity = 0.1; }")
    assert "'brand_affinity' sets the same field as 'affinity'" in _error(tmp_path, both)


def test_enumerated_values_are_checked(tmp_path: Path) -> None:
    message = _error(tmp_path, _strategy(extra_entities='audience x { type = "hot"; size = 5; }'))
    assert "'type' must be one of: cold, warm, retargeting" in message


def test_simulate_keys_reach_the_engine_parameters(tmp_path: Path) -> None:
    ast = _parse(tmp_path, _strategy(tail="simulate { agents = 50000; duration = 2w; trials = 20; }"))
    assert ast.simulation_engine.parameters == {
        "virtual_agents_count": 50000, "timeframe_days": 14, "trials": 20,
    }


def test_unsupported_simulate_keys_are_named(tmp_path: Path) -> None:
    message = _error(tmp_path, _strategy(tail='simulate { engine = "hybrid"; }'))
    assert "'engine' is not supported in strategy files yet" in message


def test_unknown_top_level_block_is_an_error(tmp_path: Path) -> None:
    message = _error(tmp_path, _strategy(tail="budgetz { x = 1; }"))
    assert "Unexpected 'budgetz' in strategy" in message


def test_invariants_are_rejected_instead_of_ignored(tmp_path: Path) -> None:
    message = _error(tmp_path, _strategy(tail="invariants { min_roas >= 2; }"))
    assert "'invariants' blocks are not supported in strategy files yet" in message


def test_missing_closing_brace_is_an_error(tmp_path: Path) -> None:
    message = _error(tmp_path, _strategy()[:-1])
    assert "Missing '}' to close the strategy block" in message


def test_when_else_lowers_to_a_conditional_branch(tmp_path: Path) -> None:
    flow = (
        TRIGGER + ' when (user_action == "AbandonCart" AND time_elapsed >= 2h) {'
        " retarget mail { discount_percentage = 15; conversion_boost = 0.021; }; }"
        " else { do_nothing; }"
    )
    step = _parse(tmp_path, _strategy(flow=flow)).logic_flow[1]
    assert step["type"] == "ConditionalBranch"
    assert step["condition"] == {"user_action": "AbandonCart", "time_elapsed": "2h"}
    assert step["true_branch"] == [{
        "action": "ExecuteRetargeting", "channel": "mail",
        "payload": {"discount_percentage": 15}, "expected_impact": {"conversion_boost": 0.021},
    }]
    assert step["false_branch"] == [{"action": "DoNothing"}]


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ('user_action == "Bounce"', "Unsupported user_action 'Bounce'"),
        ("roas < 2", "Unsupported condition field 'roas'"),
        ("time_elapsed >= 2h", "needs user_action"),
    ],
)
def test_conditions_the_runtime_cannot_execute_are_rejected(tmp_path: Path, condition: str, expected: str) -> None:
    flow = f"{TRIGGER} when ({condition}) {{ do_nothing; }}"
    assert expected in _error(tmp_path, _strategy(flow=flow))


def test_unknown_flow_statement_is_an_error(tmp_path: Path) -> None:
    message = _error(tmp_path, _strategy(flow=f"{TRIGGER} launch rockets;"))
    assert "Unexpected 'launch' in flow" in message
