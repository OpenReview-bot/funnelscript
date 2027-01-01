"""`int` is a signed 64-bit integer: literals are range-checked and overflow is controlled (#42)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from funnelscript.compiler.world_ast import WorldTypeError
from funnelscript.core import Event
from funnelscript.int64 import INT64_MAX, INT64_MIN
from funnelscript.parser import Parser
from funnelscript.runtime.world_executor import WorldExecutionError, WorldExecutor


def _world(tmp_path: Path, body: str):
    path = tmp_path / "w.fnls"
    path.write_text(f"world W {{ agent A {{ {body} }} }}", encoding="utf-8")
    return Parser.from_file(path)


def _run(world, event: str = "A.E", payload: dict | None = None) -> dict:
    result = WorldExecutor(world).run([Event(0, event, payload or {})])
    return result.state


@pytest.mark.parametrize("value", [INT64_MAX + 1, INT64_MIN - 1])
def test_state_initializer_outside_int64_is_rejected(tmp_path: Path, value: int) -> None:
    with pytest.raises(WorldTypeError, match="outside the signed 64-bit range"):
        _world(tmp_path, f"state s: int = {value};")


def test_expression_literal_outside_int64_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(WorldTypeError, match="outside the signed 64-bit range"):
        _world(tmp_path, f"state s: int = 0; rule R on event E {{ transition s = s + {INT64_MAX + 1}; }}")


def test_boundary_values_are_accepted(tmp_path: Path) -> None:
    world = _world(tmp_path, f"state hi: int = {INT64_MAX}; state lo: int = {INT64_MIN};")
    assert world is not None


def test_addition_overflow_is_a_controlled_error(tmp_path: Path) -> None:
    world = _world(tmp_path, f"state s: int = {INT64_MAX}; rule R on event E {{ transition s = s + 1; }}")
    with pytest.raises(WorldExecutionError, match="Integer overflow at line 1"):
        _run(world)


def test_multiplication_underflow_is_a_controlled_error(tmp_path: Path) -> None:
    world = _world(tmp_path, f"state s: int = {INT64_MIN}; rule R on event E {{ transition s = s * 2; }}")
    with pytest.raises(WorldExecutionError, match="Integer overflow"):
        _run(world)


def test_payload_int_outside_int64_is_rejected(tmp_path: Path) -> None:
    world = _world(tmp_path, "state s: int = 0; event Credit(amount: int); "
                             "rule R on event Credit { transition s = payload.amount; }")
    with pytest.raises(WorldExecutionError, match="'amount' is outside the signed 64-bit range"):
        _run(world, "A.Credit", {"amount": INT64_MAX + 1})


def test_results_near_the_limit_still_serialise_exactly(tmp_path: Path) -> None:
    world = _world(tmp_path, f"state s: int = {INT64_MAX - 1}; rule R on event E {{ transition s = s + 1; }}")
    state = _run(world)
    assert json.loads(json.dumps(state))["A"]["s"] == INT64_MAX
