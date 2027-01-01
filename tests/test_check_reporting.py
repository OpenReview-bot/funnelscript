"""`funnelscript check` diagnostics: readable text, exact spans, codes, JSON, many files (#37)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from funnelscript.check_runner import check_files
from funnelscript.compiler.error_codes import classify_world_error

DIV_ZERO = "world W {\n  agent A {\n    state s: int = 0;\n    rule R on event E { transition s = 1 / 0; }\n  }\n}\n"
VALID = "world W {\n  agent A {\n    state s: int = 0;\n  }\n}\n"


def _write(tmp_path: Path, name: str, source: str) -> str:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return str(path)


def test_text_diagnostic_is_compact_and_points_at_the_exact_expression(tmp_path, capsys) -> None:
    path = _write(tmp_path, "w.fnls", DIV_ZERO)
    assert check_files([path]) == 1
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "error[FNL-T213]: Division by literal zero"
    assert lines[1] == f"  --> {path}:4:40"
    assert lines[3] == "4 |     rule R on event E { transition s = 1 / 0; }"
    assert lines[4] == "  |                                        ^^^^^"
    assert lines[5].startswith("  = hint: ")
    assert len(out) < 400
    assert all(len(line) < 160 for line in lines)


def test_json_output_has_a_stable_schema(tmp_path, capsys) -> None:
    path = _write(tmp_path, "w.fnls", DIV_ZERO)
    assert check_files([path], output_format="json") == 1
    document = json.loads(capsys.readouterr().out)
    assert document["version"] == 1
    assert (document["files_checked"], document["error_count"]) == (1, 1)
    assert document["diagnostics"] == [{
        "file": path, "code": "FNL-T213", "message": "Division by literal zero", "severity": "error",
        "line": 4, "column": 40, "end_line": 4, "end_column": 45,
        "hint": "Divide by a non-zero value or guard the rule.",
    }]


def test_json_output_for_a_clean_file_is_empty(tmp_path, capsys) -> None:
    assert check_files([_write(tmp_path, "ok.fnls", VALID)], output_format="json") == 0
    assert json.loads(capsys.readouterr().out)["diagnostics"] == []


def test_many_files_report_each_and_exit_with_the_worst_code(tmp_path, capsys) -> None:
    good = _write(tmp_path, "ok.fnls", VALID)
    bad = _write(tmp_path, "bad.fnls", DIV_ZERO)
    missing = str(tmp_path / "missing.fnls")
    assert check_files([good, bad]) == 1
    out = capsys.readouterr().out
    assert f"ok: {good}: world W: 0 entities, 1 agents" in out
    assert "checked 2 files, 1 failed" in out
    assert check_files([good, missing]) == 2
    assert "error[FNL-E105]: file not found" in capsys.readouterr().err


def test_parse_errors_keep_their_location(tmp_path, capsys) -> None:
    path = _write(tmp_path, "p.fnls", "world W {\n  agent A { state s: int = ; }\n}\n")
    assert check_files([path], output_format="json") == 1
    (diagnostic,) = json.loads(capsys.readouterr().out)["diagnostics"]
    assert (diagnostic["code"], diagnostic["line"], diagnostic["column"]) == ("FNL-E102", 2, 28)


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ("Duplicate state 's' in 'A'", "FNL-T210"),
        ("Unknown emitted event 'Nope'", "FNL-T211"),
        ("abs() expects 1 argument, got 2", "FNL-T212"),
        ("Missing event arguments: ['amount']", "FNL-T212"),
        ("Division by literal zero", "FNL-T213"),
        ("Event emission delay must be finite and non-negative", "FNL-T214"),
        ("Sampling is only permitted in transitions", "FNL-T215"),
        ("Type mismatch for 'A.s': expected int, got str", "FNL-T201"),
    ],
)
def test_each_failure_class_has_its_own_code(message: str, code: str) -> None:
    assert classify_world_error(message)[0] == code
