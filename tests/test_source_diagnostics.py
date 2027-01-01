"""Empty sources and missing imports name their cause and location (issue #40)."""

from __future__ import annotations

from pathlib import Path

import pytest

from funnelscript.parser import Parser, ParserError


def _error_for(tmp_path: Path, name: str, source: str) -> str:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ParserError) as exc_info:
        Parser.from_file(path)
    return str(exc_info.value)


@pytest.mark.parametrize("source", ["", "  \n// only a comment\n"])
def test_empty_source_reports_both_dialects_with_a_code(tmp_path: Path, source: str) -> None:
    message = _error_for(tmp_path, "empty.fnls", source)
    assert message.startswith("FNL-E102 ")
    assert "expected a 'world' or 'strategy' declaration" in message
    assert str(tmp_path / "empty.fnls") in message


def test_unknown_top_level_keyword_names_both_dialects(tmp_path: Path) -> None:
    message = _error_for(tmp_path, "typo.fnls", "wrold W { }\n")
    assert "Expected a 'world' or 'strategy' declaration" in message
    assert "line 1, column 1" in message


def test_missing_relative_module_names_reference_path_and_import_site(tmp_path: Path) -> None:
    source = 'world Demo {\n  import "./missing.fnls" as M;\n}\n'
    message = _error_for(tmp_path, "main.fnls", source)
    assert "World module not found: './missing.fnls'" in message
    assert str((tmp_path / "missing.fnls").resolve()) in message
    assert "line 2, column 10" in message
    assert '  import "./missing.fnls" as M;' in message


def test_missing_package_suggests_installing(tmp_path: Path) -> None:
    source = 'world Demo {\n  import "acme/nothing_here" as P;\n}\n'
    message = _error_for(tmp_path, "main.fnls", source)
    assert "package 'acme/nothing_here'" in message
    assert "fnpm install" in message
    assert "line 2, column 10" in message


def test_missing_stdlib_module_names_reference(tmp_path: Path) -> None:
    source = 'world Demo {\n  import "std:marketing/nope.fnls" as P;\n}\n'
    message = _error_for(tmp_path, "main.fnls", source)
    assert "World module not found: 'std:marketing/nope.fnls'" in message
    assert "line 2, column 10" in message
