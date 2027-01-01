"""Formatter contract: lossless, idempotent, canonical spacing (issue #41)."""

from __future__ import annotations

from pathlib import Path

import pytest

from funnelscript.formatter import MAX_WIDTH, format_funnelscript
from funnelscript.tokens import Lexer

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(
    {
        *ROOT.glob("examples/*.fnls"),
        *ROOT.glob("packages/**/*.fnls"),
        *ROOT.glob("src/funnelscript/stdlib/**/*.fnls"),
    }
)


def _token_stream(source: str) -> list[tuple[str, str]]:
    return [(token.type.name, str(token.value)) for token in Lexer(source).tokenize()]


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_repository_sources_round_trip(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    formatted = format_funnelscript(source)
    assert format_funnelscript(formatted) == formatted
    assert _token_stream(formatted) == _token_stream(source)
    assert formatted.count("//") + formatted.count("#") == source.count("//") + source.count("#")


def test_comments_survive_in_place() -> None:
    source = (
        "// header\nworld W {\n  agent A {\n    state v: int = 0;  # count\n\n"
        "    // rule note\n    rule R on event E { transition v = v + 1; }\n  }\n}\n"
    )
    formatted = format_funnelscript(source)
    assert formatted.startswith("// header\nworld W {\n")
    assert "    state v: int = 0;  # count\n" in formatted
    assert "\n\n    // rule note\n    rule R on event E {\n" in formatted


def test_literals_keep_their_source_text() -> None:
    source = 'world W { agent A { state f: float = 1.50; state s: string = "a  b"; } }'
    formatted = format_funnelscript(source)
    assert "state f: float = 1.50;" in formatted
    assert 'state s: string = "a  b";' in formatted


def test_comparison_is_spaced_and_generics_are_glued() -> None:
    source = "world W{agent A{state p: Pool<int> = 0; state c: Currency<USD> = \"USD\";"
    source += "rule R on event E when(v<3){transition v=v+ -1*(2-1);}}}"
    formatted = format_funnelscript(source)
    assert "state p: Pool<int> = 0;" in formatted
    assert 'state c: Currency<USD> = "USD";' in formatted
    assert "rule R on event E when (v < 3) {" in formatted
    assert "transition v = v + -1 * (2 - 1);" in formatted


def test_author_line_breaks_inside_a_statement_are_kept() -> None:
    source = (
        "world W {\n  agent A {\n    rule R on event E {\n"
        "      transition v = blend(\n        v,\n        0.5\n      );\n"
        "      transition u =\n        1.8 * v\n        + 2.0;\n    }\n  }\n}\n"
    )
    assert format_funnelscript(source) == source


def test_short_named_import_stays_on_one_line() -> None:
    source = 'world D {\n  import "./b.fnls" { Counter as Balance, Visitor as Lead };\n}\n'
    assert format_funnelscript(source) == source


def test_long_named_import_breaks_one_name_per_line() -> None:
    names = ", ".join(f"VeryLongDeclarationName{i} as Alias{i}" for i in range(4))
    formatted = format_funnelscript(f'world D {{ import "./bundle.fnls" {{ {names} }}; }}')
    lines = formatted.splitlines()
    assert lines[1] == '  import "./bundle.fnls" {'
    assert lines[2] == "    VeryLongDeclarationName0 as Alias0,"
    assert lines[5] == "    VeryLongDeclarationName3 as Alias3"
    assert lines[6] == "  };"
    assert all(len(line) <= MAX_WIDTH for line in lines)
    assert format_funnelscript(formatted) == formatted


def test_block_statements_attach_else_and_semicolon() -> None:
    source = "strategy S { flow { when (x > 1) { a; } else { b; } retarget r { k = 1; }; } }"
    formatted = format_funnelscript(source)
    assert "    } else {\n" in formatted
    assert "    };\n" in formatted


def test_blank_lines_collapse_and_never_follow_an_open_brace() -> None:
    source = "world W {\n\n\n  agent A {\n\n    state v: int = 0;\n\n\n\n    state u: int = 1;\n\n  }\n}\n"
    expected = "world W {\n  agent A {\n    state v: int = 0;\n\n    state u: int = 1;\n  }\n}\n"
    assert format_funnelscript(source) == expected


def test_empty_source_formats_to_empty() -> None:
    assert format_funnelscript("   \n") == ""
