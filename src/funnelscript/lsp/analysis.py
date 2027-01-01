"""Compile an in-memory document and turn the results into LSP data."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from funnelscript.compiler.diagnostics import DimensionalTypeError, TraitConformanceError
from funnelscript.compiler.linter import WorldLinter
from funnelscript.compiler.report import Diagnostic, diagnostics_from_exception
from funnelscript.compiler.world_ast import WorldAST, WorldTypeError
from funnelscript.parser import Parser, ParserError
from funnelscript.tokens import Lexer, LexerError, SourceSpan

_FAILURES = (
    LexerError, ParserError, ValidationError, json.JSONDecodeError,
    WorldTypeError, TraitConformanceError, DimensionalTypeError,
)
_SEVERITY = {"error": 1, "warning": 2, "note": 3}
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def compile_source(text: str, path: Path) -> tuple[WorldAST | None, list[Diagnostic]]:
    """Parse and type check `text` as if it were saved at `path`."""
    try:
        tokens = Lexer(text, file=str(path)).tokenize()
        parser = Parser(tokens)
        first = tokens[0]
        if first.type.name == "IDENTIFIER" and first.value == "world":
            ast = parser.parse_world(source_path=path, ancestors=(path.resolve(),))
            WorldLinter(ast).check()
            return ast, []
        parser.parse_strategy()
        return None, []
    except _FAILURES as error:
        return None, diagnostics_from_exception(error, path)


def to_lsp_diagnostic(diagnostic: Diagnostic) -> dict[str, Any]:
    line = max((diagnostic.line or 1) - 1, 0)
    start = max((diagnostic.column or 1) - 1, 0)
    end_line = max((diagnostic.end_line or diagnostic.line or 1) - 1, line)
    end = diagnostic.end_column - 1 if diagnostic.end_column else start + 1
    message = diagnostic.message + (f"\n{diagnostic.hint}" if diagnostic.hint else "")
    return {
        "range": {"start": {"line": line, "character": start}, "end": {"line": end_line, "character": end}},
        "severity": _SEVERITY.get(diagnostic.severity, 1),
        "code": diagnostic.code,
        "source": "funnelscript",
        "message": message,
    }


def word_at(text: str, line: int, character: int) -> str | None:
    lines = text.splitlines()
    if not 0 <= line < len(lines):
        return None
    for match in _WORD.finditer(lines[line]):
        if match.start() <= character <= match.end():
            return match.group(0)
    return None


def declaration_spans(ast: WorldAST) -> dict[str, SourceSpan]:
    """Map every declared name (declaration, state, event, rule) to its span; first wins."""
    spans: dict[str, SourceSpan] = {}
    for declaration in ast.declarations:
        if declaration.span is not None:
            spans.setdefault(declaration.name, declaration.span)
        for member in (*getattr(declaration, "states", ()), *getattr(declaration, "events", ()),
                       *getattr(declaration, "rules", ())):
            if member.span is not None:
                spans.setdefault(member.name, member.span)
    return spans


def span_to_location(span: SourceSpan) -> dict[str, Any]:
    return {
        "uri": Path(span.file).resolve().as_uri(),
        "range": {
            "start": {"line": span.start_line - 1, "character": span.start_col - 1},
            "end": {"line": span.end_line - 1, "character": span.end_col - 1},
        },
    }
