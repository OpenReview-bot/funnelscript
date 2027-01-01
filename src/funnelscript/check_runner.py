"""The `funnelscript check` pipeline for one or more files, in text or JSON (issue #37).

`collect` runs parse, type check and lints for a single file and returns every
finding as a `Diagnostic`. `check_files` renders the results: plain text that never
wraps, or one JSON document for editors and CI.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

from pydantic import ValidationError

from funnelscript.compiler.diagnostics import (
    DimensionalTypeError,
    TraitConformanceError,
)
from funnelscript.compiler.linter import FunnelLinter, LintSeverity, WorldLinter
from funnelscript.compiler.report import (
    Diagnostic,
    diagnostics_from_exception,
    from_span,
    render_json,
    render_text,
)
from funnelscript.compiler.world_ast import WorldAST, WorldTypeError
from funnelscript.compiler.world_lint import WorldLinter as WorldHygieneLinter
from funnelscript.parser import Parser, ParserError
from funnelscript.tokens import LexerError

EXIT_OK, EXIT_ERRORS, EXIT_IO = 0, 1, 2
_COMPILE_ERRORS = (LexerError, ParserError, ValidationError, json.JSONDecodeError, WorldTypeError)
_LINT_ERRORS = (TraitConformanceError, DimensionalTypeError, WorldTypeError)


@dataclass
class CheckResult:
    path: str
    exit_code: int = EXIT_OK
    diagnostics: list[Diagnostic] = field(default_factory=list)
    summary: str = ""


def _strategy_findings(path: str, ast) -> CheckResult:
    linter = FunnelLinter(ast)
    result = CheckResult(path)
    for finding in linter.lint():
        severity = "error" if finding.severity == LintSeverity.ERROR else (
            "warning" if finding.severity == LintSeverity.WARNING else "note"
        )
        result.diagnostics.append(Diagnostic(
            path, finding.code, f"{finding.path}: {finding.message}", severity=severity,
            hint=finding.remediation,
        ))
    if linter.has_errors:
        result.exit_code = EXIT_ERRORS
    budget = ast.entities.budgets
    result.summary = (
        f"strategy {ast.strategy_name}: {len(ast.entities.audiences)} audiences, "
        f"{len(ast.entities.touchpoints)} touchpoints, budget {budget.total_budget:,.2f}"
    )
    return result


def _world_findings(path: str, ast: WorldAST) -> CheckResult:
    result = CheckResult(path)
    for finding in WorldHygieneLinter(ast).lint():
        message = f"{finding.subject}: {finding.message}"
        located = from_span(path, finding.code, message, finding.span, finding.hint)
        result.diagnostics.append(replace(located, severity=finding.severity))
    try:
        WorldLinter(ast).check()
    except _LINT_ERRORS as exc:
        result.diagnostics.extend(diagnostics_from_exception(exc, path))
        result.exit_code = EXIT_ERRORS
        return result
    entities = sum(item.kind == "entity" for item in ast.declarations)
    agents = sum(item.kind == "agent" for item in ast.declarations)
    result.summary = f"world {ast.name}: {entities} entities, {agents} agents"
    return result


def collect(file_path: str) -> CheckResult:
    """Check one file and return its exit code and diagnostics."""
    path = Path(file_path)
    if path.suffix == ".fnl":
        message = (f"FunnelScript source files have migrated from .fnl to .fnls; "
                   f"rename '{file_path}' to '{path.with_suffix('.fnls')}'")
        return CheckResult(file_path, EXIT_ERRORS, [Diagnostic(file_path, "FNL-E104", message)])
    if not path.exists():
        return CheckResult(file_path, EXIT_IO, [Diagnostic(file_path, "FNL-E105", "file not found")])
    try:
        ast = Parser.from_file(str(path))
    except _COMPILE_ERRORS as exc:
        return CheckResult(file_path, EXIT_ERRORS, diagnostics_from_exception(exc, file_path))
    except (OSError, UnicodeError) as exc:
        return CheckResult(file_path, EXIT_IO, [Diagnostic(file_path, "FNL-E105", f"input I/O error: {exc}")])
    if isinstance(ast, WorldAST):
        return _world_findings(file_path, ast)
    return _strategy_findings(file_path, ast)


def check_files(paths: list[str], output_format: str = "text", quiet: bool = False) -> int:
    """Check every path; the exit code is the worst of the individual results."""
    results = [collect(path) for path in paths]
    if output_format == "json":
        print(render_json([d for r in results for d in r.diagnostics], len(results)))
    elif not quiet:
        _print_text(results)
    return max((result.exit_code for result in results), default=EXIT_OK)


def _print_text(results: list[CheckResult]) -> None:
    for result in results:
        for diagnostic in result.diagnostics:
            stream = sys.stderr if result.exit_code == EXIT_IO else sys.stdout
            print(render_text(diagnostic) + "\n", file=stream)
        if result.exit_code == EXIT_OK:
            warnings = sum(d.severity == "warning" for d in result.diagnostics)
            suffix = f" with {warnings} warning(s)" if warnings else ""
            print(f"ok: {result.path}: {result.summary}{suffix}")
    failed = sum(result.exit_code != EXIT_OK for result in results)
    if len(results) > 1:
        print(f"\nchecked {len(results)} files, {failed} failed")
