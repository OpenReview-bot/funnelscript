"""FunnelScript Local Telemetry and Execution API Server.

Provides a lightweight local HTTP bridge connecting visual clients (e.g. FunnelScript Studio)
directly to the canonical Python simulation engine, World runtime, OR solver, and calibrator.
Enforces the Single Source of Truth architecture: zero duplicate simulation math in JS/TS.
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from funnelscript.compiler.diagnostics import DimensionalTypeError, TraitConformanceError
from funnelscript.compiler.linter import FunnelLinter, WorldLinter
from funnelscript.compiler.world_ast import WorldAST, WorldTypeError
from funnelscript.compiler.world_lint import WorldLinter as WorldHygieneLinter
from funnelscript.core import Event
from funnelscript.models import StrategyAST
from funnelscript.parser import Parser, ParserError
from funnelscript.runtime.engine import SimulationEngine
from funnelscript.runtime.world_executor import WorldExecutor
from funnelscript.solver.errors import SolverDomainError
from funnelscript.solver.service import FunnelScriptSolverService
from funnelscript.solver.types import SolverInput
from funnelscript.stdlib.marketing.backtest import EmpiricalBacktester
from funnelscript.stdlib.marketing.calibration import CampaignCalibrator
from funnelscript.stdlib.marketing.ingestion import IngestionError, MarketingDataIngestor
from funnelscript.tokens import Lexer, LexerError, TokenType

logger = logging.getLogger("funnelscript.server")

MAX_REQUEST_BYTES = 10 * 1024 * 1024
CAPABILITIES = ["check", "simulate", "run-world", "solve", "calibrate", "backtest"]


def _package_version() -> str:
    try:
        return version("funnelscript")
    except PackageNotFoundError:
        return "0.0.0"


def _parse_source(source: str) -> StrategyAST | WorldAST:
    """Parse FunnelScript DSL source text into StrategyAST or WorldAST."""
    tokens = Lexer(source, file="<api>").tokenize()
    parser = Parser(tokens)
    if tokens and tokens[0].type == TokenType.IDENTIFIER and tokens[0].value == "world":
        return parser.parse_world()
    return parser.parse_strategy()


def _format_dist(dist: Any) -> dict[str, float]:
    return {
        "mean": round(dist.mean, 2),
        "median": round(dist.median, 2),
        "p10": round(dist.p10, 2),
        "p90": round(dist.p90, 2),
    }


def _handle_check(raw_json: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    if "source" in raw_json:
        source = raw_json["source"]
        if not isinstance(source, str):
            return 400, {"valid": False, "error": "'source' must be a string"}
        try:
            ast = _parse_source(source)
            if isinstance(ast, WorldAST):
                warnings = [
                    {"code": f.code, "message": f.message, "severity": "warning"}
                    for f in WorldHygieneLinter(ast).lint()
                ]
                WorldLinter(ast).check()
                return 200, {
                    "valid": True,
                    "kind": "world",
                    "world": ast.name,
                    "warnings": warnings,
                    "findings": [],
                }
            findings = FunnelLinter(ast).lint()
            return 200, {
                "valid": len(findings) == 0,
                "kind": "strategy",
                "findings": [
                    {"rule": f.rule_id, "message": f.message, "severity": f.severity.value}
                    for f in findings
                ],
            }
        except (LexerError, ParserError, WorldTypeError, TraitConformanceError, DimensionalTypeError, ValidationError) as exc:
            return 200, {
                "valid": False,
                "error": str(exc),
                "code": getattr(exc, "code", None),
            }

    try:
        ast = StrategyAST.model_validate(raw_json)
    except ValidationError as exc:
        return 400, {"valid": False, "error": str(exc)}
    findings = FunnelLinter(ast).lint()
    return 200, {
        "valid": len(findings) == 0,
        "kind": "strategy",
        "findings": [
            {"rule": f.rule_id, "message": f.message, "severity": f.severity.value}
            for f in findings
        ],
    }


def _handle_simulate(raw_json: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    try:
        if "source" in raw_json:
            ast = _parse_source(str(raw_json["source"]))
            if not isinstance(ast, StrategyAST):
                return 400, {"error": "/api/simulate requires a Strategy AST; use /api/run-world for World declarations"}
        else:
            ast = StrategyAST.model_validate(raw_json)
    except (LexerError, ParserError, ValidationError) as exc:
        return 400, {"error": f"Invalid StrategyAST payload: {exc}"}

    trials = int(raw_json.get("trials_count", 50))
    seed = int(raw_json.get("seed", 12345))
    report = SimulationEngine(ast).run(num_trials=trials, seed=seed)

    daily_trajectories = []
    if report.raw_trials and report.raw_trials[0].daily_snapshots:
        for snapshot in report.raw_trials[0].daily_snapshots:
            daily_trajectories.append({
                "day": snapshot.day,
                "spend": round(snapshot.spend, 2),
                "revenue": round(snapshot.gross_revenue, 2),
                "liquid_cash": round(snapshot.liquid_cash, 2),
            })

    return 200, {
        "strategy_name": report.strategy_name,
        "trials_count": report.trials_count,
        "timeframe_days": report.timeframe_days,
        "roas": _format_dist(report.roas),
        "cac": _format_dist(report.cac),
        "spend": _format_dist(report.spend),
        "revenue": _format_dist(report.revenue),
        "probability_of_profit": round(report.probability_of_profit, 4),
        "cash_ruin_probability": round(report.cash_ruin_probability, 4),
        "worst_case_drawdown": round(report.worst_case_drawdown, 2),
        "var_95": round(report.var_95, 2),
        "cvar_95": round(report.cvar_95, 2),
        "daily_trajectories": daily_trajectories,
    }


def _handle_run_world(raw_json: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    source = raw_json.get("source")
    if not isinstance(source, str) or not source.strip():
        return 400, {"error": "Missing required 'source' (.fnls world source string)"}

    raw_events = raw_json.get("events", [])
    if not isinstance(raw_events, list):
        return 400, {"error": "'events' must be a JSON array"}

    seed = int(raw_json.get("seed", 0))
    max_events = int(raw_json.get("max_events", 100_000))

    try:
        ast = _parse_source(source)
        if not isinstance(ast, WorldAST):
            return 400, {"error": "/api/run-world requires a 'world' declaration"}
        WorldLinter(ast).check()
        events = [
            Event(
                name=str(item["name"]),
                time=float(item.get("time", 0.0)),
                payload=dict(item.get("payload", {})),
            )
            for item in raw_events
        ]
        result = WorldExecutor(ast).run(events, seed=seed, max_events=max_events)
    except (
        KeyError,
        TypeError,
        ValueError,
        LexerError,
        ParserError,
        WorldTypeError,
        TraitConformanceError,
        DimensionalTypeError,
        RuntimeError,
        RecursionError,
    ) as exc:
        return 400, {"error": str(exc), "code": getattr(exc, "code", None)}

    return 200, {
        "world": ast.name,
        "state": result.state,
        "processed_events": len(result.processed),
        "pending_events": len(result.pending),
    }


def _handle_solve(raw_json: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    try:
        solver_input = SolverInput.model_validate(raw_json)
    except ValidationError as exc:
        return 400, {"error": f"Invalid SolverInput payload: {exc}"}

    try:
        result = FunnelScriptSolverService().solve(solver_input)
    except SolverDomainError as exc:
        return 422, {"error": exc.message, "code": exc.code, "remediation": exc.remediation}

    return 200, {
        "status": result.status,
        "artifact_checksum": result.artifact_checksum,
        "optimal_allocations": result.optimal_allocations,
        "expected_revenue": result.expected_revenue,
        "expected_net_profit": result.expected_net_profit,
        "expected_blended_cac": result.expected_blended_cac,
        "shadow_prices": result.shadow_prices,
        "next_actions": [a.value for a in result.next_actions],
    }


def _write_temp_csv(csv_text: str) -> Path:
    with tempfile.NamedTemporaryFile("w", suffix=".csv", encoding="utf-8", delete=False) as tmp:
        tmp.write(csv_text)
        return Path(tmp.name)


def _load_records_from_csv(csv_text: str):
    tmp_path = _write_temp_csv(csv_text)
    try:
        return MarketingDataIngestor.load_campaign_csv(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _handle_calibrate(raw_json: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    csv_text = raw_json.get("csv")
    if not isinstance(csv_text, str) or not csv_text.strip():
        return 400, {"error": "Missing required 'csv' string payload"}

    try:
        records = _load_records_from_csv(csv_text)
        calibrated = CampaignCalibrator.calibrate(
            records,
            campaign_name=str(raw_json.get("campaign_name", "CalibratedWorld")),
        )
    except (IngestionError, ValueError) as exc:
        return 400, {"error": f"Calibration failed: {exc}"}

    return 200, {
        "campaign_name": calibrated.campaign_name,
        "observation_days": calibrated.observation_days,
        "dataset_fingerprint": calibrated.dataset_fingerprint,
        "blended_cac": round(calibrated.blended_cac, 2),
        "average_order_value": round(calibrated.average_order_value, 2),
        "settlement_delay_days": calibrated.settlement_delay_days,
        "gateway_fee_rate": round(calibrated.gateway_fee_rate, 4),
        "channels": [
            {
                "channel_id": ch.channel_id,
                "v_max": round(ch.v_max, 2),
                "k_sat": round(ch.k_sat, 2),
                "alpha": round(ch.alpha, 4),
                "r_squared": round(ch.r_squared, 4),
                "empirical_cac": round(ch.empirical_cac, 2),
                "min_spend": round(ch.min_observed_spend, 2),
                "max_spend": round(ch.max_observed_spend, 2),
            }
            for ch in calibrated.channels
        ],
        "fnls_source": calibrated.generate_fnls_source(),
    }


def _handle_backtest(raw_json: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    csv_text = raw_json.get("csv")
    if not isinstance(csv_text, str) or not csv_text.strip():
        return 400, {"error": "Missing required 'csv' string payload"}

    try:
        records = _load_records_from_csv(csv_text)
        report = EmpiricalBacktester.run_backtest(
            records,
            split_ratio=float(raw_json.get("split_ratio", 0.5)),
            initial_cash=float(raw_json.get("initial_cash", 10000.0)),
        )
    except (IngestionError, ValueError) as exc:
        return 400, {"error": f"Backtest failed: {exc}"}

    return 200, {
        "campaign_name": report.campaign_name,
        "total_days": report.total_days,
        "calibration_days": report.calibration_days,
        "holdout_days": report.holdout_days,
        "holdout_total_spend": round(report.holdout_total_spend, 2),
        "metrics": {
            "revenue": {
                "ground_truth_mean": round(report.revenue_comparison.ground_truth_mean, 2),
                "funnelscript_mape": round(report.revenue_comparison.funnelscript_mape, 2),
                "spreadsheet_mape": round(report.revenue_comparison.spreadsheet_mape, 2),
                "superiority_ratio": round(report.revenue_comparison.superiority_ratio, 2),
            },
            "conversions": {
                "ground_truth_mean": round(report.conversions_comparison.ground_truth_mean, 2),
                "funnelscript_mape": round(report.conversions_comparison.funnelscript_mape, 2),
                "spreadsheet_mape": round(report.conversions_comparison.spreadsheet_mape, 2),
                "superiority_ratio": round(report.conversions_comparison.superiority_ratio, 2),
            },
        },
    }


_POST_ROUTES: dict[str, Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]] = {
    "/api/check": _handle_check,
    "/api/simulate": _handle_simulate,
    "/api/run-world": _handle_run_world,
    "/api/solve": _handle_solve,
    "/api/calibrate": _handle_calibrate,
    "/api/backtest": _handle_backtest,
}


class FunnelScriptAPIHandler(BaseHTTPRequestHandler):
    """Handles REST API requests from the FunnelScript visual web studio."""

    def _set_cors_headers(self, status: int = 200, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._set_cors_headers(status)
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_OPTIONS(self) -> None:
        self._set_cors_headers(204)

    def do_GET(self) -> None:
        if self.path in ("/health", "/api/health"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "runtime": "FunnelScript Python Core",
                    "version": _package_version(),
                    "capabilities": CAPABILITIES,
                },
            )
        else:
            self._send_json(404, {"error": "Not Found"})

    def do_POST(self) -> None:
        handler = _POST_ROUTES.get(self.path)
        if handler is None:
            self._send_json(404, {"error": "Endpoint not found"})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length > MAX_REQUEST_BYTES:
            self._send_json(413, {"error": "Payload too large"})
            return

        body_bytes = self.rfile.read(content_length)
        try:
            raw_json = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"Malformed JSON body: {exc}"})
            return

        if not isinstance(raw_json, dict):
            self._send_json(400, {"error": "Request body must be a JSON object"})
            return

        status, payload = handler(raw_json)
        self._send_json(status, payload)


def start_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Runs the FunnelScript HTTP runtime API server."""
    server = HTTPServer((host, port), FunnelScriptAPIHandler)
    print(f"FunnelScript Runtime API serving on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()
