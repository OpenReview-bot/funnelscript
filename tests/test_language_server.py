"""The language server speaks LSP over stdio: diagnostics, formatting, definition (#43)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

from funnelscript.lsp.protocol import read_message, write_message
from funnelscript.lsp.server import serve

ROOT = Path(__file__).resolve().parents[1]
BROKEN = "world W {\n  agent A {\n    state s: int = 0;\n    rule R on event E { transition s = 1 / 0; }\n  }\n}\n"
VALID = "world W {\n  agent A {\n    state s: int = 0;\n    rule R on event E { transition s = s + 1; }\n  }\n}\n"


def _frame(*messages: dict) -> io.BytesIO:
    stream = io.BytesIO()
    for message in messages:
        write_message(stream, message)
    stream.seek(0)
    return stream


def _run(*messages: dict) -> tuple[int, list[dict]]:
    output = io.BytesIO()
    code = serve(_frame(*messages), output)
    output.seek(0)
    replies = []
    while (reply := read_message(output)) is not None:
        replies.append(reply)
    return code, replies


def _session(uri: str, text: str, *requests: dict) -> tuple[int, list[dict]]:
    return _run(
        {"id": 1, "method": "initialize", "params": {"capabilities": {}}},
        {"method": "initialized", "params": {}},
        {"method": "textDocument/didOpen",
         "params": {"textDocument": {"uri": uri, "languageId": "funnelscript", "version": 1, "text": text}}},
        *requests,
        {"id": 99, "method": "shutdown"},
        {"method": "exit"},
    )


def test_initialize_advertises_capabilities_and_clean_exit(tmp_path: Path) -> None:
    code, replies = _session((tmp_path / "w.fnls").as_uri(), VALID)
    capabilities = replies[0]["result"]["capabilities"]
    assert capabilities["documentFormattingProvider"] is True
    assert capabilities["definitionProvider"] is True
    assert code == 0


def test_open_publishes_a_located_diagnostic(tmp_path: Path) -> None:
    uri = (tmp_path / "w.fnls").as_uri()
    _, replies = _session(uri, BROKEN)
    (published,) = [r for r in replies if r.get("method") == "textDocument/publishDiagnostics"]
    assert published["params"]["uri"] == uri
    (diagnostic,) = published["params"]["diagnostics"]
    assert diagnostic["code"] == "FNL-T213"
    assert diagnostic["range"] == {"start": {"line": 3, "character": 39}, "end": {"line": 3, "character": 44}}
    assert diagnostic["severity"] == 1


def test_change_to_valid_text_clears_diagnostics(tmp_path: Path) -> None:
    uri = (tmp_path / "w.fnls").as_uri()
    change = {"method": "textDocument/didChange",
              "params": {"textDocument": {"uri": uri, "version": 2}, "contentChanges": [{"text": VALID}]}}
    _, replies = _session(uri, BROKEN, change)
    published = [r["params"]["diagnostics"] for r in replies if r.get("method") == "textDocument/publishDiagnostics"]
    assert len(published[0]) == 1
    assert published[1] == []


def test_formatting_returns_one_whole_document_edit(tmp_path: Path) -> None:
    uri = (tmp_path / "w.fnls").as_uri()
    request = {"id": 2, "method": "textDocument/formatting",
               "params": {"textDocument": {"uri": uri}, "options": {"tabSize": 2, "insertSpaces": True}}}
    _, replies = _session(uri, "world W{agent A{state s:int=0;}}", request)
    (edit,) = next(r for r in replies if r.get("id") == 2)["result"]
    assert edit["range"]["start"] == {"line": 0, "character": 0}
    assert edit["newText"] == "world W {\n  agent A {\n    state s: int = 0;\n  }\n}\n"


def test_definition_jumps_to_the_state_declaration(tmp_path: Path) -> None:
    path = tmp_path / "w.fnls"
    request = {"id": 3, "method": "textDocument/definition",
               "params": {"textDocument": {"uri": path.as_uri()}, "position": {"line": 3, "character": 39}}}
    _, replies = _session(path.as_uri(), VALID, request)
    location = next(r for r in replies if r.get("id") == 3)["result"]
    assert location["uri"] == path.resolve().as_uri()
    assert location["range"]["start"] == {"line": 2, "character": 4}


def test_unknown_request_gets_method_not_found(tmp_path: Path) -> None:
    _, replies = _session((tmp_path / "w.fnls").as_uri(), VALID, {"id": 4, "method": "textDocument/hover", "params": {}})
    assert next(r for r in replies if r.get("id") == 4)["error"]["code"] == -32601


def test_malformed_params_get_an_error_instead_of_a_crash(tmp_path: Path) -> None:
    bad = {"id": 5, "method": "textDocument/definition", "params": {"position": {}}}
    code, replies = _session((tmp_path / "w.fnls").as_uri(), VALID, bad)
    assert next(r for r in replies if r.get("id") == 5)["error"]["code"] == -32602
    assert code == 0


def test_exit_without_shutdown_returns_one() -> None:
    assert _run({"method": "exit"})[0] == 1


def test_cli_lsp_subcommand_serves_over_real_stdio(tmp_path: Path) -> None:
    payload = _frame(
        {"id": 1, "method": "initialize", "params": {}},
        {"id": 2, "method": "shutdown"},
        {"method": "exit"},
    ).getvalue()
    result = subprocess.run(
        [sys.executable, "-m", "funnelscript.cli", "lsp"], input=payload, capture_output=True,
        cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src")}, timeout=60, check=False,
    )
    assert result.returncode == 0
    first = read_message(io.BytesIO(result.stdout))
    assert first["result"]["serverInfo"]["name"] == "funnelscript-lsp"
    assert json.loads(json.dumps(first))["id"] == 1
