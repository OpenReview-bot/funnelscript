"""Stdio Language Server for FunnelScript: diagnostics, formatting and go-to-definition.

Documents use full-text sync. Every open or change re-checks the buffer and publishes
diagnostics; formatting returns one whole-document edit from the canonical formatter;
definition resolves the identifier under the cursor to its declaration, including
declarations imported from other files.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import unquote, urlparse

from funnelscript.formatter import format_funnelscript
from funnelscript.lsp.analysis import (
    compile_source,
    declaration_spans,
    span_to_location,
    to_lsp_diagnostic,
    word_at,
)
from funnelscript.lsp.protocol import ProtocolError, read_message, write_message
from funnelscript.tokens import LexerError

SERVER_INFO = {"name": "funnelscript-lsp"}
CAPABILITIES = {
    "textDocumentSync": {"openClose": True, "change": 1, "save": {"includeText": True}},
    "documentFormattingProvider": True,
    "definitionProvider": True,
}
METHOD_NOT_FOUND = -32601
INVALID_REQUEST = -32600
INVALID_PARAMS = -32602


def uri_to_path(uri: str) -> Path:
    parsed = urlparse(uri)
    return Path(unquote(parsed.path))


class LanguageServer:
    def __init__(self, output: BinaryIO) -> None:
        self.output = output
        self.documents: dict[str, str] = {}
        self.shutdown_requested = False

    def handle(self, message: dict[str, Any]) -> bool:
        """Process one message; return False when the client asked the server to exit."""
        method = message.get("method")
        if method == "exit":
            return False
        handler = getattr(self, "on_" + str(method).replace("/", "_").replace("$", "dollar"), None)
        request_id = message.get("id")
        if handler is None:
            if "id" in message:
                self._error(request_id, METHOD_NOT_FOUND, f"unsupported method {method}")
            return True
        try:
            result = handler(message.get("params") or {})
        except (KeyError, TypeError, AttributeError) as error:
            if "id" in message:
                self._error(request_id, INVALID_PARAMS, f"invalid params for {method}: {error!r}")
            return True
        if "id" in message:
            self._respond(request_id, result)
        return True

    def on_initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"capabilities": CAPABILITIES, "serverInfo": SERVER_INFO}

    def on_initialized(self, params: dict[str, Any]) -> None:
        return None

    def on_shutdown(self, params: dict[str, Any]) -> None:
        self.shutdown_requested = True
        return None

    def on_textDocument_didOpen(self, params: dict[str, Any]) -> None:
        document = params["textDocument"]
        self._update(document["uri"], document["text"])

    def on_textDocument_didChange(self, params: dict[str, Any]) -> None:
        self._update(params["textDocument"]["uri"], params["contentChanges"][-1]["text"])

    def on_textDocument_didSave(self, params: dict[str, Any]) -> None:
        uri = params["textDocument"]["uri"]
        self._update(uri, params.get("text", self.documents.get(uri, "")))

    def on_textDocument_didClose(self, params: dict[str, Any]) -> None:
        uri = params["textDocument"]["uri"]
        self.documents.pop(uri, None)
        self._notify("textDocument/publishDiagnostics", {"uri": uri, "diagnostics": []})

    def on_textDocument_formatting(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        text = self.documents.get(params["textDocument"]["uri"], "")
        try:
            formatted = format_funnelscript(text)
        except LexerError:
            return []
        if formatted == text:
            return []
        end_line = text.count("\n") + 1
        whole = {"start": {"line": 0, "character": 0}, "end": {"line": end_line, "character": 0}}
        return [{"range": whole, "newText": formatted}]

    def on_textDocument_definition(self, params: dict[str, Any]) -> dict[str, Any] | None:
        uri = params["textDocument"]["uri"]
        text = self.documents.get(uri, "")
        position = params["position"]
        word = word_at(text, position["line"], position["character"])
        ast, _ = compile_source(text, uri_to_path(uri))
        if word is None or ast is None:
            return None
        span = declaration_spans(ast).get(word)
        return span_to_location(span) if span is not None else None

    def _update(self, uri: str, text: str) -> None:
        self.documents[uri] = text
        _, diagnostics = compile_source(text, uri_to_path(uri))
        self._notify("textDocument/publishDiagnostics", {
            "uri": uri, "diagnostics": [to_lsp_diagnostic(item) for item in diagnostics],
        })

    def _respond(self, request_id: Any, result: Any) -> None:
        write_message(self.output, {"id": request_id, "result": result})

    def _error(self, request_id: Any, code: int, message: str) -> None:
        write_message(self.output, {"id": request_id, "error": {"code": code, "message": message}})

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        write_message(self.output, {"method": method, "params": params})


def serve(input_stream: BinaryIO | None = None, output_stream: BinaryIO | None = None) -> int:
    """Run until `exit`; the exit code is 0 only if `shutdown` came first, per the LSP spec."""
    reader = input_stream or sys.stdin.buffer
    server = LanguageServer(output_stream or sys.stdout.buffer)
    while True:
        try:
            message = read_message(reader)
        except (ProtocolError, ValueError) as error:
            server._error(None, INVALID_REQUEST, str(error))
            continue
        if message is None or not server.handle(message):
            return 0 if server.shutdown_requested else 1
