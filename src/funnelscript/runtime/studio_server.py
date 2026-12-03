"""FunnelScript Studio Static + API Server.

Serves the compiled FunnelScript Studio frontend alongside the canonical Python
REST API on a single origin (`http://127.0.0.1:8000`) for zero-setup local usage.
"""

from __future__ import annotations

import mimetypes
from http.server import HTTPServer
from pathlib import Path
from urllib.parse import unquote

from funnelscript.runtime.server import CAPABILITIES, FunnelScriptAPIHandler, _package_version


class FunnelScriptStudioHandler(FunnelScriptAPIHandler):
    """Serves FunnelScript REST API endpoints and static Studio frontend assets."""

    static_dir: Path | None = None

    def _serve_static(self, req_path: str) -> bool:
        if self.static_dir is None:
            return False
        root = self.static_dir.resolve()
        clean = unquote(req_path.split("?", 1)[0]).lstrip("/") or "index.html"
        target = (root / clean).resolve()
        if not target.is_relative_to(root):
            self._send_json(403, {"error": "Forbidden"})
            return True
        if not target.is_file():
            fallback = root / "index.html"
            if clean != "index.html" and "." not in Path(clean).name and fallback.is_file():
                target = fallback
            else:
                return False
        mime_type, _ = mimetypes.guess_type(str(target))
        self._set_cors_headers(200, content_type=mime_type or "application/octet-stream")
        self.wfile.write(target.read_bytes())
        return True

    def do_GET(self) -> None:
        if self.path in ("/health", "/api/health"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "runtime": "FunnelScript Python Core",
                    "version": _package_version(),
                    "capabilities": CAPABILITIES,
                    "studio": self.static_dir is not None,
                },
            )
            return
        if self._serve_static(self.path):
            return
        self._send_json(404, {"error": "Not Found"})


def start_studio_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    static_dir: Path | None = None,
) -> None:
    """Runs the unified FunnelScript Studio + Runtime API HTTP server."""
    class _ConfiguredStudioHandler(FunnelScriptStudioHandler):
        pass

    _ConfiguredStudioHandler.static_dir = static_dir
    server = HTTPServer((host, port), _ConfiguredStudioHandler)
    print(f"FunnelScript Studio serving on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Studio server...")
        server.server_close()
