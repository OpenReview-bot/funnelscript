"""Tests for FunnelScript Studio unified static + API server."""

import json
from http.server import HTTPServer
from pathlib import Path
import threading
import urllib.error
import urllib.request

from funnelscript.runtime.studio_server import FunnelScriptStudioHandler


def test_studio_server_serves_static_and_blocks_traversal(tmp_path: Path):
    (tmp_path / "index.html").write_text("<html><body>FunnelScript Studio</body></html>", encoding="utf-8")
    (tmp_path / "app.js").write_text("console.log('ok');", encoding="utf-8")

    class _TestHandler(FunnelScriptStudioHandler):
        pass

    _TestHandler.static_dir = tmp_path
    server = HTTPServer(("127.0.0.1", 0), _TestHandler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            assert "FunnelScript Studio" in resp.read().decode("utf-8")

        with urllib.request.urlopen(f"{base}/api/health") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["studio"] is True

        req = urllib.request.Request(f"{base}/../pyproject.toml")
        try:
            urllib.request.urlopen(req)
            raise AssertionError("Expected HTTPError 403 for path traversal")
        except urllib.error.HTTPError as err:
            assert err.code == 403
    finally:
        server.shutdown()
