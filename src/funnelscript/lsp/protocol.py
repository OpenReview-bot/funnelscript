"""JSON-RPC 2.0 message framing for the Language Server Protocol.

Messages are `Content-Length: N` headers, a blank line, then N bytes of UTF-8 JSON.
Only the standard library is used, so the server adds no runtime dependency.
"""

from __future__ import annotations

import json
from typing import Any, BinaryIO

MAX_MESSAGE_BYTES = 16 * 1024 * 1024


class ProtocolError(Exception):
    """The client sent bytes that are not a valid LSP message."""


def read_message(stream: BinaryIO) -> dict[str, Any] | None:
    """Read one message; return None at end of stream."""
    length: int | None = None
    while True:
        line = stream.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        name, _, value = line.decode("ascii", errors="replace").partition(":")
        if name.strip().lower() == "content-length":
            length = int(value.strip())
    if length is None or not 0 <= length <= MAX_MESSAGE_BYTES:
        raise ProtocolError("missing or invalid Content-Length header")
    body = stream.read(length)
    if len(body) != length:
        return None
    message = json.loads(body.decode("utf-8"))
    if not isinstance(message, dict):
        raise ProtocolError("message body must be a JSON object")
    return message


def write_message(stream: BinaryIO, message: dict[str, Any]) -> None:
    body = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False).encode("utf-8")
    stream.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
    stream.flush()
