"""The `int` primitive is a signed 64-bit integer (issue #42).

The bounds match NumPy's int64, JSON Schema's int64 format and the integer width of
most data warehouses. Python integers are unbounded, so every boundary where an int
enters a World (literals, event payloads, arithmetic and built-in call results) checks
the range explicitly.
"""

from __future__ import annotations

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


def is_out_of_int64(value: object) -> bool:
    """True for a Python int (not bool) outside the signed 64-bit range."""
    return type(value) is int and not INT64_MIN <= value <= INT64_MAX
