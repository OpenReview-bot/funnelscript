"""Diagnostic codes for World type errors, one per failure class (issue #37).

Raise sites that pass an explicit code keep it. A WorldTypeError raised with the
default code is classified here by its message, so every class of failure has a
stable, searchable code and a hint that fits it. The full list is documented in
docs/DIAGNOSTICS.md.
"""

from __future__ import annotations

import re

GENERIC_CODE = "FNL-T201"
GENERIC_HINT = "Verify declaration names, field references, and primitive types."

# (code, pattern matched against the start of the message, hint). First match wins.
_CLASSES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("FNL-T210", re.compile(r"Duplicate "), "Rename or remove one of the two declarations."),
    ("FNL-T211", re.compile(r"Unknown "), "Check the spelling, or declare the name before using it."),
    (
        "FNL-T212",
        re.compile(r"\w+\(\) expects|Unexpected event arguments|Missing event arguments"),
        "Pass exactly the arguments the function or event declares.",
    ),
    ("FNL-T213", re.compile(r"Division by literal zero"), "Divide by a non-zero value or guard the rule."),
    (
        "FNL-T214",
        re.compile(
            r"Non-finite|Integer .*outside the signed 64-bit range|Integer in guard|"
            r"Event emission delay must be finite|Bernoulli probability|Uniform |"
            r"Normal standard deviation|Distribution arguments must be finite"
        ),
        "Use a finite value inside the allowed range.",
    ),
    (
        "FNL-T215",
        re.compile(r"Sampling is only permitted|Arithmetic expression depth limit"),
        "Move the expression to a position where the language allows it.",
    ),
)


def classify_world_error(message: str) -> tuple[str, str]:
    """Return (code, hint) for a WorldTypeError message raised with the default code."""
    for code, pattern, hint in _CLASSES:
        if pattern.match(message):
            return code, hint
    return GENERIC_CODE, GENERIC_HINT
