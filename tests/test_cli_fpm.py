"""Verification suite for FunnelScript CLI 'fpm' command integration."""

from __future__ import annotations

import importlib
import os
import shutil
import sys
from pathlib import Path

import pytest

from funnelscript import cli as fs_cli
from funnelscript.cli import fpm_command

# Executable names the runtime tries, in order: `fnpm` (primary) then the
# deprecated `fpm` alias. Keep this in sync with `funnelscript.cli.FPM_EXECUTABLE_NAMES`;
# a probe that knows only one of the two skips these tests on a machine where the
# package manager is installed under the other name.
_FPM_EXECUTABLE_NAMES = ("fnpm", "fpm")


def _which_package_manager() -> str | None:
    """First of the runtime's executable names that resolves on PATH, or None."""
    for exe_name in _FPM_EXECUTABLE_NAMES:
        found = shutil.which(exe_name)
        if found:
            return found
    return None


def _is_fpm_available() -> bool:
    """Mirror fpm_command discovery: a candidate counts only if it can actually run.

    A sibling ``fpm/src`` directory is not enough. It must import, which also
    requires fpm's own dependencies (click, tomli-w) in this environment.
    """
    if _which_package_manager() is not None:
        return True
    candidate_dirs = [
        Path(__file__).resolve().parents[2] / "fpm",
        Path.cwd().parent / "fpm",
        Path.cwd() / "fpm",
    ]
    for cand in candidate_dirs:
        for exe_name in _FPM_EXECUTABLE_NAMES:
            venv_bin = cand / ".venv" / "bin" / exe_name
            if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
                return True
    saved_path = list(sys.path)
    saved_modules = {
        k: v for k, v in sys.modules.items() if k == "fpm" or k.startswith("fpm.")
    }
    try:
        for cand in candidate_dirs:
            if (cand / "src").is_dir():
                sys.path.insert(0, str(cand / "src"))
        importlib.import_module("fpm.cli")
        return True
    except ImportError:
        return False
    finally:
        sys.path[:] = saved_path
        for k in [k for k in sys.modules if k == "fpm" or k.startswith("fpm.")]:
            del sys.modules[k]
        sys.modules.update(saved_modules)


def test_probe_finds_the_primary_executable_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A machine with only `fnpm` installed must not make these tests skip."""
    monkeypatch.setattr(
        shutil, "which", lambda name: "/bin/fnpm" if name == "fnpm" else None
    )
    assert _which_package_manager() == "/bin/fnpm"


def test_probe_prefers_the_primary_name_over_the_legacy_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: f"/bin/{name}" if name in _FPM_EXECUTABLE_NAMES else None,
    )
    assert _which_package_manager() == "/bin/fnpm"


def test_probe_names_match_runtime_discovery() -> None:
    """The probe's name list must equal the runtime's, so neither can drift alone."""
    runtime_names = getattr(fs_cli, "FPM_EXECUTABLE_NAMES", None)
    if runtime_names is None:
        pytest.skip("runtime name tuple arrives with the discovery change")
    assert tuple(runtime_names) == _FPM_EXECUTABLE_NAMES


def test_cli_fpm_command_help(capsys):
    code = fpm_command(["--help"])
    if not _is_fpm_available():
        assert code == 1
        assert (
            "fpm (Funnel Package Manager) executable not found"
            in capsys.readouterr().out
        )
    else:
        assert code == 0


def test_cli_fpm_command_init_scaffold(tmp_path: Path, capsys):
    target_dir = tmp_path / "test_pkg"
    code = fpm_command(["init", "myorg/custom_strategy", "--dir", str(target_dir)])
    if not _is_fpm_available():
        assert code == 1
        assert (
            "fpm (Funnel Package Manager) executable not found"
            in capsys.readouterr().out
        )
    else:
        assert code == 0
        assert (target_dir / "fpm.toml").is_file()
        assert (target_dir / "index.fnls").is_file()
        assert (target_dir / "README.md").is_file()
        assert (target_dir / ".gitignore").is_file()

        manifest_content = (target_dir / "fpm.toml").read_text(encoding="utf-8")
        assert 'name = "myorg/custom_strategy"' in manifest_content


def test_cli_fpm_command_verify_on_invalid_pkg(tmp_path: Path):
    # Empty dir without fpm.toml
    bad_dir = tmp_path / "empty_pkg"
    bad_dir.mkdir()
    code = fpm_command(["verify"])
    # Should exit non-zero since no fpm.toml/fpm.lock
    assert code != 0
