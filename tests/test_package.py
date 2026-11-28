"""Smoke tests for the package scaffold.

These run in CI on CPU with only the core + dev dependencies installed.
"""

import importlib
import subprocess
import sys

import drivevla

HEAVY_MODULES = ("torch", "transformers", "peft", "carla", "cv2")


def test_version_is_set() -> None:
    assert isinstance(drivevla.__version__, str) and drivevla.__version__


def test_all_subpackages_import() -> None:
    for name in drivevla.SUBPACKAGES:
        importlib.import_module(f"drivevla.{name}")


def test_import_does_not_pull_heavy_dependencies() -> None:
    """Importing drivevla (and every subpackage) must not import heavy deps.

    Run in a fresh interpreter so other tests cannot pollute sys.modules.
    """
    code = (
        "import sys, importlib, drivevla\n"
        "for n in drivevla.SUBPACKAGES: importlib.import_module('drivevla.' + n)\n"
        f"bad = [m for m in {HEAVY_MODULES!r} if m in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"heavy modules imported at package import: {out.stdout}"
