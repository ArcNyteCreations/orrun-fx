# SPDX-License-Identifier: GPL-3.0-or-later
"""Sculpt runs on the compiled core only (docs/NATIVE_CORE.md "Compiled only"): without the orrunfx_core wheel
these tests skip; the Compiled core CI job builds it and runs them (ORRUNFX_REQUIRE_NATIVE=1 turns a missing build
into a failure there)."""

import os
from pathlib import Path

import pytest

from orrunfx.core import native

HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    if native.has("SculptStroke"):
        return
    if os.environ.get("ORRUNFX_REQUIRE_NATIVE") == "1":
        raise pytest.UsageError("ORRUNFX_REQUIRE_NATIVE=1 but the compiled core (with SculptStroke) did not import")
    skip = pytest.mark.skip(reason="Sculpt needs the compiled core (the Compiled core CI job runs these)")
    for it in items:
        if HERE in Path(str(it.fspath)).resolve().parents:
            it.add_marker(skip)
