# SPDX-License-Identifier: GPL-3.0-or-later
"""packaging/release/notices.py: the licence audit and THIRD_PARTY_NOTICES.txt (docs/LICENSING.md)."""

import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_notices", ROOT / "packaging" / "release" / "notices.py")
notices = importlib.util.module_from_spec(spec)
sys.modules["release_notices"] = notices  # dataclasses look their module up
spec.loader.exec_module(notices)

POL = notices.load_policy()
ALLOWED = set(POL["allowed"])


@pytest.mark.parametrize("expr, ok", [
    ("MIT", True),
    ("MIT OR Apache-2.0", True),
    ("(MIT OR Apache-2.0) AND Unicode-3.0", True),
    ("BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0", True),
    ("Apache-2.0 WITH LLVM-exception", True),
    ("GPL-2.0+", True),  # old style, = GPL-2.0-or-later
    ("LicenseRef-Proprietary OR MIT", True),  # we may take the free choice
    ("MIT AND LicenseRef-Proprietary", False),
    ("CC-BY-NC-4.0", False),
    ("SSPL-1.0", False),
    ("GPL-2.0-only", False),  # not compatible with GPLv3
    ("MIT AND", False),
    ("(MIT", False),
    ("", False),
])
def test_spdx_expressions(expr, ok):
    assert notices.spdx_ok(expr, ALLOWED) is ok


def test_a_licence_that_is_not_free_needs_its_note_and_nothing_else_passes_by_it():
    it = notices.Item("python", "x", "1", "Apache-2.0 AND LicenseRef-Some-EULA")
    assert notices.verdict(it, POL) == "bad"
    assert notices.verdict(it, {**POL, "accepted_with_note": ["LicenseRef-Some-EULA"]}) == "note"
    assert notices.verdict(notices.Item("python", "x", "1", "LicenseRef-Other-EULA"), POL) == "bad"
    assert notices.verdict(notices.Item("python", "x", "1", ""), POL) == "bad"


def test_the_policy_file_is_consistent():
    assert not ALLOWED & set(POL["accepted_with_note"])
    for name, o in POL["override"].items():
        assert o["why"].strip(), name
        assert notices.spdx_ok(o["licence"], ALLOWED | set(POL["accepted_with_note"])), (name, o["licence"])
    for e in POL["extra"]:
        assert notices.spdx_ok(e["licence"], ALLOWED), e["name"]
    for f in (notices.TEXTS).glob("*.txt"):
        assert f.stem in ALLOWED and len(f.read_text(encoding="utf-8")) > 500, f.name


def test_every_bundled_component_has_an_allowed_licence():
    comps = tomllib.loads(notices.COMPONENTS.read_text(encoding="utf-8"))["component"]
    for c in comps:
        if c.get("bundle"):
            it = notices.Item("component", c["name"], "", c["licence"])
            assert notices.verdict(it, POL) == "ok", (c["id"], c["licence"])


def test_overrides_name_packages_in_the_lock():
    """An override for a package we no longer use is stale: drop it."""
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {notices.canon(p["name"]) for p in lock["package"]}
    assert not set(POL["override"]) - locked


def test_what_this_environment_would_ship_passes_the_audit(tmp_path):
    """The app's installed requirements (without a frozen app: orrunfx, recursively) all have
    an allowed licence and a licence text; the notices file names each one with its licence."""
    items = notices.python_items(POL, None) + notices.component_items(None) + notices.extra_items(POL)
    assert len(items) > 10
    problems = [p for p in notices.audit(items, POL) if "PyInstaller bootloader" not in p]  # not in a test env
    assert not problems, problems
    text = notices.render(items, "0.0.0-test")
    for it in items:
        assert f"{it.name} {it.version}".strip() in text
    names = {notices.canon(i.name) for i in items}
    assert "numpy" in names and "pytest" not in names  # app requirements only, not the test tools


def test_the_gpl_and_its_exception_go_beside_the_notices(tmp_path, monkeypatch):
    frozen = tmp_path / "orrunfx"
    (frozen / "_internal" / "numpy").mkdir(parents=True)
    monkeypatch.setattr(notices, "rust_items", lambda _m: [])
    rc = notices.main(["--frozen", str(frozen)])
    out = (frozen / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    assert "numpy" in out and "LICENSE-CUDA-EXCEPTION.txt" in out
    assert (frozen / "LICENSE.txt").read_text(encoding="utf-8").startswith((ROOT / "LICENSE").read_text()[:40])
    assert "section 7" in (frozen / "LICENSE-CUDA-EXCEPTION.txt").read_text(encoding="utf-8")
    # only what the frozen folder holds is listed: scipy is installed here but not in this fake app
    assert "\n  scipy " not in out
    assert rc in (0, 1)  # 1 only when this environment lacks the bootloader's text (no PyInstaller here)
