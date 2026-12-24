# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast or repeatable: the setting reaches Warp and every solver module, and both modes simulate."""

import sys

import pytest
import warp as wp

from orrunfx.core import determinism
from orrunfx.core.commands import CommandError, Engine


def module_mode(name):
    return wp.get_module_options(sys.modules[name])["deterministic"]


@pytest.mark.parametrize("repeatable", [False, True])
def test_setting_reaches_every_solver(repeatable):
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.1, device="cpu")
    e.set_settings(repeatable=repeatable)
    e.scene.settings.rigid_engine = "newton"  # the Warp solver; the Slang one repeats either way
    e.step(1)
    want = wp.DeterministicMode.RUN_TO_RUN if repeatable else wp.DeterministicMode.NOT_GUARANTEED
    assert determinism.is_repeatable() is repeatable and wp.config.deterministic == want
    for name in ("orrunfx.solvers.rigid_newton", "orrunfx.solvers.sph_fluid"):
        assert module_mode(name) == want, name


# Modules whose atomics are exact in any order (integer counts); everything else with atomic_add/atomic_sub must
# be in determinism.SOLVER_MODULES.
EXACT_ATOMICS = {"orrunfx.core.simulation": "counts non-finite values (an integer sum)"}


def test_every_module_with_order_dependent_atomics_is_listed():
    """#365: the hair modules were missing, so repeatable runs of hair under cloth still varied on CUDA."""
    import pathlib
    import re

    src = pathlib.Path(determinism.__file__).resolve().parents[1]
    found = set()
    for f in src.rglob("*.py"):
        if re.search(r"wp\.atomic_(add|sub)\(", f.read_text(encoding="utf-8")):
            found.add(".".join(("orrunfx",) + f.relative_to(src).with_suffix("").parts))
    missing = found - set(determinism.SOLVER_MODULES) - set(EXACT_ATOMICS)
    assert not missing, f"add to core/determinism.py SOLVER_MODULES: {sorted(missing)}"


def test_hair_modules_imported_early_still_become_repeatable():
    import orrunfx.hair.cloth_contact
    import orrunfx.hair.contact  # noqa: F401

    was = determinism.is_repeatable()
    try:
        determinism.use(True)
        for name in ("orrunfx.hair.cloth_contact", "orrunfx.hair.contact"):
            assert module_mode(name) == wp.DeterministicMode.RUN_TO_RUN, name
    finally:
        determinism.use(was)


def test_a_repeatable_scene_after_a_fast_one_is_repeatable_in_newton_too():
    """The hood over hair varied on the 4090 after other scenes had run fast in the session, and never alone."""
    import newton._src.solvers.vbd.rigid_vbd_kernels
    import newton._src.solvers.vbd.solver_vbd  # noqa: F401

    was = determinism.is_repeatable()
    try:
        for repeatable, want in ((False, wp.DeterministicMode.NOT_GUARANTEED), (True, wp.DeterministicMode.RUN_TO_RUN)):
            determinism.use(repeatable)
            for name in ("newton._src.solvers.vbd.rigid_vbd_kernels", "newton._src.solvers.vbd.solver_vbd"):
                assert module_mode(name) == want, name
    finally:
        determinism.use(was)


def test_new_scenes_are_fast_and_the_setting_is_checked():
    e = Engine()
    e.new_scene(preset="dam_break", spacing=0.1)
    assert e.scene.settings.repeatable is False
    with pytest.raises(CommandError, match="repeatable is true"):
        e.set_settings(repeatable="yes")


def test_fast_mode_still_simulates_the_gate_ordering():
    e = Engine()
    e.new_scene(preset="fluid_tank_gate", spacing=0.08, device="cpu")
    b = e.step(48)["rigid"]["bodies"]
    assert b["light"]["position"][2] > b["neutral"]["position"][2] > b["heavy"]["position"][2]


def test_top_bar_switch(tmp_path):
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from orrunfx.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(end_frame=12)
    w.load_preset("dam_break", spacing=0.1, device="cpu")

    def idle():
        end = time.time() + 120
        while (w.pending or w.busy) and time.time() < end:
            app.processEvents()
            time.sleep(0.01)

    idle()
    assert w.repeat_badge.text() == "FAST"
    w.repeat_badge.click()
    idle()
    assert w.engine.scene.settings.repeatable is True and w.repeat_badge.text() == "REPEATABLE"
    w.undo()
    idle()
    assert w.repeat_badge.text() == "FAST"
    w.close()
