# SPDX-License-Identifier: GPL-3.0-or-later
"""Fast or repeatable simulation.

Repeatable runs give bit-identical results run to run, which film caches and regression tests need.
On CUDA, Warp makes atomics repeatable by recording every scatter and reading a count back to the host
after each launch, so the CPU waits for the GPU about a thousand times a frame: profiled on an RTX 4090
the gate scene ran 4.2x faster in fast mode (and on the CPU the two modes are the same speed).

So: fast while working, repeatable for caches, renders and tests. ``Settings.repeatable`` chooses;
``use()`` applies it to Warp's global default and to every orrun-fx solver module before solvers build.
"""

from __future__ import annotations

import sys

import warp as wp

# Modules that define kernels with order-dependent atomics (float sums, slots handed out by a counter). Module
# options are fixed per module, so each is set; tests/core/test_determinism.py fails when one is missing (#365:
# the hair's were, so even repeatable runs of hair under cloth varied on CUDA).
SOLVER_MODULES = (
    "orrunfx.solvers.rigid_newton",
    "orrunfx.solvers.sph_fluid",
    "orrunfx.solvers.cloth_vbd",
    "orrunfx.solvers.character",
    "orrunfx.coupling.coupler",
    "orrunfx.gas.coupling",
    "orrunfx.destruction.glue",
    "orrunfx.destruction.debris",
    "orrunfx.destruction.crumple",
    "orrunfx.hair.contact",
    "orrunfx.hair.cloth_contact",
    "orrunfx.hair.fur",
    "orrunfx.audio.events",
    "orrunfx.audio.modal.bubbles",
    "orrunfx.audio.modal.crumple",
    "orrunfx.audio.modal.synth",
)

# Newton's solvers take Warp's default when they are imported and keep it, so after a fast scene the next repeatable
# one in the same session still ran some of their kernels fast, and varied on CUDA.
NEWTON_SOLVERS = "newton._src.solvers."

_repeatable = True


def mode(repeatable: bool | None = None) -> wp.DeterministicMode:
    r = _repeatable if repeatable is None else repeatable
    return wp.DeterministicMode.RUN_TO_RUN if r else wp.DeterministicMode.NOT_GUARANTEED


def use(repeatable: bool) -> None:
    """Make every solver built from now on fast or repeatable. Kernels recompile once per mode (cached)."""
    global _repeatable
    _repeatable = bool(repeatable)
    m = mode()
    wp.config.deterministic = m
    for name, module in list(sys.modules.items()):
        if module is not None and (name in SOLVER_MODULES or name.startswith(NEWTON_SOLVERS)):
            if wp.get_module_options(module)["deterministic"] != m:
                wp.set_module_options({"deterministic": m}, module=module)


def is_repeatable() -> bool:
    return _repeatable
