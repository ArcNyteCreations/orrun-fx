# SPDX-License-Identifier: GPL-3.0-or-later
"""Which GPU the Slang renderer runs on: orrunfx.core.vulkan_backend (hardware Vulkan first, else Mesa
lavapipe; ORRUNFX_RENDERER, ORRUNFX_LAVAPIPE_ICD), shared with the sims' GPU kit."""
from __future__ import annotations

from orrunfx.core.vulkan_backend import (  # noqa: F401
    CPU_NAMES,
    MESA_VENDOR,
    Backend,
    add_lavapipe_driver,
    choose,
    is_cpu_adapter,
    pick,
)
