# SPDX-License-Identifier: GPL-3.0-or-later
"""The anatomical rig: body plans for any creature, automatic muscles (and later the control
rig, activation from motion and retargeting). Design: docs/characters/anatomical-rig.md."""

from .plans import TEMPLATES, Plan, build_plan, template

__all__ = ["TEMPLATES", "Plan", "build_plan", "template"]
