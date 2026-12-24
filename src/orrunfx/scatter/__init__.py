# SPDX-License-Identifier: GPL-3.0-or-later
"""Scatter anything on anything (docs/plans/vegetation.md): plants, stones, houses or whatever else, for any story.

``ground`` says what a surface knows of each place, ``rules`` picks the places and turns them into copies."""

from .ground import Along, Ground, Land, Skin, Within
from .rules import Layer, Placed, ScatterError, scatter

__all__ = ["Along", "Ground", "Land", "Layer", "Placed", "ScatterError", "Skin", "Within", "scatter"]
