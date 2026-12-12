# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair, fur and creature appendages: kinds, fibres, groom fields and growth (docs/HAIR.md)."""

from .field import GroomField, MeshSurface, SdfSurface, Stroke
from .grow import Roots, grow, scatter_roots
from .kinds import KINDS, Kind, kind
from .strands import Strands

__all__ = [
           "KINDS",
           "GroomField",
           "Kind",
           "MeshSurface",
           "Roots",
           "SdfSurface",
           "Strands",
           "Stroke",
           "grow",
           "kind",
           "scatter_roots",
]
