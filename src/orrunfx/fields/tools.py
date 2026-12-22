# SPDX-License-Identifier: GPL-3.0-or-later
"""The field modeling tools (F4, F4b), defined once: the window's tool switch, Ctrl K and the shelf's Fields tab
all read these rows (key: label, what the mouse does, icon)."""

from __future__ import annotations

FIELD_TOOLS: dict[str, tuple[str, str, str]] = {
    "pull": ("Pull", "Drag up or down on a face to pull it out or push it in (Shift: fine). The shape that "
                     "made it grows; its other side stays", "empty_arrows"),
    "bevel": ("Bevel", "Drag away from an edge to round or chamfer it (C switches; Shift: fine): a seam between "
                       "two shapes, or a box's or cylinder's own edges", "sharpcurve"),
    "slot": ("Slot", "Drag across a face to cut a slot along the stroke (width and depth in the Lens)", "mesh_plane"),
    "loopcut": ("Loop Cut", "Drag along a box's face: it splits in two along the stroke, so each half "
                            "pulls on its own", "split_horizontal"),
    "draw": ("Draw Cut", "Drag a shape out on a face (box: corner to corner; circle and n-gon: centre to rim; "
                         "lasso: draw round it; C the next shape). Then it stays live: move to set the depth, "
                         "single letters change it, click or Space confirms. L changes the last one again", "mod_mask"),
    "edgebevel": ("Bevel Edge", "Drag away from one straight edge to round or chamfer just that edge (C switches; "
                                "Shift: fine); every other edge stays sharp", "snap_edge"),
    "editbevel": ("Edit Bevel", "Point at a bevel or fillet that is already there: drag changes its width, C switches "
                                "round and flat, Delete takes it away", "mod_simpledeform"),
    "panel": ("Panel Line", "Drag along the surface to cut a panel line that follows the stroke (or runs right "
                            "round the part, in Loop mode)", "greasepencil"),
    "plug": ("Plug", "Click a face to drop the chosen plug there (vent, bolt, rivet, hole, panel, handle), lined "
                     "up with the face; its parts stay ordinary nodes", "snap_midpoint"),
}  # fmt: skip

__all__ = ["FIELD_TOOLS"]
