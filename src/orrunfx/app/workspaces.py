# SPDX-License-Identifier: GPL-3.0-or-later
"""Workspaces: named layouts of the window, each tuned for one kind of work.

A workspace is data, not code: which areas it opens, which property tabs come first. The main window reads this table;
adding a workspace means adding a row (see docs/WORKSPACES.md).
"""

from __future__ import annotations

from dataclasses import dataclass

@dataclass(frozen=True)
class Workspace:
    name: str
    icon: str
    hint: str  # one line: what the workspace is for (tab tooltip and status bar)
    docks: tuple[str, ...]  # areas open until the user rearranges them (then their layout is kept)
    group: str = "scene"  # tabs are grouped: "scene", "character" or "shot"
    enabled: bool = True
    shortcut: str = ""  # direct key, besides Ctrl+PgUp / Ctrl+PgDn


WORKSPACES: tuple[Workspace, ...] = (
    Workspace("Layout", "view3d", "Build and simulate the scene: objects, nodes and the timeline",
              ("Outliner", "Properties", "Activity", "Agent", "Node Editor", "Spreadsheet", "Curves"), shortcut="Ctrl+1"),
    Workspace("Character", "outliner_ob_armature",
              "Make characters: shape the body and face, pick hero or background, make background batches",
              ("Outliner", "Character", "Create"), group="character", shortcut="Ctrl+2"),
    Workspace("Poly", "outliner_ob_mesh",
              "Characters: the posed mesh for final renders, Paint and cloth colliders",
              ("Outliner", "Character", "Properties"), group="character", shortcut="Ctrl+3"),
    Workspace("Groom", "particle_data",
              "Hair and fur: comb, part, lengthen, thin, puff, clump and smooth with brushes on the skin",
              ("Outliner", "Properties"), group="character", shortcut="Ctrl+9"),
    Workspace("Cloth", "mod_cloth",
              "Garments: the 2D pattern window beside the 3D view; draw panels, sew them, pick fabrics, simulate",
              ("Pattern", "Outliner", "Properties"), group="shot", shortcut="Ctrl+7"),
    Workspace("Animate", "armature_data",
              "Animate characters: pose them on the body, keys in the Dope Sheet under the timeline, onion skins",
              ("Outliner", "Properties"), group="shot", shortcut="Ctrl+8"),
    Workspace("FX", "mod_physics",
              "Effects, Houdini style: parameters over the node network beside the viewport, the spreadsheet below",
              ("Properties", "Node Editor", "Spreadsheet", "Curves"), group="shot", shortcut="Ctrl+5"),
    Workspace("Review", "render_animation",
              "Watch the shot: viewport and timeline only, Lit and looping in real time; F12 saves a picture",
              (), group="shot", shortcut="Ctrl+6"),
)

BY_NAME = {w.name: w for w in WORKSPACES}


def enabled() -> list[Workspace]:
    return [w for w in WORKSPACES if w.enabled]


def neighbour(name: str, step: int) -> str:
    """The enabled workspace step tabs away from name, wrapping around (Ctrl+PgUp / Ctrl+PgDn)."""
    names = [w.name for w in enabled()]
    i = names.index(name) if name in names else 0
    return names[(i + step) % len(names)]
