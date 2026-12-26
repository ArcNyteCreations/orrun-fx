# SPDX-License-Identifier: GPL-3.0-or-later
"""Design tokens and the Qt stylesheet built from them.

The look follows Blender's default theme (GPL-2.0-or-later, Blender Authors),
release/datafiles/userdef/userdef_default_theme.c at commit
065ab41fcccc5451775000235a745af0d48f4cb2. Each value notes the theme field it
comes from; values marked "orrun-fx" are our own, mostly where Blender's
value fails our WCAG contrast checks. Every colour, size and timing in the
app comes from TOKENS so the UI can be re-themed in one place
(see docs/UI_DESIGN.md).
"""

from __future__ import annotations

import re

TOKENS = {
    # surfaces
    "bg.app": "#161616",  # tui.editor_border: the gaps between areas
    "bg.header": "#303030",  # space_*.header
    "bg.panel": "#303030",  # space_*.back (region background)
    "bg.raised": "#3d3d3d",  # tui.panel_back: property panels, menus
    "bg.input": "#1d1d1d",  # wcol_text.inner: text and search fields
    "bg.button": "#545454",  # wcol_regular / wcol_num .inner
    "bg.button.hover": "#656565",  # Blender lightens the inner colour on hover
    "bg.tool": "#282828",  # wcol_toolbar_item.inner
    "bg.tab": "#1d1d1d",  # wcol_tab.inner (inactive workspace tab)
    "bg.tab.active": "#303030",  # wcol_tab.inner_sel
    "bg.hover": "#3a3a3a",  # list row hover (orrun-fx)
    "bg.card": "#262626",  # orrun-fx: dialogs drawn over the window (start screen)
    "border": "#3d3d3d",  # wcol_*.outline
    "border.strong": "#545454",  # orrun-fx: outline on raised surfaces
    "border.focus": "#4772b3",  # wcol_*.inner_sel
    "area.outline": "rgba(255, 255, 255, 0.06)",  # tui.editor_outline
    # text
    "text": "#e6e6e6",  # wcol_*.text
    "text.hi": "#ffffff",  # wcol_*.text_sel
    "text.dim": "#c2c2c2",  # orrun-fx: secondary labels
    "text.faint": "#a8a8a8",  # orrun-fx: hints (Blender's #989898 is below 4.5:1 on panels)
    "text.link": "#8fb3ff",  # orrun-fx: links (the accent is too dark for text on dark panels)
    "text.disabled": "#7a7a7a",  # orrun-fx: disabled controls (WCAG exempts them)
    # selection
    "accent": "#4772b3",  # wcol_*.inner_sel: selection, focus, toggled buttons, playhead
    # the scene Dope Sheet (scene_dope.py): axis channels, keys, holds, the box and the dimmed out-of-range frames
    "dope.axis.x": "#e5484d", "dope.axis.y": "#46a758", "dope.axis.z": "#3e7bfa",
    "dope.key": "#e8e8e8", "dope.key.small": "#9aa0a6", "dope.key.edge": "rgba(0, 0, 0, 0.78)",
    "dope.dim": "rgba(0, 0, 0, 0.35)", "dope.marker": "rgba(255, 255, 255, 0.2)",
    "dope.row.alt": "rgba(255, 255, 255, 0.03)", "dope.hold": "rgba(255, 255, 255, 0.18)",
    "dope.live": "rgba(95, 211, 138, 0.75)",  # frames that fill themselves in between two keys
    "dope.box.edge": "rgba(255, 255, 255, 0.63)", "dope.box.fill": "rgba(255, 255, 255, 0.08)",
    "dope.ruler": "rgba(0, 0, 0, 0.24)",
    "accent.soft": "rgba(71, 114, 179, 0.45)",  # outliner selected row
    "button.main": "#4772b3", "button.main.ink": "#ffffff",  # the one button of a pop-up that goes ahead
    "button.danger": "#8a2f38", "button.danger.ink": "#ffffff",  # and one that can't be taken back
    "accent.fill": "#4772b3",  # orrun-fx: backgrounds of pressed, checked and selected items (white text sits on it)
    "active": "#ffa028",  # space_view3d.active: the active object
    "select": "#ed5700",  # space_view3d.select: other selected objects
    # semantic state colours only
    "state.cooking": "#4cc2ff",
    "state.cached": "#3ddc97",
    "state.warning": "#ffc857",
    "state.error": "#ff8f9f",
    # solver colours (outliner icons, cache lanes, viewport)
    "solver.rigid": "#c9a7ff",
    "solver.fluid": "#4cc2ff",
    "solver.cloth": "#f2b36b",
    "solver.anim": "#b8c4d6",
    "state.stale": "#a8a8a8",  # orrun-fx (Stage): stale or frozen, drawn as a hollow diamond
    "state.asleep": "#a8a8a8",  # a sleeping sim, drawn as a hollow circle
    "state.live": "#ff5a36",  # the red dot: only the Rendered view and a live render
    "state.agent": "#9fb8ff",  # an AI agent is acting
    # character pipelines (orrun-fx): the Poly and Splat workspaces, their tabs, output cards and outliner rows
    "pipe.poly": "#5fd4b4",
    "pipe.splat": "#f59ac8",
    "pipe.poly.soft": "rgba(95, 212, 180, 0.10)",
    "pipe.splat.soft": "rgba(245, 154, 200, 0.10)",
    "flesh.muscles": "#a8463f",  # the Flesh verb's layers: muscle and bone under a character's skin
    "flesh.bones": "#e6dcc4",
    "flesh.fat": "#f0d48c",
    "flesh.breasts": "#f0c98c",
    "char.clay": "#c9bcb1",  # orrun-fx: a character's posed mesh in the viewport (neutral sculpting clay)
    "solver.gas": "#ff9f5a",
    # viewport (space_view3d)
    "vp.top": "#3d3d3d",  # .back
    "vp.bottom": "#303030",  # .back_grad
    "vp.grid": "#474747",  # .grid (#545454 at 50 % over the background)
    "vp.grid.major": "#545454",  # .grid_major
    "vp.outline": "#0a0a0a",  # Solid outline around objects (Blender's shading.object_outline_color)
    # view modes (view_modes.py): Wire's edges and points, Heatmap's grey for objects without the quantity
    "vp.wire": "#c2c2c2", "vp.heat.nodata": "#5c6066",
    "vp.color.fluid": "#8bb3ff",  # Color mode's fluid: periwinkle, clear of signal cyan (owner, 2026-12-14)
    # ink drawn straight on the stage, no glass under it: the tank's edges (front, back), words under Shader
    # Check's spheres and the groom brush. Each preset derives them from its text roles (STAGE_INK); the Light
    # appearance swaps them for dark ink, while the glass keeps its light text (Gamma phase 5)
    "vp.tank": "#c2c2c2", "vp.tank.back": "#a8a8a8", "vp.matte": "#000000", "vp.label": "#c2c2c2", "vp.cursor": "#e6e6e6",
    "vp.poly": "#5fd4b4", "vp.splat": "#f59ac8",  # Compare's view titles (the pipeline colours)
    # displayed and template geometry (display / template node flags)
    "geo.display": "#a7b6c9",  # faces of the displayed node
    "geo.wire": "#1f2a36",  # its edges
    "geo.points": "#7fd3ff",  # its loose points and object boxes
    "geo.template": "#c9a7ff",  # template nodes: a faint wireframe
    # viewport handles (gizmos): Blender's axis colours (axis.x/y/z, set once further down), a warm box,
    # white when hot
    "handle.box": "#ffbe33",
    "handle.center": "#e6e6e6",
    "handle.hot": "#ffffff",
    # control rig (A6): how much room a joint has left; shape says it too (thick ring, solid box at the limit)
    "rig.room": "#8c9bab",  # steel: plenty of room
    "rig.left": "#45b4ff", "rig.right": "#ff8f42", "rig.middle": "#a5e84a",  # the controls of the body's left, right and middle
    "rig.near": "#ffe03a",  # yellow: nearing what the body can do
    "rig.limit": "#f0503f",  # red: at the limit
    # onion skins (A7): the poses of the keys before and after the playhead, as faint bones
    "rig.onion.before": "#4cc6e0",  # cyan: where the pose comes from
    "rig.onion.after": "#d77ad0",  # magenta: where it goes
    "rig.muscle": "#e8875f",  # muscle channels in the Dope Sheet: a warm flesh orange
    "rig.pin": "#5fd38a",  # a joint held in place while others are dragged (drawn solid too)
    # the physics ghost: its bones, and how far the motion is from it (the bar and the Lens say it in words too)
    "rig.ghost": "#b48cff", "ghost.ok": "#5fd38a", "ghost.off": "#ff7a45", "ghost.open": "#8c9bab",
    # timeline (space_action)
    "tl.playhead": "#4772b3",  # .playhead
    "tl.marker": "#ffffff",  # .time_marker_selected
    # node editor (space_node)
    "node.back": "#1d1d1d",  # .back over the region colour
    "node.canvas": "#1d1d1d",  # the fill behind the node network and the pattern canvas (Stage: frosted)
    "node.grid": "#2a2a2a",  # .grid, lifted for the dot grid
    "node.body": "#303030",  # node backdrop
    "flag.display": "#4fa3ff",  # Houdini's blue display flag
    "flag.template": "#e58ad9",  # Houdini's pink template flag (bypass uses state.warning, Houdini's yellow)
    "axis.x": "#ff6b81",  # Blender's axis colours, lifted to read as text on dark headers
    "axis.y": "#9be22d",
    "axis.z": "#5aa9ff",
    "node.geometry": "#1d725e",  # .nodeclass_geometry: object nodes
    "node.attribute": "#1d2546",  # .nodeclass_attribute: colliders
    "node.filter": "#412b51",  # .nodeclass_filter: solvers
    "node.output": "#3e232a",  # .nodeclass_output
    "node.hair": "#6b4a1f",  # hair and fur nodes (warm brown, like a pelt)
    "node.asset": "#5a4314",  # assets (packaged networks): warm, like a group node
    "node.field": "#3f5468",  # field modeling nodes (hard-surface shapes; steel blue-grey, apart from hair's brown)
    # node sockets and wires, by data type
    "socket.objects": "#00d6a3",
    "socket.solver": "#6363c7",
    "socket.coupling": "#c7a363",
    "socket.geometry": "#4cb8ff",
    "socket.field": "#e8913a",  # field wires (wires only: orange badges and states mean warning)
    "socket.other": "#a1a1a1",
    # type scale (Blender 4 ships Inter)
    "font.ui": "Inter, 'Segoe UI Variable Text', 'Segoe UI', sans-serif",
    "font.mono": "'JetBrains Mono', 'Cascadia Mono', Consolas, 'DejaVu Sans Mono', monospace",
    "size.xs": 12,  # the floor: no text in the app is smaller than 12 px (Gamma bible, Ingrid's re-judge)
    "size.sm": 12,
    "size.md": 13,
    "size.lg": 15,
    # spacing and shape
    "space.1": 4,
    "space.2": 8,
    "space.3": 12,
    "radius": 4,  # wcol_*.roundness 0.2 of a 20 px widget
    "radius.area": 6,  # area corners
    # motion
    "motion.fast": 120,
    "motion.normal": 180,
    # Stage materials (docs: "Orrun FX design system: Stage"); Classic keeps them for the overlays it shares
    "bg.stage": "#05080c",  # behind the shot
    "glass.chrome": "rgba(34, 44, 58, 0.55)",  # frost tier 1: rail, title pill, chips, status
    "glass.plate": "rgba(10, 15, 22, 0.90)",  # frost tier 2: anything holding text you read
    "glass.blur": 8,  # px, blur of the shot behind tier 1
    "border.glass": "#6b7686",  # the thin metal edge on every glass surface
    "size.row": 24,  # rows, buttons and top bars
    "chamfer": 10,  # the one corner cut (top left and bottom right)
    "chamfer.small": 4,  # chips and buttons
    "glass.drawer": "rgba(24, 32, 44, 0.84)",  # docked drawers over the shot: the shot still glows through
    "glass.bed": "rgba(4, 7, 11, 0.55)",  # text beds: rows darken only under the words
    "frost.chrome": "rgba(6, 7, 8, 0.30)",  # tint over the blurred shot: rail, pill, chips (obsidian: neutral black)
    "frost.drawer": "rgba(5, 6, 7, 0.42)",  # tint over the blurred shot: drawers (text sits on beds)
    "glass.menu": "#161e29",  # menus and the search box in Stage: slate glass plate (pop-ups cannot blur the shot)
    "steel.hi": "#d3dbe4",  # a pale steel tint (the start screen's marks)
    "motion.drawer": 160,  # ms, a drawer sliding in
    "bg.track": "#1d1d1d",  # the timeline's track (Stage: a glass text bed)
    # Gamma materials (design bible "Orrun FX design bible (Gamma)", 2026-12-13; values from the v3 mockup
    # renderer, judges/2026-12-13/design-round/rafe-four/src/page.html design D[11]). Stage reads these; Classic
    # never draws them.
    "font.label": "Rajdhani, 'Segoe UI', sans-serif",  # labels, buttons and headings
    "font.readout": "'JetBrains Mono', 'Cascadia Mono', Consolas, 'DejaVu Sans Mono', monospace",  # every number
    "glass.top": "rgba(14, 15, 17, 0.42)",  # the obsidian body over the blurred shot: a touch lighter at the top...
    "glass.bottom": "rgba(3, 4, 5, 0.58)",  # ...darker at the bottom (bible v3: no blue-grey gradient)
    "glass.fallback": "rgba(8, 9, 10, 0.97)",  # no blur (first frame, Reduce transparency, a slow GPU): plain tint
    "glass.textbed": "rgba(3, 4, 5, 0.55)",  # the text bed inside the rim (obsidian: thinner, the dimmed body already carries the words)
    "glass.textbed.worst": "#1b1c1d",  # the text bed over a pure white shot (obsidian: neutral, no blue-grey) (contrast checks use the worst case)
    # the glass rim (Rafe's re-judge: glass catching light, never steel; three lines and a pale band)
    "rim.outer": "rgba(255, 252, 246, 0.58)",  # bright outer line on the lit edges (top, left)
    "rim.outer.shade": "rgba(168, 186, 201, 0.46)",  # the same line on the edges away from the light: cool, never gone (mockup v4)
    "rim.dark": "rgba(0, 0, 0, 0.55)",  # a dark line just inside it, so the rim reads over a bright shot
    "rim.band": "rgba(120, 146, 168, 0.15)",  # the pale band: the thickness of the glass
    "rim.inner": "rgba(146, 166, 182, 0.42)",  # thin inner line where the band meets the text bed
    "rim.width": 6,  # px of band on panels; bars and small parts use rim.width.small
    "rim.width.small": 3,
    # cut-glass chamfers (top left lit, bottom right in shade): a facet band, its edge line, its inner line
    "facet.lit": "rgba(236, 236, 240, 0.14)", "facet.lit.edge": "rgba(255, 253, 248, 0.85)",
    "facet.lit.inner": "rgba(245, 245, 248, 0.28)",
    "facet.shade": "rgba(230, 230, 236, 0.05)", "facet.shade.edge": "rgba(196, 210, 222, 0.55)",
    "facet.shade.inner": "rgba(245, 245, 248, 0.12)",
    "facet.width": 5,
    # Gamma text roles on the bed: value, key, tertiary (hints, units) and the edge of an editable field
    "text.value": "#f2f7fa", "text.key": "#b6c6cf", "text.tertiary": "#9bb0bc", "field.edge": "#8798a4",
    "signal": "#38e0ff",  # cyan: live data only (playhead, cache range, live readouts)
    # scrub fields (edit box): a dark bed, a neutral grey fill bar for the value; focus is the amber ring, never cyan
    "field.bed": "rgba(0, 0, 0, 0.38)", "field.fill": "rgba(235, 245, 255, 0.16)",
    # selection (phase 3): Stage is white over a dark keyline (bible). Classic leaves sel.line empty: the selection
    # then wears "active" (Blender's orange, or the user's own active colour) with no keyline
    "sel.line": "", "sel.keyline": "rgba(0, 0, 0, 0)", "sel.outline": "#ffa028",  # (the line round the selected object)
    # Edit mode (M1): element selection is Blender orange, filled over a dark keyline, in three states (none, hover
    # outline, selected fill). Owner 2026-12-14 chose Blender orange; Blender's own #ff8500 sits 0.056 OKLab from
    # the latch amber, so this is its redder sibling, 0.12+ away (view_modes.MIN_DISTANCE). Amber stays latch/focus.
    "edit.select": "#ff6200", "edit.select.fill": "rgba(255, 98, 0, 0.30)", "edit.keyline": "rgba(14, 8, 4, 0.90)",
    "edit.wire": "rgba(235, 245, 255, 0.55)", "edit.wire.hidden": "rgba(235, 245, 255, 0.22)",
    "edit.normal": "#9fd0ff", "edit.crease": "#ffd23f",
    # Rig mode (R1): a violet mode frame (apart from edit orange, latch amber and signal cyan); gizmos are white over a
    # dark halo with a filled limit wedge, turning amber only at a limit (judges, 2026-12-14); part tags carry a tint
    # swatch beside their name (never colour alone)
    "rig.frame": "#b48cff", "rig.gizmo": "#f2f7fa", "rig.halo": "rgba(8, 10, 14, 0.88)",
    "rig.wedge": "rgba(242, 247, 250, 0.20)", "rig.stop": "#ff9f2e",
    "rig.part.0": "#7fb3ff", "rig.part.1": "#8fe3a8", "rig.part.2": "#f2c46d", "rig.part.3": "#e58fd0",
    "rig.part.4": "#9fe6e0", "rig.part.5": "#c7a6ff",
    # buttons: slabs on the main L, flat inside the view (bible "Controls"). Neutral glass: cyan is live data
    # only, and amber means "on or focused" (owner, 2026-12-14).
    "slab.base": "rgba(6, 12, 18, 0.72)", "slab.fill": "rgba(255, 255, 255, 0.05)",
    "slab.edge": "rgba(235, 245, 255, 0.22)", "slab.top": "rgba(255, 255, 255, 0.12)", "slab.bottom": "rgba(0, 0, 0, 0.30)",
    "slab.hover": "rgba(255, 255, 255, 0.10)", "slab.hover.edge": "rgba(235, 245, 255, 0.55)",
    "slab.down": "rgba(0, 0, 0, 0.45)", "slab.down.top": "#000000", "slab.down.bottom": "rgba(255, 255, 255, 0.15)",
    # in-view buttons are obsidian: black volcanic glass, polished. A deep body, a curved reflection of the light
    # above it, cool bounce light along the bottom, a dark outer keyline and a fine lit edge that fades from the
    # top-left cut (owner, 2026-12-14: "a little bigger than their font", one corner cut)
    "obsidian.top": "#151b22", "obsidian.bottom": "#030508",
    "obsidian.reflect": "rgba(225, 238, 255, 0.20)",  # the curved highlight in the upper part of the face
    "obsidian.bounce": "rgba(120, 150, 205, 0.16)",  # cool light thrown back up along the bottom
    "obsidian.keyline": "rgba(0, 0, 0, 0.85)", "obsidian.lit": "rgba(255, 255, 255, 0.75)",
    "obsidian.edge": "rgba(205, 225, 245, 0.16)", "obsidian.hover.edge": "rgba(235, 245, 255, 0.55)",
    "obsidian.pad": 5,  # px of face above and below the words (the click target stays MIN_TARGET)
    # the glass catches light: a soft sheen from the top-left that fades out before the middle
    "glass.sheen": "rgba(222, 214, 245, 0.08)",  # obsidian: a faint violet glare
    "rim.glint": "rgba(255, 255, 255, 0.95)",  # where the light runs along the polished top and left edges
    "rim.bevel": "rgba(232, 232, 238, 0.16)",  # the rounded edge of the glass, bright at its lip
    "flat.rule": "rgba(235, 245, 255, 0.14)", "flat.hover": "rgba(255, 255, 255, 0.08)",
    "flat.hover.edge": "rgba(235, 245, 255, 0.40)", "flat.down": "rgba(0, 0, 0, 0.45)",
    # latched: a lighter grey fill with a solid amber square; focus: 2 px amber inside a 2 px white outline.
    # Warnings moved to yellow and always carry their mark and word, so the two never read alike.
    # latched is steel with a lit edge (Arc's mockup v4, 2026-12-23): latch.top falls to latch.fill
    "latch.fill": "#2b3c4b", "latch.top": "#41566a", "latch.edge": "#8ba0b2",
    "row.pick": "#33475a", "row.stripe": "rgba(255, 255, 255, 0.025)", "band.head": "rgba(150, 175, 195, 0.12)",
    # what an icon in the sidebar stands for: a shape, something cut out of one, the scene, simulation, data, a lamp
    "tint.shape": "#ffb765", "tint.cut": "#a9d5ff", "tint.scene": "#ff9d96", "tint.sim": "#7db6ff", "tint.data": "#79dd9b",
    "tint.lamp": "#ffd08a",
    "latch.mark": "#ff9f2e", "latch.mark.size": 8,
    "latch.mark.edge": "rgba(0, 0, 0, 0)",  # Light glass rims the amber square so it holds on a pale fill
    "focus.ring": "#ff9f2e", "focus.outline": "#ffffff",
    "chamfer.button": 6,  # slab corner cut
    "chamfer.l": 18,  # the two glass Ls: outer corner, both ends and the inner corner (bible "Layout")
    "l.arm": 48, "l.leg": 46, "l.leg.icons": 50,  # arm thickness, leg width (sideways words / icons, 1366)
}

# The node look (node networks N1, render/node_look.py): obsidian cards, family colours, wire colours. One set
# for every theme; the painter reads them from TOKENS, so a theme may override any of them.
from ..render.node_look import NODE_CONTRAST, NODE_TOKENS  # noqa: E402

TOKENS.update({k: v for k, v in NODE_TOKENS.items() if k not in TOKENS})
TOKENS_VERSION = [0]  # bumped by set_tokens, so caches of token-derived values know to refresh

# Themes are sets of token values. use_theme() rewrites TOKENS in place, so code that reads TOKENS at paint
# time follows the switch; stylesheet() must be applied again after a switch.
CLASSIC = dict(TOKENS)
THEMES: dict[str, dict] = {
    "classic": {},
    "stage": {
        # surfaces: near-black blue plates under a cool steel edge; the shot is the brightest thing on screen
        "bg.app": "#03060a", "bg.header": "#0d131b", "bg.panel": "#0a0e15", "bg.raised": "#111821",
        "bg.input": "#070b10", "bg.button": "#18212c", "bg.button.hover": "#212d3a", "bg.tool": "#0d131b",
        "bg.tab": "#070b10", "bg.tab.active": "#111821", "bg.hover": "#16202b", "bg.card": "#0d131b",
        "border": "#253040", "border.strong": "#6b7686", "border.focus": "#ff9f2e",
        "area.outline": "#253040",
        # text
        "text": "#f2f7fa", "text.dim": "#b6c6cf", "text.faint": "#9bb0bc", "text.link": "#8fd6ff",  # Gamma roles
        "text.disabled": "#8b95a1",  # still reads as off, but legible (judges, round 10)
        # cyan is live data (Gamma, owner 2026-12-14); focus is amber
        "accent": "#38e0ff",  # painted live data only (playheads, cache bars); never a fill or an edge in the QSS
        # pressed, checked and selected fills are the latched grey; selected rows a quiet white (Gamma phase 2)
        "accent.soft": "rgba(242, 247, 250, 0.10)", "accent.fill": "#3a444c",
        "button.main": "#c3d0d9", "button.main.ink": "#0c1318",
        "active": "#38e0ff", "select": "#2a8fc4",
        # states: each has its own colour and shape
        "state.cooking": "#ffb347", "state.stale": "#b0bac6", "state.asleep": "#b0bac6",
        "tl.playhead": "#38e0ff", "bg.track": "rgba(4, 7, 11, 0.32)",
        # the shot's empty studio: dark, cool, so lit objects carry the frame
        "vp.top": "#1a222c", "vp.bottom": "#0b1016", "vp.grid": "#222c37", "vp.grid.major": "#2e3a47",
        "node.back": "#070b10", "node.canvas": "rgba(5, 8, 12, 0.24)", "node.grid": "#151d26", "node.body": "#111821",
        # shape: chamfers, no rounded corners
        "radius": 0, "radius.area": 0,
        # Gamma (bible 2026-12-13): Rajdhani labels, JetBrains Mono numbers. Rajdhani is narrow and small for its
        # size, so Stage runs one step larger; 12 px stays the floor everywhere.
        "font.ui": "Rajdhani, 'Segoe UI', sans-serif",
        "size.xs": 13, "size.sm": 14, "size.md": 15, "size.lg": 17,
        "size.row": 32,  # every click target is at least 32 px (MIN_TARGET)
        "bg.stage": "#03060a",
        "state.cached": "#41e29a", "state.warning": "#ffd23f", "state.error": "#ff5c60",
        "glass.bed": "rgba(6, 12, 18, 0.88)",
        "sel.line": "#ffffff", "sel.keyline": "rgba(6, 12, 18, 0.85)",  # selection: white + keyline + brackets
    },
}
THEME = {"name": "classic", "appearance": "dark"}

# Appearance (Preferences > Themes > Appearance; bible "Gamma", owner 2026-12-13/14): a user setting, never driven
# by the scene. Dark is the look. Light swaps the stage (the empty studio behind the shot and the ink drawn
# straight on it) and, in Stage, the glass (LIGHT_GLASS). frost_alpha keeps text on either glass at 4.5:1.
# "system" follows the computer's dark/light setting.
STAGE_INK = {"vp.tank": "text.dim", "vp.tank.back": "text.faint", "vp.label": "text.dim", "vp.cursor": "text",
             "vp.poly": "pipe.poly", "vp.splat": "pipe.splat", "vp.wire": "text.dim"}
LIGHT_STAGE = {
    # a mid, cool studio (owner 2026-12-14: the first pale one was far too bright and hid the floor grid)
    "vp.top": "#a9b3bc", "vp.bottom": "#8d98a2",
    "vp.grid": "#7a8590", "vp.grid.major": "#5f6b76",
    "vp.tank": "#1f282f", "vp.tank.back": "#36424c", "vp.label": "#0b1218", "vp.cursor": "#05090c",
    "vp.poly": "#04362b", "vp.splat": "#5a0f39",
    "vp.wire": "#1f282f", "vp.heat.nodata": "#5c6066",
    "geo.points": "#0b3f66", "geo.template": "#4a2290",  # node overlays: the pale defaults vanish on a light stage
}
# Light glass (owner 2026-12-14, replacing "the same dark glass"): in Light, Stage's glass, menus and buttons turn a
# pale blue glass with dark text. Stage only; Classic and High Contrast keep their panels and change the stage alone.
LIGHT_GLASS = {
    # the frosted body, its text bed and the plain tint without blur
    "frost.chrome": "rgba(188, 211, 234, 0.45)", "frost.drawer": "rgba(194, 215, 236, 0.58)",
    "glass.top": "rgba(208, 226, 244, 0.60)", "glass.bottom": "rgba(168, 195, 222, 0.68)",
    "glass.textbed": "rgba(214, 229, 244, 0.82)", "glass.textbed.worst": "#afbcc8",  # the bed over a black shot
    "glass.fallback": "rgba(200, 219, 238, 0.95)", "glass.chrome": "rgba(200, 219, 238, 0.62)",
    "glass.drawer": "rgba(204, 222, 240, 0.90)", "glass.plate": "rgba(212, 228, 243, 0.95)",
    "glass.menu": "#d6e4f0", "glass.bed": "rgba(214, 229, 244, 0.85)", "glass.sheen": "rgba(255, 255, 255, 0.40)",
    "border.glass": "#8ea3b4",
    # the rim: white light on the lit edges, a blue-grey line inside so the edge holds over the stage
    "rim.outer": "rgba(255, 255, 255, 0.90)", "rim.outer.shade": "rgba(255, 255, 255, 0.50)",
    "rim.dark": "rgba(28, 52, 76, 0.50)", "rim.band": "rgba(150, 190, 226, 0.26)",
    "rim.inner": "rgba(255, 255, 255, 0.75)", "rim.bevel": "rgba(255, 255, 255, 0.55)",
    "facet.lit": "rgba(255, 255, 255, 0.45)", "facet.lit.edge": "rgba(255, 255, 255, 0.95)",
    "facet.lit.inner": "rgba(255, 255, 255, 0.60)", "facet.shade": "rgba(110, 150, 190, 0.20)",
    "facet.shade.edge": "rgba(50, 85, 120, 0.55)", "facet.shade.inner": "rgba(255, 255, 255, 0.35)",
    # text on the bed
    "text.value": "#0c1721", "text.key": "#2a3f50", "text.tertiary": "#31455a", "field.edge": "#4a6072",
    "field.bed": "rgba(250, 252, 255, 0.72)", "field.fill": "rgba(40, 90, 140, 0.18)",
    # in-view buttons: pale polished glass instead of obsidian
    "obsidian.top": "#f7fafd", "obsidian.bottom": "#c0d0dd", "obsidian.bounce": "rgba(140, 185, 235, 0.35)",
    "obsidian.edge": "rgba(255, 255, 255, 0.85)", "obsidian.hover.edge": "rgba(30, 75, 120, 0.75)",
    "obsidian.keyline": "rgba(36, 62, 88, 0.60)", "obsidian.lit": "rgba(255, 255, 255, 0.95)",
    "obsidian.reflect": "rgba(255, 255, 255, 0.60)",
    # main-L slabs and flat controls
    "slab.base": "rgba(226, 236, 245, 0.88)", "slab.fill": "rgba(255, 255, 255, 0.35)",
    "slab.edge": "rgba(46, 82, 114, 0.38)", "slab.top": "rgba(255, 255, 255, 0.85)",
    "slab.bottom": "rgba(36, 66, 96, 0.20)", "slab.hover": "rgba(255, 255, 255, 0.50)",
    "slab.hover.edge": "rgba(30, 75, 120, 0.70)", "slab.down": "rgba(56, 92, 128, 0.30)",
    "slab.down.top": "#7a93a7", "slab.down.bottom": "rgba(255, 255, 255, 0.65)",
    "flat.rule": "rgba(40, 70, 100, 0.28)", "flat.hover": "rgba(255, 255, 255, 0.45)",
    "flat.hover.edge": "rgba(30, 75, 120, 0.55)", "flat.down": "rgba(56, 92, 128, 0.28)",
    # on and focused: the same amber, a darker blue-grey latch and a dark outline round the ring (white vanishes)
    "latch.fill": "#9fb4c5", "latch.top": "#b9cad8", "latch.edge": "#5f7a90",
    "row.pick": "#b4c7d6", "row.stripe": "rgba(20, 60, 100, 0.05)", "band.head": "rgba(20, 60, 100, 0.10)",
    "tint.shape": "#6a3a00", "tint.cut": "#084981", "tint.scene": "#881d15", "tint.sim": "#124781", "tint.data": "#0b532c",
    "tint.lamp": "#604100",
    "latch.mark.edge": "#3d2600", "focus.outline": "#0c1721",
    "border.focus": "#9a4f00",  # the stylesheet's focus edge: the amber's own hue, deep enough for 3:1
    # panels, menus and dialogs the stylesheet draws
    "bg.app": "#d3dee8", "bg.header": "#e2eaf1", "bg.panel": "#e7eef4", "bg.raised": "#f0f5f9",
    "bg.input": "#f7fafc", "bg.button": "#d0dce6", "bg.button.hover": "#c1d1de", "bg.tool": "#e2eaf1",
    "bg.tab": "#d9e3ec", "bg.tab.active": "#f0f5f9", "bg.hover": "#ccd9e5", "bg.card": "#e2eaf1",
    "bg.stage": "#8d98a2", "bg.track": "rgba(255, 255, 255, 0.40)",
    "border": "#a6b9c9", "border.strong": "#5f7586", "area.outline": "#a6b9c9",
    "text": "#0c1721", "text.hi": "#000000", "text.dim": "#2a3f50", "text.faint": "#3c5163",
    "text.disabled": "#5f7182", "text.link": "#0a4f8a",
    "accent.soft": "rgba(20, 60, 100, 0.12)", "accent.fill": "#9fb4c5", "button.main": "#24516f", "button.main.ink": "#ffffff",
    # live data and states, deep enough to read on pale glass (same hues as Dark)
    "accent": "#006a85", "active": "#006a85", "signal": "#006a85", "tl.playhead": "#006a85", "select": "#1a5f94",
    "state.cooking": "#8f4700", "state.stale": "#4a5c6d", "state.asleep": "#4a5c6d", "state.cached": "#044a2b",
    "state.warning": "#574100", "state.error": "#8c1611", "state.live": "#b0300c", "state.agent": "#2b3f9a",
    "solver.rigid": "#5b2bb0", "solver.fluid": "#00628f", "solver.gas": "#8f4300", "solver.cloth": "#7e4a00",
    "pipe.poly": "#05604b", "pipe.splat": "#8a1d5a",
    "pipe.poly.soft": "rgba(5, 96, 75, 0.12)", "pipe.splat.soft": "rgba(138, 29, 90, 0.12)",
    "rig.room": "#4c5d6d", "rig.left": "#0a5a96", "rig.right": "#9c4208", "rig.middle": "#3d6410", "rig.near": "#6f5a00", "rig.limit": "#b02818", "rig.onion.before": "#006a85",
    "rig.onion.after": "#8a2a84", "rig.muscle": "#9a4114",
    "rig.pin": "#1b6b3c", "rig.ghost": "#6a3fc0", "ghost.ok": "#1b6b3c", "ghost.off": "#a83a0c", "ghost.open": "#4c5d6d",
    "axis.x": "#b0182f", "axis.y": "#3f6b00", "axis.z": "#0d55b0",
    "node.back": "#dce6ee", "node.canvas": "rgba(255, 255, 255, 0.25)", "node.grid": "#c0cfdb",
    "node.body": "#f0f5f9", "flag.display": "#0d5fb8", "flag.template": "#9a2a8f",
}
# ink on the stage, checked on both ends of its gradient in both appearances (tests/app/test_gamma_appearance.py);
# they are part of CONTRAST_PAIRS, so the custom-colours page warns about them too
STAGE_PAIRS = [(fg, bg, need) for fg, need in (("vp.label", 4.5), ("vp.tank", 3.0), ("vp.cursor", 3.0),
                                               ("vp.wire", 3.0), ("vp.poly", 4.5), ("vp.splat", 4.5))
               for bg in ("vp.top", "vp.bottom")]


# Text roles and the backgrounds they may sit on. tests/app/test_design_system.py
# checks every pair against WCAG 2.2: 4.5:1 for body text (AA), 3:1 for
# large or bold labels and for non-text UI parts such as focus rings.
CONTRAST_PAIRS = [
    (fg, bg, 4.5)
    for fg in ("text", "text.dim", "text.faint", "active", "solver.rigid", "solver.fluid", "solver.gas", "pipe.poly", "pipe.splat",
               "state.cooking", "state.cached", "state.warning", "state.error")
    for bg in ("bg.app", "bg.panel", "bg.raised", "bg.input", "bg.tool", "bg.card")
] + [
    ("text", "bg.hover", 4.5), ("text.dim", "bg.hover", 4.5), ("text", "bg.button", 4.5),
    ("text.hi", "accent.fill", 4.5), ("text", "bg.tab", 4.5), ("text.dim", "bg.tab", 4.5),
    ("border.focus", "bg.input", 3.0), ("accent", "bg.app", 3.0),
    ("text.link", "bg.card", 4.5), ("text.link", "bg.panel", 4.5), ("text", "bg.hover", 4.5),
    ("axis.x", "bg.tab.active", 4.5), ("axis.y", "bg.tab.active", 4.5), ("axis.z", "bg.tab.active", 4.5),
    ("rig.room", "bg.app", 3.0), ("rig.near", "bg.app", 3.0), ("rig.limit", "bg.app", 3.0),
    ("rig.left", "bg.app", 3.0), ("rig.right", "bg.app", 3.0), ("rig.middle", "bg.app", 3.0),
    ("rig.room", "bg.panel", 3.0), ("rig.near", "bg.panel", 3.0), ("rig.limit", "bg.panel", 3.0),
    ("rig.onion.before", "bg.app", 3.0), ("rig.onion.after", "bg.app", 3.0), ("rig.muscle", "bg.app", 3.0),
    ("rig.pin", "bg.app", 3.0), ("rig.ghost", "bg.app", 3.0), ("ghost.ok", "bg.app", 3.0), ("ghost.off", "bg.app", 3.0),
    ("ghost.open", "bg.app", 3.0),
    ("flag.display", "node.body", 3.0), ("flag.template", "node.body", 3.0), ("state.warning", "node.body", 3.0),
] + [  # Gamma: every text role on the text bed over a white shot (the worst case), and the field edge
    (fg, "glass.textbed.worst", 4.5)
    for fg in ("text.value", "text.key", "text.tertiary", "state.cached", "state.warning", "state.error")
] + [("field.edge", "glass.textbed.worst", 3.0), ("signal", "glass.textbed.worst", 3.0),
      # the amber passes on its own, or (Light glass) through the dark edge drawn round it: 4th item = that edge
      ("latch.mark", "glass.textbed.worst", 3.0, "latch.mark.edge"), ("focus.ring", "glass.textbed.worst", 3.0, "focus.outline"),
    ("latch.mark", "latch.fill", 3.0, "latch.mark.edge"), ("text.value", "latch.fill", 4.5), ("text.value", "latch.top", 4.5), ("text.value", "row.pick", 4.5)] + [
    (f"tint.{k}", "glass.textbed.worst", 4.5) for k in ("shape", "cut", "scene", "sim", "data", "lamp")] + NODE_CONTRAST + STAGE_PAIRS  # fmt: skip

# Spacing follows a 4 px grid; every margin and gap in the app is one of these.
SPACING = (2, 4, 8, 12, 16, 24, 32)
# Type scale (px) with a ratio of about 1.15; four sizes cover the whole app.
TYPE_SCALE = (12, 13, 14, 15, 17)  # 12 px is the floor (Gamma bible); 14 and 17 are Stage's Rajdhani steps
# Smallest pointer target (px): the Gamma bible's 32 px, above WCAG 2.5.8's 24 px.
MIN_TARGET = 32


def stylesheet(t: dict = TOKENS) -> str:
    if THEME["name"] == "stage":  # the Gamma style paints the controls; the stylesheet keeps colours and spacing
        return strip_painted(_base_stylesheet(t) + stage_stylesheet(t))
    return _base_stylesheet(t)


# Controls that stage/gamma_style.GammaStyle paints in Stage (glass-look judges, 2026-12-15: stylesheets are the
# "web app" look). A stylesheet rule that sets a background or a border takes the painting away from the style, so
# in Stage those declarations are dropped from every rule that names one of these; colours, fonts, padding and
# sizes stay.
PAINTED = ("QPushButton", "QToolButton", "QMenu", "QLineEdit", "QComboBox", "QSpinBox", "QDoubleSpinBox",
           "QScrollBar", "QTabBar", "QToolTip", "QProgressBar", "QCheckBox", "QRadioButton")
_PAINT_PROPS = ("background", "border", "image")


def strip_painted(qss: str) -> str:
    """qss without the background/border declarations of rules about the PAINTED controls."""
    out = []
    names = re.compile(r"\b(" + "|".join(PAINTED) + r")\b")
    for block in qss.split("}"):
        if "{" not in block:
            out.append(block)
            continue
        sel, _, body = block.partition("{")
        if not names.search(sel):
            out.append(block + "}")
            continue
        if "::" in sel and "menu-indicator" not in sel:
            continue  # sub-controls (menu rows, tabs, scroll bar parts): any box there takes over the painting
        if re.search(r"\b(QMenu|QToolTip)\b", sel):
            continue  # menus and tooltips are the style's own: their padding would hand the rows back to the sheet
        keep = [d for d in body.split(";") if d.strip() and not (d.strip().split(":")[0].strip().startswith(_PAINT_PROPS)
                and "menu-indicator" not in sel)]
        if keep:
            out.append(sel + "{" + ";".join(keep) + "; }")
    return "".join(out)


def _for_sidebar(sheet: str) -> str:
    """The rules for panels in a drawer hold for the same panels in the sidebar: each is said once, for both."""
    out = []
    for block in sheet.split("}"):
        sel, brace, body = block.partition("{")
        if brace and "QFrame#stageDrawer" in sel:
            sel = sel.rstrip() + ", " + re.sub(r"/\*.*?\*/", "", sel, flags=re.S).strip().replace("QFrame#stageDrawer", "QWidget#stageSidebar") + " "
        out.append(sel + brace + body)
    return "}".join(out)


def stage_stylesheet(t: dict = TOKENS) -> str:
    """What Stage adds over the shared rules: 24 px rows, steel edges, tabular numbers."""
    return _for_sidebar(_stage_rules(t))


def _stage_rules(t: dict) -> str:
    row = t["size.row"]
    return f"""
QMainWindow, QWidget#central {{ background: {t["bg.stage"]}; }}
QFrame#area {{ border: 1px solid {t["border.glass"]}; }}
QFrame#areaHeader {{ min-height: {row}px; max-height: {row}px; border-bottom: 1px solid {t["border"]}; }}
QLabel#areaTitle {{ font-weight: 600; }}
QDoubleSpinBox, QSpinBox {{ font-family: {t["font.mono"]}; }}
QPushButton, QToolButton {{ min-height: 20px; }}
QToolButton#icon, QToolButton#ghost {{ min-height: 0; }}
QTreeWidget::item, QListWidget::item {{ min-height: {row - 4}px; }}
QMenu {{ background: {t["glass.menu"]}; border: 1px solid {t["rim.outer.shade"]}; border-top: 1px solid {t["rim.outer"]};
    border-radius: 0; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 10px; border-radius: 0; border-left: 2px solid transparent; }}
QMenu::item:selected {{ background: {t["accent.soft"]}; color: {t["text.hi"]}; border-left: 2px solid {t["text.value"]}; }}
QMenu::tearoff {{ height: 5px; margin: 0 8px 3px 8px; border-top: 1px dashed {t["border.glass"]}; }}
QFrame#palettePopup {{ background: transparent; border: none; }}
QFrame#palettePopup QLineEdit {{ background: {t["bg.input"]}; }}
QFrame#palettePopup QListWidget::item:selected {{ background: {t["accent.soft"]}; color: {t["text.hi"]};
    border-left: 2px solid {t["text.value"]}; }}
QToolTip {{ border: 1px solid {t["rim.outer"]}; background: {t["glass.fallback"]}; color: {t["text.value"]}; }}
QLabel#stageScene {{ font-size: {t["size.md"]}px; font-weight: 600; color: {t["text.hi"]}; }}
QLabel#stageSaved, QLabel#stageCook, QLabel#stageSoon {{ font-size: {t["size.xs"]}px; color: {t["text.dim"]}; }}
QLabel#stageCache {{ font-size: {t["size.xs"]}px; font-family: {t["font.mono"]}; color: {t["text.dim"]}; }}
QToolButton#stageFrame {{ font-family: {t["font.mono"]}; }}
/* drawers: glass slots over the shot; the panels inside drop their own fills so the shot glows through */
QLabel#drawerTitle {{ font-size: {t["size.md"]}px; font-weight: 600; color: {t["text.hi"]}; }}
QLabel#drawerCaption {{ font-size: {t["size.xs"]}px; font-family: {t["font.mono"]}; color: {t["text.dim"]};
    letter-spacing: 1px; padding: 0 8px 2px 0; }}
QFrame#stageDrawer QFrame#area, QFrame#stageDrawer QFrame#panel, QFrame#stageDrawer QWidget#panel,
QFrame#stageDrawer QTreeWidget, QFrame#stageDrawer QListWidget, QFrame#stageDrawer QScrollArea,
QFrame#stageDrawer QScrollArea > QWidget > QWidget, QFrame#stageDrawer QStackedWidget, QFrame#stageDrawer QTabWidget::pane, QFrame#stageDrawer QTabWidget > QStackedWidget > QWidget {{
    background: transparent; border: none; }}
QFrame#stageDrawer QTabBar {{ background: transparent; }}
QFrame#stageDrawer QTabBar::tab {{ background: transparent; border-bottom: 2px solid transparent; }}
QFrame#stageDrawer QTabBar::tab:selected {{ background: {t["accent.soft"]}; border-bottom: 2px solid {t["accent"]}; }}
QFrame#stageDrawer QFrame#areaHeader {{ background: transparent; border: none; border-bottom: 1px solid {t["border"]}; }}
QFrame#stageDrawer QGraphicsView {{ background: transparent; border: none; }}
QFrame#stageDrawer QFrame#propPanel {{ background: {t["glass.bed"]}; }}
QFrame#stageDrawer QFrame#propTabs {{ background: rgba(4, 7, 11, 0.28); border-right: 1px solid {t["border"]}; }}
QFrame#stageDrawer QTreeWidget::item:selected {{ background: {t["accent.soft"]}; border-left: 2px solid {t["text.value"]}; }}
QMainWindow::separator:hover {{ background: {t["rim.outer"]}; }}
QFrame#viewportFrame {{ border: none; }}  /* the view is frameless: the shot runs edge to edge (Gamma) */
QFrame#stageDrawer QTreeWidget::item:selected:!first {{ border-left: none; }}
QWidget#sideObjects QTreeWidget {{ alternate-background-color: {t["row.stripe"]}; }}
QWidget#sideObjects QTreeWidget::item:selected {{ background: {t["row.pick"]}; color: {t["text.hi"]}; border-left: 3px solid {t["latch.mark"]}; }}
QWidget#sideObjects QTreeWidget::item:selected:!first {{ border-left: none; }}
QWidget#sideObjects QTreeView::branch:selected {{ background: {t["row.pick"]}; }}
QFrame#stageDrawer QDoubleSpinBox, QFrame#stageDrawer QSpinBox, QFrame#stageDrawer QLineEdit,
QFrame#stageDrawer QComboBox {{ background: {t["glass.bed"]}; border: 1px solid {t["border.strong"]}; }}
QFrame#stageDrawer QDoubleSpinBox:focus, QFrame#stageDrawer QSpinBox:focus, QFrame#stageDrawer QLineEdit:focus,
QFrame#stageDrawer QComboBox:focus {{ background: {t["accent.soft"]}; border: 1px solid {t["border.focus"]}; }}
"""


def _base_stylesheet(t: dict) -> str:
    r, ra = t["radius"], t["radius.area"]
    return f"""
* {{ font-family: {t["font.ui"]}; font-size: {t["size.sm"]}px; color: {t["text"]}; }}
QMainWindow, QWidget#central {{ background: {t["bg.app"]}; }}
QMainWindow::separator {{ background: {t["bg.app"]}; width: 4px; height: 4px; }}
QMainWindow::separator:hover {{ background: {t["accent"]}; }}
QDockWidget > QWidget {{ background: {t["bg.panel"]}; border: none;
    border-bottom-left-radius: {ra}px; border-bottom-right-radius: {ra}px; }}

/* areas: each editor is a rounded block with its own header, like Blender */
QFrame#area {{ background: {t["bg.panel"]}; border: 1px solid {t["area.outline"]}; border-radius: {ra}px; }}
QFrame#areaHeader {{ background: {t["bg.header"]}; border: none; border-bottom: 1px solid {t["bg.app"]};
    border-top-left-radius: {ra}px; border-top-right-radius: {ra}px; }}
QLabel#areaTitle {{ color: {t["text"]}; }}
QFrame#panel, QWidget#panel {{ background: {t["bg.panel"]}; border: none; }}
QFrame#viewportFrame {{ background: {t["vp.bottom"]}; border: 1px solid {t["area.outline"]}; border-radius: {ra}px; }}

/* tabbed areas (outliner | activity) */
QTabBar {{ background: {t["bg.app"]}; }}
QTabBar::tab {{ background: {t["bg.tab"]}; color: {t["text.dim"]}; padding: 4px 12px; border: none;
    border-bottom-left-radius: {r}px; border-bottom-right-radius: {r}px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: {t["bg.panel"]}; color: {t["text.hi"]}; }}
QTabBar::tab:hover {{ color: {t["text"]}; }}

/* top bar */
QFrame#topbar {{ background: {t["bg.tab"]}; border: none; }}
QToolButton#menu {{ background: transparent; border: none; border-radius: {r}px; padding: 4px 6px; color: {t["text"]}; }}
QToolButton#menu:hover, QToolButton#menu:open {{ background: {t["bg.button"]}; }}
QToolButton#menu::menu-indicator {{ image: none; width: 0; }}
QToolButton#tab {{ background: {t["bg.tab"]}; border: none; color: {t["text.dim"]}; padding: 5px 10px;
    border-top-left-radius: {r}px; border-top-right-radius: {r}px; border-bottom-left-radius: 0; border-bottom-right-radius: 0; }}
QToolButton#tab:hover {{ color: {t["text"]}; }}
QToolButton#tab:checked {{ background: {t["bg.tab.active"]}; color: {t["text.hi"]}; }}
QToolButton#tab:disabled {{ color: {t["text.disabled"]}; }}
QToolButton#tab[pipeline="poly"]:checked {{ border-bottom: 2px solid {t["pipe.poly"]}; padding-bottom: 3px; }}
QToolButton#tab[pipeline="splat"]:checked {{ border-bottom: 2px solid {t["pipe.splat"]}; padding-bottom: 3px; }}
QFrame#tabGroup {{ background: {t["border"]}; max-width: 1px; min-width: 1px; margin: 7px 6px 5px 6px; }}
QLabel#tabGroupLabel {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; padding: 0 2px 6px 0; }}
QLabel#pipeChip {{ border-radius: {r}px; padding: 1px 6px; font-size: {t["size.xs"]}px; font-weight: 600; }}
QLabel#pipeChip[pipeline="poly"] {{ color: {t["pipe.poly"]}; background: {t["pipe.poly.soft"]}; }}
QLabel#pipeChip[pipeline="splat"] {{ color: {t["pipe.splat"]}; background: {t["pipe.splat.soft"]}; }}

/* character area: one output card per pipeline, the lit one belongs to the workspace you are in */
QFrame#outputCard {{ background: {t["bg.raised"]}; border: 1px solid transparent; border-left: 3px solid {t["border.strong"]};
    border-radius: {r}px; }}
QFrame#outputCard[lit="true"][pipeline="poly"] {{ border-left-color: {t["pipe.poly"]}; background: {t["bg.hover"]}; }}
QFrame#outputCard[lit="true"][pipeline="splat"] {{ border-left-color: {t["pipe.splat"]}; background: {t["bg.hover"]}; }}
QLabel#cardTitle {{ font-weight: 600; }}
QFrame#emptyState {{ background: {t["bg.raised"]}; border-radius: {ra}px; }}
QFrame#viewportHint {{ background: rgba(22, 22, 22, 0.82); border: 1px solid {t["border"]}; border-radius: {ra}px; }}

/* menus and tooltips (wcol_menu_back, wcol_menu_item, wcol_tooltip) */
QMenu {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {r}px; padding: 4px; }}
QMenu::item {{ padding: 4px 24px 4px 10px; border-radius: 3px; }}
QMenu::item:selected {{ background: {t["accent.fill"]}; color: {t["text.hi"]}; }}
QMenu::item:disabled {{ color: {t["text.disabled"]}; }}
QMenu::separator {{ height: 1px; background: {t["border"]}; margin: 4px 6px; }}
QMenu::icon {{ padding-left: 6px; }}
QMenu::tearoff {{ height: 7px; margin: 0 8px 3px 8px; border-top: 2px dotted {t["text.faint"]}; }}
QMenu::tearoff:selected {{ border-top: 2px dotted {t["text.hi"]}; }}
QToolTip {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; color: {t["text"]}; padding: 4px 8px; }}

/* lists (outliner, activity) */
QTreeWidget, QListWidget {{ background: {t["bg.panel"]}; border: none; outline: 0; padding: 2px; }}
QTreeWidget::item, QListWidget::item {{ padding: 2px 4px; min-height: 20px; }}
QTreeWidget::item:hover, QListWidget::item:hover {{ background: {t["bg.hover"]}; }}
QTreeWidget::item:selected, QListWidget::item:selected {{ background: {t["accent.soft"]}; color: {t["text.hi"]}; }}
QTreeView {{ show-decoration-selected: 1; selection-background-color: transparent; }}
QTreeView::branch {{ background: transparent; }}
QTreeView::branch:selected {{ background: {t["accent.soft"]}; }}

/* labels */
QLabel#dim {{ color: {t["text.dim"]}; }}
QLabel#faint {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; }}
QLabel#section {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; padding-top: 6px; }}
QLabel#title {{ font-size: {t["size.md"]}px; font-weight: 600; }}
QLabel#mono, QLabel#frame {{ font-family: {t["font.mono"]}; }}
QLabel#badge {{ border-radius: {r}px; padding: 1px 6px; font-size: {t["size.xs"]}px; font-weight: 600; }}
QLabel#fieldLabel {{ color: {t["text.dim"]}; }}

/* property panels (tui.panel_header / panel_back) */
QFrame#propPanel {{ background: {t["bg.raised"]}; border: none; border-radius: {r}px; }}
QToolButton#panelHeader {{ background: transparent; border: none; color: {t["text"]}; font-weight: 600;
    padding: 4px 2px; text-align: left; }}
QFrame#propTabs {{ background: {t["bg.tab"]}; }}
QToolButton#propTab {{ background: transparent; border: none; border-radius: {r}px; padding: 4px; }}
QToolButton#propTab:hover {{ background: {t["bg.button"]}; }}
QToolButton#propTab:checked {{ background: {t["accent.fill"]}; }}

/* fields (wcol_num, wcol_text): numbers sit on button grey, text on dark */
QDoubleSpinBox, QSpinBox {{
    background: {t["bg.button"]}; border: 1px solid {t["border"]}; border-radius: {r}px;
    padding: 2px 6px; min-height: 18px; selection-background-color: {t["accent.fill"]};
}}
QDoubleSpinBox:hover, QSpinBox:hover {{ background: {t["bg.button.hover"]}; }}
QDoubleSpinBox:focus, QSpinBox:focus {{ background: {t["bg.input"]}; border-color: {t["border.focus"]}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::up-button, QSpinBox::down-button {{ width: 0; border: none; }}
QLineEdit, QComboBox {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {r}px;
    padding: 3px 6px; selection-background-color: {t["accent.fill"]}; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {t["border.focus"]}; }}
QPlainTextEdit#lines {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {r}px; padding: 1px 3px;
    selection-background-color: {t["accent.fill"]}; }}
QPlainTextEdit#lines:focus {{ border-color: {t["border.focus"]}; }}

/* buttons (wcol_regular, wcol_toggle, wcol_toolbar_item) */
QPushButton, QToolButton {{ background: {t["bg.button"]}; border: 1px solid {t["border"]}; border-radius: {r}px;
    padding: 3px 10px; min-height: 18px; }}
QPushButton:hover, QToolButton:hover {{ background: {t["bg.button.hover"]}; }}
QPushButton:pressed, QToolButton:pressed, QToolButton:checked {{ background: {t["accent.fill"]}; color: {t["text.hi"]}; }}
QToolButton:disabled {{ color: {t["text.disabled"]}; }}
QPushButton[role="main"] {{ background: {t["button.main"]}; color: {t["button.main.ink"]}; font-weight: 600; }}
QPushButton[role="danger"] {{ background: {t["button.danger"]}; color: {t["button.danger.ink"]}; font-weight: 600; }}
QPushButton[role="main"]:disabled, QPushButton[role="danger"]:disabled {{ background: {t["bg.button"]}; color: {t["text.disabled"]}; }}
QLabel#prefHead {{ font-size: {t["size.md"]}px; font-weight: 600; color: {t["text.hi"]}; padding-bottom: 2px; }}
QLabel#prefGroup {{ color: {t["text.dim"]}; font-weight: 600; padding-top: 10px; }}
QLabel#prefNote, QLabel#prefSaid {{ color: {t["text.dim"]}; }}
QLabel#prefKey {{ font-size: {t["size.md"]}px; font-weight: 600; color: {t["text.hi"]}; background: {t["bg.input"]}; border-radius: {r}px; }}
QLabel#menuTitle {{ font-weight: 600; color: {t["text.hi"]}; background: transparent; }}
QLabel#dialogTitle {{ font-weight: 600; color: {t["text.hi"]}; }}
QLabel#dialogWords {{ color: {t["text"]}; }}
QToolButton#dialogClose {{ background: transparent; border: none; padding: 0; min-height: 0; }}
QToolButton#primary {{ background: {t["accent.fill"]}; color: {t["text.hi"]}; font-weight: 600; }}
QToolButton#icon {{ background: transparent; border: none; padding: 3px; min-height: 0; }}
QToolButton#icon:hover {{ background: {t["bg.button"]}; }}
QToolButton#icon:checked {{ background: {t["accent.fill"]}; }}
QToolButton#ghost {{ background: transparent; border: none; color: {t["text.dim"]}; padding: 3px 8px; }}
QToolButton#ghost:hover {{ background: {t["bg.button"]}; color: {t["text"]}; }}
QToolButton#toggle {{ background: {t["bg.button"]}; }}
QToolButton#toggle:checked {{ background: {t["accent.fill"]}; color: {t["text.hi"]}; }}
QToolButton#tool {{ background: {t["bg.tool"]}; border: none; border-radius: {r}px; padding: 4px; }}
QToolButton#tool:hover {{ background: {t["bg.button"]}; }}
QToolButton#tool:checked {{ background: {t["accent.fill"]}; }}
/* joined button rows, like Blender's aligned buttons */
QToolButton[seg="first"] {{ border-top-right-radius: 0; border-bottom-right-radius: 0; }}
QToolButton[seg="mid"] {{ border-radius: 0; border-left: none; }}
QToolButton[seg="last"] {{ border-top-left-radius: 0; border-bottom-left-radius: 0; border-left: none; }}

/* search */
QToolButton#palette {{ background: {t["bg.input"]}; border: 1px solid {t["border"]}; border-radius: {r}px;
    color: {t["text.faint"]}; padding: 3px 10px; text-align: left; }}
QToolButton#palette:hover {{ border-color: {t["border.strong"]}; color: {t["text.dim"]}; }}
QFrame#palettePopup {{ background: {t["bg.input"]}; border: 1px solid {t["border.strong"]}; border-radius: {ra}px; }}
QFrame#palettePopup QListWidget {{ background: transparent; border: none; }}
QFrame#palettePopup QListWidget::item {{ padding: 2px 4px; border-radius: 3px; }}
QFrame#palettePopup QListWidget::item:selected {{ background: {t["accent.fill"]}; color: {t["text.hi"]}; }}

/* progress (wcol_progress) and status bar */
QProgressBar#cook {{ background: {t["bg.input"]}; border: none; border-radius: 3px; max-height: 6px; }}
QProgressBar#cook::chunk {{ background: {t["state.cooking"]}; border-radius: 3px; }}
QStatusBar {{ background: {t["bg.tab"]}; color: {t["text.faint"]}; font-size: {t["size.xs"]}px; }}
QStatusBar QLabel {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; }}
QStatusBar::item {{ border: none; }}

/* scroll bars (wcol_scroll) */
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t["bg.button"]}; border-radius: 3px; min-height: 24px; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t["bg.button"]}; border-radius: 3px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
"""


def palette(t: dict = TOKENS):
    """A dark QPalette from the tokens, so widgets the stylesheet doesn't reach (message boxes, file dialogs,
    combo-box popups, tooltips) are dark too. The stylesheet sets light text everywhere; on the platform's light
    palette that text was unreadable on white (AI judge run, December 2026)."""
    from PySide6.QtGui import QColor, QPalette

    p = QPalette()
    roles = {
        QPalette.Window: "bg.panel", QPalette.WindowText: "text", QPalette.Base: "bg.input",
        QPalette.AlternateBase: "bg.raised", QPalette.Text: "text", QPalette.Button: "bg.button",
        QPalette.ButtonText: "text", QPalette.BrightText: "text.hi", QPalette.Highlight: "accent.fill",
        QPalette.HighlightedText: "text.hi", QPalette.ToolTipBase: "bg.raised", QPalette.ToolTipText: "text",
        QPalette.PlaceholderText: "text.faint", QPalette.Link: "text.link", QPalette.LinkVisited: "text.link",
        QPalette.Light: "border.strong", QPalette.Midlight: "bg.button", QPalette.Mid: "border",
        QPalette.Dark: "bg.app", QPalette.Shadow: "bg.app",
    }  # fmt: skip
    for role, key in roles.items():
        p.setColor(role, QColor(t[key]))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, QColor(t["text.disabled"]))
    return p


def apply_app_theme(app=None) -> None:
    """Fusion style + the dark palette + the stylesheet on the whole application, so every window, dialog
    and popup (including ones with no parent) wears the theme. Safe to call more than once."""
    from PySide6.QtWidgets import QApplication

    app = app or QApplication.instance()
    if app is None or app.property("orrunfx_theme") == THEME["name"]:
        return
    from . import fonts
    from .stage.gamma_style import install, uninstall
    from .stage.glass import filters_paused

    fonts.load()  # Rajdhani and JetBrains Mono, when their components are installed
    with filters_paused(app):
        if THEME["name"] == "stage":  # Gamma: one painter for every stock control (stage/gamma_style.py)
            install(app)
        else:
            uninstall(app)
            app.setStyle("Fusion")
        app.setPalette(palette())
        # Fusion puts stock icons on OK/Cancel; Blender-style dialogs have plain text buttons
        app.setStyleSheet(stylesheet() + "\nQDialogButtonBox { dialogbuttonbox-buttons-have-icons: 0; }\n")
    app.setProperty("orrunfx_theme", THEME["name"])


# -- live themes (Preferences > Themes and Interface > Resolution Scale) --------------------------------------------
FACTORY = CLASSIC  # the tokens as shipped; every theme starts from these

# Theme presets: token overrides over FACTORY (THEMES above holds classic and stage). Each must pass CONTRAST_PAIRS.
THEMES.update({
    "high_contrast": {  # orrun-fx: black surfaces, white text, bright outlines and a yellow focus ring
        "bg.app": "#000000", "bg.header": "#0d0d0d", "bg.panel": "#121212", "bg.raised": "#1e1e1e",
        "bg.input": "#000000", "bg.button": "#3a3a3a", "bg.button.hover": "#4d4d4d", "bg.tool": "#0d0d0d",
        "bg.tab": "#000000", "bg.tab.active": "#1e1e1e", "bg.hover": "#2a2a2a", "bg.card": "#0d0d0d",
        "border": "#8a8a8a", "border.strong": "#bdbdbd", "border.focus": "#ffd400",
        "text": "#ffffff", "text.hi": "#ffffff", "text.dim": "#e6e6e6", "text.faint": "#cfcfcf",
        "text.link": "#a8c8ff", "text.disabled": "#8f8f8f", "accent": "#2f6fd6",
    },
})  # fmt: skip

SCALED = ("size.xs", "size.sm", "size.md", "size.lg", "space.1", "space.2", "space.3", "radius", "radius.area")


def build_tokens(theme: str = "classic", colours: dict | None = None, scale: float = 1.0,
                 appearance: str = "dark") -> dict:
    """The tokens for a theme preset, the Light stage over it (appearance "light"; resolve "system" with
    resolve_appearance first), the user's own colours over that, and sizes times the resolution scale."""
    t = dict(FACTORY)
    preset = THEMES.get(theme, {})
    t.update(preset)
    if appearance == "light":
        t.update(LIGHT_STAGE)
        if theme == "stage":
            t.update(LIGHT_GLASS)
    own = {k: v for k, v in (colours or {}).items()
           if k in FACTORY and isinstance(FACTORY[k], str) and FACTORY[k].startswith("#")}
    t.update(own)
    for k, src in STAGE_INK.items():  # dark ink follows the text roles, the user's own text colours included
        if k not in preset and k not in own and appearance != "light":
            t[k] = t[src]
    for k in SCALED:  # from the preset's own value (Stage: square corners stay 0)
        t[k] = 0 if t[k] == 0 else max(1, round(t[k] * scale))
    return t


def resolve_appearance(choice: str) -> str:
    """"dark" or "light" for an Appearance choice; "system" asks Qt for the computer's colour scheme (dark when
    it is unknown, as on most Linux desktops without a portal)."""
    if choice != "system":
        return "light" if choice == "light" else "dark"
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.instance() is not None and QGuiApplication.styleHints().colorScheme() == Qt.ColorScheme.Light:
            return "light"
    except (ImportError, AttributeError):  # no Qt, or Qt older than 6.5
        pass
    return "dark"


def use_theme(name: str) -> list[str]:
    """Wear a theme preset as shipped (no custom colours, scale 1); "stage" also turns on the Stage stylesheet."""
    if name not in THEMES:
        raise ValueError(f"unknown theme {name!r}; choose from {', '.join(THEMES)}")
    changed = set_tokens(build_tokens(name, appearance=THEME["appearance"]))
    THEME["name"] = name
    return changed


def set_tokens(t: dict) -> list[str]:
    """Change TOKENS in place (every module that imported it sees the new values); the keys that changed."""
    changed = [k for k, v in t.items() if TOKENS.get(k) != v]
    TOKENS.update(t)
    if changed:
        TOKENS_VERSION[0] += 1  # painters that cache what they read from TOKENS read it again
    return changed


def refresh_app_theme(app=None) -> None:
    """Put the current TOKENS on the whole application again (after set_tokens)."""
    from PySide6.QtWidgets import QApplication

    app = app or QApplication.instance()
    if app is None:
        return
    from .stage.glass import filters_paused

    app.setProperty("orrunfx_theme", None)
    apply_app_theme(app)
    with filters_paused(app):
        for w in app.topLevelWidgets():
            if w.styleSheet():  # windows that set the stylesheet themselves (MainWindow) get the new one
                w.setStyleSheet(stylesheet())
            w.update()


def contrast_failures(t: dict, pairs: list | None = None) -> list[str]:
    """CONTRAST_PAIRS (or the given pairs) a token set fails (for custom colours: the page warns, as tests do for
    presets)."""
    def lum(hexcol: str) -> float:
        c = [int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    def ok(c: str) -> bool:
        return c.startswith("#") and len(c) == 7

    def ratio(a: str, b: str) -> float:
        hi, lo = sorted((lum(a), lum(b)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    out = []
    for fg, bg, need, *edge in CONTRAST_PAIRS if pairs is None else pairs:
        a, b = t.get(fg, ""), t.get(bg, "")
        if not (ok(a) and ok(b)):
            continue
        r = ratio(a, b)
        if r < need and edge:  # a rimmed mark: the rim must stand off the background and the mark off the rim
            e = t.get(edge[0], "")
            if ok(e) and ratio(e, b) >= need and ratio(e, a) >= need:
                continue
        if r < need:
            out.append(f"{fg} on {bg}: {r:.2f}:1, needs {need}:1")
    return out
