# SPDX-License-Identifier: GPL-3.0-or-later
"""Design tokens and the Qt stylesheet built from them.

The look follows Blender's default theme (GPL-2.0-or-later, Blender Authors),
release/datafiles/userdef/userdef_default_theme.c at commit
065ab41fcccc5451775000235a745af0d48f4cb2. Each value notes the theme field it
comes from; values marked "Orrastra" are our own, mostly where Blender's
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
    "bg.hover": "#3a3a3a",  # list row hover (Orrastra)
    "bg.card": "#262626",  # Orrastra: dialogs drawn over the window (start screen)
    "border": "#3d3d3d",  # wcol_*.outline
    "border.strong": "#545454",  # Orrastra: outline on raised surfaces
    "border.focus": "#4772b3",  # wcol_*.inner_sel
    "area.outline": "rgba(255, 255, 255, 0.06)",  # tui.editor_outline
    # text
    "text": "#e6e6e6",  # wcol_*.text
    "text.hi": "#ffffff",  # wcol_*.text_sel
    "text.dim": "#c2c2c2",  # Orrastra: secondary labels
    "text.faint": "#a8a8a8",  # Orrastra: hints (Blender's #989898 is below 4.5:1 on panels)
    "text.link": "#8fb3ff",  # Orrastra: links (the accent is too dark for text on dark panels)
    "text.disabled": "#7a7a7a",  # Orrastra: disabled controls (WCAG exempts them)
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
    "accent.fill": "#4772b3",  # Orrastra: backgrounds of pressed, checked and selected items (white text sits on it)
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
    "state.stale": "#a8a8a8",  # Orrastra (Stage): stale or frozen, drawn as a hollow diamond
    "state.asleep": "#a8a8a8",  # a sleeping sim, drawn as a hollow circle
    "state.live": "#ff5a36",  # the red dot: only the Rendered view and a live render
    "state.agent": "#9fb8ff",  # an AI agent is acting
    # characters
    "pipe.poly": "#5fd4b4",
    "flesh.muscles": "#a8463f",  # the Flesh verb's layers: muscle and bone under a character's skin
    "flesh.bones": "#e6dcc4",
    "flesh.fat": "#f0d48c",
    "flesh.breasts": "#f0c98c",
    "char.clay": "#c9bcb1",  # Orrastra: a character's posed mesh in the viewport (neutral sculpting clay)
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
    # ink drawn straight on the stage, no panel under it: the tank's edges (front, back), words under Shader
    # Check's spheres and the groom brush. Each preset derives them from its text roles (STAGE_INK); the Light
    # appearance swaps them for dark ink
    "vp.tank": "#c2c2c2", "vp.tank.back": "#a8a8a8", "vp.matte": "#000000", "vp.label": "#c2c2c2", "vp.cursor": "#e6e6e6",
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
    # what a control can be painted instead of its side's colour (saved in the character as the colour itself, so every theme shows the same)
    "rig.pick.cyan": "#4cc6e0", "rig.pick.amber": "#f5a82e", "rig.pick.green": "#5fd38a", "rig.pick.pink": "#d77ad0", "rig.pick.blue": "#7fb3ff",
    "rig.dot.edge": "rgba(0, 0, 0, 0.78)",  # round a dot on the head and hand pictures
    "rig.dot.track": "rgba(0, 0, 0, 0.47)",  # under the lines that show how far a dot goes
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
    "node.canvas": "#1d1d1d",  # the fill behind the node network and the pattern canvas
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
    # Stage materials (docs: "Orrun FX design system: Stage"); Classic keeps them for the overlays it shares
    "bg.stage": "#05080c",  # behind the shot
    "size.row": 24,  # rows, buttons and top bars
    "panel.edge": "#4a4a4a",  # the thin edge of a panel, and the line between its parts
    "button.pad": 5,  # px of a button's face above and below its words (the click target stays MIN_TARGET)
    "motion.drawer": 160,  # ms, a drawer sliding in
    "bg.track": "#1d1d1d",  # the timeline's track
    # the Stage's own values; Classic never draws them
    "font.label": "Inter, 'Segoe UI Variable Text', 'Segoe UI', sans-serif",  # labels, buttons and headings
    "font.readout": "Inter, 'Segoe UI Variable Text', 'Segoe UI', sans-serif",  # every number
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
    # a group of settings: a raised box with a soft shadow; a drag slider and its knob (slider_field.py)
    "card": "#3d3d3d", "card.edge": "#484848", "card.shadow": "rgba(0, 0, 0, 0.35)", "field.line": "#545454",
    "slider.track": "#1d1d1d", "slider.fill": "#4772b3", "slider.knob": "#e6e6e6", "slider.knob.edge": "#1d1d1d",
    # buttons: slabs on the bars, flat on the panels. Cyan is live data only, amber means "on or focused" (owner, 2026-12-14)
    "slab.base": "rgba(6, 12, 18, 0.72)",
    "slab.edge": "rgba(235, 245, 255, 0.22)",
    "slab.hover": "rgba(255, 255, 255, 0.10)", "slab.hover.edge": "rgba(235, 245, 255, 0.55)",
    "slab.down": "rgba(0, 0, 0, 0.45)",
    "flat.rule": "rgba(235, 245, 255, 0.14)", "flat.hover": "rgba(255, 255, 255, 0.08)",
    "flat.down": "rgba(0, 0, 0, 0.45)",
    # what is on: a warm fill with an amber edge. Warnings are yellow and always carry their mark and word
    "latch.fill": "#2b3c4b", "latch.edge": "#8ba0b2",
    "row.pick": "#33475a", "row.stripe": "rgba(255, 255, 255, 0.025)",
    # what an icon in the sidebar stands for: a shape, something cut out of one, the scene, simulation, data, a lamp
    "tint.shape": "#ffb765", "tint.cut": "#a9d5ff", "tint.scene": "#ff9d96", "tint.sim": "#7db6ff", "tint.data": "#79dd9b",
    "tint.lamp": "#ffd08a",
    "latch.mark": "#ff9f2e",
    "focus.ring": "#ff9f2e", "focus.outline": "#ffffff",
    "l.arm": 48,  # the thickness of the two bars
}

# The node look (node networks N1, render/node_look.py): gray cards, family colours, wire colours. One set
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
        # surfaces (Arc, 2026-12-27): neutral grays, no tint. The gaps between areas are the darkest, then the panels, then
        # the boxes that group settings, then the controls: each step up is a step lighter
        "bg.app": "#1c1c1c", "bg.header": "#2e2e2e", "bg.panel": "#2b2b2b", "bg.raised": "#373737",
        "bg.input": "#212121", "bg.button": "#4c4c4c", "bg.button.hover": "#5a5a5a", "bg.tool": "#2e2e2e",
        "bg.tab": "#212121", "bg.tab.active": "#373737", "bg.hover": "#434343", "bg.card": "#2e2e2e",
        "border": "#1c1c1c", "border.strong": "#5c5c5c", "border.focus": "#ff9f2e", "area.outline": "#1c1c1c",
        "card": "#373737", "card.edge": "#444444", "card.shadow": "rgba(0, 0, 0, 0.42)",  # a group of settings
        # text
        "text": "#e4e4e4", "text.dim": "#c4c4c4", "text.faint": "#ababab", "text.link": "#8fd6ff",
        "text.disabled": "#7d7d7d", "text.value": "#f2f2f2", "text.key": "#cbcbcb", "text.tertiary": "#ababab",
        # cyan is live data; focus and "on" are amber
        "accent": "#38e0ff",  # painted live data only (playheads, cache bars); never a fill or an edge in the QSS
        "accent.soft": "rgba(255, 255, 255, 0.10)", "accent.fill": "#5a5a5a",
        "button.main": "#ff9f2e", "button.main.ink": "#1a1206",
        "active": "#38e0ff", "select": "#2a8fc4",
        # states: each has its own colour and shape
        "state.cooking": "#ffb347", "state.stale": "#b6b6b6", "state.asleep": "#b6b6b6",
        "state.cached": "#41e29a", "state.warning": "#ffd23f", "state.error": "#ff8f8f",
        "tl.playhead": "#38e0ff", "bg.track": "#212121",
        # the empty studio behind the shot
        "vp.top": "#404040", "vp.bottom": "#363636", "vp.grid": "#4b4b4b", "vp.grid.major": "#585858",
        "geo.display": "#b9b9b9", "geo.wire": "#2a2a2a",
        "node.back": "#212121", "node.canvas": "#212121", "node.grid": "#2c2c2c", "node.body": "#373737",
        "radius": 4, "radius.area": 6,
        "size.xs": 12, "size.sm": 12, "size.md": 13, "size.lg": 15,
        "size.row": 32,  # every click target is at least 32 px (MIN_TARGET)
        "bg.stage": "#1c1c1c",
        "panel.edge": "#444444", "axis.x": "#ff8296",
        # controls
        "field.bed": "#212121", "field.edge": "#8e8e8e", "field.line": "#4f4f4f", "field.fill": "rgba(255, 159, 46, 0.30)",
        "slider.track": "#1f1f1f", "slider.fill": "#e8912a", "slider.knob": "#d9d9d9", "slider.knob.edge": "#1c1c1c",
        "slab.base": "#4c4c4c", "slab.edge": "#5c5c5c", "slab.hover": "#5a5a5a", "slab.hover.edge": "#6e6e6e",
        "slab.down": "#3a3a3a", "flat.rule": "#454545", "flat.hover": "rgba(255, 255, 255, 0.08)",
        "flat.down": "rgba(0, 0, 0, 0.28)",
        "latch.fill": "#4a3b28", "latch.edge": "#ff9f2e",
        "row.pick": "#4d4d4d", "row.stripe": "rgba(255, 255, 255, 0.022)",
        "sel.line": "#ffffff", "sel.keyline": "rgba(20, 20, 20, 0.85)",  # selection: white + keyline + brackets
    },
}
THEME = {"name": "classic", "appearance": "dark"}

# Appearance (Preferences > Themes > Appearance; bible "Gamma", owner 2026-12-13/14): a user setting, never driven
# by the scene. Dark is the look. Light swaps the stage (the empty studio behind the shot and the ink drawn
# straight on it) and, in Stage, the panels (LIGHT_PANELS).
# "system" follows the computer's dark/light setting.
STAGE_INK = {"vp.tank": "text.dim", "vp.tank.back": "text.faint", "vp.label": "text.dim", "vp.cursor": "text",
             "vp.wire": "text.dim"}
LIGHT_STAGE = {
    # a mid, cool studio (owner 2026-12-14: the first pale one was far too bright and hid the floor grid)
    "vp.top": "#a9b3bc", "vp.bottom": "#8d98a2",
    "vp.grid": "#7a8590", "vp.grid.major": "#5f6b76",
    "vp.tank": "#1f282f", "vp.tank.back": "#36424c", "vp.label": "#0b1218", "vp.cursor": "#05090c",
    "vp.wire": "#1f282f", "vp.heat.nodata": "#5c6066",
    "geo.points": "#0b3f66", "geo.template": "#4a2290",  # node overlays: the pale defaults vanish on a light stage
}
# Light panels: the same steps as Dark, in light neutral grays (Stage only; Classic and High Contrast keep their panels
# and change the stage alone). Panel, box, field and button each stand apart without a tint.
LIGHT_PANELS = {
    "bg.app": "#c4c4c4", "bg.header": "#dedede", "bg.panel": "#dcdcdc", "bg.raised": "#ebebeb",
    "bg.input": "#f7f7f7", "bg.button": "#fafafa", "bg.button.hover": "#ffffff", "bg.tool": "#dedede",
    "bg.tab": "#cfcfcf", "bg.tab.active": "#ebebeb", "bg.hover": "#e4e4e4", "bg.card": "#e3e3e3",
    "bg.stage": "#a0a0a0", "bg.track": "#cdcdcd",
    "border": "#b0b0b0", "border.strong": "#767676", "area.outline": "#b0b0b0", "panel.edge": "#b2b2b2",
    "card": "#ebebeb", "card.edge": "#cccccc", "card.shadow": "rgba(0, 0, 0, 0.18)",
    # text
    "text": "#1a1a1a", "text.hi": "#000000", "text.dim": "#333333", "text.faint": "#3d3d3d",
    "text.disabled": "#7a7a7a", "text.link": "#0a4f8a", "text.value": "#141414", "text.key": "#333333", "text.tertiary": "#4a4a4a",
    # controls
    "field.bed": "#f7f7f7", "field.edge": "#6e6e6e", "field.line": "#b0b0b0", "field.fill": "rgba(214, 120, 20, 0.28)",
    "slider.track": "#bcbcbc", "slider.fill": "#d67814", "slider.knob": "#ffffff", "slider.knob.edge": "#6e6e6e",
    "slab.base": "#f0f0f0", "slab.edge": "#a6a6a6", "slab.hover": "#ffffff", "slab.hover.edge": "#767676",
    "slab.down": "#c4c4c4", "flat.rule": "#b2b2b2", "flat.hover": "rgba(255, 255, 255, 0.45)", "flat.down": "rgba(0, 0, 0, 0.14)",
    # on and focused: the same amber, deep enough to read on light gray
    "latch.fill": "#f3dcbf", "latch.edge": "#a04f00", "latch.mark": "#a04f00", "focus.ring": "#a04f00", "focus.outline": "#1a1a1a",
    "border.focus": "#9a4f00", "row.pick": "#c6c6c6", "row.stripe": "rgba(0, 0, 0, 0.030)",
    "accent.soft": "rgba(0, 0, 0, 0.09)", "accent.fill": "#bcbcbc", "button.main": "#a04f00", "button.main.ink": "#ffffff",
    "tint.shape": "#6a3a00", "tint.cut": "#084981", "tint.scene": "#881d15", "tint.sim": "#124781", "tint.data": "#0b532c",
    "tint.lamp": "#604100",
    # live data and states, deep enough to read on light gray (same hues as Dark)
    "accent": "#00566c", "active": "#00566c", "signal": "#00566c", "tl.playhead": "#00566c", "select": "#1a5f94",
    "state.cooking": "#7a3c00", "state.stale": "#4a5c6d", "state.asleep": "#4a5c6d", "state.cached": "#044a2b",
    "state.warning": "#574100", "state.error": "#861510", "state.live": "#b0300c", "state.agent": "#2b3f9a",
    "solver.rigid": "#5b2bb0", "solver.fluid": "#005278", "solver.gas": "#7a3900", "solver.cloth": "#7e4a00",
    "pipe.poly": "#045240",
    "rig.room": "#4c5d6d", "rig.left": "#0a5a96", "rig.right": "#9c4208", "rig.middle": "#3d6410", "rig.near": "#6f5a00", "rig.limit": "#b02818", "rig.onion.before": "#00566c",
    "rig.onion.after": "#8a2a84", "rig.muscle": "#9a4114",
    "rig.pin": "#1b6b3c", "rig.ghost": "#6a3fc0", "ghost.ok": "#1b6b3c", "ghost.off": "#a83a0c", "ghost.open": "#4c5d6d",
    "axis.x": "#b0182f", "axis.y": "#3f6b00", "axis.z": "#0d55b0",
    "node.back": "#bdbdbd", "node.canvas": "#bdbdbd", "node.grid": "#aeaeae",
    "node.body": "#e2e2e2", "flag.display": "#0d5fb8", "flag.template": "#9a2a8f",
}
# ink on the stage, checked on both ends of its gradient in both appearances (tests/app/test_gamma_appearance.py);
# they are part of CONTRAST_PAIRS, so the custom-colours page warns about them too
STAGE_PAIRS = [(fg, bg, need) for fg, need in (("vp.label", 4.5), ("vp.tank", 3.0), ("vp.cursor", 3.0),
                                               ("vp.wire", 3.0))
               for bg in ("vp.top", "vp.bottom")]


# Text roles and the backgrounds they may sit on. tests/app/test_design_system.py
# checks every pair against WCAG 2.2: 4.5:1 for body text (AA), 3:1 for
# large or bold labels and for non-text UI parts such as focus rings.
CONTRAST_PAIRS = [
    (fg, bg, 4.5)
    for fg in ("text", "text.dim", "text.faint", "active", "solver.rigid", "solver.fluid", "solver.gas", "pipe.poly",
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
] + [  # the Stage: every text role on a panel and on a box, the marks, and what is on
    (fg, bg, 4.5) for bg in ("bg.panel", "card")
    for fg in ("text.value", "text.key", "text.tertiary", "state.cached", "state.warning", "state.error",
               "tint.shape", "tint.cut", "tint.scene", "tint.sim", "tint.data", "tint.lamp")
] + [
    ("field.edge", "card", 3.0), ("signal", "card", 3.0), ("latch.mark", "card", 3.0), ("focus.ring", "card", 3.0),
    ("latch.mark", "latch.fill", 3.0), ("text.value", "latch.fill", 4.5), ("text.value", "row.pick", 4.5),
] + NODE_CONTRAST + STAGE_PAIRS

# Spacing follows a 4 px grid; every margin and gap in the app is one of these.
SPACING = (2, 4, 8, 12, 16, 24, 32)
# Type scale (px) with a ratio of about 1.15; four sizes cover the whole app.
TYPE_SCALE = (12, 13, 14, 15, 17)  # 12 px is the floor (Gamma bible); 14 and 17 are the Stage's own steps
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
QFrame#area {{ border: 1px solid {t["panel.edge"]}; }}
QFrame#areaHeader {{ min-height: {row}px; max-height: {row}px; border-bottom: 1px solid {t["border"]}; }}
QLabel#areaTitle {{ font-weight: 600; }}
QPushButton, QToolButton {{ min-height: 20px; }}
QToolButton#icon, QToolButton#ghost {{ min-height: 0; }}
QTreeWidget::item, QListWidget::item {{ min-height: {row - 4}px; }}
QMenu {{ background: {t["bg.header"]}; border: 1px solid {t["panel.edge"]}; border-top: 1px solid {t["panel.edge"]};
    border-radius: 0; padding: 4px; }}
QMenu::item {{ padding: 5px 24px 5px 10px; border-radius: 0; border-left: 2px solid transparent; }}
QMenu::item:selected {{ background: {t["accent.soft"]}; color: {t["text.hi"]}; border-left: 2px solid {t["text.value"]}; }}
QMenu::tearoff {{ height: 5px; margin: 0 8px 3px 8px; border-top: 1px dashed {t["panel.edge"]}; }}
QFrame#palettePopup {{ background: transparent; border: none; }}
QFrame#palettePopup QLineEdit {{ background: {t["bg.input"]}; }}
QFrame#palettePopup QListWidget::item:selected {{ background: {t["accent.soft"]}; color: {t["text.hi"]};
    border-left: 2px solid {t["text.value"]}; }}
QToolTip {{ border: 1px solid {t["panel.edge"]}; background: {t["bg.panel"]}; color: {t["text.value"]}; }}
QLabel#stageScene {{ font-size: {t["size.md"]}px; font-weight: 600; color: {t["text.hi"]}; }}
QLabel#stageSaved, QLabel#stageCook, QLabel#stageSoon {{ font-size: {t["size.xs"]}px; color: {t["text.dim"]}; }}
QLabel#stageCache {{ font-size: {t["size.xs"]}px; font-family: {t["font.mono"]}; color: {t["text.dim"]}; }}
QToolButton#stageFrame {{ font-family: {t["font.mono"]}; }}
/* drawers: slots over the shot; the panels inside drop their own fills */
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
QFrame#stageDrawer QFrame#propTabs {{ background: transparent; border-right: 1px solid {t["border"]}; }}
QFrame#stageDrawer QTreeWidget::item:selected {{ background: {t["accent.soft"]}; border-left: 2px solid {t["text.value"]}; }}
QMainWindow::separator:hover {{ background: {t["panel.edge"]}; }}
QFrame#viewportFrame {{ border: none; }}  /* the view is frameless: the shot runs edge to edge (Gamma) */
QFrame#stageDrawer QTreeWidget::item:selected:!first {{ border-left: none; }}
QWidget#sideObjects QTreeWidget {{ alternate-background-color: {t["row.stripe"]}; }}
QWidget#sideObjects QTreeWidget::item:selected {{ background: {t["row.pick"]}; color: {t["text.hi"]}; border-left: 3px solid {t["latch.mark"]}; }}
QWidget#sideObjects QTreeWidget::item:selected:!first {{ border-left: none; }}
QWidget#sideObjects QTreeView::branch:selected {{ background: {t["row.pick"]}; }}
QFrame#stageDrawer QDoubleSpinBox, QFrame#stageDrawer QSpinBox, QFrame#stageDrawer QLineEdit,
QFrame#stageDrawer QComboBox {{ background: {t["bg.panel"]}; border: 1px solid {t["border.strong"]}; }}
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
QFrame#tabGroup {{ background: {t["border"]}; max-width: 1px; min-width: 1px; margin: 7px 6px 5px 6px; }}
QLabel#tabGroupLabel {{ color: {t["text.faint"]}; font-size: {t["size.xs"]}px; padding: 0 2px 6px 0; }}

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
QFrame#propPanel {{ background: transparent; border: none; }}  /* it paints its own box and shadow */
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
    from .stage.paint import filters_paused

    fonts.load()  # Inter and JetBrains Mono, when their components are installed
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
    "high_contrast": {  # Orrastra: black surfaces, white text, bright outlines and a yellow focus ring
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
            t.update(LIGHT_PANELS)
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
    from .stage.paint import filters_paused

    app.setProperty("orrunfx_theme", None)
    apply_app_theme(app)
    from .icons import recolour

    recolour()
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
    for fg, bg, need in CONTRAST_PAIRS if pairs is None else pairs:
        a, b = t.get(fg, ""), t.get(bg, "")
        if not (ok(a) and ok(b)):
            continue
        r = ratio(a, b)
        if r < need:
            out.append(f"{fg} on {bg}: {r:.2f}:1, needs {need}:1")
    return out
