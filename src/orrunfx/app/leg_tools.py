# SPDX-License-Identifier: GPL-3.0-or-later
"""Which tools the Stage's tool column shows, and what each icon does (stage/window.py draws them).

The column follows the mode first (Edit's operations, Sculpt's brushes, Paint's and Rig's tools), then the workspace
(the cloth, simulation, posing and grooming tools, which are the shelf's own rows), and in the modeling workspaces it
offers the field tools. Every row already exists elsewhere (keymap, shelf, mode panel): this file only gathers them.
"""

from __future__ import annotations

from ..fields.tools import FIELD_TOOLS
from .stage.window import LegTool

EDIT_OPS = (("move", "Move", "tool_move", "Move what is selected  (G)"),
            ("rotate", "Rotate", "tool_rotate", "Rotate what is selected  (R)"),
            ("scale", "Scale", "tool_scale", "Scale what is selected  (S)"),
            ("extrude", "Extrude", "op_extrude", "Pull the selected faces out  (E)"),
            ("inset", "Inset", "op_inset", "A smaller face inside each selected one  (I)"),
            ("bevel", "Bevel", "op_bevel", "Round or chamfer the selected edges  (Ctrl+B)"),
            ("loopcut", "Loop Cut", "split_horizontal", "A cut all the way round  (Ctrl+R)"),
            ("knife", "Knife", "op_knife", "Draw a cut across faces  (K)"))
SCULPT = ("draw", "clay_strips", "inflate", "smooth", "grab", "crease", "flatten", "mask")
PAINT_ICONS = {"paint": "brush_data", "erase": "x", "pick": "color", "smudge": "brush_smooth", "soften": "mod_simpledeform",
               "clone": "tool_duplicate", "path": "outliner_data_curve", "fill": "matfluid"}
RIG_ICONS = {"build": "tool_settings", "pose": "outliner_ob_armature", "weights": "mod_vertex_weight"}
MODEL_WORKSPACES = ("Layout",)


def tools(win) -> list[LegTool]:
    """The icons for the window as it is now."""
    mode = win.edit_mode.mode
    if mode == "edit":
        kind = getattr(win.edit_mode.modal, "kind", None)
        return [LegTool(f"edit:{k}", w, ic, tip, on=k == kind) for k, w, ic, tip in EDIT_OPS]
    if mode == "sculpt":
        from ..sculpt.brushes import BRUSH_WORDS

        now = win.sculpt_mode.brush
        return [LegTool(f"sculpt:{b}", BRUSH_WORDS[b], f"brush_{b}", f"{BRUSH_WORDS[b]} brush. Every brush is on the "
                        "sidebar's Tool page", on=b == now) for b in SCULPT]
    if mode == "parts":
        from .parts_mode import TOOLS

        return [LegTool(f"parts:{k}", t.word, t.icon, t.tip, on=k == win.parts_mode.tool) for k, t in TOOLS.items()]
    if mode in ("paint", "rig"):
        panel = win.paint_mode.panel if mode == "paint" else win.rig_panel
        icons = PAINT_ICONS if mode == "paint" else RIG_ICONS
        now = win.paint_mode.tool if mode == "paint" else win.rig_mode.tool
        return [LegTool(f"{mode}:{k}", b.text() or b.accessibleName(), icons.get(k, "tool_settings"), b.toolTip(), on=k == now)
                for k, b in panel.tool_buttons.items()]
    v = win.viewport
    out = [LegTool("select", "Select", "tool_select", "Click an object to select it  (W)", on=v.tool == "select"),
           LegTool("move", "Move", "tool_move", "Drag an object to move it (Shift: up and down). G moves the selected one "
                   "at once  (G)", on=v.tool == "move"),
           LegTool("rotate", "Rotate", "tool_rotate", "Drag to turn the object. R turns the selected one at once  (R)", on=v.tool == "rotate"),
           LegTool("scale", "Scale", "tool_scale", "Drag to make the object bigger or smaller. S scales the selected one at once  (S)",
                   on=v.tool == "scale")]
    if win.workspace in MODEL_WORKSPACES:
        now = getattr(win, "field_tool", None) if v.tool == "field" else None
        return out + [LegTool(f"field_{k}", label, ic, tip, on=k == now, section=1)
                      for k, (label, tip, ic) in FIELD_TOOLS.items()]
    tab = win.SHELF_TAB.get(win.workspace)
    if tab in win.shelf.pages and win.shelf.has_tab(tab):
        for key in win.shelf.order(tab):
            t = win.shelf.buttons[key].tool
            on = (key == getattr(win, "cloth_tool", None) or
                  (key.startswith("groom_") and v.tool == "groom" and key[6:] == win.groom_brush))
            out.append(LegTool(key, t.label, t.icon, t.tip, on=on, section=1))
    return out


def use(win, key: str) -> None:
    """An icon was pressed."""
    if ":" in key:
        mode, what = key.split(":", 1)
        if mode == "edit":
            win.edit_mode.start_knife() if what == "knife" else win.edit_mode.start(what)
        elif mode == "sculpt":
            win.sculpt_mode.set_brush(what)
        elif mode == "parts":
            win.parts_mode.choose(what)
        else:
            (win.paint_mode.panel if mode == "paint" else win.rig_panel).tool_buttons[what].click()
    elif key in ("select", "move", "rotate", "scale"):
        win.set_tool(key)
    else:
        win.shelf.buttons[key].click()


__all__ = ["tools", "use"]
