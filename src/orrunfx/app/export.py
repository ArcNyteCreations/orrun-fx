# SPDX-License-Identifier: GPL-3.0-or-later
"""File > Export: every file the app can write for another program, in one menu (judges r13: the Bake notice
pointed at "File > Export Cache", which did not exist). Each item says why it is greyed out, in its label and
its tooltip, so a first-timer knows what to do first."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMenu

from .names import EXPORT as N

# kind -> (dialog filter, default file name, the engine command)
KINDS = {
    "scene": ("USD scene (*.usdc *.usda *.usd);;Alembic (*.abc);;glTF, one file (*.glb *.gltf);;FBX (*.fbx)", "shot.usdc",
              "export_scene"),
    "cache": ("USD scene (*.usda);;USD binary, smaller and faster (*.usdc *.usd)", "shot.usda", "export_cache"),
    "cache_hero": ("USD scene (*.usda);;USD binary, smaller and faster (*.usdc *.usd)", "shot_closeup.usda", "export_cache"),
    "gas": ("OpenVDB volume (*.vdb)", "smoke.vdb", "export_gas_vdb"),
    "gas_seq": ("", "smoke_frames", "export_baked_gas"),  # a folder: gas_####.vdb + pyro.json, from the bake
    "hair": ("USD scene (*.usda)", "hair.usda", "export_hair"),
    # the displayed field as quads + texture maps; one name, every format beside it (.gltf, .usda, .mtlx, PNGs)
    "textured": ("glTF 2.0 + USD + MaterialX (*.gltf)", "prop.gltf", "field_export"),
}


def field_node(w) -> str | None:
    """The displayed node when it outputs a field (what Textured Mesh exports), else None."""
    disp = (w.engine.scene.graph or {}).get("display")
    if not disp:
        return None
    try:
        return disp if w.engine.field(disp, frame=float(w.slider.value())) is not None else None
    except Exception:  # a node that can't cook has nothing to export
        return None


def recorded_frames(w) -> int:
    """Frames the scene's cache holds (a bake, or a recording): what Export Cache writes."""
    rec = getattr(w.engine, "recorder", None)
    n = len(rec.frames) if rec is not None and getattr(rec, "frames", None) is not None else 0
    return max(n, int(getattr(w, "_baked_frames", 0) or 0))


def play_range(w) -> tuple[int, int]:
    """The play range, cut to the frames that are recorded when the scene is a simulation."""
    lo, hi = int(w.slider.range_in), int(w.slider.range_out)
    rec = getattr(w.engine, "recorder", None)
    if w.engine.scene.object_names() and rec is not None and rec.frames:
        first, last = int(rec.frames[0]["frame"]), int(rec.frames[-1]["frame"])
        lo, hi = max(lo, first), min(hi, last)
        if hi < lo:  # none of it was baked: all that was
            return first, last
    return lo, hi


def fibre_node(w) -> str | None:
    """The selected node when it outputs fibres (Groom Hair, Hair Dynamics...), else None."""
    from ..core.nodegraph import GraphError, node_type

    name = getattr(w, "selected_node", None)
    node = (w.engine.scene.graph or {}).get("nodes", {}).get(name) if name else None
    if not isinstance(node, dict):
        return None
    try:
        t = node_type(node.get("type", ""), node.get("version"))
    except GraphError:
        return None
    return name if any(s.name == "fibres" for s in t.outputs) else None


def why_not(w, kind: str) -> str:
    """Why an export cannot run now, in a few plain words ("" when it can)."""
    if getattr(w, "_baking", None) is not None:
        return N["wait_bake"]
    if kind == "scene":
        s = w.engine.scene
        if s.object_names():
            return "" if recorded_frames(w) else N["need_bake"]
        return "" if (s.graph or {}).get("display") or s.render.camera else N["need_scene"]
    if kind in ("cache", "cache_hero"):
        return "" if recorded_frames(w) else N["need_bake"]
    if kind == "gas":
        return "" if w.engine._gas_domain() else N["need_gas"]
    if kind == "gas_seq":
        if not w.engine._gas_domain():
            return N["need_gas"]
        return "" if getattr(w, "_baked_gas", 0) else N["need_bake"]
    if kind == "hair":
        return "" if fibre_node(w) else N["need_hair"]
    if kind == "textured":
        return "" if field_node(w) else N["need_field"]
    return ""


def build_menu(w, parent) -> QMenu:
    """The Export submenu. Items are refreshed each time it opens (a bake or a selection may have changed)."""
    m = QMenu(N["menu"], parent)
    m.setToolTipsVisible(True)
    w.export_actions = {}
    for kind in KINDS:
        a = m.addAction(N[kind])
        a.triggered.connect(lambda _=False, k=kind: export(w, k))
        w.export_actions[kind] = a
    m.aboutToShow.connect(lambda: refresh(w))
    refresh(w)
    return m


def refresh(w) -> None:
    for kind, a in w.export_actions.items():
        reason = why_not(w, kind)
        a.setEnabled(not reason)
        a.setText(N[kind] + (f"  · {reason}" if reason else ""))
        a.setToolTip(N[kind + "_tip"] + (f"\n{N['greyed']}: {reason}" if reason else ""))
        a.setStatusTip(a.toolTip())


def export(w, kind: str, path: str | None = None) -> bool:
    """Ask for a file (unless ``path`` is given) and queue the export. False when it cannot run or was cancelled;
    the reason goes to the hint line."""
    reason = why_not(w, kind)
    if reason:
        w.notice(f"{N[kind]}: {reason}")
        return False
    filt, default, command = KINDS[kind]
    if not path:
        if kind == "textured" and (thing := w.ops.current()) is not None:  # named after what goes out
            name = re.sub(r"[^\w .-]", "", w.ops.label(thing[0])).strip(" .-")
            default = (name or "object") + Path(default).suffix
        start = str(Path(w.scene_path).with_name(default)) if getattr(w, "scene_path", None) else \
            str(w._folder("paths.renders") / default)
        if not filt:  # a sequence goes to a folder
            path = QFileDialog.getExistingDirectory(w, N[kind].rstrip("…"), str(Path(start).parent))
        else:
            path, chosen = QFileDialog.getSaveFileName(w, N[kind].rstrip("…"), start, filt)
            path = with_suffix(path, chosen or filt)
    if not path:
        return False
    args: dict = {"path": path}
    if kind == "gas_seq":  # the play range of what was baked; the bake process wrote the files, nothing steps
        args = {"folder": path, "start": int(w.slider.range_in), "end": int(w.slider.range_out)}
    elif kind == "scene":
        args.update(zip(("start", "end"), play_range(w), strict=True))
    elif kind == "cache_hero":
        args["hero"] = True
    elif kind == "textured":  # the field as it is on screen
        args.update(node=field_node(w), frame=float(w.slider.value()))
    elif kind == "hair":
        node = fibre_node(w)
        args["node"] = node
        g = w.engine.scene.graph["nodes"][node]
        from ..core.nodegraph import node_type

        if node_type(g["type"], g.get("version")).time_dependent and not str(path).endswith(".npz"):
            args.update(start=int(w.slider.range_in), end=int(w.slider.range_out))  # a simulated groom: the range
    w._exporting = command  # its failure is said as "Export failed" (only this command's, not an agent's)
    w.send(command, **args)
    return True


def with_suffix(path: str, chosen_filter: str) -> str:
    """A typed name without the file type gets the chosen filter's ("smoke" -> "smoke.vdb"); a name whose type
    the filter does not list gets it too (Qt's own dialog does not add it)."""
    import re

    if not path:
        return path
    exts = re.findall(r"\*(\.\w+)", chosen_filter.split(";;")[0])
    suffix = Path(path).suffix.lower()
    if exts and suffix not in exts:
        if suffix in _USD and exts[0] in _USD:  # shot.usda with the binary filter: shot.usdc, not shot.usda.usdc
            return path[: -len(suffix)] + exts[0]
        return path + exts[0]
    return path


_USD = (".usda", ".usdc", ".usd")


def done_text(name: str, result) -> str | None:
    """The hint line after an export finished (None for any other command)."""
    if name not in ("export_cache", "export_gas_vdb", "export_baked_gas", "export_hair", "field_export",
                    "export_scene") \
            or not isinstance(result, dict):
        return None
    if name == "field_export":
        maps = len(result.get("maps") or [])
        return (f"Exported {result.get('faces', 0):,} quads and {maps} texture maps (glTF, USD, MaterialX) to "
                f"{Path(str(result.get('folder', ''))).name}")
    if name == "export_baked_gas":
        fr, b = result.get("frames") or [0], int(result.get("bytes", 0))
        size = f", {b / 1e6:.1f} MB" if b >= 1e6 else f", {max(1, round(b / 1e3))} KB"
        span = f"frames {fr[0]}-{fr[-1]}" if len(fr) > 1 else f"frame {fr[0]}"
        return f"Exported smoke and fire {span} ({len(fr)} files) to {Path(str(result.get('folder', ''))).name}{size}"
    p = Path(str(result.get("path", "")))
    size = ""
    try:
        b = p.stat().st_size
        size = f", {b / 1e6:.1f} MB" if b >= 1e6 else f", {max(1, round(b / 1e3))} KB"
    except OSError:
        pass
    if name == "export_scene":
        a, b = result.get("start"), result.get("end")
        n = len(result.get("objects", []))
        left = "".join(f"  ·  {t}" for t in result.get("notes", [])[:3])
        return (f"Exported {n} object{'s' * (n != 1)}, " + (f"frames {a} to {b}" if a != b else f"frame {a}")
                + f", to {p.name}{size}{left}")
    what = {"export_cache": f"{result.get('frames', '')} frames".strip(),
            "export_gas_vdb": f"smoke and fire at frame {result.get('frame', '?')}",
            "export_hair": "hair"}[name]
    return f"Exported {what} to {p.name}{size}"
