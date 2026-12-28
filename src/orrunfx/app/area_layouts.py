"""Which areas each workspace opens with, and the window's side of split areas (docs/UI_DESIGN.md "Split areas").

Every workspace keeps its own layout, between sessions too. The main view's camera goes along from one workspace to the next;
the other views belong to theirs and start from a word: a side of the scene, the shot's camera, or close on what is worked on."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QActionGroup, QCursor
from PySide6.QtWidgets import QMenu

from .areas import VIEW, Areas, Leaf, Split
from .camera_view import IN_USE
from .icons import icon

KEY = "stage/areas/"
SIDES = (("persp", "Perspective"), ("front", "Front"), ("back", "Back"), ("left", "Left"), ("side", "Right"), ("top", "Top"),
         ("bottom", "Bottom"))
TURNS = {"back": (-90.0, 0.0), "left": (0.0, 0.0), "bottom": (90.0, -90.0)}  # yaw and pitch of the sides the camera has no word for


def default_areas(verb: str) -> Areas:
    """A workspace's areas on a wide screen: what the job needs side by side."""
    def view(i: int, start: str, shading: str = "") -> Leaf:
        return Leaf(i, VIEW, {"start": start, **({"shading": shading} if shading else {})})

    if verb == "Animate":
        return Areas(Split("x", 0.61, Leaf(1), Split("y", 0.5, view(2, "shot"), view(3, "close"))))
    if verb == "Paint":
        return Areas(Split("x", 0.63, Leaf(1), Split("y", 0.5, view(2, "close"), view(3, "top"))))
    if verb == "Rig":
        return Areas(Split("x", 0.63, Leaf(1), view(2, "front")))
    return Areas()


def quad_areas(main: int) -> Areas:
    """Blender's Quad View: top and the own view over front and right."""
    i = iter(n for n in range(1, 9) if n != main)
    top, front, right = (Leaf(next(i), VIEW, {"start": s}) for s in ("top", "front", "side"))
    return Areas(Split("y", 0.5, Split("x", 0.5, top, Leaf(main)), Split("x", 0.5, front, right)))


class AreaLayouts:
    def __init__(self, win: Any):
        self.win = win
        self.kept: dict[str, Areas] = {}  # each workspace's layout this session
        self.own: set[str] = set()  # those the person changed
        self.verb: str | None = None
        self.wide: bool | None = None
        self.quad_was: Areas | None = None  # the layout to go back to from Quad View
        self.quad: Areas | None = None
        c = self.chrome = win.stage.split
        c.on_change = self.changed
        c.on_apply = self.apply
        c.on_axis = win._look_along
        c.on_born = self.born
        c.on_shade = lambda key: (win.set_shading(key), self.looks_changed())
        c.fill_view = self.fill_view
        c.kinds = self.kinds
        c.notice = lambda t: win.notice(t, 4000)
        c.modes = self.modes
        win.stage.on_replace = self.replace_low
        win.stage.on_width = lambda: QTimer.singleShot(0, win, self.width_changed)
        v = self.view = win.viewport
        v.pane_locked = self.locked
        v.on_view_changed = c.lines.update

    # -- small answers -------------------------------------------------------------------------------------------------
    @staticmethod
    def modes() -> tuple:
        from .main_window import shadings

        return shadings()

    def kinds(self) -> list[str]:
        """The editors an area can show: the bottom panels, less those in a window of their own."""
        from .stage.window import low_names

        away = self.win._in_bench_window()
        pattern = not self.win.stage.drawer_buttons["Pattern"].isHidden()
        return [n for n in low_names() if n not in away and (n != "Pattern" or pattern)]

    def locked(self) -> bool:
        """A tool holds the mouse: it stays with its view until it is done."""
        w = self.win
        e, s, p = w.edit_mode, w.sculpt_mode, w.paint_mode
        held = (e.modal, e._drag, s.stroke, s.adjust, s.joint_drag, p.stroke, p.adjust, getattr(p, "drag", None), w.cut_mode.cut, w.ops.kind)
        return any(x is not None for x in held) or any(
            getattr(m, "drag", None) is not None for m in (w.rig_mode, w.curve_mode, w.retopo_mode, w.parts_mode)) or w.ops.box.start is not None

    # -- a workspace comes --------------------------------------------------------------------------------------------------
    def _wide(self) -> bool:
        from .stage.bench import can_pin

        return can_pin(self.win.stage.host.width())

    def _for(self, verb: str) -> Areas:
        if verb not in self.kept:
            s = self.win.settings
            text = s.value(KEY + verb) if s is not None else None
            from .stage.window import low_names

            got = Areas.from_json(str(text), tuple(low_names())) if text else None
            if got is not None:
                self.own.add(verb)
            self.kept[verb] = got or (default_areas(verb) if self._wide() else Areas())
        return self.kept[verb]

    def switch(self, verb: str) -> list[str]:
        """Put a workspace's areas up; returns the editors in them."""
        self.wide = self._wide()
        if verb != self.verb:
            self._leave_quad()
            self.verb = verb
            self._put(self._for(verb))
        return self.chrome.areas.editors()

    def _put(self, areas: Areas, main: int | None = None) -> None:
        c = self.chrome
        if areas is c.areas:
            return
        if c.full is not None:  # every view is there again before the main one is taken along
            c.full = None
            c.tell_views()
        c.keep_looks()
        self.view.keep_main(areas.views()[0].id if main is None else main)
        c.areas = areas

    def looks_changed(self) -> None:
        """A view got another side or shading: kept with the layout."""
        if self.verb is not None and not self.chrome.whole() and self.quad is None:
            self.own.add(self.verb)
            self.save()

    def width_changed(self) -> None:
        """Over or under the width that has room for several areas: layouts nobody touched follow."""
        wide = self._wide()
        if self.verb is None or wide == self.wide:
            return
        self.wide = wide
        for verb in [k for k in self.kept if k not in self.own]:
            del self.kept[verb]
        if self.verb not in self.own and self.quad is None:
            self._put(self._for(self.verb))
            self.apply()

    def reset(self) -> None:
        """This workspace's areas as they come."""
        verb = self.verb
        if verb is None:
            return
        self._leave_quad()
        self.own.discard(verb)
        self.kept.pop(verb, None)
        if self.win.settings is not None:
            self.win.settings.remove(KEY + verb)
        self._put(self._for(verb))
        self.apply()

    # -- the person changes one ------------------------------------------------------------------------------------------------
    def changed(self) -> None:
        if self.verb is not None and self.quad is None:
            self.own.add(self.verb)
            self.save()
        self.apply()

    def save(self) -> None:
        """Keep the layout, and how each view starts: its side and shading, never a place in a scene that may be another one."""
        s, verb = self.win.settings, self.verb
        if s is None or verb is None or self.quad is not None:
            return
        self.chrome.keep_looks()
        plain = Areas.from_json(self.chrome.areas.to_json(), tuple(self.chrome.areas.editors()))
        assert plain is not None
        for n in plain.views():
            start = "shot" if n.look.get("through") == IN_USE else n.look.get("start", "persp")
            n.look = {k: x for k, x in (("start", start), ("shading", n.look.get("shading"))) if x}
        s.setValue(KEY + verb, plain.to_json())

    def apply(self) -> None:
        """The open panels follow the areas."""
        w, st = self.win, self.win.stage
        inside = self.chrome.names()
        for n in inside & st.pinned_names():
            st.drop_pinned(n)
        low = [n for n in w.stage_open if n in getattr(self, "_were", set()) and n not in inside]
        w.stage_open = [n for n in w.stage_open if n not in low] + [n for n in inside if n not in w.stage_open]
        self._were = set(inside)
        w._stage_apply()
        st.place()
        if "Graph" in inside:
            QTimer.singleShot(0, w, w._refit_graph)

    def opened(self) -> None:
        """The panels in areas are open now (a workspace came up)."""
        self._were = set(self.chrome.names())

    def close_editor(self, name: str) -> None:
        leaf = self.chrome.areas.showing(name)
        if leaf is not None:
            self.chrome.close(leaf.id)

    def replace_low(self, old: str, new: str) -> None:
        """A bottom panel's type picker: another panel in its place; one that is open already changes places with it."""
        w, st = self.win, self.win.stage
        if old == new:
            return
        if self.chrome.areas.showing(new) is not None:
            self.close_editor(new)
        b = st.bench
        if old in st.pinned_names():
            if new not in w.stage_open:
                w.stage_open.append(new)
            for g in b.groups:
                g[:] = [old if n == new else new if n == old else n for n in g]
            b.active = [old if n == new else new if n == old else n for n in b.active]
            st.bench_changed()
            return
        if new in st.pinned_names():
            st.drop_pinned(new)
        came = st._came
        if new in w.stage_open and new in came and old in came:
            i, j = came.index(old), came.index(new)
            came[i], came[j] = new, old
        else:
            w.stage_open = [new if n == old else n for n in w.stage_open]
            st._came = [new if n == old else n for n in came if n != new]
        w._stage_apply()
        st.place()

    # -- views -----------------------------------------------------------------------------------------------------------------
    def start(self, how: str) -> None:
        """Turn the live view to a starting place, at once."""
        v = self.view
        v.settle()
        if how == "shot":
            if self.win.camera_view.cameras() or self.win.engine.scene.render.camera is not None:
                self.win.camera_view.look(IN_USE)
                v.view_now.wants = ""
                return
            v.view_now.wants, how = "shot", "front"
        cam = v.camera
        cam.ortho = cam.on_axis = False
        box = v.scene_bounds()
        if how == "close":
            cam.set_view("front")
            cam.yaw += 0.35
            cam.pitch = 0.12
            box = self._close_box(box)
        elif how in TURNS:
            cam.yaw, cam.pitch = np.radians(TURNS[how][0]), np.radians(TURNS[how][1])
        elif how in cam.VIEWS and how != "persp":
            cam.set_view(how)
        if how in TURNS or how in ("front", "side", "top"):
            cam.to_axis(v.nav["auto_perspective"] or self.quad is not None)  # (Quad View's sides always are)
            cam.before = False
        if box is not None:
            cam.frame(*box)
            v._fit_room()

    def _close_box(self, box):
        """The head of the person worked on, else the middle of what is picked."""
        v, w = self.view, self.win
        people = v.characters()
        name = w.selected if w.selected in people else next(iter(people), None)
        if name is not None and (b := v.object_corners(name)) is not None:
            lo, hi = b.min(0), b.max(0)
            c, tall = 0.5 * (lo + hi), float(hi[2] - lo[2])
            c[2] = hi[2] - 0.09 * tall
            return c - 0.1 * tall, c + 0.1 * tall
        picked = w.ops.several()
        pts = [p for k in picked if (p := v.object_corners(k)) is not None]
        if pts:
            both = np.concatenate(pts)
            box = both.min(0), both.max(0)
        if box is None:
            return None
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        c, half = 0.5 * (lo + hi), 0.32 * (hi - lo)
        return c - half, c + half

    def born(self, ids: list[int]) -> None:
        for i in ids:
            v, leaf = self.view.view(i), self.chrome.areas.leaf(i)
            if v is not None and leaf is not None and "start" in leaf.look and "target" not in leaf.look:
                with self.view.as_pane(v):
                    self.start(leaf.look["start"])
        self.view.update()

    def scene_came(self) -> None:
        """Another scene: the side views look at it afresh. (The main view is the window's to place.)"""
        for areas in (*self.kept.values(), self.chrome.areas):
            for n in areas.views():
                n.look = {k: x for k, x in n.look.items() if k in ("start", "shading")}
        self.born([v.id for v in self.view.view_list if v.id != self.chrome.main()])

    def sync(self) -> None:
        """On every status tick: the headers' words, and a view that waits for the shot's camera."""
        if self.view.shot_cameras:
            for v in self.view.view_list:
                if v.wants == "shot":
                    with self.view.as_pane(v):
                        self.start("shot")
        self.chrome.sync(self.word)

    def main_view(self):
        """The view the full header belongs to."""
        i = self.chrome.main()
        return self.view.view(i) if i is not None and self.view.view(i) is not None else self.view.view_now

    def is_main(self) -> bool:
        return self.main_view() is self.view.view_now

    def word(self, _i: int = 0) -> str:
        """What the live view is, in a word."""
        if self.view.looking_through():
            return str(getattr(self.view.camera, "name", "") or "Camera")[:24]
        return self.win._view_word()

    def fill_view(self, m: QMenu, i: int) -> None:
        """The menu of a view's name: its sides, the cameras, framing."""
        w, v = self.win, self.view

        def go(do) -> None:
            v.activate(i)
            do()
            leaf = self.chrome.areas.leaf(i)
            if leaf is not None:
                leaf.look.pop("start", None)
            self.looks_changed()
            self.chrome.sync(self.word)

        def side(key: str) -> None:
            w.view_actions[key].trigger()
            leaf = self.chrome.areas.leaf(i)
            if leaf is not None:
                leaf.look["start"] = key
            self.looks_changed()

        now = self.word()
        group = QActionGroup(m)
        for key, word in SIDES:
            a = m.addAction(word, lambda k=key: (go(lambda: None), side(k), self.chrome.sync(self.word)))
            a.setCheckable(True)
            a.setChecked(now == word)
            group.addAction(a)
        m.addSeparator()
        for node, cam in ((IN_USE, "Shot Camera"), *((k, str(c.get("name") or k)) for k, c in w.camera_view.cameras().items())):
            a = m.addAction(icon("view_camera"), cam, lambda n=node: go(lambda: w.camera_view.look(n)))
            a.setEnabled(node != IN_USE or bool(w.camera_view.cameras()) or w.engine.scene.render.camera is not None)
        m.addSeparator()
        m.addAction(icon("zoom_all"), "Frame All", lambda: go(w.frame_all))
        m.addAction("Frame Selected", lambda: go(w.frame_selected))

    # -- commands -----------------------------------------------------------------------------------------------------------------
    def split_here(self, way: str) -> None:
        self.chrome.split(self.under_mouse(), way)

    def under_mouse(self) -> int:
        c = self.chrome
        i = c.under(c.host.mapFromGlobal(QCursor.pos()))
        return i if i is not None else self.view.view_now.id

    def fill(self) -> bool:
        """Ctrl+Space with several areas: the one under the mouse takes the room, or all are back."""
        c = self.chrome
        if c.whole():
            return False
        c.fill(None if c.full is not None else self.under_mouse())
        return True

    def toggle_quad(self) -> None:
        """Blender's Quad View: top, front, right and the view you were in; again goes back."""
        if self.quad is not None:
            self._leave_quad()
        else:
            self.quad_was = self.chrome.areas
            live = self.view.view_now
            if live is not self.view.view_list[0]:  # the view you are in goes along
                self.view.view_list = [live, *(v for v in self.view.view_list if v is not live)]
            self._quad_id = live.id
            self.quad = quad_areas(live.id)
            self._put(self.quad, live.id)
        self.apply()

    def _leave_quad(self) -> None:
        if self.quad is None or self.quad_was is None:
            return
        own = self.view.view(self._quad_id)
        if own is not None:
            self.view.view_list = [own, *(v for v in self.view.view_list if v is not own)]
        was, self.quad_was, self.quad = self.quad_was, None, None
        self._put(was, self._quad_id)


__all__ = ["AreaLayouts", "default_areas", "quad_areas"]
