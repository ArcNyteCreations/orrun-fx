# SPDX-License-Identifier: GPL-3.0-or-later
"""The scene map for agents and scripts: list and plot every object, pick one, fly the artist's view there.

``scene_map`` works headless and in the app (the same proxies the Map drawer draws, docs/plans/scene-map.md).
``map_select`` and ``map_fly_to`` act on the artist's window: the app sets ``view_hook`` on its engine and they
pass the request on to the window's thread (queued, so a script never waits on the UI); headless they only check
the name and say no window is open. None of them changes the scene or the undo history.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

MAP_COMMANDS = ("scene_map", "map_select", "map_fly_to")
MAX_LISTED = 500  # objects listed in a scene_map answer (the count is always the whole number)


class MapCommands:
    """Mixed into Engine. Reads only."""

    view_hook = None  # set by the app: view_hook(action, name), action "select" or "fly_to"; queued to the UI

    if TYPE_CHECKING:
        scene: Any
        sim: Any

        def brick_gen(self, name: str) -> Any: ...

    def _map_shown(self) -> dict:
        """Where the simulation has carried the rigid bodies, by name (their start pose is in the scene), and each character's
        body: simulated, or as its package has it (the scene only has the point it stands on)."""
        from ..scene import scene_map as SM

        sim = getattr(self, "sim", None)
        out: dict = self._map_people(sim)
        rigid = sim.solvers.get("rigid") if sim is not None else None
        if rigid is None:
            return out
        try:
            from ..render.preview import _quat

            xf = np.asarray(rigid.body_transforms(), float)
            for i, b in enumerate(self.scene.rigid_boxes):
                if i < len(xf):
                    out[b.name] = SM.oriented_box(xf[i, :3], _quat(xf[i, 3:]), b.half_extents)
        except Exception:  # noqa: BLE001 - the start poses are a fine map when the solver cannot say
            pass
        return out

    def _map_people(self, sim) -> dict:
        from ..scene import scene_map as SM

        out: dict = {}
        solver = sim.solvers.get("character") if sim is not None else None
        for c in getattr(self.scene, "characters", ()):
            try:
                p = solver.skin_mesh(c.name)[0] if solver is not None else None
            except Exception:  # noqa: BLE001 - not simulated yet: as it stands in its package
                p = None
            if p is None or not len(p):
                try:
                    from ..solvers.character import load_character

                    p = np.asarray(load_character(c).body.points, float) + np.asarray(c.position, float)
                except Exception:  # noqa: BLE001 - no readable package: its point is all there is
                    continue
            out[c.name] = SM.box(np.min(p, axis=0), np.max(p, axis=0))
        return out

    def _map_proxies(self):
        from ..scene import scene_map as SM

        return SM.proxies(self.scene, self._map_shown(), brick_gen=self.brick_gen)

    def scene_map(self, view: str = "plan", query: str = "", slice_lo: float | None = None,
                  slice_hi: float | None = None, picture: bool = True, width: int = 1024,
                  path: str | None = None, selected: str | None = None) -> dict:
        """The scene map: every object as a cheap proxy (a box; brick objects also their occupied-brick points),
        the shot camera and its frustum. view: plan (from above), side (elevation) or 3d. query: Find filter text,
        e.g. "type:debris near:Pod" or "tower above:20" (words match names; type:, near:<name>[,metres],
        above:, below:). slice_lo/slice_hi: keep only what reaches into this height range (metres).
        picture: also draw the map (the image convention). selected: an object to show in orange-red.
        Returns {count (all objects), shown (after slice), matched, objects: [{name, kind, lo, hi, centre}],
        shot_camera, image...}."""
        from ..render import scene_map_draw as D
        from ..scene import scene_map as SM
        from .commands import CommandError

        if view not in SM.VIEWS:
            raise CommandError(f"view must be one of {', '.join(SM.VIEWS)}, not {view!r}")
        q = SM.parse_query(query)
        if q.errors:
            raise CommandError("; ".join(q.errors))
        everything = self._map_proxies()
        sliced = everything if slice_lo is None and slice_hi is None else SM.height_slice(everything, slice_lo,
                                                                                            slice_hi)
        found = SM.matches(sliced, q)
        shot = SM.shot_camera_of(self.scene)
        out: dict[str, Any] = {
            "count": len(everything), "shown": len(sliced), "matched": len(found),
            "objects": [p.as_dict() for p in found[:MAX_LISTED]], "listed": min(len(found), MAX_LISTED),
            "summary": SM.summary(found),
            "shot_camera": None if shot is None else {"eye": shot["eye"].tolist(), "target": shot["target"].tolist(),
                                                      "source": shot["source"]},
        }
        if picture:
            from ..render import preview

            w, h = preview.clamp_size(width, None)
            cam = SM.MapCamera(view)
            b = SM.bounds(found or sliced or everything)
            if b is not None:
                lo, hi = b
                if shot is not None and q.empty:  # the whole map holds the shot camera too
                    lo, hi = np.minimum(lo, shot["eye"]), np.maximum(hi, shot["eye"])
                cam.fit(lo, hi, w, h)
            title = f"{len(everything):,} objects" + (f" · {len(found):,} match {query.strip()!r}" if not q.empty
                                                      else "")
            cap = f"scene map, {view} view: {title}" + ("" if shot is None else f"; shot camera from {shot['source']}")
            opt = D.MapDraw(selected=selected, matched=None if q.empty else {p.name for p in found},
                            shot=shot, slice=None if slice_lo is None and slice_hi is None else (slice_lo, slice_hi),
                            title=title)
            out.update(D.render_png(sliced, cam, w, h, path, opt, cap))
        return out

    def _map_target(self, name: str) -> None:
        from .commands import CommandError

        names = set(self.scene.object_names()) | {b.get("name") for b in (self.scene.bricks or [])}
        if name not in names:
            raise CommandError(f"no object named {name!r} (scene_map lists them)")

    def map_select(self, name: str) -> dict:
        """Select an object in the artist's window, as a click on the map does (the Lens shows it). Needs the
        running app; headless it only checks the name."""
        self._map_target(name)
        if self.view_hook is None:
            return {"selected": name, "source": "offscreen", "note": "no app open: nothing to select in"}
        self.view_hook("select", name)
        return {"selected": name, "source": "app"}

    def map_fly_to(self, name: str) -> dict:
        """Fly the artist's main view to an object (the map's F): it frames the object; the render settings'
        shot camera is not touched. Needs the running app; headless it only checks the name."""
        self._map_target(name)
        if self.view_hook is None:
            return {"flew_to": name, "source": "offscreen", "note": "no app open: no view to fly"}
        self.view_hook("fly_to", name)
        return {"flew_to": name, "source": "app"}
