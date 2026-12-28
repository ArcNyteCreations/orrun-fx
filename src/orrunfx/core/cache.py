# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame caches: recorded while a sim runs, exported as USD (.usda text, or .usdc/.usd binary).

With a path, CacheRecorder writes every frame to a crash-safe frame cache file as it is cooked
(core/framecache.py), so RAM holds no frames and a crash or kill keeps every frame already cooked; without
one it keeps frames in memory, as before.

The export goes through OpenUSD (usd-core, core/usd_out.py): arrays are handed over as packed numpy data and
OpenUSD's C++ writes the file. Blender, Houdini and usdview all open it. Rigid bodies become animated Cube
xforms, the water becomes an animated Points prim, a character's simulated skin an animated
Mesh on its body mesh's topology.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

MAX_BUILD_META = 900_000  # bytes of JSON (a meta record holds at most 1 MB, framecache.MAX_HEADER)


class CacheRecorder:
    def __init__(self, path: str | Path | None = None, codec: str = "zstd", resume: bool = False):
        """``path``: stream frames to this frame cache file (``resume`` keeps the frames already committed in
        it, as after a crash; otherwise it starts empty). ``error`` is set, and recording stops, if the disk
        fills or fails: the frames committed before that stay readable."""
        self.fps = 24.0
        self.error: str | None = None
        self.faces: dict = {}  # character name -> (face_counts, face_indices) or None
        self.path = Path(path) if path is not None else None
        self._writer = None
        self._ckpt = None  # what the last checkpoint wrote (unchanged arrays are not written again)
        self._frames: list[dict] = []
        if self.path is not None:
            from .framecache import open_writer

            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not resume:
                self.path.unlink(missing_ok=True)
            self._codec = codec
            self._writer = open_writer(self.path, codec=codec)
            self._load_statics()

    # -- frames: a list in memory, or read back from the cache file -------------------------------------
    @property
    def frames(self):
        return self._frames if self._writer is None else _DiskFrames(self.path)

    def frame_numbers(self) -> list[int]:
        """The numbers of the recorded frames, without loading them from the file."""
        fr = self.frames
        return fr.numbers() if isinstance(fr, _DiskFrames) else [int(f["frame"]) for f in fr]

    @frames.setter
    def frames(self, value) -> None:
        if self._writer is not None:
            raise AttributeError("a recorder on a file cannot take a list of frames; use clear()")
        self._frames = value

    def clear(self) -> None:
        if self._writer is None:
            self._frames = []
            return
        self._writer.close()
        self.path.unlink(missing_ok=True)
        from .framecache import open_writer

        self._writer = open_writer(self.path, codec=self._codec)
        self._statics_written = None
        self._ckpt = None
        self.error = None

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()

    def last_checkpoint(self):
        """(frame, arrays, scalars) of the newest checkpoint in the file, or None."""
        if self.path is None or not self.path.exists():
            return None
        from .checkpoint import checkpoints, load
        from .framecache import open_reader

        r = open_reader(self.path)
        frames = checkpoints(r)
        if not frames:
            return None
        return (frames[-1], *load(r, frames[-1]))

    def note_build(self, scene_key: str, digests: dict[str, str]) -> None:
        """Keep what a fresh build of the scene held (checkpoint.build_digests) with the frames: after an edit, a
        resume from this file's checkpoints compares it with its own build (core/simcache.py)."""
        if self._writer is None or self.error is not None:
            return
        meta = {"build": digests, "scene_key": scene_key}
        if len(json.dumps(meta)) > MAX_BUILD_META:
            meta = {"build": None, "scene_key": scene_key}  # too many arrays to list: edits resume from frame 0
        try:
            self._writer.meta(meta)
            self._writer.commit(STATIC_FRAME)
        except OSError as e:
            self.error = f"recording stopped: {e.strerror or e}"

    def last_build(self) -> dict | None:
        """The newest ``note_build`` record in the file: {"build": digests or None, "scene_key": ...}, or None."""
        if self.path is None or not self.path.exists():
            return None
        from .framecache import open_reader

        for m in reversed(open_reader(self.path).metas()):
            if "scene_key" in m:
                return m
        return None

    def record(self, sim, checkpoint: bool = False) -> None:
        """Keep this frame. ``checkpoint`` (file recordings only) also saves the whole sim state with it, so a
        crash can carry on from here (core/checkpoint.py)."""
        self.fps = sim.scene.settings.fps
        f = {"frame": sim.frame}
        if "rigid" in sim.solvers:
            f["bodies"] = sim.solvers["rigid"].body_transforms().copy()
            from ..destruction.cuts import cuts_of, rubble

            cuts = cuts_of(sim.solvers["rigid"])
            if cuts is not None:
                f["cuts"] = cuts
            bars = sim.solvers["rigid"].bar_lines() if hasattr(sim.solvers["rigid"], "bar_lines") else None
            if bars is not None:
                f["bars"] = bars
            rub = rubble(sim.solvers["rigid"])
            if rub is not None:
                c, f["dust"], _ = rub
                f["debris"] = (c["x"], c["r"])
                f["chunks"] = {k: c[k] for k in ("v", "q", "kind", "id")}
        if "liquid" in sim.solvers:  # (a sea or river has full water only here and there)
            water = sim.solvers["liquid"]
            f["points"] = water.positions()[water.flags() < 2]
        worn: dict = {}
        if "character" in sim.solvers:
            from ..cloth.tuck import drawn

            ch = sim.solvers["character"]
            f["skins"] = {r.obj.name: drawn(sim, r.obj.name, ch.skin_mesh(r.obj.name)[0]).astype(np.float32) for r in ch.runs}
            if hasattr(ch, "joints"):  # the skeleton, for the USD bake's UsdSkel animation
                f["joints"] = {r.obj.name: ch.joints(r.obj.name).astype(np.float32) for r in ch.runs}
            self.faces = {r.obj.name: ch.skin_faces(r.obj.name) for r in ch.runs}
            worn = self._outfits(ch)
        if "metal" in sim.solvers:
            m = sim.solvers["metal"]
            f["sheets"] = {sh.name: m.positions(sh.name).astype(np.float32) for sh in m.sheets}
            self.sheet_faces = {sh.name: m.triangles(sh.name) for sh in m.sheets}
            if any(sh.tear > 0 for sh in m.sheets):  # their triangles change as they tear
                f["sheet_tris"] = {sh.name: self.sheet_faces[sh.name].astype(np.int32) for sh in m.sheets if sh.tear > 0}
        self.cloth_faces = {}
        if "cloth" in sim.solvers:
            c = sim.solvers["cloth"]
            names = [g.name for g in sim.scene.garments if g.solver == "cloth"]
            names += [s.name for s in getattr(sim.scene, "straps", []) if getattr(s, "solver", "cloth") == "cloth"]
            f["cloth"] = {n: c.positions(n).astype(np.float32).copy() for n in names if n in c.objects}
            self.cloth_faces = {n: c.triangles(n) for n in f["cloth"]}
            torn = [x.name for x in (*sim.scene.garments, *getattr(sim.scene, "straps", [])) if x.name in f["cloth"] and (x.tear > 0 or x.cut_by)]
            if torn:  # their triangles change as they tear
                f["cloth_tris"] = {n: np.array(self.cloth_faces[n], np.int32) for n in torn}
            if hasattr(c, "hardware_names"):  # hardware pieces' poses (x, y, z, qx, qy, qz, qw)
                hw = {n: np.asarray(c.hardware_transform(n), float).copy() for n in c.hardware_names()}
                if hw:
                    f["hardware"] = hw
        if worn:
            f["cloth"] = {**f.get("cloth", {}), **{n: x["points"].astype(np.float32) for n, x in worn.items()}}
            shown = {n: _shown(x) for n, x in worn.items()}
            self.cloth_faces |= {n: tris for n, (tris, _parts) in shown.items()}
            self.cloth_parts = {n: parts for n, (_tris, parts) in shown.items()}
            self.cloth_rest = {n: x["rest"] for n, x in worn.items() if x.get("rest") is not None}
        else:
            self.cloth_parts, self.cloth_rest = {}, {}
        if self._writer is not None:
            if self.error is None:
                try:
                    self._write_disk(f, sim if checkpoint else None)
                except OSError as e:  # disk full or gone: keep what is committed, never stop the sim
                    self.error = f"recording stopped at frame {f['frame']}: {e.strerror or e}"
        elif self._frames and self._frames[-1]["frame"] == f["frame"]:
            self._frames[-1] = f
        else:
            self._frames.append(f)

    def _outfits(self, ch) -> dict[str, dict]:
        """The characters' ready outfits and armor now, as the views draw them; the skin under them is left out of ``faces``."""
        from ..character.armory import dressed

        out = {}
        for r in ch.runs if hasattr(ch, "outfit") else ():
            n = r.obj.name
            try:
                now, plates = ch.outfit(n), ch.armor(n)
            except (ValueError, FloatingPointError):  # clothes that won't pose never stop a recording
                continue
            worn, hidden = dressed(n, now, plates)
            if hidden is not None:
                out |= worn
                self.faces[n] = uncovered(self.faces[n], hidden)
        return out

    # -- the file -------------------------------------------------------------------------------------
    def _write_disk(self, f: dict, sim=None) -> None:
        w = self._writer
        statics = _flatten_statics(self.faces, getattr(self, "sheet_faces", {}), getattr(self, "cloth_faces", {}),
                                   getattr(self, "cloth_parts", {}), getattr(self, "cloth_rest", {}))  # fmt: skip
        if not _same(statics, getattr(self, "_statics_written", None)):
            for name, a in statics.items():  # topology: frame -1, rewritten only when it changes
                w.write_array(STATIC_FRAME, name, a)
            w.meta({"fps": self.fps})
            w.commit(STATIC_FRAME)
            self._statics_written = statics
        for name, a in _flatten(f).items():
            w.write_array(f["frame"], name, a)
        if sim is not None:
            if self._ckpt is None:
                from .checkpoint import CheckpointWriter

                self._ckpt = CheckpointWriter()
            self._ckpt.write(w, f["frame"], sim)
        w.commit(f["frame"])

    def _load_statics(self) -> None:
        from .framecache import open_reader

        if not self.path.exists() or not self.path.stat().st_size:
            return
        r = open_reader(self.path)
        for m in r.metas():
            self.fps = float(m.get("fps", self.fps))
        if STATIC_FRAME in r.frames():
            st = {n: r.read_array(STATIC_FRAME, n) for n in r.names(STATIC_FRAME)}
            self.faces, self.sheet_faces, self.cloth_faces, self.cloth_parts, self.cloth_rest = _unflatten_statics(st)
            self._statics_written = st

    def write_usda(self, path: str, scene, hero: bool = False) -> dict:
        """Write the recorded frames as USD: text for .usda, binary for .usdc/.usd. ``hero`` adds, for each
        garment, its thick shell ("hero": rolled hems, seam ridges, pattern UVs in primvars:st) and its surfels
        ("Surfels") for close-up renders."""
        from .usd_out import UsdOut, custom

        self.hero = bool(hero)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        start, end = self.frames[0]["frame"], self.frames[-1]["frame"]
        w = UsdOut("World", start, end, self.fps)
        w.prim("/World", "Xform")
        if scene.tank is not None:
            # the static tank, as a guide cube (not rendered by default) that renderers rebuild as glass
            lo, hi = np.array(scene.tank.lo, float), np.array(scene.tank.hi, float)
            t = w.prim("/World/tank", "Cube", custom(orrunfx="tank"))
            w.attr(t, "size", "double", 2)
            w.attr(t, "purpose", "uniform token", "guide")
            w.attr(t, "xformOp:translate", "double3", (lo + hi) / 2)
            w.attr(t, "xformOp:scale", "float3", (hi - lo) / 2)
            w.attr(t, "xformOpOrder", "uniform token[]", ["xformOp:translate", "xformOp:scale"])
        boxes = [b for b in scene.rigid_boxes if b.solver == "rigid"]
        # names of fixed prims are kept free, and each later group avoids every name already written
        idents = _unique_idents(_FIXED + [b.name for b in boxes] + [b.name for b in scene.liquid_bodies[:1]])[len(_FIXED):]

        def taken() -> list[str]:
            return list(dict.fromkeys(_FIXED + idents + w.children("/World")))

        for i, b in enumerate(boxes):
            x = w.prim(f"/World/{idents[i]}", "Xform")
            _pose(w, x, [(f["frame"], f["bodies"][i]) for f in self.frames])
            g = w.prim(f"{x}/geo", "Cube")
            w.attr(g, "size", "double", 2)
            w.attr(g, "xformOp:scale", "float3", b.half_extents)
            w.attr(g, "xformOpOrder", "uniform token[]", ["xformOp:scale"])
        self._breakables_usd(w, scene, len(boxes), taken())
        self._debris_usd(w)
        self._rebar_usd(w)
        self._sheets_usd(w, scene, taken())
        self._cloth_usd(w, scene, taken())
        self._hardware_usd(w, scene, taken())
        if any("points" in f for f in self.frames):
            fl = w.prim(f"/World/{idents[len(boxes)]}", "Points")
            w.attr(fl, "points", "point3f[]", samples=[(f["frame"], f["points"]) for f in self.frames])
            w.attr(fl, "widths", "float[]", [0.5 * min(b.cell for b in scene.liquid_bodies)])
            w.attr(fl, "widths:interpolation", "uniform token", "constant")
        names = list(dict.fromkeys(n for f in self.frames for n in f.get("skins", {})))
        used = taken()
        for name, ident in zip(names, _unique_idents(used + [f"{n}_skin" for n in names])[len(used):], strict=True):
            _skin_prim(w, name, ident, [f for f in self.frames if name in f.get("skins", {})], self.faces.get(name))
        _stones_usd(w, scene, self.frames, taken(), self.faces)
        _skeletons_usd(w, scene, self.frames)
        w.save(p)
        return {"path": str(p), "frames": len(self.frames), "start": start, "end": end}

    def _sheets_usd(self, w, scene, used: list[str]) -> None:
        """Each metal sheet as one animated Mesh (the dented plate; a renderer gives it its thickness)."""
        from .usd_out import custom

        faces = getattr(self, "sheet_faces", {})
        names = [m.name for m in scene.metal_sheets if m.name in faces and any("sheets" in f for f in self.frames)]
        if not names:
            return
        idents = _unique_idents(list(used) + names)[len(used):]
        thick = {m.name: m.thickness for m in scene.metal_sheets}
        for ident, name in zip(idents, names, strict=True):
            m = w.prim(f"/World/{ident}", "Mesh", custom(orrunfx="metal_sheet"))
            _torn_topology(w, m, [(f["frame"], f["sheet_tris"][name]) for f in self.frames if name in f.get("sheet_tris", {})], faces[name])
            w.attr(m, "doubleSided", "uniform bool", True)
            w.attr(m, "primvars:orrunfx:thickness", "float", thick[name])
            w.attr(m, "points", "point3f[]", samples=[(f["frame"], f["sheets"][name]) for f in self.frames
                                                      if f.get("sheets", {}).get(name) is not None])

    def _cloth_usd(self, w, scene, used: list[str]) -> None:
        """Garments and straps as animated Meshes; a garment's stitches as BasisCurves (one curve per
        thread, widths = the thread's diameter, its colour, kind and style in customData) and its
        fasteners as Meshes riding on the cloth."""
        from ..cloth.stitching import has_trims
        from .usd_out import custom

        faces = getattr(self, "cloth_faces", {})
        names = [n for n in faces if any(n in f.get("cloth", {}) for f in self.frames)]
        if not names:
            return
        frames = {n: [f for f in self.frames if n in f.get("cloth", {})] for n in names}
        idents = _unique_idents(list(used) + names)[len(used):]
        garments = {g.name: g for g in scene.garments}
        worn = outfit_pieces(scene)
        for ident, name in zip(idents, names, strict=True):
            # an Xform holding the cloth Mesh ("geo") and, for a garment, its stitches and fasteners
            x = w.prim(f"/World/{ident}", "Xform", custom(orrunfx="garment" if name in garments else "outfit" if name in worn else "strap"))
            m = w.prim(f"{x}/geo", "Mesh")
            _torn_topology(w, m, [(f["frame"], f["cloth_tris"][name]) for f in frames[name] if name in f.get("cloth_tris", {})], faces[name])
            w.attr(m, "doubleSided", "uniform bool", True)
            w.attr(m, "subdivisionScheme", "uniform token", "none")
            w.attr(m, "points", "point3f[]", samples=[(f["frame"], f["cloth"][name]) for f in frames[name]])
            if name in worn:
                rgb = np.zeros((len(faces[name]), 3))
                for part, ids in parts_of(self, name).items():
                    rgb[ids] = linear(worn[name].get(part, worn[name][""])[1])
                w.attr(m, "primvars:displayColor", "color3f[]", rgb)
                w.attr(m, "primvars:displayColor:interpolation", "uniform token", "uniform")
            g = garments.get(name)
            if g is not None:
                self._pattern_usd(w, x, m, g, frames[name])
            if g is not None and has_trims(g):
                self._trims_usd(w, x, g, frames[name])
            if g is not None and getattr(self, "hero", False):
                self._hero_usd(w, x, g, frames[name])

    def _pattern_usd(self, w, parent: str, mesh: str, g, frames: list[dict]) -> None:
        """What another program needs to finish a garment: its pattern coordinates as UVs (metres), its fabric's thickness, the
        fabric of each face, and a mail garment's rings as copies of one ring."""
        from scipy.spatial.transform import Rotation

        from ..cloth.finish import finished
        from ..cloth.materials import sheet
        from ..cloth.pattern import build_garment
        from .usd_out import custom

        gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, g.fasteners)
        if len(gm.positions) != len(frames[0]["cloth"][g.name]):
            return  # edited since: the cloth on record is another pattern's
        w.attr(mesh, "primvars:st", "texCoord2f[]", gm.rest, interp="vertex")
        w.attr(mesh, "primvars:orrun:panel", "int[]", gm.tri_panel, interp="uniform")
        w.attr(mesh, "primvars:orrunfx:thickness", "float", g.solid_thickness or max(sheet(p.material).thickness for p in g.panels))
        if not any(sheet(p.material).lock for p in g.panels):
            return
        shots = [finished(g, f["cloth"][g.name]).rings for f in frames]
        for i, (name, points, tris, metal, _) in enumerate(shots[0]):
            at = [np.asarray(s[i][4]) for s in shots]
            inst = w.prim(f"{parent}/rings{i}", "PointInstancer", custom(orrunfx="mail", panel=name.split(".")[0], material=metal))
            one = w.prim(f"{inst}/ring", "Mesh")
            _topology(w, one, tris)
            w.attr(one, "subdivisionScheme", "uniform token", "none")
            w.attr(one, "points", "point3f[]", points)
            w.rel(inst, "prototypes", one)
            w.attr(inst, "protoIndices", "int[]", np.zeros(len(at[0]), int))
            w.attr(inst, "positions", "point3f[]", samples=[(f["frame"], a[:, :, 3]) for f, a in zip(frames, at, strict=True)])
            w.attr(inst, "orientations", "quath[]",
                   samples=[(f["frame"], Rotation.from_matrix(a[:, :, :3]).as_quat()) for f, a in zip(frames, at, strict=True)])

    def _hero_usd(self, w, parent: str, g, frames: list[dict]) -> None:
        """A garment's hero shell (Mesh "hero") and surfels (Points "Surfels", orrun:/splatchar: primvars)."""
        from ..cloth import hero as H
        from ..cloth.pattern import build_garment
        from .usd_out import custom

        gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, getattr(g, "fasteners", ()))
        if len(gm.positions) != len(frames[0]["cloth"][g.name]):
            return  # the cloth on record is not this pattern's mesh (edited since): no hero output
        shells = [H.hero_shell(g, gm, f["cloth"][g.name]) for f in frames]
        sh = shells[0]
        sb = H.hero_surfels(g, gm)
        surf = [sb.frame(f["cloth"][g.name]) for f in frames]
        s0 = surf[0]
        mats = list(sb.materials)
        m = w.prim(f"{parent}/hero", "Mesh", custom(orrunfx="hero_shell", materials=mats))
        _topology(w, m, sh.triangles)
        w.attr(m, "subdivisionScheme", "uniform token", "none")
        w.attr(m, "primvars:st", "texCoord2f[]", sh.st, interp="vertex")
        w.attr(m, "primvars:orrun:panel", "int[]", sh.panel, interp="uniform")
        w.attr(m, "primvars:orrun:side", "int[]", sh.side, interp="uniform")
        w.attr(m, "points", "point3f[]", samples=[(f["frame"], s.points) for f, s in zip(frames, shells, strict=True)])
        s = w.prim(f"{parent}/Surfels", "Points", custom(orrunfx="cloth_surfels", kernel="surfel", materials=mats))
        w.attr(s, "points", "point3f[]", samples=[(f["frame"], x["position"]) for f, x in zip(frames, surf, strict=True)])
        # surfel rotations are stored (w, x, y, z), as USD writes them
        w.attr(s, "orientations", "quatf[]",
               samples=[(f["frame"], np.asarray(x["rotation"], np.float32).reshape(-1, 4)[:, [1, 2, 3, 0]])
                        for f, x in zip(frames, surf, strict=True)])
        w.attr(s, "scales", "float3[]", s0["scale"])
        w.attr(s, "widths", "float[]", 6 * np.asarray(s0["scale"], np.float64).reshape(-1, 3)[:, 0])
        w.attr(s, "opacities", "float[]", np.ones(len(s0["opacity"])))
        w.attr(s, "primvars:splatchar:albedo", "color3f[]", s0["albedo"], interp="vertex")
        w.attr(s, "primvars:splatchar:roughness", "float[]", s0["roughness"], interp="vertex")
        w.attr(s, "primvars:orrun:material", "int[]", s0["material"], interp="vertex")
        w.attr(s, "primvars:orrun:shell", "int[]", s0["shell"], interp="vertex")

    def _hardware_usd(self, w, scene, used: list[str]) -> None:
        """Each hardware piece the cloth solver moved: an Xform keyed with its pose, holding its render Mesh
        ("geo": the fine render_* mesh when it has one) in its own frame. Its looks bind per face through
        GeomSubsets to placeholder Materials under /World/Looks (customData look = the look name), for a
        renderer or Blender to resolve."""
        from .usd_out import custom

        pieces = [h for h in getattr(scene, "hardware", []) if any(h.name in f.get("hardware", {}) for f in self.frames)]
        if not pieces:
            return
        idents = _unique_idents(list(used) + [h.name for h in pieces])[len(used):]
        looks = sorted({lk for h in pieces for lk in h.looks})
        look_ids = dict(zip(looks, _unique_idents(looks), strict=True))
        if looks:
            w.prim("/World/Looks", "Scope")
            for lk in looks:
                w.prim(f"/World/Looks/{look_ids[lk]}", "Material", custom(look=lk))
        for ident, h in zip(idents, pieces, strict=True):
            pts, tri = hardware_render_mesh(h)
            x = w.prim(f"/World/{ident}", "Xform", custom(orrunfx="hardware", material=h.material))
            _pose(w, x, [(f["frame"], f["hardware"][h.name]) for f in self.frames if h.name in f.get("hardware", {})])
            m = w.prim(f"{x}/geo", "Mesh", api=("MaterialBindingAPI",) if h.looks else ())
            _topology(w, m, tri)
            w.attr(m, "points", "point3f[]", pts)
            w.attr(m, "subdivisionScheme", "uniform token", "none")
            if len(h.looks) == 1 and not h.face_look:
                w.rel(m, "material:binding", f"/World/Looks/{look_ids[h.looks[0]]}")
            elif h.looks:
                fl = np.asarray(h.face_look, int)
                w.attr(m, "subsetFamily:materialBind:familyType", "uniform token", "partition")
                for k, lk in enumerate(h.looks):
                    idx = np.flatnonzero(fl == k)
                    if not len(idx):
                        continue
                    sub = w.prim(f"{m}/look_{k}", "GeomSubset", custom(look=lk), api=("MaterialBindingAPI",))
                    w.attr(sub, "elementType", "uniform token", "face")
                    w.attr(sub, "familyName", "uniform token", "materialBind")
                    w.attr(sub, "indices", "int[]", idx)
                    w.rel(sub, "material:binding", f"/World/Looks/{look_ids[lk]}")

    def _trims_usd(self, w, parent: str, g, frames: list[dict]) -> None:
        from ..cloth.stitching import garment_trims
        from .usd_out import custom

        tr = garment_trims(g)
        curves = [tr.curves(f["cloth"][g.name]) for f in frames]
        meshes = [tr.meshes(f["cloth"][g.name]) for f in frames]

        def thread(c: str, st, counts) -> None:
            w.attr(c, "type", "uniform token", "linear")
            w.attr(c, "curveVertexCounts", "int[]", counts)
            w.attr(c, "widths", "float[]", [st.diameter])
            w.attr(c, "widths:interpolation", "uniform token", "constant")
            w.attr(c, "primvars:displayColor", "color3f[]", [st.color])
            w.attr(c, "primvars:displayColor:interpolation", "uniform token", "constant")

        for i, r in enumerate(tr.runs):
            st = r.style
            c = w.prim(f"{parent}/stitch_{i:03d}", "BasisCurves", custom(
                orrunfx="stitch", kind=st.kind, style=st.name, pattern=st.pattern, seam=int(r.seam),
                emission=float(st.emission)))
            thread(c, st, [len(r.over)])
            w.attr(c, "points", "point3f[]", samples=[(f["frame"], cv[i]) for f, cv in zip(frames, curves, strict=True)])
        loose = [tr.loose(f["cloth"][g.name]) for f in frames]
        for i, fp in enumerate(tr.frays):  # loose threads where a seam was ripped: one curve each, 4 points
            st = fp.style
            c = w.prim(f"{parent}/fray_{i:03d}", "BasisCurves", custom(orrunfx="fray", kind=st.kind, style=st.name))
            thread(c, st, np.full(len(fp.length), 4))
            w.attr(c, "points", "point3f[]", samples=[(f["frame"], cv[i]) for f, cv in zip(frames, loose, strict=True)])
        fidents = _unique_idents([f"fastener_{fa.fastener.name}" for fa in tr.fasteners])
        for j, fa in enumerate(tr.fasteners):
            st = fa.style
            per_frame = [(f["frame"], m[j]) for f, m in zip(frames, meshes, strict=True)]
            m = w.prim(f"{parent}/{fidents[j]}", "Mesh", custom(
                orrunfx="fastener", kind=fa.fastener.kind, style=st.name, metal=st.metal))
            _topology(w, m, per_frame[0][1][1])
            w.attr(m, "subdivisionScheme", "uniform token", "none")
            w.attr(m, "primvars:displayColor", "color3f[]", [st.color])
            w.attr(m, "primvars:displayColor:interpolation", "uniform token", "constant")
            w.attr(m, "points", "point3f[]", samples=[(fr, mm[0]) for fr, mm in per_frame])

    def _rebar_usd(self, w) -> None:
        """The steel bars in breaking things as animated BasisCurves: a snapped bar is two curves from then on."""
        from .usd_out import custom

        got = [(f["frame"], f["bars"]) for f in self.frames if len(f.get("bars", {}).get("n", ()))]
        if not got:
            return
        c = w.prim("/World/breakRebar", "BasisCurves", custom(orrunfx="rebar"))
        w.attr(c, "type", "uniform token", "linear")
        w.attr(c, "curveVertexCounts", "int[]", samples=[(k, b["n"]) for k, b in got])
        w.attr(c, "points", "point3f[]", samples=[(k, b["x"]) for k, b in got])
        w.attr(c, "widths", "float[]", samples=[(k, 2 * np.asarray(b["r"])) for k, b in got])
        w.attr(c, "widths:interpolation", "uniform token", "uniform")

    def _debris_usd(self, w) -> None:
        """Debris chunks and dust as animated Points ("debris" with each chunk's width, "dust" with a fine
        constant width); pyro and renderers take them from here."""
        from .usd_out import custom

        if not any("debris" in f for f in self.frames):
            return
        for name, width in (("breakDebris", None), ("breakDust", 0.004)):
            key = name[5:].lower()
            pr = w.prim(f"/World/{name}", "Points", custom(orrunfx=name))
            pts = [(f["frame"], f[key][0] if key == "debris" else f[key]) for f in self.frames if f.get(key) is not None]
            w.attr(pr, "points", "point3f[]", samples=pts)
            if width is None:
                w.attr(pr, "widths", "float[]", samples=[(f["frame"], 2 * np.asarray(f["debris"][1], np.float64))
                                                         for f in self.frames if f.get("debris") is not None])
            else:
                w.attr(pr, "widths", "float[]", [width])
                w.attr(pr, "widths:interpolation", "uniform token", "constant")

    def _breakables_usd(self, w, scene, first: int, used: list[str]) -> None:
        """Each breakable as an Xform of pieces: each piece an animated Xform holding its render mesh, with
        the broken faces in a GeomSubset named "interior" (bind the inside look to it)."""
        brs = [b for b in getattr(scene, "breakables", []) if b.solver == "rigid"]
        if not brs or not all("bodies" in f for f in self.frames):
            return
        from ..destruction.build import inside_of, material_of
        from ..destruction.cuts import from_array, tree_of
        from ..fields.inside import pattern_value
        from .usd_out import custom

        names = _unique_idents(used + [b.name for b in brs])[len(used):]
        cuts = from_array(self.frames[-1]["cuts"]) if "cuts" in self.frames[-1] else []
        born, died = {}, {}  # body -> the first frame it is there, the first it is not
        for f in self.frames:
            for c in from_array(f.get("cuts", ())):
                died.setdefault(c.body, f["frame"])
                for k in range(c.first, c.first + c.count):
                    born.setdefault(k, f["frame"])
        tree = tree_of(scene)
        assert tree is not None
        for b, ident, mine in zip(brs, names, tree.alive(cuts, ever=True), strict=True):
            mat = material_of(b)
            spec = inside_of(b)
            x = w.prim(f"/World/{ident}", "Xform", custom(orrunfx="breakable", material=mat.name, look=mat.look,
                                                          interior=mat.interior))
            start = min(mine)
            for k, (_, p) in mine.items():
                if k >= len(self.frames[0]["bodies"]):
                    break
                px = w.prim(f"{x}/piece_{k - start if k not in born else k:04d}", "Xform")
                there = [f for f in self.frames if born.get(k, f["frame"]) <= f["frame"] <= died.get(k, f["frame"])]
                _pose(w, px, [(f["frame"], f["bodies"][k]) for f in there])
                if k in born or k in died:
                    seen = [f["frame"] for f in self.frames]
                    w.attr(px, "visibility", "token", samples=[
                        (i, "inherited" if born.get(k, i) <= i and i < died.get(k, i + 1) else "invisible") for i in seen])
                m = w.prim(f"{px}/geo", "Mesh")
                _topology(w, m, p.faces)
                w.attr(m, "points", "point3f[]", p.vertices)
                w.attr(m, "subdivisionScheme", "uniform token", "none")
                if spec is not None:  # ring or layer number per point (FS5): an inside shader makes rings of it
                    w.attr(m, "primvars:inside", "float[]", pattern_value(spec, p.vertices + p.centre), interp="vertex")
                inner = np.nonzero(p.interior)[0]
                if len(inner):
                    sub = w.prim(f"{m}/interior", "GeomSubset")
                    w.attr(sub, "elementType", "uniform token", "face")
                    w.attr(sub, "familyName", "uniform token", "materialBind")
                    w.attr(sub, "indices", "int[]", inner)


def hardware_render_mesh(h) -> tuple[np.ndarray, np.ndarray]:
    """A hardware piece's mesh for renders, in its own frame: render_* when set, else its surface."""
    if getattr(h, "render_points", ()) and getattr(h, "render_triangles", ()):
        return np.asarray(h.render_points, float), np.asarray(h.render_triangles, int)
    from ..cloth.hardware import hardware_mesh

    v, f = hardware_mesh(h)
    return np.asarray(v, float), np.asarray(f, int)


_FIXED = ["tank", "Looks", "breakDebris", "breakDust", "breakRebar"]  # prims written under these names whatever the scene


def _pose(w, prim: str, poses: list) -> None:
    """Keyed translate + orient from (frame, (x, y, z, qx, qy, qz, qw)) pairs."""
    w.attr(prim, "xformOp:translate", "double3", samples=[(fr, np.asarray(t)[:3]) for fr, t in poses])
    w.attr(prim, "xformOp:orient", "quatf", samples=[(fr, np.asarray(t)[3:7]) for fr, t in poses])
    w.attr(prim, "xformOpOrder", "uniform token[]", ["xformOp:translate", "xformOp:orient"])


def _topology(w, mesh: str, tri) -> None:
    tri = np.asarray(tri).reshape(-1, 3)
    w.attr(mesh, "faceVertexCounts", "int[]", np.full(len(tri), 3))
    w.attr(mesh, "faceVertexIndices", "int[]", tri)


def uncovered(faces, hidden: np.ndarray):
    """(counts, indices) without the faces whose points are all ``hidden`` under clothes."""
    if faces is None:
        return None
    counts, indices = (np.asarray(x) for x in faces)
    ends = np.cumsum(counts)
    seen = np.add.reduceat(~hidden[indices], ends - counts) > 0
    return counts[seen], indices[np.repeat(seen, counts)]


def _torn_topology(w, m, tris: list, faces) -> None:
    """A mesh's triangles; one that can tear (``tris``: (frame, triangles)) writes new ones only on the frames they change."""
    if not tris:
        _topology(w, m, faces)
        return
    new = [t for i, t in enumerate(tris) if not i or not np.array_equal(t[1], tris[i - 1][1])]
    w.attr(m, "faceVertexCounts", "int[]", samples=[(k, np.full(len(t), 3)) for k, t in new])
    w.attr(m, "faceVertexIndices", "int[]", samples=new)


def linear(rgb) -> tuple[float, float, float]:
    """An sRGB colour as linear light."""
    c = np.asarray(rgb, float)
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).tolist())


def outfit_pieces(scene) -> dict[str, dict[str, tuple[str, tuple, float | None]]]:
    """{"character.piece": {part: (fabric, sRGB colour, roughness or None for the fabric's own)}} of every ready outfit and
    armor in the scene; "" is the piece itself, the others its trims."""
    from ..character import armor as AR
    from ..character.armory import NAMES, look_of
    from ..character.wardrobe import TRIM, settings_of

    out: dict = {}
    for c in getattr(scene, "characters", None) or []:
        for piece, p in (settings_of(c.outfit)["pieces"] if c.outfit else {}).items():
            looks = out[f"{c.name}.{piece}"] = {"": (p["fabric"], p["colour"], None)}
            if p["make"] in TRIM:
                what, fabric, colour = TRIM[p["make"]]
                looks[what] = (fabric, colour, None)
        for piece, p in (AR.settings_of(c.armor)["pieces"] if getattr(c, "armor", None) else {}).items():
            out[f"{c.name}.{piece}"] = {what: look_of(p, kind) for kind, what in NAMES.items()}
    return out


def _skin_prim(w, name: str, ident: str, frames: list[dict], faces) -> None:
    """A character's skin: an animated Mesh with the body's faces, or Points in bakes from before 2026-12-26 that had none."""
    from .usd_out import custom

    pr = w.prim(f"/World/{ident}", "Mesh" if faces is not None else "Points", custom(orrunfx="character", character=name))
    if faces is not None:
        counts, indices = faces
        w.attr(pr, "faceVertexCounts", "int[]", counts)
        w.attr(pr, "faceVertexIndices", "int[]", indices)
        w.attr(pr, "subdivisionScheme", "uniform token", "none")
    else:
        w.attr(pr, "widths", "float[]", [0.004])
        w.attr(pr, "widths:interpolation", "uniform token", "constant")
    w.attr(pr, "points", "point3f[]", samples=[(f["frame"], f["skins"][name]) for f in frames])


def stones_of(scene, faces: dict) -> dict[str, tuple[str, Any, Any]]:
    """{prim name wanted: (character, its ``character.hide_make.Hide``, which of its stones aren't under clothes or None for all)} of the
    characters with a stone hide. ``faces``: each character's recorded skin faces, which leave out what is covered."""
    from ..character import hide_make
    from .character_view import unused

    out = {}
    for c in getattr(scene, "characters", None) or []:
        if getattr(c, "hide", None):
            try:
                made = hide_make.make(c.package, c.hide)
            except (OSError, ValueError, KeyError, TypeError, IndexError):  # it isn't drawn either
                continue
            if made is not None:
                out[f"{c.name}_stones"] = (c.name, made, made.bare(unused(faces.get(c.name), len(made.carried.rest))))
    return out


def _stones_usd(w, scene, frames: list[dict], used: list[str], faces: dict) -> None:
    """The stones on a character's skin: one animated Mesh of their tops, each stone in its colours (a renderer elsewhere has no field models)."""
    from .usd_out import custom

    there = {n: x for n, x in stones_of(scene, faces).items() if any(x[0] in f.get("skins", {}) for f in frames)}
    for ident, (name, hide, bare) in zip(_unique_idents(used + list(there))[len(used):], there.values(), strict=True):
        mine = [f for f in frames if name in f.get("skins", {}) and len(f["skins"][name]) == len(hide.carried.rest)]
        if not mine:
            continue
        _p, tris, which, colours = hide.mesh()
        if bare is not None:
            tris = tris[bare[which[tris[:, 0]]]]
        m = w.prim(f"/World/{ident}", "Mesh", custom(orrunfx="character_stones", character=name))
        w.attr(m, "faceVertexCounts", "int[]", np.full(len(tris), 3))
        w.attr(m, "faceVertexIndices", "int[]", tris.ravel())
        w.attr(m, "subdivisionScheme", "uniform token", "none")
        w.attr(m, "primvars:displayColor", "color3f[]", colours)
        w.attr(m, "primvars:displayColor:interpolation", "uniform token", "vertex")
        w.attr(m, "points", "point3f[]", samples=[(f["frame"], hide.posed_mesh(f["skins"][name])[0].astype(np.float32)) for f in mine])


def _skeletons_usd(w, scene, frames) -> None:
    """Each character's skeleton, baked: a SkelRoot holding a UsdSkel Skeleton and its SkelAnimation (joint
    translations and rotations per frame, parent-relative), so Blender and other USD readers get an
    armature that moves with the baked skin. Written only for frames that recorded joints (A7)."""
    from .usd_out import custom

    names = list(dict.fromkeys(n for f in frames for n in f.get("joints", {})))
    chars = {c.name: c for c in getattr(scene, "characters", [])}
    taken = set(w.children("/World"))
    idents = []
    for ident in _unique_idents([f"{n}_rig" for n in names]):  # never the name of a prim already written
        base, k = ident, 2
        while ident in taken:
            ident, k = f"{base}_{k}", k + 1
        taken.add(ident)
        idents.append(ident)
    for name, ident in zip(names, idents, strict=True):
        c = chars.get(name)
        if c is None:
            continue
        try:
            from ..solvers.character import load_character

            sk = load_character(c).skeleton
        except Exception:  # noqa: BLE001 - a package that cannot be read now: the skin is still baked
            continue
        mine = [f for f in frames if name in f.get("joints", {}) and len(f["joints"][name]) == len(sk.joints)]
        if not mine:
            continue
        paths = sk.paths()
        par = np.asarray(sk.parents)
        child = par >= 0
        trans, rots = [], []
        for f in mine:
            wm = np.asarray(f["joints"][name], np.float64)
            local = wm.copy()
            local[child] = np.linalg.inv(wm[par[child]]) @ wm[child]
            trans.append((f["frame"], local[:, :3, 3]))
            rots.append((f["frame"], _quat_xyzw(local[:, :3, :3])))
        root = w.prim(f"/World/{ident}", "SkelRoot", custom(orrunfx="character_rig", character=name))
        s = w.prim(f"{root}/skeleton", "Skeleton", api=("SkelBindingAPI",))
        w.attr(s, "joints", "uniform token[]", paths)
        # USD matrices are row vectors: the transpose of ours
        w.attr(s, "bindTransforms", "uniform matrix4d[]", np.swapaxes(np.asarray(sk.bind, np.float64), -1, -2))
        w.attr(s, "restTransforms", "uniform matrix4d[]", np.swapaxes(np.asarray(sk.rest_local(), np.float64), -1, -2))
        anim = w.prim(f"{s}/anim", "SkelAnimation")
        w.rel(s, "skel:animationSource", anim)
        w.attr(anim, "joints", "uniform token[]", paths)
        w.attr(anim, "translations", "float3[]", samples=trans)
        w.attr(anim, "rotations", "quatf[]", samples=rots)
        w.attr(anim, "scales", "half3[]", np.ones((len(paths), 3)))


def _quat_xyzw(r: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) as unit quaternions, rows (x, y, z, w)."""
    rs = np.asarray(r, np.float64).reshape(-1, 3, 3)
    out = np.empty((len(rs), 4))
    for n in range(len(rs)):
        m = rs[n]
        t = np.trace(m)
        if t > 0:
            s = 2.0 * np.sqrt(1.0 + t)
            q = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
        else:
            i = int(np.argmax(np.diag(m)))
            j, k = (i + 1) % 3, (i + 2) % 3
            s = 2.0 * np.sqrt(max(1.0 + m[i, i] - m[j, j] - m[k, k], 1e-300))
            v = [0.0, 0.0, 0.0]
            v[i] = 0.25 * s
            v[j] = (m[j, i] + m[i, j]) / s
            v[k] = (m[k, i] + m[i, k]) / s
            q = ((m[k, j] - m[j, k]) / s, *v)
        q = np.asarray(q) / np.linalg.norm(q)
        out[n] = (q[1], q[2], q[3], q[0])
    return out


def _ident(name: str) -> str:
    # USD prim names: ASCII letters, digits and _ only, not starting with a digit
    s = "".join(c if (c.isascii() and c.isalnum()) or c == "_" else "_" for c in name)
    return s if s and not s[0].isdigit() else f"_{s}"


def _unique_idents(names: list[str]) -> list[str]:
    """Prim names for objects; names that clean up the same ("a b", "a_b") get _2, _3..."""
    out: list[str] = []
    used: set[str] = set()
    for n in names:
        base = ident = _ident(n)
        k = 2
        while ident in used:
            ident, k = f"{base}_{k}", k + 1
        used.add(ident)
        out.append(ident)
    return out


__all__ = ["CacheRecorder", "np"]


# -- frame dicts <-> named arrays in the frame cache ---------------------------------------------------------
STATIC_FRAME = -1  # topology (faces) lives in this frame of the file
_GROUPS = ("chunks", "bars", "skins", "joints", "sheets", "sheet_tris", "cloth", "cloth_tris", "hardware")


def _flatten(f: dict) -> dict[str, np.ndarray]:
    out = {}
    for k, v in f.items():
        if k == "frame":
            continue
        if k == "debris":
            out["debris/x"], out["debris/r"] = v
        elif k in _GROUPS:
            out.update({f"{k}/{n}": a for n, a in v.items()})
            out[f"{k}/"] = np.zeros(0, np.uint8)  # keeps an empty group (no objects) as present
        else:
            out[k] = v
    return out


def _unflatten(frame: int, arrays: dict[str, np.ndarray]) -> dict:
    f: dict = {"frame": frame}
    for name, a in arrays.items():
        head, _, rest = name.partition("/")
        if head in ("debris", "splats"):
            continue
        if head in _GROUPS:
            group = f.setdefault(head, {})
            if rest:
                group[rest] = a
        else:
            f[name] = a
    if "debris/x" in arrays:
        f["debris"] = (arrays["debris/x"], arrays["debris/r"])
    return f


def _shown(x: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """What is drawn of something worn (a ``core.cloth_view`` entry): (its triangles, {part: which of them}). The rest lies
    under other pieces and may come through them."""
    ids = [np.asarray(i, np.int64) for _what, _fabric, i in x["panels"]]
    ends = np.cumsum([0, *map(len, ids)])
    tris = np.asarray(x["triangles"])[np.concatenate(ids)] if ids else np.zeros((0, 3), np.int32)
    return tris, {p[0]: np.arange(a, b) for p, a, b in zip(x["panels"], ends[:-1], ends[1:], strict=True)}


def parts_of(rec, name: str) -> dict[str, np.ndarray]:
    """{part: triangle numbers} of something worn in a recording; one part ("") in recordings that don't say."""
    got = getattr(rec, "cloth_parts", {}).get(name)
    return got if got is not None else {"": np.arange(len(rec.cloth_faces[name]))}


def _flatten_statics(faces: dict, sheet_faces: dict, cloth_faces: dict, cloth_parts: dict | None = None, cloth_rest: dict | None = None) -> dict[str, np.ndarray]:
    out = {}
    for n, fc in faces.items():
        if fc is None:
            out[f"faces_none/{n}"] = np.zeros(0, np.uint8)
        else:
            out[f"faces/{n}/counts"], out[f"faces/{n}/indices"] = (np.asarray(x) for x in fc)
    out.update({f"sheet_faces/{n}": np.asarray(t) for n, t in sheet_faces.items()})
    out.update({f"cloth_faces/{n}": np.asarray(t) for n, t in cloth_faces.items()})
    out.update({f"cloth_parts/{n}/{what}": np.asarray(i) for n, parts in (cloth_parts or {}).items() for what, i in parts.items()})
    out.update({f"cloth_rest/{n}": np.asarray(x) for n, x in (cloth_rest or {}).items()})
    return out


def _unflatten_statics(st: dict[str, np.ndarray]) -> tuple[dict, dict, dict, dict, dict]:
    faces, sheet, cloth, parts, still = {}, {}, {}, {}, {}
    for name, a in st.items():
        head, _, rest = name.partition("/")
        if head == "faces_none":
            faces[rest] = None
        elif head == "faces":
            n, _, part = rest.rpartition("/")
            pair = faces.setdefault(n, [None, None])
            pair[0 if part == "counts" else 1] = a
        elif head == "sheet_faces":
            sheet[rest] = a
        elif head == "cloth_faces":
            cloth[rest] = a
        elif head == "cloth_parts":
            n, _, what = rest.rpartition("/")
            parts.setdefault(n, {})[what] = a
        elif head == "cloth_rest":
            still[rest] = a
    faces = {n: (tuple(v) if v is not None else None) for n, v in faces.items()}
    return faces, sheet, cloth, parts, still


def _same(a: dict | None, b: dict | None) -> bool:
    if a is None or b is None or a.keys() != b.keys():
        return False
    return all(x.shape == b[k].shape and x.dtype == b[k].dtype and np.array_equal(x, b[k]) for k, x in a.items())


class _DiskFrames:
    """The committed frames of a cache file as a read-only sequence of frame dicts, loaded on demand
    (one frame at a time, so a long recording never has to fit in RAM)."""

    def __init__(self, path: Path):
        from .framecache import open_reader

        self._r = open_reader(path)
        self._ids = [f for f in self._r.frames() if f != STATIC_FRAME]

    def numbers(self) -> list[int]:
        """The frame numbers, without loading a frame."""
        return [int(f) for f in self._ids]

    def __len__(self) -> int:
        return len(self._ids)

    def __bool__(self) -> bool:
        return bool(self._ids)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        f = self._ids[i]
        # (recordings made before format 54 also hold splats, which nothing reads any more)
        return _unflatten(f, {n: self._r.read_array(f, n) for n in self._r.names(f)
                              if not n.startswith(("ckpt/", "splats/"))})

    def __iter__(self):
        for k in range(len(self)):
            yield self[k]
