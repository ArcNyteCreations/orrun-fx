# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame caches: recorded while a sim runs, exported as plain-text USD (.usda).

With a path, CacheRecorder writes every frame to a crash-safe frame cache file as it is cooked
(core/framecache.py), so RAM holds no frames and a crash or kill keeps every frame already cooked; without
one it keeps frames in memory, as before.

Phase 1 writes USDA directly so there is no dependency on the USD libraries;
Blender, Houdini and usdview all open it. Rigid bodies become animated Cube
xforms, the fluid becomes an animated Points prim, a character's simulated skin an animated
Mesh on its body mesh's topology.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class CacheRecorder:
    def __init__(self, path: str | Path | None = None, codec: str = "zstd", resume: bool = False):
        """``path``: stream frames to this frame cache file (``resume`` keeps the frames already committed in
        it, as after a crash; otherwise it starts empty). ``error`` is set, and recording stops, if the disk
        fills or fails: the frames committed before that stay readable."""
        self.fps = 24.0
        self.error: str | None = None
        self.splat_errors: dict[str, str] = {}  # character -> why its splats were left out of a frame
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

    def record(self, sim, checkpoint: bool = False) -> None:
        """Keep this frame. ``checkpoint`` (file recordings only) also saves the whole sim state with it, so a
        crash can carry on from here (core/checkpoint.py)."""
        self.fps = sim.scene.settings.fps
        f = {"frame": sim.frame}
        if "rigid" in sim.solvers:
            f["bodies"] = sim.solvers["rigid"].body_transforms().copy()
            deb = getattr(sim.solvers["rigid"], "debris", None)
            if deb is not None:
                x, r, _ = deb.chunks()
                f["debris"] = (x.copy(), r.copy())
                f["dust"] = deb.dust()[0].copy()
        if "fluid" in sim.solvers:
            f["points"] = sim.solvers["fluid"].positions().copy()
        if "character" in sim.solvers:
            ch = sim.solvers["character"]
            f["skins"] = {r.obj.name: ch.skin_mesh(r.obj.name)[0].astype(np.float32) for r in ch.runs}
            if hasattr(ch, "joints"):  # the skeleton, for the USD bake's UsdSkel animation
                f["joints"] = {r.obj.name: ch.joints(r.obj.name).astype(np.float32) for r in ch.runs}
            self.faces = {r.obj.name: ch.skin_faces(r.obj.name) for r in ch.runs}
            if hasattr(ch, "splat_store"):  # the posed splats, compact (32 bytes a splat), for the renderer
                stores = {}
                for r in ch.runs:
                    try:
                        st = ch.splat_store(r.obj.name)
                    except (ValueError, FloatingPointError) as e:  # a splat that won't pose never stops a recording
                        self.splat_errors[r.obj.name] = f"frame {sim.frame}: {e}"
                        continue
                    if st is not None:
                        stores[r.obj.name] = st
                if stores:
                    f["splats"] = stores
        if "metal" in sim.solvers:
            m = sim.solvers["metal"]
            f["sheets"] = {sh.name: m.positions(sh.name).astype(np.float32) for sh in m.sheets}
            self.sheet_faces = {sh.name: m.triangles(sh.name) for sh in m.sheets}
        if "cloth" in sim.solvers:
            c = sim.solvers["cloth"]
            names = [g.name for g in sim.scene.garments if g.solver == "cloth"]
            names += [s.name for s in getattr(sim.scene, "straps", []) if getattr(s, "solver", "cloth") == "cloth"]
            f["cloth"] = {n: c.positions(n).astype(np.float32).copy() for n in names if n in c.objects}
            self.cloth_faces = {n: c.triangles(n) for n in f["cloth"]}
            if hasattr(c, "hardware_names"):  # hardware pieces' poses (x, y, z, qx, qy, qz, qw)
                hw = {n: np.asarray(c.hardware_transform(n), float).copy() for n in c.hardware_names()}
                if hw:
                    f["hardware"] = hw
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

    # -- the file -------------------------------------------------------------------------------------
    def _write_disk(self, f: dict, sim=None) -> None:
        w = self._writer
        statics = _flatten_statics(self.faces, getattr(self, "sheet_faces", {}), getattr(self, "cloth_faces", {}))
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
            self.faces, self.sheet_faces, self.cloth_faces = _unflatten_statics(st)
            self._statics_written = st

    def write_usda(self, path: str, scene, hero: bool = False) -> dict:
        """Write the recorded frames as USD. ``hero`` adds, for each garment, its thick shell ("hero": rolled
        hems, seam ridges, pattern UVs in primvars:st) and its surfels ("Surfels") for close-up renders."""
        self.hero = bool(hero)
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        start, end = self.frames[0]["frame"], self.frames[-1]["frame"]
        out = [
            "#usda 1.0",
            "(",
            '    defaultPrim = "World"',
            f"    startTimeCode = {start}",
            f"    endTimeCode = {end}",
            f"    timeCodesPerSecond = {self.fps:g}",
            '    upAxis = "Z"',
            "    metersPerUnit = 1",
            ")",
            "",
            'def Xform "World"',
            "{",
        ]
        if scene.tank is not None:
            # the static tank, as a guide cube (not rendered by default) that renderers rebuild as glass
            lo, hi = np.array(scene.tank.lo, float), np.array(scene.tank.hi, float)
            out += [
                '    def Cube "tank" (',
                '        customData = {string orrunfx = "tank"}',
                "    )",
                "    {",
                "        double size = 2",
                '        uniform token purpose = "guide"',
                f"        double3 xformOp:translate = ({_v((lo + hi) / 2)})",
                f"        float3 xformOp:scale = ({_v((hi - lo) / 2)})",
                '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
                "    }",
            ]
        boxes = [b for b in scene.rigid_boxes if b.solver == "rigid"]
        idents = _unique_idents([b.name for b in boxes] + [f.name for f in scene.fluids[:1]])
        for i, b in enumerate(boxes):
            out += [
                f'    def Xform "{idents[i]}"',
                "    {",
                "        double3 xformOp:translate.timeSamples = {",
                *[f"            {f['frame']}: ({_v(f['bodies'][i, :3])})," for f in self.frames],
                "        }",
                "        quatf xformOp:orient.timeSamples = {",
                *[f"            {f['frame']}: ({_q(f['bodies'][i, 3:])})," for f in self.frames],
                "        }",
                '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                '        def Cube "geo"',
                "        {",
                "            double size = 2",
                f"            float3 xformOp:scale = ({_v(b.half_extents)})",
                '            uniform token[] xformOpOrder = ["xformOp:scale"]',
                "        }",
                "    }",
            ]
        out += self._breakables_usda(scene, len(boxes), idents)
        out += self._debris_usda()
        out += self._sheets_usda(scene, idents)
        out += self._cloth_usda(scene, idents)
        out += self._hardware_usda(scene, idents)
        if any("points" in f for f in self.frames):
            fluid = scene.fluids[0]
            width = fluid.spacing
            out += [
                f'    def Points "{idents[len(boxes)]}"',
                "    {",
                "        point3f[] points.timeSamples = {",
                *[f"            {f['frame']}: [{', '.join(f'({_v(x)})' for x in f['points'])}]," for f in self.frames],
                "        }",
                f"        float[] widths = [{width:g}]",
                '        uniform token widths:interpolation = "constant"',
                "    }",
            ]
        names = list(dict.fromkeys(n for f in self.frames for n in f.get("skins", {})))
        for name, ident in zip(names, _unique_idents([f"{n}_skin" for n in names]), strict=True):
            out += _skin_prim(name, ident, [f for f in self.frames if name in f.get("skins", {})], self.faces.get(name))
        out += _skeletons_usda(scene, self.frames, out)
        out.append("}")
        p.write_text("\n".join(out) + "\n", encoding="utf-8")
        return {"path": str(p), "frames": len(self.frames), "start": start, "end": end}


    def _sheets_usda(self, scene, used: list[str]) -> list[str]:
        """Each metal sheet as one animated Mesh (the dented plate; a renderer gives it its thickness)."""
        faces = getattr(self, "sheet_faces", {})
        names = [m.name for m in scene.metal_sheets if m.name in faces and any("sheets" in f for f in self.frames)]
        if not names:
            return []
        idents = _unique_idents(list(used) + names)[len(used):]
        thick = {m.name: m.thickness for m in scene.metal_sheets}
        out: list[str] = []
        for ident, name in zip(idents, names, strict=True):
            tri = faces[name]
            out += [f'    def Mesh "{ident}" (', '        customData = {string orrunfx = "metal_sheet"}', "    )", "    {",
                    f"        int[] faceVertexCounts = [{', '.join('3' for _ in range(len(tri)))}]",
                    f"        int[] faceVertexIndices = [{', '.join(str(int(i)) for i in tri.ravel())}]",
                    "        uniform bool doubleSided = 1",
                    f"        float primvars:orrunfx:thickness = {thick[name]:g}",
                    "        point3f[] points.timeSamples = {"]
            for f in self.frames:
                pts = f.get("sheets", {}).get(name)
                if pts is not None:
                    out.append(f"            {f['frame']}: [{', '.join(f'({_v(x)})' for x in pts)}],")
            out += ["        }", "    }"]
        return out

    def _cloth_usda(self, scene, used: list[str]) -> list[str]:
        """Garments and straps as animated Meshes; a garment's stitches as BasisCurves (one curve per
        thread, widths = the thread's diameter, its colour, kind and style in customData) and its
        fasteners as Meshes riding on the cloth."""
        from ..cloth.stitching import has_trims

        faces = getattr(self, "cloth_faces", {})
        names = [n for n in faces if any(n in f.get("cloth", {}) for f in self.frames)]
        if not names:
            return []
        frames = {n: [f for f in self.frames if n in f.get("cloth", {})] for n in names}
        idents = _unique_idents(list(used) + names)[len(used):]
        garments = {g.name: g for g in scene.garments}
        out: list[str] = []
        for ident, name in zip(idents, names, strict=True):
            tri = faces[name]
            kind = "garment" if name in garments else "strap"
            # an Xform holding the cloth Mesh ("geo") and, for a garment, its stitches and fasteners
            out += [f'    def Xform "{ident}" (', f'        customData = {{string orrunfx = "{kind}"}}', "    )", "    {",
                    '        def Mesh "geo"', "        {",
                    f"            int[] faceVertexCounts = [{', '.join('3' for _ in range(len(tri)))}]",
                    f"            int[] faceVertexIndices = [{', '.join(str(int(i)) for i in tri.ravel())}]",
                    "            uniform bool doubleSided = 1",
                    '            uniform token subdivisionScheme = "none"',
                    "            point3f[] points.timeSamples = {",
                    *[f"                {f['frame']}: [{', '.join(f'({_p(x)})' for x in f['cloth'][name])}]," for f in frames[name]],
                    "            }", "        }"]  # fmt: skip
            g = garments.get(name)
            if g is not None and has_trims(g):
                out += self._trims_usda(g, frames[name])
            if g is not None and getattr(self, "hero", False):
                out += self._hero_usda(g, frames[name])
            out.append("    }")
        return out

    def _hero_usda(self, g, frames: list[dict]) -> list[str]:
        """A garment's hero shell (Mesh "hero") and surfels (Points "Surfels", orrun:/splatchar: primvars)."""
        from ..cloth import hero as H
        from ..cloth.pattern import build_garment

        gm = build_garment(g.panels, g.seams, g.resolution, g.tacks, getattr(g, "fasteners", ()))
        if len(gm.positions) != len(frames[0]["cloth"][g.name]):
            return []  # the cloth on record is not this pattern's mesh (edited since): no hero output
        shells = [H.hero_shell(g, gm, f["cloth"][g.name]) for f in frames]
        sh = shells[0]
        sb = H.hero_surfels(g, gm)
        surf = [sb.frame(f["cloth"][g.name]) for f in frames]
        s0 = surf[0]
        mats = ", ".join(_str(m) for m in sb.materials)
        out = ['        def Mesh "hero" (',
               f'            customData = {{string orrunfx = "hero_shell"; string[] materials = [{mats}]}}',
               "        )", "        {",
               f"            int[] faceVertexCounts = [{', '.join('3' for _ in range(len(sh.triangles)))}]",
               f"            int[] faceVertexIndices = [{', '.join(str(int(i)) for i in sh.triangles.ravel())}]",
               '            uniform token subdivisionScheme = "none"',
               f"            texCoord2f[] primvars:st = [{', '.join(f'({_p(u)})' for u in sh.st)}]" + ' (interpolation = "vertex")',
               f"            int[] primvars:orrun:panel = [{', '.join(str(int(i)) for i in sh.panel)}]" + ' (interpolation = "uniform")',
               f"            int[] primvars:orrun:side = [{', '.join(str(int(i)) for i in sh.side)}]" + ' (interpolation = "uniform")',
               "            point3f[] points.timeSamples = {",
               *[f"                {f['frame']}: [{', '.join(f'({_p(x)})' for x in s.points)}]," for f, s in zip(frames, shells, strict=True)],
               "            }", "        }",
               '        def Points "Surfels" (',
               f'            customData = {{string orrunfx = "cloth_surfels"; string kernel = "surfel"; string[] materials = [{mats}]}}',
               "        )", "        {",
               "            point3f[] points.timeSamples = {",
               *[f"                {f['frame']}: [{', '.join(f'({_p(x)})' for x in s['position'])}]," for f, s in zip(frames, surf, strict=True)],
               "            }",
               "            quatf[] orientations.timeSamples = {",
               *[f"                {f['frame']}: [{', '.join(f'({_p(q)})' for q in s['rotation'])}]," for f, s in zip(frames, surf, strict=True)],
               "            }",
               f"            float3[] scales = [{', '.join(f'({_p(x)})' for x in s0['scale'])}]",
               f"            float[] widths = [{', '.join(f'{6 * float(x[0]):.5g}' for x in s0['scale'])}]",
               f"            float[] opacities = [{', '.join('1' for _ in s0['opacity'])}]",
               f"            color3f[] primvars:splatchar:albedo = [{', '.join(f'({_v(c)})' for c in s0['albedo'])}]" + ' (interpolation = "vertex")',
               f"            float[] primvars:splatchar:roughness = [{', '.join(f'{float(r):.4g}' for r in s0['roughness'])}]" + ' (interpolation = "vertex")',
               f"            int[] primvars:orrun:material = [{', '.join(str(int(m)) for m in s0['material'])}]" + ' (interpolation = "vertex")',
               f"            int[] primvars:orrun:shell = [{', '.join(str(int(m)) for m in s0['shell'])}]" + ' (interpolation = "vertex")',
               "        }"]  # fmt: skip
        return out

    def _hardware_usda(self, scene, used: list[str]) -> list[str]:
        """Each hardware piece the cloth solver moved: an Xform keyed with its pose, holding its render Mesh
        ("geo": the fine render_* mesh when it has one) in its own frame. Its looks bind per face through
        GeomSubsets to placeholder Materials under /World/Looks (customData look = the look name), for a
        renderer or Blender to resolve."""
        pieces = [h for h in getattr(scene, "hardware", []) if any(h.name in f.get("hardware", {}) for f in self.frames)]
        if not pieces:
            return []
        idents = _unique_idents(list(used) + [h.name for h in pieces])[len(used):]
        looks = sorted({lk for h in pieces for lk in h.looks})
        look_ids = dict(zip(looks, _unique_idents(looks), strict=True))
        out: list[str] = []
        if looks:
            out += ['    def Scope "Looks"', "    {"]
            for lk in looks:
                out += [f'        def Material "{look_ids[lk]}" (', f"            customData = {{string look = {_str(lk)}}}",
                        "        )", "        {", "        }"]  # fmt: skip
            out.append("    }")
        for ident, h in zip(idents, pieces, strict=True):
            pts, tri = hardware_render_mesh(h)
            frames = [f for f in self.frames if h.name in f.get("hardware", {})]
            bind = ['            prepend apiSchemas = ["MaterialBindingAPI"]'] if h.looks else []
            out += [f'    def Xform "{ident}" (',
                    f'        customData = {{string orrunfx = "hardware"; string material = {_str(h.material)}}}',
                    "    )", "    {",
                    "        double3 xformOp:translate.timeSamples = {",
                    *[f"            {f['frame']}: ({_p(f['hardware'][h.name][:3])})," for f in frames],
                    "        }",
                    "        quatf xformOp:orient.timeSamples = {",
                    *[f"            {f['frame']}: ({_q(f['hardware'][h.name][3:])})," for f in frames],
                    "        }",
                    '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                    '        def Mesh "geo" (', *bind, "        )", "        {",
                    f"            int[] faceVertexCounts = [{', '.join('3' for _ in range(len(tri)))}]",
                    f"            int[] faceVertexIndices = [{', '.join(str(int(i)) for i in tri.ravel())}]",
                    f"            point3f[] points = [{', '.join(f'({_p(x)})' for x in pts)}]",
                    '            uniform token subdivisionScheme = "none"']  # fmt: skip
            if len(h.looks) == 1 and not h.face_look:
                out.append(f"            rel material:binding = </World/Looks/{look_ids[h.looks[0]]}>")
            elif h.looks:
                fl = np.asarray(h.face_look, int)
                out.append('            uniform token subsetFamily:materialBind:familyType = "partition"')
                for k, lk in enumerate(h.looks):
                    idx = np.flatnonzero(fl == k)
                    if not len(idx):
                        continue
                    out += [f'            def GeomSubset "look_{k}" (', '                prepend apiSchemas = ["MaterialBindingAPI"]',
                            f"                customData = {{string look = {_str(lk)}}}", "            )", "            {",
                            '                uniform token elementType = "face"', '                uniform token familyName = "materialBind"',
                            f"                int[] indices = [{', '.join(str(int(i)) for i in idx)}]",
                            f"                rel material:binding = </World/Looks/{look_ids[lk]}>", "            }"]  # fmt: skip
            out += ["        }", "    }"]
        return out

    def _trims_usda(self, g, frames: list[dict]) -> list[str]:
        from ..cloth.stitching import garment_trims

        tr = garment_trims(g)
        curves = [tr.curves(f["cloth"][g.name]) for f in frames]
        meshes = [tr.meshes(f["cloth"][g.name]) for f in frames]
        out: list[str] = []
        for i, r in enumerate(tr.runs):
            st = r.style
            n = len(r.over)
            out += [f'        def BasisCurves "stitch_{i:03d}" (',
                    f'            customData = {{string orrunfx = "stitch"; string kind = "{st.kind}"; string style = {_str(st.name)};'
                    f' string pattern = "{st.pattern}"; int seam = {r.seam}; double emission = {st.emission:g}}}',
                    "        )", "        {",
                    '            uniform token type = "linear"',
                    f"            int[] curveVertexCounts = [{n}]",
                    f"            float[] widths = [{st.diameter:g}]",
                    '            uniform token widths:interpolation = "constant"',
                    f"            color3f[] primvars:displayColor = [({_v(st.color)})]",
                    '            uniform token primvars:displayColor:interpolation = "constant"',
                    "            point3f[] points.timeSamples = {",
                    *[f"                {f['frame']}: [{', '.join(f'({_p(x)})' for x in c[i])}]," for f, c in zip(frames, curves, strict=True)],
                    "            }", "        }"]  # fmt: skip
        loose = [tr.loose(f["cloth"][g.name]) for f in frames]
        for i, fp in enumerate(tr.frays):  # loose threads where a seam was ripped: one curve each, 4 points
            st = fp.style
            n = len(fp.length)
            out += [f'        def BasisCurves "fray_{i:03d}" (',
                    f'            customData = {{string orrunfx = "fray"; string kind = "{st.kind}"; string style = {_str(st.name)}}}',
                    "        )", "        {",
                    '            uniform token type = "linear"',
                    f"            int[] curveVertexCounts = [{', '.join('4' for _ in range(n))}]",
                    f"            float[] widths = [{st.diameter:g}]",
                    '            uniform token widths:interpolation = "constant"',
                    f"            color3f[] primvars:displayColor = [({_v(st.color)})]",
                    '            uniform token primvars:displayColor:interpolation = "constant"',
                    "            point3f[] points.timeSamples = {",
                    *[f"                {f['frame']}: [{', '.join(f'({_p(x)})' for x in c[i].reshape(-1, 3))}],"
                      for f, c in zip(frames, loose, strict=True)],
                    "            }", "        }"]  # fmt: skip
        fidents = _unique_idents([f"fastener_{fp.fastener.name}" for fp in tr.fasteners])
        for j, fp in enumerate(tr.fasteners):
            st = fp.style
            per_frame = [(f["frame"], m[j]) for f, m in zip(frames, meshes, strict=True)]
            tri = per_frame[0][1][1]
            out += [f'        def Mesh "{fidents[j]}" (',
                    f'            customData = {{string orrunfx = "fastener"; string kind = "{fp.fastener.kind}"; string style = {_str(st.name)};'
                    f' string metal = "{st.metal}"}}',
                    "        )", "        {",
                    f"            int[] faceVertexCounts = [{', '.join('3' for _ in range(len(tri)))}]",
                    f"            int[] faceVertexIndices = [{', '.join(str(int(i)) for i in tri.ravel())}]",
                    '            uniform token subdivisionScheme = "none"',
                    f"            color3f[] primvars:displayColor = [({_v(st.color)})]",
                    '            uniform token primvars:displayColor:interpolation = "constant"',
                    "            point3f[] points.timeSamples = {",
                    *[f"                {fr}: [{', '.join(f'({_p(x)})' for x in m[0])}]," for fr, m in per_frame],
                    "            }", "        }"]  # fmt: skip
        return out

    def _debris_usda(self) -> list[str]:
        """Debris chunks and dust as animated Points ("debris" with each chunk's width, "dust" with a fine
        constant width); pyro and renderers take them from here."""
        if not any("debris" in f for f in self.frames):
            return []
        out: list[str] = []
        for name, width in (("breakDebris", None), ("breakDust", 0.004)):
            out += [f'    def Points "{name}" (', f'        customData = {{string orrunfx = "{name}"}}', "    )", "    {",
                    "        point3f[] points.timeSamples = {"]
            for f in self.frames:
                pts = f.get(name[5:].lower())
                if name == "breakDebris" and pts is not None:
                    pts = pts[0]
                if pts is None:
                    continue
                out.append(f"            {f['frame']}: [{', '.join(f'({_v(x)})' for x in pts)}],")
            out.append("        }")
            if width is None:
                out.append("        float[] widths.timeSamples = {")
                for f in self.frames:
                    if f.get("debris") is not None:
                        out.append(f"            {f['frame']}: [{', '.join(f'{2 * float(r):.4g}' for r in f['debris'][1])}],")
                out.append("        }")
            else:
                out.append(f"        float[] widths = [{width:g}]")
                out.append('        uniform token widths:interpolation = "constant"')
            out.append("    }")
        return out

    def _breakables_usda(self, scene, first: int, used: list[str]) -> list[str]:
        """Each breakable as an Xform of pieces: each piece an animated Xform holding its render mesh, with
        the broken faces in a GeomSubset named "interior" (bind the inside look to it)."""
        brs = [b for b in getattr(scene, "breakables", []) if b.solver == "rigid"]
        if not brs or not all("bodies" in f for f in self.frames):
            return []
        from ..destruction.build import break_up, inside_of, material_of
        from ..fields.inside import pattern_value

        out: list[str] = []
        names = _unique_idents(used + [b.name for b in brs])[len(used):]
        body = first
        for b, ident in zip(brs, names, strict=True):
            fr = break_up(b)
            mat = material_of(b)
            spec = inside_of(b)
            out += [
                f'    def Xform "{ident}" (',
                f'        customData = {{string orrunfx = "breakable"; string material = "{mat.name}"; '
                f'string look = "{mat.look}"; string interior = "{mat.interior}"}}',
                "    )",
                "    {",
            ]
            for p in fr.pieces:
                k = body + p.index
                if k >= len(self.frames[0]["bodies"]):
                    break
                inner = [int(i) for i in np.nonzero(p.interior)[0]]
                out += [
                    f'        def Xform "piece_{p.index:04d}"',
                    "        {",
                    "            double3 xformOp:translate.timeSamples = {",
                    *[f"                {f['frame']}: ({_v(f['bodies'][k, :3])})," for f in self.frames],
                    "            }",
                    "            quatf xformOp:orient.timeSamples = {",
                    *[f"                {f['frame']}: ({_q(f['bodies'][k, 3:])})," for f in self.frames],
                    "            }",
                    '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                    '            def Mesh "geo"',
                    "            {",
                    f"                int[] faceVertexCounts = [{', '.join(['3'] * len(p.faces))}]",
                    f"                int[] faceVertexIndices = [{', '.join(str(int(i)) for i in p.faces.ravel())}]",
                    f"                point3f[] points = [{', '.join(f'({_v(x)})' for x in p.vertices)}]",
                    '                uniform token subdivisionScheme = "none"',
                ]
                if spec is not None:  # ring or layer number per point (FS5): an inside shader makes rings of it
                    vals = pattern_value(spec, p.vertices + p.centre)
                    out += [f"                float[] primvars:inside = [{', '.join(f'{x:.5g}' for x in vals)}] (",
                            '                    interpolation = "vertex"', "                )"]
                if inner:
                    out += [
                        '                def GeomSubset "interior"',
                        "                {",
                        '                    uniform token elementType = "face"',
                        '                    uniform token familyName = "materialBind"',
                        f"                    int[] indices = [{', '.join(map(str, inner))}]",
                        "                }",
                    ]
                out += ["            }", "        }"]
            out.append("    }")
            body += len(fr.pieces)
        return out
def hardware_render_mesh(h) -> tuple[np.ndarray, np.ndarray]:
    """A hardware piece's mesh for renders, in its own frame: render_* when set, else its surface."""
    if getattr(h, "render_points", ()) and getattr(h, "render_triangles", ()):
        return np.asarray(h.render_points, float), np.asarray(h.render_triangles, int)
    if h.shape == "mesh":  # its own closed surface: no tet fill (that needs pytetwild, ZOZO only)
        from ..cloth.hardware import mesh_surface

        v, f = mesh_surface(h)
        return np.asarray(v, float), np.asarray(f, int)
    from ..solvers.cloth_zozo import hardware_mesh

    v, f, _ = hardware_mesh(h)
    return np.asarray(v, float), np.asarray(f, int)


def _skin_prim(name: str, ident: str, frames: list[dict], faces) -> list[str]:
    """A character's skin: an animated Mesh with the body's faces, or Points for a meshless skin sheet."""
    pts = [f"            {f['frame']}: [{', '.join(f'({_p(x)})' for x in f['skins'][name])}]," for f in frames]
    head = [f'    def {"Mesh" if faces is not None else "Points"} "{ident}" (',
            f'        customData = {{string orrunfx = "character"; string character = {_str(name)}}}',
            "    )", "    {"]  # fmt: skip
    if faces is not None:
        counts, indices = faces
        head += [
            f"        int[] faceVertexCounts = [{', '.join(str(int(c)) for c in counts)}]",
            f"        int[] faceVertexIndices = [{', '.join(str(int(i)) for i in indices)}]",
            '        uniform token subdivisionScheme = "none"',
        ]
    else:
        head += ["        float[] widths = [0.004]", '        uniform token widths:interpolation = "constant"']
    return [*head, "        point3f[] points.timeSamples = {", *pts, "        }", "    }"]


def _skeletons_usda(scene, frames, written: list[str] = ()) -> list[str]:
    """Each character's skeleton, baked: a SkelRoot holding a UsdSkel Skeleton and its SkelAnimation (joint
    translations and rotations per frame, parent-relative), so Blender and other USD readers get an
    armature that moves with the baked skin. Written only for frames that recorded joints (A7)."""
    out = []
    import re

    names = list(dict.fromkeys(n for f in frames for n in f.get("joints", {})))
    chars = {c.name: c for c in getattr(scene, "characters", [])}
    taken = {m.group(1) for line in written if (m := re.match(r'    def \w+ "([^"]+)"', line))}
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
        rest = sk.rest_local()
        toks = ", ".join(_str(p) for p in paths)

        def mats(m):  # USD matrices are row vectors: the transpose of ours
            return ", ".join("(" + ", ".join("(" + ", ".join(f"{float(x):.9g}" for x in row) + ")" for row in a.T) + ")"
                             for a in m)

        trans, rots = [], []
        for f in mine:
            w = np.asarray(f["joints"][name], np.float64)
            local = w.copy()
            child = par >= 0
            local[child] = np.linalg.inv(w[par[child]]) @ w[child]
            trans.append(f"                    {f['frame']}: [{', '.join(f'({_p(t)})' for t in local[:, :3, 3])}],")
            rots.append(f"                    {f['frame']}: [{', '.join(f'({_qwxyz(r)})' for r in local[:, :3, :3])}],")
        anim = f"/World/{ident}/skeleton/anim"
        out += [
            f'    def SkelRoot "{ident}" (',
            f'        customData = {{string orrunfx = "character_rig"; string character = {_str(name)}}}',
            "    )",
            "    {",
            '        def Skeleton "skeleton" (',
            '            prepend apiSchemas = ["SkelBindingAPI"]',
            "        )",
            "        {",
            f"            uniform token[] joints = [{toks}]",
            f"            uniform matrix4d[] bindTransforms = [{mats(sk.bind)}]",
            f"            uniform matrix4d[] restTransforms = [{mats(rest)}]",
            f"            rel skel:animationSource = <{anim}>",
            '            def SkelAnimation "anim"',
            "            {",
            f"                uniform token[] joints = [{toks}]",
            "                float3[] translations.timeSamples = {",
            *trans,
            "                }",
            "                quatf[] rotations.timeSamples = {",
            *rots,
            "                }",
            f"                half3[] scales = [{', '.join(['(1, 1, 1)'] * len(paths))}]",
            "            }",
            "        }",
            "    }",
        ]
    return out


def _qwxyz(r: np.ndarray) -> str:
    """A rotation matrix as a USD quaternion (w, x, y, z), unit length."""
    m = np.asarray(r, np.float64)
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
    return ", ".join(f"{float(x):.7g}" for x in q)


def _str(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def _p(a) -> str:
    # skin moves by fractions of a millimetre: 7 significant digits keep 1 micrometre at 2 m
    return ", ".join(f"{float(x):.7g}" for x in a)


def _v(a) -> str:
    return ", ".join(f"{float(x):.5g}" for x in a)


def _q(xyzw) -> str:
    # Warp stores quaternions as (x, y, z, w); USD quatf literals are (w, x, y, z)
    x, y, z, w = (float(c) for c in xyzw)
    return f"{w:.6g}, {x:.6g}, {y:.6g}, {z:.6g}"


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
_GROUPS = ("skins", "joints", "sheets", "cloth", "hardware")


def _flatten(f: dict) -> dict[str, np.ndarray]:
    out = {}
    for k, v in f.items():
        if k == "frame":
            continue
        if k == "debris":
            out["debris/x"], out["debris/r"] = v
        elif k == "splats":  # name -> SplatStore: its plain arrays (core/splatstore.py to_arrays)
            from .splatstore import to_arrays

            for n, store in v.items():
                out.update({f"splats/{n}/{key}": a for key, a in to_arrays(store).items()})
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
    splats: dict[str, dict] = {}
    for name, a in arrays.items():
        if name.startswith("splats/"):
            n, _, key = name[len("splats/"):].rpartition("/")
            splats.setdefault(n, {})[key] = a
    if splats:
        from .splatstore import from_arrays

        f["splats"] = {n: from_arrays(d) for n, d in splats.items()}
    return f


def read_splats(path, frame: int, name: str):
    """One character's posed splats at ``frame`` of a frame cache file, as a SplatStore (None when that frame
    has none): what a renderer reads, without the character core or the sim."""
    from .framecache import open_reader
    from .splatstore import from_arrays

    r = open_reader(path)
    if frame not in r.frames():
        return None
    head = f"splats/{name}/"
    arrays = {n[len(head):]: r.read_array(frame, n) for n in r.names(frame) if n.startswith(head)}
    return from_arrays(arrays) if arrays else None


def _flatten_statics(faces: dict, sheet_faces: dict, cloth_faces: dict) -> dict[str, np.ndarray]:
    out = {}
    for n, fc in faces.items():
        if fc is None:
            out[f"faces_none/{n}"] = np.zeros(0, np.uint8)
        else:
            out[f"faces/{n}/counts"], out[f"faces/{n}/indices"] = (np.asarray(x) for x in fc)
    out.update({f"sheet_faces/{n}": np.asarray(t) for n, t in sheet_faces.items()})
    out.update({f"cloth_faces/{n}": np.asarray(t) for n, t in cloth_faces.items()})
    return out


def _unflatten_statics(st: dict[str, np.ndarray]) -> tuple[dict, dict, dict]:
    faces, sheet, cloth = {}, {}, {}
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
    faces = {n: (tuple(v) if v is not None else None) for n, v in faces.items()}
    return faces, sheet, cloth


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

    def __len__(self) -> int:
        return len(self._ids)

    def __bool__(self) -> bool:
        return bool(self._ids)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[k] for k in range(*i.indices(len(self)))]
        f = self._ids[i]
        # splats are left out: USD export reads every frame several times and never draws them (read_splats does)
        return _unflatten(f, {n: self._r.read_array(f, n) for n in self._r.names(f)
                              if not n.startswith(("ckpt/", "splats/"))})

    def __iter__(self):
        for k in range(len(self)):
            yield self[k]
