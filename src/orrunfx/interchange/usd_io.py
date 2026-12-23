# SPDX-License-Identifier: GPL-3.0-or-later
"""OpenUSD (.usd, .usda, .usdc, and .usdz to read) to and from a :class:`~orrunfx.interchange.model.Doc`.

Files are written in metres and Z up, with UsdSkel for skinned characters and UsdPreviewSurface for materials. A file
opens with all its layers and references composed, whatever its axes and units.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import images
from .files import replace_file
from .model import (Y_UP_TO_Z_UP, Camera, Curves, Doc, Image, InterchangeError, Material, Mesh, MeshFrames, Node, Points,
                    Skeleton, Skin, still, trs, unique_names)

MAX_FRAMES = 100_000
SPOT = {"colour": "diffuseColor", "normal": "normal", "emission": "emissiveColor"}


def _names(names: list[str]) -> list[str]:
    """Different valid USD names."""
    from pxr import Tf

    return unique_names([Tf.MakeValidIdentifier(n) for n in names])


# -- writing --------------------------------------------------------------------------------------------------------
def write(doc: Doc, path: str | Path) -> list[str]:
    """Write ``doc`` as USD; its textures go in a folder beside the file. Returns the notes."""
    from pxr import Usd

    path = Path(path)
    tmp = path.with_name(f".{path.stem}.partial{path.suffix}")
    tmp.unlink(missing_ok=True)
    try:
        stage = Usd.Stage.CreateNew(str(tmp))
        w = _Writer(doc, stage, path)
        w.write()
        stage.GetRootLayer().Save()
        del stage, w.stage
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return w.notes


class _Writer:
    def __init__(self, d: Doc, stage, path: Path):
        self.d, self.stage, self.path = d, stage, path
        self.notes: list[str] = []
        self.children: dict[int, list[int]] = {}
        self.moving = len(d.frames) > 1

    def write(self) -> None:
        from pxr import UsdGeom, UsdShade

        d, stage = self.d, self.stage
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetTimeCodesPerSecond(d.fps)
        stage.SetFramesPerSecond(d.fps)
        if self.moving or d.frames[0] != 0:
            stage.SetStartTimeCode(float(d.frames[0]))
            stage.SetEndTimeCode(float(d.frames[-1]))
        top = UsdGeom.Xform.Define(stage, "/Scene")
        stage.SetDefaultPrim(top.GetPrim())
        self.materials = []
        if d.materials:
            stage.DefinePrim("/Scene/Materials", "Scope")
        for m, name in zip(d.materials, _names([m.name for m in d.materials]), strict=True):
            self.materials.append(UsdShade.Material.Define(stage, f"/Scene/Materials/{name}"))
            self._material(m, self.materials[-1], name)
        for i, n in enumerate(d.nodes):
            home = n.data.skin.skeleton if isinstance(n.data, Mesh) and n.data.skin is not None else n.parent
            self.children.setdefault(home, []).append(i)  # a skinned mesh lives under its skeleton
            if home != n.parent and any(o.parent == i for o in d.nodes):
                self.children.setdefault(n.parent, []).append(~i)  # and leaves its place for what hangs there
        self._level(-1, "/Scene", ["Materials"] if d.materials else [])

    def _level(self, parent: int, path: str, taken: list[str]) -> None:
        todo = [(parent, path, taken)]
        while todo:
            up, at, used = todo.pop()
            kids = self.children.get(up, [])
            names = _names([*used, *(self.d.nodes[k if k >= 0 else ~k].name for k in kids)])[len(used):]
            for k, name in zip(kids, names, strict=True):
                where = f"{at}/{name}"
                if k < 0:
                    self._place(self.stage.DefinePrim(where, "Xform"), self.d.nodes[~k])
                    todo.append((~k, where, []))
                else:
                    used = self._node(k, where)
                    if self._keeps_children(k):
                        todo.append((k, where, used))

    def _keeps_children(self, k: int) -> bool:
        data = self.d.nodes[k].data
        return not (isinstance(data, Mesh) and data.skin is not None)

    def _samples(self, attr, a: np.ndarray | list, convert) -> None:
        """Set ``attr`` from one value, or from one a frame (first axis), keeping still ones as plain values."""
        if len(a) == 1:
            attr.Set(convert(a[0]))
            return
        for f, v in zip(self.d.frames, a, strict=True):
            attr.Set(convert(v), float(f))

    def _place(self, prim, n: Node, m: np.ndarray | None = None) -> None:
        from pxr import Gf, UsdGeom

        m = np.asarray(n.matrix if m is None else m, float).reshape(-1, 4, 4)
        m = m[:1] if still(m) else m
        if len(m) > 1 or not np.array_equal(m[0], np.eye(4)):
            op = UsdGeom.Xformable(prim).AddTransformOp()
            self._samples(op, m, lambda v: Gf.Matrix4d(*v.T.ravel().tolist()))
        if prim.GetName() != n.name:
            prim.SetDisplayName(n.name)

    def _node(self, i: int, path: str) -> list[str]:
        """Write node ``i`` at ``path``; returns the child names it took."""
        n, d = self.d.nodes[i], self.d.nodes[i].data
        if isinstance(d, Skeleton):
            self._place(self.stage.DefinePrim(path, "SkelRoot"), n)
            self._skeleton(d, path)
            return ["Skeleton", "Motion"]
        kind = {Mesh: "Mesh", MeshFrames: "Mesh", Points: "Points", Curves: "BasisCurves", Camera: "Camera"}.get(type(d), "Xform")
        shape, used = path, []
        if d is not None and self._keeps_children(i) and self.children.get(i):
            self._place(self.stage.DefinePrim(path, "Xform"), n)  # shapes don't hold other shapes in USD
            shape, used = f"{path}/Shape", ["Shape"]
            prim = self.stage.DefinePrim(shape, kind)
        else:
            prim = self.stage.DefinePrim(path, kind)
            self._place(prim, n, np.eye(4) if not self._keeps_children(i) else None)
        if isinstance(d, (Mesh, MeshFrames)):
            self._mesh(prim, d, path)
        elif isinstance(d, (Points, Curves)):
            self._loose(prim, d)
        elif isinstance(d, Camera):
            self._camera(prim, d)
        return used

    def _points(self, prim, parts) -> None:
        """Points and their bounds: a list of arrays (one a frame), one (N, 3), or (F, N, 3)."""
        from pxr import UsdGeom, Vt

        g = UsdGeom.PointBased(prim)
        parts = parts if isinstance(parts, list) else np.asarray(parts, float).reshape(-1, np.shape(parts)[-2], 3)
        parts = parts[:1] if not isinstance(parts, list) and still(parts) else parts
        vec = lambda a: Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a, np.float32))  # noqa: E731
        box = [np.stack([p.min(0), p.max(0)]) if len(p) else np.zeros((2, 3)) for p in parts]
        self._samples(g.CreatePointsAttr(), parts, vec)
        self._samples(g.CreateExtentAttr(), box, vec)

    def _mesh(self, prim, m: Mesh | MeshFrames, path: str) -> None:
        from pxr import Sdf, UsdGeom, UsdShade, Vt

        g = UsdGeom.Mesh(prim)
        frames = m.frames if isinstance(m, MeshFrames) else [m]
        g.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        self._points(prim, [np.asarray(f.points, float) for f in frames] if isinstance(m, MeshFrames) else m.points)
        ints = lambda a: Vt.IntArray.FromNumpy(np.ascontiguousarray(a, np.int32))  # noqa: E731
        self._samples(g.CreateFaceVertexCountsAttr(), [f.counts for f in frames], ints)
        self._samples(g.CreateFaceVertexIndicesAttr(), [f.indices for f in frames], ints)
        pv = UsdGeom.PrimvarsAPI(prim)
        if all(f.uv is not None for f in frames):
            st = pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
            self._samples(st, [f.uv for f in frames],
                          lambda a: Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(a, np.float32)))
        moves = isinstance(m, Mesh) and np.ndim(m.points) == 3
        if all(f.normals is not None for f in frames) and not moves:
            self._samples(g.CreateNormalsAttr(), [f.normals for f in frames],
                          lambda a: Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a, np.float32)))
            g.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        if isinstance(m, MeshFrames):
            used = {int(k) for f in frames for k in (np.unique(f.material) if f.material is not None else [-1])
                    if len(f.counts)}
            if len(used) == 1 and min(used) >= 0:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.materials[min(used)])
            elif used - {-1}:
                self.notes.append(f"{path.rsplit('/', 1)[-1]}: its faces change over time, and USD cannot change which "
                                  "material each has; they are left out")
            return
        if m.material is not None:
            mat = np.asarray(m.material)
            used = [int(k) for k in np.unique(mat)]
            if len(used) == 1 and used[0] >= 0:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.materials[used[0]])
            elif len(used) > 1:
                api = UsdShade.MaterialBindingAPI.Apply(prim)
                for k in used:
                    if k >= 0:
                        s = api.CreateMaterialBindSubset(self.materials[k].GetPrim().GetName(),
                                                         ints(np.flatnonzero(mat == k)))
                        UsdShade.MaterialBindingAPI.Apply(s.GetPrim()).Bind(self.materials[k])
        if m.skin is not None:
            self._skin(prim, m.skin, path)

    def _skin(self, prim, s: Skin, path: str) -> None:
        from pxr import Gf, Sdf, UsdSkel, Vt

        b = UsdSkel.BindingAPI.Apply(prim)
        k = np.asarray(s.joints).shape[1]
        b.CreateJointIndicesPrimvar(False, k).Set(Vt.IntArray.FromNumpy(np.ascontiguousarray(s.joints, np.int32).ravel()))
        b.CreateJointWeightsPrimvar(False, k).Set(Vt.FloatArray.FromNumpy(np.ascontiguousarray(s.weights, np.float32).ravel()))
        b.CreateGeomBindTransformAttr(Gf.Matrix4d(*np.asarray(s.bind, float).T.ravel().tolist()))
        b.CreateSkeletonRel().SetTargets([Sdf.Path(path.rsplit("/", 1)[0] + "/Skeleton")])

    def _skeleton(self, sk: Skeleton, path: str) -> None:
        from pxr import Gf, UsdSkel, Vt

        names = _names(sk.names)
        paths: list[str] = []
        for j, p in enumerate(sk.parents):
            paths.append(names[j] if p < 0 else f"{paths[p]}/{names[j]}")
        s = UsdSkel.Skeleton.Define(self.stage, f"{path}/Skeleton")
        mats = lambda a: Vt.Matrix4dArray([Gf.Matrix4d(*v.T.ravel().tolist()) for v in a])  # noqa: E731
        local = np.asarray(sk.local, float)
        first = local if local.ndim == 3 else local[0]
        s.CreateJointsAttr(paths)
        s.CreateJointNamesAttr(list(sk.names))
        s.CreateBindTransformsAttr(mats(sk.bind))
        s.CreateRestTransformsAttr(mats(first))
        a = UsdSkel.Animation.Define(self.stage, f"{path}/Motion")
        a.CreateJointsAttr(paths)
        t, q, z = trs(local.reshape(-1, *local.shape[-3:]))
        q = np.concatenate([q[..., 3:], q[..., :3]], -1).astype(np.float32)
        still_ = still(local) if local.ndim == 4 else True
        t, q, z = (x[:1] if still_ else x for x in (t, q, z))
        self._samples(a.CreateTranslationsAttr(), t, lambda v: Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
        self._samples(a.CreateRotationsAttr(), q, lambda v: Vt.QuatfArray([Gf.Quatf(*map(float, x)) for x in v]))
        self._samples(a.CreateScalesAttr(), z, lambda v: Vt.Vec3hArray([Gf.Vec3h(*map(float, x)) for x in v]))
        UsdSkel.BindingAPI.Apply(s.GetPrim()).CreateAnimationSourceRel().SetTargets([a.GetPath()])

    def _loose(self, prim, d: Points | Curves) -> None:
        from pxr import UsdGeom, Vt

        self._points(prim, [np.asarray(p, float) for p in d.points] if isinstance(d.points, list) else d.points)
        w = np.asarray(d.widths, float)
        g = UsdGeom.Points(prim) if isinstance(d, Points) else UsdGeom.BasisCurves(prim)
        rows = w.reshape(1, -1) if w.ndim < 2 else w
        self._samples(g.CreateWidthsAttr(), rows, lambda a: Vt.FloatArray.FromNumpy(np.ascontiguousarray(a, np.float32)))
        g.SetWidthsInterpolation(UsdGeom.Tokens.constant if w.ndim == 0 else UsdGeom.Tokens.vertex)
        if isinstance(d, Curves):
            g.CreateTypeAttr(UsdGeom.Tokens.linear)
            g.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(d.counts, np.int32)))

    def _camera(self, prim, c: Camera) -> None:
        from pxr import Gf, UsdGeom

        # USD tells lens and film in tenths of the scene's unit; its own tools read them as millimetres either way
        k = 0.01
        g = UsdGeom.Camera(prim)
        focal = np.atleast_1d(np.asarray(c.focal, float))
        self._samples(g.CreateFocalLengthAttr(), focal[:1] if still(focal) else focal, lambda v: float(v) * k)
        g.CreateHorizontalApertureAttr(c.width * k)
        g.CreateVerticalApertureAttr(c.height * k)
        g.CreateClippingRangeAttr(Gf.Vec2f(c.near, c.far))

    def _material(self, m: Material, out, name: str) -> None:
        from pxr import Gf, Sdf, UsdShade

        if name != m.name:
            out.GetPrim().SetDisplayName(m.name)
        at, V = str(out.GetPath()), Sdf.ValueTypeNames
        s = UsdShade.Shader.Define(self.stage, f"{at}/Surface")
        s.CreateIdAttr("UsdPreviewSurface")
        out.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
        for key, kind, v in (("diffuseColor", V.Color3f, Gf.Vec3f(*map(float, m.colour))), ("metallic", V.Float, m.metallic),
                             ("roughness", V.Float, m.roughness), ("opacity", V.Float, m.opacity),
                             ("emissiveColor", V.Color3f, Gf.Vec3f(*map(float, m.emission)))):
            s.CreateInput(key, kind).Set(v)
        if not m.images:
            return
        st = UsdShade.Shader.Define(self.stage, f"{at}/UV")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", V.String).Set("st")
        folder = self.path.with_name(f"{self.path.stem}_textures")
        for key, im in m.images.items():
            data = images.data_of(im)
            ext = {"png": ".png", "jpeg": ".jpg"}.get(images.kind_of(data), Path(im.path).suffix)
            folder.mkdir(exist_ok=True)
            file = folder / f"{name}_{key}{ext}"
            replace_file(file, data)
            t = UsdShade.Shader.Define(self.stage, f"{at}/{key}")
            t.CreateIdAttr("UsdUVTexture")
            t.CreateInput("file", V.Asset).Set(f"./{folder.name}/{file.name}")
            t.CreateInput("st", V.Float2).ConnectToSource(st.ConnectableAPI(), "result")
            t.CreateInput("sourceColorSpace", V.Token).Set("sRGB" if key in ("colour", "emission") else "raw")
            for wrap in ("wrapS", "wrapT"):
                t.CreateInput(wrap, V.Token).Set("repeat")
            if key == "metal_rough":
                s.GetInput("roughness").ConnectToSource(t.ConnectableAPI(), "g")
                s.GetInput("metallic").ConnectToSource(t.ConnectableAPI(), "b")
                for o in "gb":
                    t.CreateOutput(o, V.Float)
                continue
            if key == "normal":
                t.CreateInput("scale", V.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                t.CreateInput("bias", V.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            t.CreateOutput("rgb", V.Float3)
            kind = V.Normal3f if key == "normal" else V.Color3f
            s.CreateInput(SPOT[key], kind).ConnectToSource(t.ConnectableAPI(), "rgb")


# -- reading --------------------------------------------------------------------------------------------------------
def read(path: str | Path, fps: float | None = None, clip: str | None = None) -> Doc:
    """A USD file as a Doc, sampled once a frame at ``fps`` or the stage's own rate."""
    from pxr import Tf, Usd

    path = Path(path)
    if clip is not None:
        raise InterchangeError("a USD file holds one animation; it has no clips to name")
    if not path.is_file():
        raise InterchangeError(f"{path.name}: no such file")
    try:
        try:
            stage = Usd.Stage.Open(str(path))
        except Tf.ErrorException:  # its own words name USD's source files, not what is wrong
            raise InterchangeError(f"{path.name} is not a USD file this can read (damaged, or not USD)") from None
        stage.Reload()  # a layer another stage still holds is as old as that stage
        return _Reader(stage, path, fps).read()
    except InterchangeError:
        raise
    except Tf.ErrorException as e:
        why = str(e).strip().splitlines()[-1].strip()
        raise InterchangeError(f"{path.name} is not a USD file this can read: {why}") from None
    except (ValueError, IndexError, TypeError, RuntimeError) as e:
        raise InterchangeError(f"{path.name} is not a USD file this can read ({type(e).__name__}: {e})") from None


def _m(g) -> np.ndarray:
    return np.array(g, float).T


class _Reader:
    def __init__(self, stage, path: Path, fps: float | None):
        from pxr import UsdSkel

        self.stage, self.path = stage, path
        rate = stage.GetTimeCodesPerSecond() or 24.0
        self.doc = d = Doc(fps=float(fps or rate))
        if not 0 < d.fps <= 1000:
            raise InterchangeError("the frame rate must be from 0 to 1000")
        self.per = rate / d.fps  # time codes a frame
        self._timeline()
        self.codes = d.frames * self.per
        self.skels = UsdSkel.Cache()
        self.at: dict[str, int] = {}  # prim path -> node
        self.claimed: set[int] = set()  # nodes that already stand for a shape below them
        self.materials: dict[str, int] = {}
        self.unread: dict[str, int] = {}

    def _timeline(self) -> None:
        from pxr import Usd

        stage, d = self.stage, self.doc
        lo, hi = np.inf, -np.inf
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            for a in prim.GetAuthoredAttributes():
                if a.GetNumTimeSamples() > 1:
                    t = a.GetTimeSamples()
                    lo, hi = min(lo, t[0]), max(hi, t[-1])
        if lo > hi:
            if stage.HasAuthoredTimeCodeRange() and stage.GetStartTimeCode() == stage.GetEndTimeCode():
                d.frames = np.array([stage.GetStartTimeCode() / self.per])  # one frame of a shot
            return
        if stage.HasAuthoredTimeCodeRange() and stage.GetEndTimeCode() > stage.GetStartTimeCode():
            lo, hi = stage.GetStartTimeCode(), stage.GetEndTimeCode()
        first = np.floor(lo / self.per + 1e-3)
        n = int(np.ceil(hi / self.per - 1e-3) - first) + 1
        if not 0 < n <= MAX_FRAMES:
            raise InterchangeError(f"{self.path.name}: its animation is {n} frames long (at most {MAX_FRAMES})")
        d.frames = first + np.arange(n, dtype=float)

    def _every(self, attr, convert, moves: bool | None = None) -> list:
        """An attribute at every frame, or a list of one when it holds still."""
        from pxr import Usd

        if len(self.codes) < 2 or not (attr.ValueMightBeTimeVarying() if moves is None else moves):
            v = attr.Get(Usd.TimeCode.EarliestTime())
            return [convert(v)]
        return [convert(attr.Get(float(t))) for t in self.codes]

    def read(self) -> Doc:
        from pxr import Usd, UsdGeom, UsdSkel

        d = self.doc
        todo: list = []
        for prim in self.stage.Traverse(Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdSkel.Root):
                self.skels.Populate(UsdSkel.Root(prim), Usd.TraverseInstanceProxies())
        prims = iter(Usd.PrimRange(self.stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
        for prim in prims:
            if prim.IsA(UsdGeom.PointInstancer):
                prims.PruneChildren()  # what it copies is drawn only where it puts the copies
            if not prim.IsA(UsdGeom.Imageable) or prim.IsA(UsdGeom.Scope):
                continue
            seen = UsdGeom.Imageable(prim)
            if seen.ComputeVisibility(self._first()) == UsdGeom.Tokens.invisible \
                    and not seen.GetVisibilityAttr().ValueMightBeTimeVarying():
                continue
            if seen.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
                continue
            shape = self._shape(prim)
            i = self._node(prim, shape)
            if shape:
                todo.append((prim, i))
        for prim, i in sorted(todo, key=lambda x: not x[0].IsA(UsdSkel.Skeleton)):  # skeletons before their skins
            d.nodes[i].data = self._data(prim)
        for kind, n in self.unread.items():
            d.notes.append(f"{n} {kind} object{'s' if n > 1 else ''} not read")
        k = UsdGeom.GetStageMetersPerUnit(self.stage)
        if UsdGeom.GetStageUpAxis(self.stage) == UsdGeom.Tokens.y:
            return d.in_basis(Y_UP_TO_Z_UP, k)
        return d if k == 1 else d.in_basis(np.eye(3), k)

    @staticmethod
    def _shape(prim) -> bool:
        from pxr import UsdGeom, UsdSkel

        return any(prim.IsA(k) for k in (UsdGeom.Gprim, UsdGeom.Camera, UsdSkel.Skeleton, UsdGeom.PointInstancer))

    def _same_object(self, prim) -> bool:
        """Whether shape ``prim`` and the transform right above it are one object, as many tools write them."""
        up = prim.GetParent()
        i = self.at.get(str(up.GetPath()))
        if i is None or i in self.claimed or self._shape(up):
            return False
        name, above = prim.GetName(), up.GetName()
        return name.startswith(above) or name in ("Shape", "Skeleton") or (
            len(up.GetChildren()) == 1 and not up.GetParent().IsPseudoRoot())

    def _node(self, prim, shape: bool) -> int:
        from pxr import UsdGeom

        up, parent = prim.GetParent(), -1
        while up and not up.IsPseudoRoot():
            if (p := self.at.get(str(up.GetPath()))) is not None:
                parent = p
                break
            up = up.GetParent()
        m = np.eye(4)
        x = UsdGeom.Xformable(prim)
        if x:
            q = UsdGeom.XformCache()
            if x.GetResetXformStack():
                parent = -1
            if x.TransformMightBeTimeVarying() and len(self.codes) > 1:
                many = []
                for t in self.codes:
                    q.SetTime(float(t))
                    many.append(_m(q.GetLocalTransformation(prim)[0]))
                m = np.stack(many)
                m = m[0] if still(m) else m
            else:
                m = _m(x.GetLocalTransformation(self._first()))
        plain = np.array_equal(m, np.eye(4))
        if plain and shape and parent >= 0 and self._same_object(prim):
            i = self.at[str(prim.GetPath())] = parent
            self.claimed.add(i)
            return i
        if plain and not shape and prim == self.stage.GetDefaultPrim() and prim.GetChildren():
            return -1  # the whole scene's own root says nothing
        i = self.doc.add(Node(prim.GetDisplayName() or prim.GetName(), parent, m))
        self.at[str(prim.GetPath())] = i
        return i

    @staticmethod
    def _first():
        from pxr import Usd

        return Usd.TimeCode.EarliestTime()

    def _data(self, prim):
        from pxr import UsdGeom, UsdSkel

        if prim.IsA(UsdSkel.Skeleton):
            return self._skeleton(prim)
        if prim.IsA(UsdGeom.Mesh):
            return self._mesh(prim)
        if prim.IsA(UsdGeom.Points):
            g = UsdGeom.Points(prim)
            return Points(self._same_count(self._every(g.GetPointsAttr(), _rows)), self._widths(g, 0.01))
        if prim.IsA(UsdGeom.BasisCurves):
            return self._curves(prim)
        if prim.IsA(UsdGeom.Camera):
            return self._camera(prim)
        if prim.IsA(UsdGeom.PointInstancer):
            self.doc.notes.append(f"{prim.GetName()}: its copies came in as points where they stand")
            return Points(self._same_count(self._every(UsdGeom.PointInstancer(prim).GetPositionsAttr(), _rows)))
        if prim.IsA(UsdGeom.Cube):
            h = 0.5 * float(UsdGeom.Cube(prim).GetSizeAttr().Get(self._first()))
            p = h * np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float)
            faces = [0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5]
            return Mesh(p, np.full(6, 4), np.array(faces), material=self._face_materials(prim, 6))
        kind = prim.GetTypeName()
        self.unread[kind] = self.unread.get(kind, 0) + 1
        return None

    @staticmethod
    def _same_count(parts: list[np.ndarray]) -> np.ndarray | list[np.ndarray]:
        if len({len(p) for p in parts}) > 1:
            return parts
        a = np.stack(parts)
        return a[0] if still(a) else a

    def _widths(self, g, other: float):
        w = g.GetWidthsAttr().Get(self._first())
        if w is None or not len(w):
            return other
        if g.GetWidthsAttr().ValueMightBeTimeVarying():
            return float(np.mean(w))
        return float(w[0]) if len(w) == 1 else np.array(w, float)

    def _curves(self, prim) -> Curves | None:
        from pxr import UsdGeom

        g = UsdGeom.BasisCurves(prim)
        counts = np.array(g.GetCurveVertexCountsAttr().Get(self._first()) or [], np.int64)
        pts = self._every(g.GetPointsAttr(), _rows)
        if {len(p) for p in pts} != {int(counts.sum())}:
            self.doc.notes.append(f"{prim.GetName()}: its curves change in number; only the first frame was read")
            pts = pts[:1]
            if len(pts[0]) != counts.sum():
                raise InterchangeError(f"{self.path.name}: the curves of {prim.GetName()} do not fit their points")
        if g.GetTypeAttr().Get() != UsdGeom.Tokens.linear:
            self.doc.notes.append(f"{prim.GetName()}: smooth curves came in as straight lines between their control points")
        held = self._same_count(pts)
        w = self._widths(g, 0.001)
        if np.ndim(w) == 1 and len(w) != counts.sum():
            w = float(np.mean(w))
        return Curves(np.asarray(held), counts, w)

    def _camera(self, prim) -> Camera:
        from pxr import UsdGeom

        g = UsdGeom.Camera(prim)
        if g.GetProjectionAttr().Get() == UsdGeom.Tokens.orthographic:
            self.doc.notes.append(f"{prim.GetName()}: an orthographic camera came in as perspective")
        focal = np.array(self._every(g.GetFocalLengthAttr(), float))
        wide, high = (float(a.Get(self._first())) for a in (g.GetHorizontalApertureAttr(), g.GetVerticalApertureAttr()))
        k = 1000 * 0.1 * UsdGeom.GetStageMetersPerUnit(self.stage)  # tenths of a unit, by the book
        if not 4 <= wide * k <= 200:  # but many tools write plain millimetres
            k = 1.0 if 4 <= wide <= 200 else 36.0 / wide if wide > 0 else 1.0
        near, far = g.GetClippingRangeAttr().Get(self._first())
        near = float(near) if near > 0 else 0.01
        focal = focal * k
        return Camera(float(focal[0]) if still(focal) else focal, wide * k, high * k, near, float(far) if far > near else 10000.0)

    # -- meshes
    def _mesh(self, prim) -> Mesh | MeshFrames | None:
        from pxr import UsdGeom

        g = UsdGeom.Mesh(prim)
        ints = lambda v: np.array(v if v is not None else [], np.int64)  # noqa: E731
        counts, idx = (self._every(a, ints) for a in (g.GetFaceVertexCountsAttr(), g.GetFaceVertexIndicesAttr()))
        pts = self._shaped(prim, self._every(g.GetPointsAttr(), _rows))
        if not len(counts[0]) and len(counts) == 1:
            return None
        n = max(len(counts), len(idx), len(pts))
        changes = any(any(not np.array_equal(x[0], y) for y in x[1:]) for x in (counts, idx)) or len({len(p) for p in pts}) > 1
        left = g.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        uv, normals = self._uv(prim), self._normals(g)
        mat = self._face_materials(prim, len(counts[0]))

        def pick(x: list, k: int):
            return x[min(k, len(x) - 1)]

        def one(k: int, p: np.ndarray) -> Mesh:
            c, i = pick(counts, k), pick(idx, k)
            if (c < 0).any() or c.sum() != len(i) or (len(i) and not 0 <= i.min() <= i.max() < p.shape[-2]):
                raise InterchangeError(f"{self.path.name}: the faces of {prim.GetName()} do not fit its points")
            order = np.arange(len(i))
            if left:
                end = np.cumsum(c)
                order = np.repeat(end + end - c - 1, c) - order
            keep = c >= 3
            order = order[np.repeat(keep, c)] if not keep.all() else order
            face = np.repeat(np.arange(len(c)), c)
            q, r = (_per_corner(pick(x, k), kind, i, face, order) if x else None for x, kind in (uv, normals))
            return Mesh(p, c[keep], i[order], q, r, mat[keep] if mat is not None and len(mat) == len(keep) else None)

        if changes:
            return MeshFrames([one(k, pick(pts, k)) for k in range(n)])
        held = np.asarray(self._same_count(pts))
        m = one(0, held)
        if held.ndim == 3:
            m.normals = None  # they would be the first frame's
        m.skin = self._skin(prim, held.shape[-2])
        return m

    def _uv(self, prim) -> tuple[list[np.ndarray], str]:
        """The first texture coordinates, whatever a tool called them, at every frame."""
        from pxr import Usd, UsdGeom

        found = [p for p in UsdGeom.PrimvarsAPI(prim).GetPrimvarsWithValues() if str(p.GetTypeName()) in (
            "texCoord2f[]", "texCoord2d[]", "texCoord2h[]", "float2[]")]
        if not found:
            return [], ""
        p = min(found, key=lambda p: ({"st": 0, "UVMap": 1, "uv": 2}.get(p.GetPrimvarName(), 3)
                                      + 4 * (str(p.GetTypeName()) == "float2[]")))
        times = [Usd.TimeCode(float(t)) for t in self.codes] if len(self.codes) > 1 and p.ValueMightBeTimeVarying() \
            else [self._first()]
        return [np.array(p.ComputeFlattened(t), float).reshape(-1, 2) for t in times], str(p.GetInterpolation())

    def _normals(self, g) -> tuple[list[np.ndarray], str]:
        from pxr import UsdGeom

        p = UsdGeom.PrimvarsAPI(g.GetPrim()).GetPrimvar("normals")
        if p and p.HasValue():
            return [_rows(p.ComputeFlattened(self._first()))], str(p.GetInterpolation())
        a = g.GetNormalsAttr()
        return (self._every(a, _rows), str(g.GetNormalsInterpolation())) if a.HasValue() else ([], "")

    def _face_materials(self, prim, faces: int) -> np.ndarray | None:
        from pxr import UsdShade

        api = UsdShade.MaterialBindingAPI(prim)
        whole = api.ComputeBoundMaterial()[0]
        subs = api.GetMaterialBindSubsets()
        if not whole and not subs:
            return None
        out = np.full(faces, self._material(whole) if whole else -1)
        for s in subs:
            m = UsdShade.MaterialBindingAPI(s.GetPrim()).ComputeBoundMaterial()[0]
            at = np.array(s.GetIndicesAttr().Get(self._first()) or [], np.int64)
            if m:
                out[at[(at >= 0) & (at < faces)]] = self._material(m)
        return out

    # -- materials
    def _material(self, mat) -> int:
        from pxr import UsdShade

        path = str(mat.GetPath())
        if path in self.materials:
            return self.materials[path]
        p = mat.GetPrim()
        out = Material(p.GetDisplayName() or p.GetName())
        self.materials[path] = len(self.doc.materials)
        self.doc.materials.append(out)
        s = mat.ComputeSurfaceSource()[0]
        if not s or s.GetIdAttr().Get() != "UsdPreviewSurface":
            self.doc.notes.append(f"material {out.name} is not a preview surface; it came in plain")
            return self.materials[path]

        def value(name: str, other):
            i = s.GetInput(name)
            v = i.GetAttr().Get(self._first()) if i else None
            if i and v is None:
                for a in i.GetValueProducingAttributes():
                    v = a.Get(self._first()) if a and a.GetTypeName() == i.GetTypeName() else None
            return other if v is None else v

        def texture(name: str):
            i = s.GetInput(name)
            for a in i.GetValueProducingAttributes() if i else ():
                t = UsdShade.Shader(a.GetPrim())
                if t and t.GetIdAttr().Get() == "UsdUVTexture" and (f := t.GetInput("file")):
                    for b in f.GetValueProducingAttributes():
                        if (im := self._image(b.Get(self._first()))) is not None:
                            return im, a.GetBaseName()
            return None, ""

        c, e = value("diffuseColor", (0.18, 0.18, 0.18)), value("emissiveColor", (0, 0, 0))
        out.colour, out.emission = (float(c[0]), float(c[1]), float(c[2])), (float(e[0]), float(e[1]), float(e[2]))
        out.metallic, out.roughness = float(value("metallic", 0.0)), float(value("roughness", 0.5))
        out.opacity = float(value("opacity", 1.0))
        for key, name in SPOT.items():
            if (im := texture(name)[0]) is not None:
                out.images[key] = im
        if "colour" in out.images:
            out.colour = (1.0, 1.0, 1.0)
        if "emission" in out.images:
            out.emission = (1.0, 1.0, 1.0)
        (rough, r), (metal, b) = texture("roughness"), texture("metallic")
        try:
            if rough and metal and (r, b) == ("g", "b") and (rough.path, rough.data) == (metal.path, metal.data):
                out.images["metal_rough"] = rough
            elif rough or metal:
                out.images["metal_rough"] = images.pack(rough, metal, f"{out.name}_metal_rough")
        except InterchangeError as x:
            self.doc.notes.append(str(x))
        if "metal_rough" in out.images:
            out.roughness, out.metallic = 1.0 if rough else out.roughness, 1.0 if metal else out.metallic
        return self.materials[path]

    def _image(self, asset) -> Image | None:
        """A texture's file, or its bytes when it is packed in a .usdz."""
        from pxr import Ar

        if asset is None or not asset.path:
            return None
        where = asset.resolvedPath
        name = Path(asset.path.replace("\\", "/")).name
        if where and Path(where).is_file():
            return Image(name, path=where)
        found = Ar.GetResolver().OpenAsset(Ar.ResolvedPath(where)) if where else None
        if found:
            with found:
                return Image(name, data=bytes(found.GetBuffer()))
        self.doc.notes.append(f"texture {asset.path} was not found")
        return None

    # -- skeletons
    def _skeleton(self, prim) -> Skeleton | None:
        from pxr import Usd, UsdSkel

        q = self.skels.GetSkelQuery(UsdSkel.Skeleton(prim))
        if not q:
            return None
        order = list(q.GetJointOrder())
        top = q.GetTopology()
        parents = np.array([top.GetParent(j) for j in range(len(order))], np.int64)
        names = UsdSkel.Skeleton(prim).GetJointNamesAttr().Get()
        names = list(names) if names and len(names) == len(order) else [str(j).rsplit("/", 1)[-1] for j in order]
        a = q.GetAnimQuery()
        moves = bool(a) and a.JointTransformsMightBeTimeVarying() and len(self.codes) > 1
        times = [Usd.TimeCode(float(t)) for t in self.codes] if moves else [self._first()]
        local = []
        for t in times:
            m = q.ComputeJointLocalTransforms(t)
            if not m:
                raise InterchangeError(f"{self.path.name}: the skeleton {prim.GetName()} has no pose")
            local.append(np.swapaxes(np.array(m, float).reshape(-1, 4, 4), 1, 2))
        pose = np.stack(local)
        bind = UsdSkel.Skeleton(prim).GetBindTransformsAttr().Get()
        if bind is None or len(bind) != len(order):
            raise InterchangeError(f"{self.path.name}: the skeleton {prim.GetName()} has no bind pose")
        return Skeleton(names, parents, np.swapaxes(np.array(bind, float).reshape(-1, 4, 4), 1, 2),
                        pose[0] if still(pose) else pose)

    def _skin(self, prim, count: int) -> Skin | None:
        from pxr import UsdSkel

        q = self.skels.GetSkinningQuery(prim)
        skel = UsdSkel.BindingAPI(prim).GetInheritedSkeleton()
        if not q or not q.HasJointInfluences() or not skel or str(skel.GetPath()) not in self.at:
            return None
        k = self.at[str(skel.GetPath())]
        sk = self.doc.nodes[k].data
        if not isinstance(sk, Skeleton):
            return None
        got = q.ComputeJointInfluences(self._first())
        if not got:
            return None
        per = q.GetNumInfluencesPerComponent()
        j, w = np.array(got[0], np.int64).reshape(-1, per), np.array(got[1], float).reshape(-1, per)
        if len(j) == 1 and count != 1:  # the whole mesh follows as one piece
            j, w = np.repeat(j, count, 0), np.repeat(w, count, 0)
        own = q.GetJointOrder()
        if own:  # this mesh numbers the joints its own way
            order = {str(p): i for i, p in enumerate(self.skels.GetSkelQuery(skel).GetJointOrder())}
            j = np.array([order.get(str(p), 0) for p in own], np.int64)[j]
        if len(j) != count or (len(j) and not 0 <= np.min(j) <= np.max(j) < len(sk.names)):
            raise InterchangeError(f"{self.path.name}: the skin of {prim.GetName()} does not fit its points or bones")
        total = w.sum(1, keepdims=True)
        loose = total[:, 0] <= 0
        w[loose, 0], j[loose, 0] = 1.0, 0
        return Skin(k, j, w / np.where(total > 0, total, 1.0), _m(q.GetGeomBindTransform()))

    def _shaped(self, prim, pts: list[np.ndarray]) -> list[np.ndarray]:
        """The points with their blend shapes on, at every frame."""
        from pxr import UsdSkel

        b = UsdSkel.BindingAPI(prim)
        names, targets = b.GetBlendShapesAttr().Get(), b.GetBlendShapeTargetsRel().GetTargets()
        skel = b.GetInheritedSkeleton()
        q = self.skels.GetSkelQuery(skel) if skel and names and targets else None
        a = q.GetAnimQuery() if q else None
        if not a or len(names) != len(targets):
            return pts
        order = {str(n): k for k, n in enumerate(a.GetBlendShapeOrder())}
        shapes = []
        for n, t in zip(names, targets, strict=True):
            s = UsdSkel.BlendShape(self.stage.GetPrimAtPath(t))
            if str(n) not in order or not s:
                continue
            off = s.GetOffsetsAttr().Get()
            at = s.GetPointIndicesAttr().Get()
            shapes.append((order[str(n)], slice(None) if at is None or not len(at) else np.array(at, np.int64), _rows(off)))
            if s.GetInbetweens():
                self.doc.notes.append(f"{prim.GetName()}: the in-between steps of shape {n} were not read")
        out = []
        for f, t in enumerate(self.codes):
            w = a.ComputeBlendShapeWeights(float(t))
            p = pts[min(f, len(pts) - 1)].copy()
            for k, at, off in shapes:
                if w[k]:
                    p[at] += w[k] * off
            out.append(p)
        return out


def _rows(v) -> np.ndarray:
    return np.zeros((0, 3)) if v is None or not len(v) else np.array(v, float).reshape(-1, 3)


def _per_corner(v: np.ndarray, kind: str, idx: np.ndarray, face: np.ndarray, order: np.ndarray) -> np.ndarray | None:
    """A primvar's values at each corner of ``order``, from any of USD's ways to spread them; None if they don't fit."""
    at = {"faceVarying": np.arange(len(idx)), "vertex": idx, "varying": idx, "uniform": face,
          "constant": np.zeros(len(idx), np.int64)}.get(kind)
    if at is None or (len(at) and np.max(at) >= len(v)):
        return None
    return v[at][order]
