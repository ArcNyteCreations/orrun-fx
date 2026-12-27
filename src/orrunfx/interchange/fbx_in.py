# SPDX-License-Identifier: GPL-3.0-or-later
"""FBX files to a :class:`~orrunfx.interchange.model.Doc`. The compiled core reads the file (with ufbx, which Blender
and Godot use too) and has already turned it to metres; this puts its parts in the Doc's terms.

FBX has no skeleton object, only bones anywhere among the nodes. Bones that hang together, or that one skin uses
together, become one :class:`Skeleton` on the node above them.
"""

from __future__ import annotations

from pathlib import Path, PureWindowsPath

import numpy as np

from ..core import native
from . import images
from .model import Y_UP_TO_Z_UP, Camera, Doc, Image, InterchangeError, Material, Mesh, Node, Skeleton, Skin, still

# an FBX camera looks along its own +X with +Y up; ours looks along -Z
CAMERA = np.array([[0.0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]])
EPS = 1e-9  # motion smaller than this is the file's own rounding


def _core():
    core = native._core
    if core is None or not hasattr(core, "fbx_scene"):
        raise InterchangeError("reading FBX needs the compiled core (native/orrunfx-core); reinstall Orrastra")
    return core


def read(path: str | Path, fps: float | None = None, clip: str | None = None) -> Doc:
    """An .fbx as a Doc, its animation sampled once a frame. ``fps`` None uses the file's own rate, ``clip``
    None its fullest animation clip."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise InterchangeError(f"{path.name}: {e.strerror or e}") from None
    core = _core()
    try:
        got = core.fbx_scene(raw, fps, clip)
        doc = _Reader(got, path, clip is not None).doc
        return doc.in_basis(Y_UP_TO_Z_UP) if got["y_up"] else doc
    except InterchangeError:
        raise
    except (ValueError, IndexError, KeyError) as e:  # numpy's LinAlgError is a ValueError
        raise InterchangeError(f"{path.name} is not an FBX file this can read: {e}") from None


def _square(m: np.ndarray) -> np.ndarray:
    """(..., 3, 4) as (..., 4, 4)."""
    out = np.zeros((*m.shape[:-2], 4, 4))
    out[..., :3, :] = m
    out[..., 3, 3] = 1.0
    return out


def _settle(m: np.ndarray) -> np.ndarray:
    return m[0] if still(m, EPS) else m


class _Group:
    """Bones that make one skeleton: where it hangs, its joints in file order, and its place in the Doc."""

    def __init__(self, holder: int, joints: list[int]):
        self.holder, self.joints = holder, joints
        self.rank = {j: k for k, j in enumerate(joints)}
        self.posed: dict[int, np.ndarray] = {}  # joint -> its matrix in the holder's space
        self.nodes: list[tuple[int, dict[int, np.ndarray]]] = []  # Doc node, and the binds skins gave it


class _Reader:
    def __init__(self, raw: dict, path: Path, chosen: bool):
        self.raw, self.path = raw, path
        self.nodes = raw["nodes"]
        self.parent = [n["parent"] for n in self.nodes]
        own = [CAMERA if "camera" in n else np.eye(4) for n in self.nodes]
        self.local = [(own[p] if p >= 0 else np.eye(4)) @ _square(n["matrix"]) @ c.T
                      for n, p, c in zip(self.nodes, self.parent, own, strict=True)]
        self.rest = [_square(n["rest_world"]) @ c.T for n, c in zip(self.nodes, own, strict=True)]
        self.doc = d = Doc(frames=raw["start"] + np.arange(raw["frames"], dtype=float), fps=float(raw["fps"]))
        d.clips = list(raw["clips"])
        d.materials = [self._material(m) for m in raw["materials"]]
        if len(raw["clips"]) > 1 and not chosen:
            d.notes.append(f"the file has {len(raw['clips'])} animation clips ({', '.join(raw['clips'][:20])}); "
                           f"{raw['clip']} was read")
        self.at: dict[int, int] = {}  # file node -> Doc node
        self.group_of: dict[int, _Group] = {}
        self._groups()
        for i, n in enumerate(self.nodes):
            if n["root"]:
                continue
            if i in self.group_of:
                self._joint(i)
            else:
                self.at[i] = d.add(self._under(i, n["name"] or f"node_{i}"))
        self.hidden = 0
        for i, n in enumerate(self.nodes):
            self._hold(i, n)
        if self.hidden:
            d.notes.append(f"{self.hidden} hidden object{'s' if self.hidden > 1 else ''} left out")

    # -- skeletons
    def _up(self, i: int) -> list[int]:
        """The nodes above ``i``, nearest first, without the file's root."""
        out = []
        while (i := self.parent[i]) >= 0 and not self.nodes[i]["root"]:
            out.append(i)
        return out

    def _groups(self) -> None:
        skins = [[int(b) for b in m["skin"]["bones"] if b >= 0] for m in self.raw["meshes"] if "skin" in m]
        joints = {i for i, n in enumerate(self.nodes) if n["bone"]} | {b for s in skins for b in s}
        while True:  # nodes between joints are joints too, and a skin's bones need one common holder
            for j in list(joints):
                above = self._up(j)
                last = max((k for k, a in enumerate(above) if a in joints), default=-1)
                joints.update(above[:last + 1])
            top = {j: next((a for a in reversed(self._up(j)) if a in joints), j) for j in joints}
            grown = False
            for s in skins:
                tops = {top[b] for b in s}
                if len({self._holder(t) for t in tops}) > 1:
                    ups = [self._up(t) for t in tops]
                    common = set(ups[0]).intersection(*ups[1:])
                    for u in ups:
                        new = [a for a in u if a not in common]
                        grown |= bool(set(new) - joints)
                        joints.update(new)
                    if not grown:  # one top is itself above another's holder: hang both from the scene
                        break
            if not grown:
                break
        lead = {t: t for t in top.values()}

        def find(t: int) -> int:
            while lead[t] != t:
                t = lead[t]
            return t

        for s in skins:
            for b in s[1:]:
                lead[find(top[b])] = find(top[s[0]])
        sets: dict[int, list[int]] = {}
        for j in sorted(joints):
            sets.setdefault(find(top[j]), []).append(j)
        for t, js in sets.items():
            g = _Group(self._holder(t), js)
            for j in js:
                p = self.parent[j]
                g.posed[j] = g.posed[p] @ self.local[j] if p in g.rank else self.local[j]
                self.group_of[j] = g

    def _holder(self, top: int) -> int:
        p = self.parent[top]
        return -1 if p < 0 or self.nodes[p]["root"] else p

    def _under(self, i: int, name: str) -> Node:
        """An empty Doc node where file node ``i`` is; one below a joint follows it."""
        p = self.parent[i]
        g = self.group_of.get(p)
        if g is not None:
            return Node(name, self.at.get(g.holder, -1), _settle(g.posed[p] @ self.local[i]))
        return Node(name, self.at.get(p, -1), _settle(self.local[i]))

    def _joint(self, i: int) -> None:
        g = self.group_of[i]
        if i == g.joints[0]:
            self._skeleton(g, {})
        if "mesh" in self.nodes[i] or "camera" in self.nodes[i]:  # a joint that carries something itself
            self.at[i] = self.doc.add(Node(self.nodes[i]["name"], self.at.get(g.holder, -1), _settle(g.posed[i])))

    def _skeleton(self, g: _Group, binds: dict[int, np.ndarray]) -> int:
        """Put the group's skeleton in the Doc: on its holder when that holds nothing, else on a node under it."""
        d = self.doc
        inv = np.linalg.inv(self._home(g))
        # a joint no skin binds stands where the file's bind pose has it, else where it is with no motion
        stood = {j: _square(self.nodes[j]["bind_world"]) if "bind_world" in self.nodes[j] else self.rest[j]
                 for j in g.joints}
        bind = np.stack([binds.get(j, inv @ stood[j]) for j in g.joints])
        local = np.stack([self.local[j] for j in g.joints], 1)
        sk = Skeleton([self.nodes[j]["name"] for j in g.joints],
                      np.array([g.rank.get(self.parent[j], -1) for j in g.joints]), bind, _settle(local))
        h = self.at.get(g.holder, -1)
        if h >= 0 and d.nodes[h].data is None and not {"mesh", "camera"} & self.nodes[g.holder].keys():
            d.nodes[h].data = sk
            k = h
        else:
            k = d.add(Node(f"{sk.names[0]}_skeleton", h, np.eye(4), sk))
        g.nodes.append((k, dict(binds)))
        return k

    def _home(self, g: _Group) -> np.ndarray:
        return np.eye(4) if g.holder < 0 else self.rest[g.holder]

    def _skin(self, s: dict, count: int, name: str) -> Skin | None:
        bones, cluster, vertex, weight = s["bones"], s["cluster"], s["vertex"], s["weight"]
        keep = (weight > 0) & (bones[cluster] >= 0) if len(cluster) else np.zeros(0, bool)
        cluster, vertex, weight = cluster[keep], vertex[keep], weight[keep]
        if not len(cluster):
            return None
        g = self.group_of[int(bones[cluster[0]])]
        inv = np.linalg.inv(self._home(g))
        to_bone, to_world = _square(s["geometry_to_bone"]), _square(s["bind_to_world"])
        c0 = int(cluster[0])
        bind = inv @ to_world[c0] @ to_bone[c0]
        # the binds that send this mesh where its clusters say, exactly, whatever else the file holds
        binds = {int(bones[c]): bind @ np.linalg.inv(to_bone[c]) for c in np.unique(cluster)}
        for k, known in g.nodes:
            if all(np.allclose(known[j], b, rtol=1e-6, atol=1e-7) for j, b in binds.items() if j in known):
                known.update(binds)
                sk = self.doc.nodes[k].skeleton()
                for j, b in binds.items():
                    sk.bind[g.rank[j]] = b
                break
        else:  # another mesh was bound to these bones in another pose
            k = self._skeleton(g, binds)
        order = np.argsort(vertex, kind="stable")
        vertex, cluster, weight = vertex[order], cluster[order], weight[order]
        n = np.bincount(vertex, minlength=count)
        slot = np.arange(len(vertex)) - np.repeat(np.cumsum(n) - n, n)
        most = int(np.max(n))
        j, w = np.zeros((count, most), np.int64), np.zeros((count, most))
        rank = np.array([g.rank.get(int(b), 0) for b in bones])
        j[vertex, slot], w[vertex, slot] = rank[cluster], weight
        loose = n == 0
        if loose.any():
            self.doc.notes.append(f"{name}: {int(loose.sum())} points follow no bone; they follow "
                                  f"{self.nodes[int(bones[c0])]['name']}")
            j[loose, 0], w[loose, 0] = rank[c0], 1.0
        return Skin(k, j, w / w.sum(1, keepdims=True), bind)

    # -- what nodes hold
    def _hold(self, i: int, n: dict) -> None:
        d = self.doc
        if "camera" in n:
            c = n["camera"]
            if c["orthographic"]:
                d.notes.append(f"{n['name']}: an orthographic camera came in as perspective")
            f = c["focal"]
            near = float(c["near"]) if c["near"] > 0 else 0.01
            far = float(c["far"]) if c["far"] > near else 10000.0
            d.nodes[self.at[i]].data = Camera(float(f[0]) if still(f, EPS) else f, float(c["width"]),
                                              float(c["height"]), near, far)
        elif "mesh" in n:
            if not all(self.nodes[k]["visible"] for k in (i, *self._up(i))):
                self.hidden += 1
                return
            m = self.raw["meshes"][n["mesh"]]
            if not len(m["counts"]):
                return
            if m["caches"]:
                d.notes.append(f"{n['name']}: its point cache is in another file and was not read")
            if m["skins"] > 1:
                d.notes.append(f"{n['name']}: only the first of its {m['skins']} skins was read")
            pts = _settle(m["points"])
            mats, face = np.array(n["materials"], np.int64), m["face_material"]
            material = np.where((face >= 0) & (face < len(mats)), mats[np.clip(face, 0, len(mats) - 1)], -1) \
                if len(mats) else None
            d.nodes[self.at[i]].data = Mesh(pts, m["counts"], m["indices"], m.get("uv"),
                                            m.get("normals") if pts.ndim == 2 else None, material,  # moving: the first frame's
                                            self._skin(m["skin"], pts.shape[-2], n["name"]) if "skin" in m else None,
                                            {s["name"]: (s["vertex"], s["offset"]) for s in m.get("shapes", ())})

    def _material(self, m: dict) -> Material:
        out = Material(m["name"] or "material", tuple(m["colour"]), m["metallic"], m["roughness"], m["opacity"],
                       tuple(m["emission"]))
        for key in ("colour", "normal", "emission"):
            if (im := self._image(m.get(key + "_map"))) is not None:
                out.images[key] = im
        rough, metal = self._image(m.get("roughness_map")), self._image(m.get("metallic_map"))
        if rough or metal:
            try:
                out.images["metal_rough"] = images.pack(rough, metal, f"{out.name}_metal_rough")
            except InterchangeError as e:
                self.doc.notes.append(str(e))
        # a texture stands in for the plain value, not times it
        if "colour" in out.images:
            out.colour = (1.0, 1.0, 1.0)
        if rough and "metal_rough" in out.images:
            out.roughness = 1.0
        if metal and "metal_rough" in out.images:
            out.metallic = 1.0
        return out

    def _image(self, t: dict | None) -> Image | None:
        """A texture packed in the file, or beside it; a file never reaches outside its own folder."""
        if t is None:
            return None
        said = t["relative"] or t["absolute"]
        name = PureWindowsPath(said).name or t["name"]
        if t["data"]:
            return Image(name, data=t["data"])
        root = self.path.resolve().parent
        for rel in (PureWindowsPath(t["relative"]).as_posix(), name, f"{self.path.stem}.fbm/{name}", f"textures/{name}"):
            p = (root / rel).resolve() if rel and rel != "." else root
            if p.is_relative_to(root) and p.is_file():
                return Image(name, path=str(p))
        self.doc.notes.append(f"texture {name} is not beside the file")
        return None
