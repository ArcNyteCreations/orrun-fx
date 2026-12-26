# SPDX-License-Identifier: GPL-3.0-or-later
"""NeDO: the fast preview cloth backend for soft garments (owner decision 2026-12-15, docs/CLOTH.md "NeDO").

NeDO (NVIDIA's learned cloth optimizer, github.com/zhojyu/nedo, Apache-2.0) solves an implicit Euler step with a
small trained network in about 15 iterations. Against shipped VBD on a 4090 it was 8-15x faster per frame, with no
layer or self pass-through and far less body penetration (project files cloth/nedo-vs-vbd/SUMMARY.md). It is not
repeatable run to run, has no rigid bodies and is erratic on stiff sheets, so it only runs previews of soft
garments; everything else stays on VBD (and ZOZO stays the hero solver for film and caches).

``NedoClothSolver`` is the VBD ``ClothSolver`` with its time step handed to NeDO, so everything around the solve is
the same: the scene is built into the same Newton model (particles, flat rest shape, per-edge bending, seam
springs, pins, colliders, hair volume shells) and ``positions``, ``surface``, ``stats``, ``max_stretch`` read the
same state. Dressing (sewing) stays on VBD; NeDO takes over when the seams are closed, one step every ``STRIDE``
substeps. NeDO runs in its own Python environment (the ``nedo`` component: PyTorch, Triton and the pinned NeDO
tree), as a subprocess (``nedo_worker.py``), so Orrun FX carries no PyTorch.

VBD takes over, with the reason in ``stats()["nedo"]["fallback"]`` and in ``sim_health``, when the scene has
something NeDO cannot do (``scene_refusal``: hardware, snaps, drags and timed pins, springy attachments, laced
seams, stiff or very mixed sheets, moving air, field colliders, cloth pushing rigid bodies back, repeatable runs),
on a device that is not CUDA, when NeDO is not installed, or when the NeDO process fails mid-run.

Mapping (both energies have the same form, so these are exact, not fits):
- membrane: NeDO's shifted Neo-Hookean takes (mu, lambda) like Newton's StVK triangles; NeDO has one material
  per model, so area-weighted means are used (``MIX_MAX`` bounds how different the sheets may be);
- bending: Newton E = 0.5 ke L theta^2 per edge, NeDO E = 0.5 w theta^2 per hinge: w = ke L
  (``nedo_worker.hinge_weights``);
- mass: Newton's per-particle masses are copied in;
- seams: zero-length stitches with the seam springs' mean stiffness;
- pins: world pins (mass 0) and rigid attachments to colliders become NeDO pins with moving targets;
- colliders: planes, boxes and meshes (with hair volume shells) are triangulated into NeDO's body mesh;
- external forces (hair pushing a hood, air drag) come from the same kernels VBD uses; a constant force over a
  step is exactly a velocity kick of h f / m before it (``kick``), the same one-step lag as VBD's particle_f.
"""

from __future__ import annotations

import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any

import newton
import numpy as np
import warp as wp

from ..cloth import materials as mats
from ..scene.scene import AnimatedBox, Scene
from . import cloth_vbd as V
from . import nedo_worker as W
from .cloth_vbd import BackendUnavailable, ClothSolver

NEDO_COMMIT = "7fdfb8c074c44d8257089f992e37cb431ed58933"  # zhojyu/nedo 2026-12-14, weights 2026-12-08 in the tree
WEIGHTS = W.WEIGHTS
WORKER = Path(__file__).with_name("nedo_worker.py")

STRIDE = 4  # VBD substeps per NeDO step: 48 / 4 = 12 NeDO steps a frame at 24 fps (1/288 s), as measured
ITERATIONS = 15  # NeDO iterations per step: 5 left 16% stretch under fast motion, 15 matched VBD (5.4% vs 4.9%)
CONTACT_STIFFNESS = 1000.0  # N/m, NeDO's own default, used in the head-to-head
# seconds to wait for an answer: the first ones import PyTorch and compile NeDO's Triton kernels; a step after that
# takes milliseconds, so a minute means the process hangs (a stalled GPU): it is killed and VBD carries on
FIRST_TIMEOUT = 900.0
STEP_TIMEOUT = 60.0

# Soft sheets only. NeDO was trained on membrane mu ~10-20 N/m; cotton (5e3 N/m stretch, mu ~1.9e3), linen and
# wool garments ran clean, but leather (1e5, bend 5e-4 N m) was erratic on the cantilever (tip rising at 30
# iterations) and webbing (2e5, 2e-4) is stiffer still. Canvas and denim (3e4 / 8e-5) are the stiffest let in.
SOFT_STRETCH_MAX = 3.0e4  # N/m
SOFT_BEND_MAX = 1.0e-4  # N m
MIX_MAX = 10.0  # stiffest / softest sheet stretch in one solver: NeDO solves one material (the area mean)


# -- install ---------------------------------------------------------------------------------------------------------
def paths() -> tuple[str, str]:
    """The NeDO environment's Python and the NeDO tree, as the ``nedo`` component sets them."""
    return os.environ.get("ORRUNFX_NEDO_PYTHON", ""), os.environ.get("ORRUNFX_NEDO_ROOT", "")


def available() -> tuple[bool, str]:
    """Is NeDO installed (cheap: files only; the process itself is checked when a run starts)?"""
    py, root = paths()
    if not py or not root:
        return False, ("NeDO is not installed: install the 'nedo' component (Help > Components, or "
                       "orrunfx-components install nedo); it sets ORRUNFX_NEDO_PYTHON and ORRUNFX_NEDO_ROOT")
    if not Path(py).is_file():
        return False, f"NeDO's Python {py} is missing: reinstall the 'nedo' component"
    if not (Path(root) / "nedo" / "__init__.py").is_file() or not (Path(root) / WEIGHTS).is_file():
        return False, f"NeDO tree {root} has no nedo package or no weights ({WEIGHTS}): reinstall the 'nedo' component"
    return True, f"NeDO {NEDO_COMMIT[:7]} at {root}"


# -- what NeDO can solve ---------------------------------------------------------------------------------------------
def _sheet(name: str):
    try:
        return mats.sheet(name)
    except KeyError:
        return None


def two_way_rigid(scene: Scene) -> bool:
    """Does the cloth push other solvers' bodies back (lagged two-way)? NeDO reports no contact forces."""
    sources = {r["source"] for r in scene.coupling if r["target"] == "cloth"}
    return any(o.solver in sources and not isinstance(o, AnimatedBox) for o in scene.colliders())


def scene_refusal(scene: Scene, solver: str = "cloth") -> str | None:
    """Why NeDO cannot run this scene's cloth (None: it can). Checked before anything is built."""
    s = scene.settings
    if s.repeatable:
        return "repeatable runs stay on VBD: NeDO differs run to run (no bit-identical mode)"
    g = np.asarray(s.gravity, float)
    if not (abs(g[0]) < 1e-9 and abs(g[1]) < 1e-9 and g[2] < 0):
        return "gravity must point down the z axis for NeDO"
    if any(h.solver == solver for h in scene.hardware):
        return "rigid hardware (buckles, rings) needs VBD: NeDO has no rigid bodies"
    if any(sn.solver == solver for sn in scene.snaps):
        return "snaps need VBD or ZOZO"
    garments = [x for x in scene.garments if x.solver == solver]
    straps = [x for x in scene.straps if x.solver == solver]
    names = {x.name for x in garments} | {x.name for x in straps}
    for a in scene.attachments:
        if a.object not in names:
            continue
        if a.release is not None or a.path:
            return f"attachment {a.object} {a.where}: drags and pins that let go need VBD"
        if a.stiffness is not None:
            return f"attachment {a.object} {a.where}: springy attachments need VBD"
    from ..cloth.stitching import resolve_stitch

    for x in garments:
        for sm in x.seams:
            st = resolve_stitch(getattr(sm, "stitch", None))
            if st is not None and st.gap > 0:
                return f"garment {x.name!r}: laced seams (a gap that stays) need VBD"
    sheets = [_sheet(p.material) and mats.of_panel(p) for x in garments for p in x.panels] + [_sheet(x.material) for x in straps]
    sheets = [m for m in sheets if m is not None]
    for m in sheets:
        if m.lock:
            return f"{m.name} is linked rings, which need ZOZO"
        if m.stretch > SOFT_STRETCH_MAX or m.bend > SOFT_BEND_MAX:
            return (f"{m.name} is too stiff for NeDO (stretch {m.stretch:g} N/m, bend {m.bend:g} N m; NeDO takes up "
                    f"to {SOFT_STRETCH_MAX:g} and {SOFT_BEND_MAX:g})")
    if sheets:
        k = [m.stretch for m in sheets]
        if max(k) / max(min(k), 1e-9) > MIX_MAX:
            return f"sheets too different for NeDO's one material (stretch {min(k):g} to {max(k):g} N/m)"
    for r in scene.coupling:
        if r["target"] == "cloth" and r.get("mode") == "field":
            return "moving air (a gas field) blowing on the cloth needs VBD"
    if getattr(scene, "field_colliders", None):
        return "field parts as colliders need VBD"
    if two_way_rigid(scene):
        return "cloth pushing rigid bodies back (two-way) needs VBD"
    return None


def kick(v: np.ndarray, f: np.ndarray, inv_mass: np.ndarray, h: float) -> np.ndarray:
    """A constant force f [N] over a step of h is exactly a velocity change h f / m at its start (implicit Euler's
    inertial target moves by h^2 f / m). Pinned particles (inverse mass 0) are not moved."""
    return (v + h * f * inv_mass[:, None]).astype(np.float32)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v (..., 3) by unit quaternions q (..., 4) stored x, y, z, w (Warp's order)."""
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def box_mesh(he) -> tuple[np.ndarray, np.ndarray]:
    """Box corners (bit 0 -> +x, bit 1 -> +y, bit 2 -> +z) and 12 outward-facing triangles."""
    c = np.array([[1 if i & 1 else -1, 1 if i & 2 else -1, 1 if i & 4 else -1] for i in range(8)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    t = np.array([tri for a, b, cc, d in quads for tri in ((a, b, cc), (a, cc, d))], np.int64)
    return c * np.asarray(he, float), t


def closed(f: np.ndarray) -> bool:
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return bool((n == 2).all())


def outward(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """A closed shell's triangles turned to face outwards (positive signed volume)."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum()
    return t if vol >= 0 else t[:, ::-1].copy()


def _host(a) -> np.ndarray:
    """A Warp array the built model holds, copied to the host."""
    assert a is not None
    return a.numpy()


# -- the NeDO process -----------------------------------------------------------------------------------------------
class NedoError(RuntimeError):
    pass


class NedoProcess:
    """``nedo_worker.py`` running in the NeDO environment; one request at a time."""

    def __init__(self, cmd: list[str], env: dict | None = None):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)  # no console window from the windowed app
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  env=env, creationflags=flags)
        self.tail: list[str] = []
        self._drain = threading.Thread(target=self._read_err, daemon=True)  # a full stderr pipe would block it
        self._drain.start()
        self._answers: queue.Queue = queue.Queue()  # read on a thread, so a hung process cannot block a step
        threading.Thread(target=self._read_out, daemon=True).start()

    @classmethod
    def start(cls) -> NedoProcess:
        py, root = paths()
        return cls([py, str(WORKER)], {**os.environ, "ORRUNFX_NEDO_ROOT": root, "PYTHONUTF8": "1"})

    def _read_err(self) -> None:
        assert self.p.stderr is not None
        for line in self.p.stderr:
            self.tail = (self.tail + [line.decode("utf-8", "replace").rstrip()])[-40:]

    def _read_out(self) -> None:
        while True:
            try:
                self._answers.put(W.read_msg(self.p.stdout))
            except (OSError, EOFError, ValueError) as e:
                self._answers.put(e)
                return

    def request(self, head: dict, arrays: dict | None = None, timeout: float = FIRST_TIMEOUT) -> tuple[dict, dict]:
        if self.p.poll() is not None:
            raise NedoError(f"the NeDO process has exited (code {self.p.returncode}): {self.log()}")
        try:
            W.write_msg(self.p.stdin, head, arrays)
            got = self._answers.get(timeout=timeout)
        except queue.Empty:
            self.p.kill()
            raise NedoError(f"the NeDO process did not answer within {timeout:g} s: {self.log()}") from None
        except (OSError, ValueError) as e:
            got = e
        if isinstance(got, Exception):
            self._drain.join(timeout=2)  # its last words, when it died
            raise NedoError(f"the NeDO process stopped answering ({got}): {self.log()}")
        out, arr = got
        if "error" in out:
            raise NedoError(str(out["error"]).strip().splitlines()[-1] if out["error"] else "error")
        return out, arr

    def log(self) -> str:
        return " | ".join(t for t in self.tail[-6:] if t) or "no output"

    def close(self) -> None:
        if self.p.poll() is None:
            try:
                W.write_msg(self.p.stdin, {"op": "close"})
                self._answers.get(timeout=10)
            except (OSError, ValueError, queue.Empty):
                pass
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        for s in (self.p.stdin, self.p.stdout):
            try:
                if s is not None:
                    s.close()
            except OSError:
                pass


# -- the solver -----------------------------------------------------------------------------------------------------
class NedoClothSolver(ClothSolver):
    """The VBD cloth solver with its time step handed to NeDO (see the module docstring)."""

    checkpointable = False  # part of its state lives in the NeDO process (core/checkpoint.py), as ZOZO's does

    def __init__(self, name: str = "cloth", substeps: int = 48, iterations: int = 10, self_contact: bool = False,
                 air_drag: float = 1.0, stride: int = STRIDE, nedo_iterations: int = ITERATIONS):
        super().__init__(name, substeps, iterations, "vbd", self_contact, air_drag)
        self.backend = "nedo"
        # a NeDO step ends on a frame's last substep: the stride divides the substeps (48 -> 4, 30 -> 3)
        self.stride = max(k for k in range(1, int(stride) + 1) if substeps % k == 0)
        self.nedo_iterations = int(nedo_iterations)
        self.fallback: str | None = None  # why VBD runs instead (None: NeDO runs)
        self.proc: NedoProcess | None = None
        self.nedo_steps = 0
        self.info: dict = {}

    def _model(self) -> newton.Model:
        assert self.model is not None
        return self.model

    def _mesh_points(self, name: str):
        mesh = self._hair_volumes[name][1].mesh
        assert mesh is not None
        return mesh.points

    # -- build ------------------------------------------------------------------------------------------------
    def build(self, scene: Scene, device: str) -> None:
        self.close()
        super().build(scene, device)
        self.nedo_steps = 0
        self.info = {}
        self._acc = 0.0
        self._h = None
        self.fallback = self._refusal(scene, device)

    def _refusal(self, scene: Scene, device: str) -> str | None:
        ok, why = available()
        if not ok:
            return why
        if not str(device).startswith("cuda"):
            return f"NeDO needs a CUDA GPU (device {device})"
        why = scene_refusal(scene, self.name)
        if why:
            return why
        # what the build itself shows (the scene check covers the common cases first)
        if self.hardware:
            return "rigid hardware (buckles, rings) needs VBD: NeDO has no rigid bodies"
        if self._timed:
            return "drags and pins that let go need VBD"
        stiff = getattr(self.model, "attachment_particle_body_stiffness", None)
        if stiff is not None and stiff.shape[0] and np.isfinite(_host(stiff)).any():
            return "springy attachments need VBD"
        covered = np.zeros(self._model().particle_count, bool)
        for o in self.objects.values():
            covered[o["start"]:o["start"] + o["count"]] = True
        if not covered.all():
            return "particles outside cloth objects"
        try:
            self._body_shapes()
        except BackendUnavailable as e:
            return str(e)
        return None

    def _body_shapes(self) -> None:
        """Colliders as one triangle mesh: per shape local vertices (shape transform applied), body, triangles."""
        m = self._model()
        GT = newton.GeoType
        n = m.shape_count
        types = _host(m.shape_type) if n else np.zeros(0, int)
        flags = _host(m.shape_flags) if n else np.zeros(0, int)
        bodies = _host(m.shape_body) if n else np.zeros(0, int)
        xf = _host(m.shape_transform) if n else np.zeros((0, 7))
        scale = _host(m.shape_scale) if n else np.zeros((0, 3))
        hair = {s: name for name, (s, _) in self._hair_volumes.items()}
        verts, tris, owner, dynamic, shut = [], [], [], [], []
        off = 0
        for s in range(len(types)):
            if not flags[s] & int(newton.ShapeFlags.COLLIDE_PARTICLES):
                continue
            t = int(types[s])
            if t == GT.PLANE:
                L = 20.0
                v = np.array([[-L, -L, 0], [L, -L, 0], [L, L, 0], [-L, L, 0]], float)
                f = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
            elif t == GT.BOX:
                v, f = box_mesh(scale[s])
            elif t in (GT.MESH, GT.CONVEX_MESH):
                src: Any = m.shape_source[s]
                v = np.asarray(src.vertices, float) * scale[s]
                f = np.asarray(src.indices, np.int64).reshape(-1, 3)
                if s not in hair and closed(f):
                    f = outward(v, f)
            else:
                raise BackendUnavailable(f"collider shape {GT(t).name} is not triangulated for NeDO")
            vt = quat_rotate(np.broadcast_to(xf[s, 3:], (len(v), 4)), v) + xf[s, :3]
            if s in hair:
                dynamic.append((hair[s], off, len(v)))
            verts.append(vt)
            shut.append(np.full(len(f), t != GT.PLANE and s not in hair and closed(f)))
            tris.append(f + off)
            owner.append(np.full(len(v), int(bodies[s])))
            off += len(v)
        if not verts:
            raise BackendUnavailable("NeDO needs at least one collider (a floor)")
        self._body_local = np.concatenate(verts)
        self._body_tris = np.concatenate(tris)
        self._body_owner = np.concatenate(owner)
        self._body_dynamic = dynamic
        self.body_closed = np.concatenate(shut)  # which triangles bound a closed collider (for measures)

    def body_points(self) -> np.ndarray:
        """Collider vertices in world space now (Z up)."""
        out = self._body_local.copy()
        moving = self._body_owner >= 0
        if moving.any():
            q = _host(self.state_0.body_q)[self._body_owner[moving]]
            out[moving] = quat_rotate(q[:, 3:], out[moving]) + q[:, :3]
        for name, a, n in self._body_dynamic:
            out[a:a + n] = _host(self._mesh_points(name))
        return out.astype(np.float32)

    def body_triangles(self) -> np.ndarray:
        return self._body_tris

    # -- NeDO set-up --------------------------------------------------------------------------------------------
    def nedo_inputs(self, h: float) -> tuple[dict, dict]:
        """The cloth as NeDO gets it (Z up; the worker turns it): header and arrays of the ``setup`` message."""
        m = self._model()
        N = m.particle_count
        rest = np.zeros((N, 3))
        for o in self.objects.values():
            rest[o["start"]:o["start"] + o["count"]] = o["flat"]
        mass = _host(m.particle_mass).astype(np.float64)
        pinned = mass <= 0
        att = [i for i, _, _ in self.attachment_records]
        pinned[att] = True
        self._pin_ids = np.flatnonzero(pinned)
        self._pin_static = _host(self.state_0.particle_q)[pinned].astype(np.float64)
        row = {int(p): k for k, p in enumerate(self._pin_ids)}
        self._att_rows = np.array([row[i] for i in att], np.int64)
        self._att_body = np.array([b for _, b, _ in self.attachment_records], np.int64)
        self._att_local = np.array([loc for _, _, loc in self.attachment_records], float).reshape(-1, 3)
        self._inv_mass = np.where(pinned, 0.0, 1.0 / np.where(mass > 0, mass, 1.0)).astype(np.float32)
        tm = _host(m.tri_materials)  # ke (mu), ka (lambda), kd, drag, lift
        area = _host(m.tri_areas)
        mu = float((tm[:, 0] * area).sum() / area.sum())
        lam = float((tm[:, 1] * area).sum() / area.sum())
        if m.edge_count:
            edges = _host(m.edge_indices)[:, 2:4]
            edge_ke = _host(m.edge_bending_properties)[:, 0]
        else:
            edges, edge_ke = np.zeros((0, 2), np.int32), np.zeros(0)
        stitches, stitch_k = None, 0.0
        if self._springs:
            stitches = np.asarray(self._springs, np.int64).reshape(-1, 2)
            stitch_k = float(np.mean(_host(m.spring_stiffness)))
        head = {"op": "setup", "device": str(self.device), "dt": float(h), "mu": mu, "lambda": lam,
                "friction": float(self.friction), "gravity": float(-self.gravity[2]),
                "contact_radius": float(np.median(_host(m.particle_radius))),
                "contact_stiffness": CONTACT_STIFFNESS, "iterations": self.nedo_iterations, "stitch_k": stitch_k}
        arrays = {"rest": rest, "faces": _host(m.tri_indices).astype(np.int64), "pinned": pinned,
                  "mass": mass, "edges": edges.astype(np.int64), "edge_ke": edge_ke.astype(np.float64),
                  "stitches": stitches, "body_faces": self._body_tris.astype(np.int64), "body": self.body_points(),
                  "x": _host(self.state_0.particle_q), "v": _host(self.state_0.particle_qd)}
        self.info.update(mu=mu, **{"lambda": lam}, material_spread=float(np.ptp(tm[:, 0]) / max(mu, 1e-9)))
        return head, arrays

    def _start(self, h: float) -> None:
        if self.proc is None:
            self.proc = NedoProcess.start()
            self.info["worker"] = self.proc.request({"op": "hello"})[0]
            if not self.info["worker"].get("cuda"):
                raise NedoError("NeDO's PyTorch sees no CUDA GPU")
        head, arrays = self.nedo_inputs(h)
        self.info["setup"] = self.proc.request(head, arrays)[0]
        self._h = h
        self._warm = False  # the first step after a set-up builds NeDO's CUDA graph

    def pins_now(self) -> np.ndarray | None:
        if len(self._pin_ids) == 0:
            return None
        p = self._pin_static.copy()
        if len(self._att_rows):
            q = _host(self.state_0.body_q)[self._att_body]
            p[self._att_rows] = quat_rotate(q[:, 3:], self._att_local) + q[:, :3]
        return p.astype(np.float32)

    def external_forces(self) -> np.ndarray | None:
        """This step's external forces [N] per particle (hair pushes and air drag), from VBD's own kernels."""
        sf = getattr(self, "_surface_forces", {})
        if not sf and not (self.air_drag > 0 and self._model().tri_count):
            return None
        st = self.state_0
        st.clear_forces()
        for f in sf.values():
            wp.launch(V._add_surface_forces, f.shape[0], [self._surface_ids, f, st.particle_f], device=self.device)
        if self.air_drag > 0 and self._model().tri_count:
            wp.launch(V._air_drag, self._model().tri_count,
                      [self._model().tri_indices, st.particle_q, st.particle_qd, wp.vec3(0.0, 0.0, 0.0),
                       self.air_drag, 0.1 * self.air_drag, st.particle_f], device=self.device)  # fmt: skip
        return _host(st.particle_f)

    # -- step ----------------------------------------------------------------------------------------------------
    def fall_back(self, reason: str) -> None:
        """Hand the cloth to VBD for the rest of the run (it already holds the latest positions and velocities)."""
        self.fallback = reason
        self.close()

    def step(self, dt: float) -> None:
        if self.fallback is None and not self.sewing:
            if getattr(self, "_gas_field", None) is not None and self.air_drag > 0:
                self.fall_back("moving air (a gas field) blowing on the cloth needs VBD")
            elif self._fields:
                self.fall_back("field parts as colliders need VBD")
        if self.fallback is not None or self.sewing:
            super().step(dt)  # VBD: dressing (seams drawn shut gradually), or what NeDO cannot do
            return
        self.time += dt
        self._tau += dt
        if self._all_mirrors.shape[0]:
            wp.launch(V._drive_mirrors, self._all_mirrors.shape[0],
                      [self._all_mirrors, self._tau, self._base_q, self._base_qd, self.state_0.body_q, self.state_0.body_qd],
                      device=self.device)  # fmt: skip
        self._acc += dt
        if self._acc < self.stride * dt * (1 - 1e-6):
            return
        h, self._acc = self._acc, 0.0
        try:
            if self._h is None or abs(h - self._h) > 1e-6 * h:
                self._start(h)  # NeDO's step length is fixed per model: set up again for a new one
            x = _host(self.state_0.particle_q)
            v = _host(self.state_0.particle_qd)
            f = self.external_forces()
            if f is not None:
                v = kick(v, f, self._inv_mass, h)
            assert self.proc is not None
            _, out = self.proc.request({"op": "step"}, {"x": x, "v": v, "body": self.body_points(),
                                                        "pins": self.pins_now()},
                                       timeout=STEP_TIMEOUT if self._warm else FIRST_TIMEOUT)
            self._warm = True
        except NedoError as e:
            self.fall_back(f"NeDO stopped: {e}")
            return
        if not (np.isfinite(out["x"]).all() and np.isfinite(out["v"]).all()):
            self.fall_back("NeDO returned NaN; VBD carries on from the step before")
            return
        q, qd = self.state_0.particle_q, self.state_0.particle_qd
        assert q is not None and qd is not None
        q.assign(out["x"])
        qd.assign(out["v"])
        self.nedo_steps += 1

    # NeDO solves every piece every step: sleeping and off-screen freezing are VBD's (docs/SPARSE_SOLVERS.md)
    def end_frame(self, frame_dt: float) -> None:
        if self.fallback is not None or self.sewing:
            super().end_frame(frame_dt)

    def regions(self):
        if self.fallback is not None:
            return super().regions()
        from ..core.activity import Regions

        return Regions.empty()

    def set_relevance(self, levels, policy: str = "freeze") -> bool:
        return super().set_relevance(levels, policy) if self.fallback is not None else False

    def reset(self) -> None:
        super().reset()
        self._acc = 0.0
        self._h = None  # the next step sets NeDO up again: the colliders' last pose there is from before the reset

    def stats(self) -> dict:
        out = super().stats()
        out["backend"] = "vbd" if self.fallback else "nedo"
        out["nedo"] = {"fallback": self.fallback, "steps": self.nedo_steps, "iterations": self.nedo_iterations,
                       "stride": self.stride, **{k: v for k, v in self.info.items() if k != "setup"}}
        return out

    def close(self) -> None:
        if self.proc is not None:
            self.proc.close()
            self.proc = None
        self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass


__all__ = ["NedoClothSolver", "NedoError", "NedoProcess", "available", "kick", "paths", "scene_refusal",
           "two_way_rigid"]
