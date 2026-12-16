# SPDX-License-Identifier: GPL-3.0-or-later
"""The NeDO cloth worker: runs NeDO (github.com/zhojyu/nedo, Apache-2.0) in its own Python environment.

NeDO is a learned cloth optimizer on PyTorch and Triton. Orrun FX does not carry PyTorch, so, like the film-audio
tools (``components/python_tool.py``), NeDO gets a private environment (the ``nedo`` component) and runs there as a
subprocess. ``cloth_nedo.NedoClothSolver`` starts this file with that environment's Python and talks to it over
stdin/stdout:

* ``hello``: versions and the GPU (a check that the environment works);
* ``setup``: the cloth (flat rest shape, triangles, masses, pins, stitches, per-edge bending, one material) and
  the colliders' triangles, in Orrun FX's frame (Z up);
* ``step``: positions and velocities (external forces already added as a velocity kick), collider vertices and
  pin targets now; answers the positions and velocities one implicit step of ``h`` later;
* ``close``.

Each message is a 4-byte little-endian header length, a JSON header (with ``arrays``: name, dtype, shape) and the
arrays' raw bytes. Everything above ``main`` is plain Python and numpy, so Orrun FX imports this module for the
codec and the mapping helpers, and the CPU tests check them without PyTorch.

NeDO is Y-up with gravity along -y: positions turn (x, y, z) -> (x, z, -y) going in (a proper rotation).
"""

from __future__ import annotations

import json
import os
import struct
import sys
import traceback
from typing import Any

import numpy as np

PROTOCOL = 1
WEIGHTS = "checkpoints/2026-12-08.pt"  # inside the pinned NeDO tree (components.toml "nedo")


# -- codec --------------------------------------------------------------------------------------------------------
def _exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("the other side closed the pipe")
        buf += chunk
    return bytes(buf)


def write_msg(stream, head: dict, arrays: dict | None = None) -> None:
    """One message, put together first and written at once: an error while packing never leaves half of one."""
    arrays = {k: np.ascontiguousarray(v) for k, v in (arrays or {}).items() if v is not None}
    meta = [{"name": k, "dtype": a.dtype.str, "shape": list(a.shape)} for k, a in arrays.items()]
    h = json.dumps({**head, "arrays": meta}).encode()
    stream.write(b"".join([struct.pack("<I", len(h)), h, *(a.tobytes() for a in arrays.values())]))
    stream.flush()


def read_msg(stream) -> tuple[dict, dict]:
    (n,) = struct.unpack("<I", _exact(stream, 4))
    head = json.loads(_exact(stream, n))
    arrays = {}
    for m in head.pop("arrays", []):
        dt = np.dtype(m["dtype"])
        count = int(np.prod(m["shape"], dtype=np.int64))
        arrays[m["name"]] = np.frombuffer(_exact(stream, count * dt.itemsize), dt).reshape(m["shape"]).copy()
    return head, arrays


# -- frames and mapping (numpy, checked on the CPU) ------------------------------------------------------------------
def to_n(p: np.ndarray) -> np.ndarray:
    """Orrun FX's Z-up frame to NeDO's Y-up frame (a rotation about x)."""
    p = np.asarray(p)
    return np.stack((p[..., 0], p[..., 2], -p[..., 1]), -1)


def from_n(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q)
    return np.stack((q[..., 0], -q[..., 2], q[..., 1]), -1)


def hinge_weights(hinges: np.ndarray, rest: np.ndarray, edges: np.ndarray, edge_ke: np.ndarray) -> np.ndarray:
    """NeDO's per-hinge bending weight from Newton's per-edge bending stiffness.

    Newton VBD bends with E = 0.5 ke L theta^2 per edge, NeDO with E = 0.5 w theta^2 per hinge, so w = ke L on the
    same edge (L its flat rest length): exact, not a fit. ``hinges`` (H, 4) is NeDO's ``bending_indices`` (the two
    opposite vertices, then the shared edge); ``edges`` (E, 2) and ``edge_ke`` (E,) are Newton's. A hinge Newton
    does not bend (a seam between panels) gets 0."""
    edges = np.sort(np.asarray(edges, np.int64).reshape(-1, 2), 1)
    key = edges[:, 0] * (1 << 32) + edges[:, 1]
    order = np.argsort(key)
    key, ke = key[order], np.asarray(edge_ke, float)[order]
    h = np.sort(np.asarray(hinges, np.int64)[:, 2:4], 1)
    hk = h[:, 0] * (1 << 32) + h[:, 1]
    at = np.clip(np.searchsorted(key, hk), 0, max(len(key) - 1, 0))
    found = (key[at] == hk) if len(key) else np.zeros(len(hk), bool)
    L = np.linalg.norm(rest[h[:, 1]] - rest[h[:, 0]], axis=1)
    return np.where(found, ke[at] if len(key) else 0.0, 0.0) * L


# -- the worker ------------------------------------------------------------------------------------------------------
class Session:
    """One NeDO cloth model and solver (lives in the NeDO environment: imports torch and nedo)."""

    def __init__(self, root: str):
        if root not in sys.path:
            sys.path.insert(0, root)
        import torch  # ty: ignore[import-not-found]

        self.root = root
        self.torch = torch
        self.solver: Any = None

    def hello(self) -> dict:
        import torch  # ty: ignore[import-not-found]
        import triton  # ty: ignore[import-not-found]

        import nedo  # noqa: F401  # ty: ignore[import-not-found]

        cuda = torch.cuda.is_available()
        return {"protocol": PROTOCOL, "torch": torch.__version__, "triton": triton.__version__,
                "cuda": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else ""}

    def setup(self, head: dict, a: dict) -> dict:
        torch = self.torch
        from nedo.config import Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint  # ty: ignore[import-not-found]
        from nedo.energy import StitchEnergy  # ty: ignore[import-not-found]
        from nedo.model import ModelBuilder  # ty: ignore[import-not-found]
        from nedo.nn.network import LearnedOptimizer  # ty: ignore[import-not-found]
        from nedo.solver.solver import Solver  # ty: ignore[import-not-found]
        from nedo.state import State  # ty: ignore[import-not-found]

        dev = torch.device(head.get("device", "cuda:0"))
        self.dev = dev
        f32 = dict(device=dev, dtype=torch.float32)
        rest = a["rest"].astype(np.float64)
        pinned = a["pinned"].astype(bool)
        material = Material(density=1.0, tri_ke=float(head["mu"]), tri_ka=float(head["lambda"]), edge_ke=0.0,
                            friction=float(head["friction"]), cloth_friction=float(head["friction"]))
        r, kc = float(head["contact_radius"]), float(head["contact_stiffness"])
        physics = PhysicsConfig(dt=float(head["dt"]), gravity=float(head["gravity"]), damping_rate=0.0,
                                body_contact_radius=r, body_contact_stiffness=kc,
                                cloth_contact_radius=r, cloth_contact_stiffness=kc, friction_eps=0.01)
        cfg = SolverConfig(iterations=int(head["iterations"]), cuda_graph=True, reuse_contacts=True, dat=True,
                           query_radius=0.02, initialization="adaptive", filter_rings=2, edge_eps=1e-5,
                           collision_backend="counting")
        stitches = None
        st = a.get("stitches")
        if st is not None and len(st):
            idx = torch.tensor(np.stack([st[:, 0], st[:, 1], st[:, 1]], 1).astype(np.int64), device=dev)
            stitches = (idx, torch.zeros(len(st), **f32))  # zero-length stitches (i, j, j) with ratio 0
        builder = ModelBuilder(torch.tensor(to_n(rest), **f32), torch.tensor(a["faces"].astype(np.int64), device=dev),
                               pinned=torch.tensor(pinned, device=dev), stitches=stitches)
        model = builder.build(material, physics, filter_rings=cfg.filter_rings)
        # Newton's per-particle masses, exactly; a pinned particle (mass 0 in Newton) keeps a small stand-in
        area_mass = model.vertex_mass.cpu().numpy()
        mass = np.where(a["mass"] > 0, a["mass"], np.maximum(area_mass * 0.2, 1e-6))
        model.vertex_mass = torch.tensor(mass, **f32)
        hinges = model.bending_indices.cpu().numpy()
        model.bending_weight = torch.tensor(hinge_weights(hinges, rest, a["edges"], a["edge_ke"]), **f32)
        ckpt = load_checkpoint(os.path.join(self.root, WEIGHTS))
        weights = inference_weights(ckpt)
        network = LearnedOptimizer(**weights["config"]["network"]).to(dev).eval()
        network.load_state_dict(weights["network"])
        self.body_faces = torch.tensor(a["body_faces"].astype(np.int64), device=dev)
        solver = Solver(model, network, self.body_faces, config=cfg, prescribe_pins=False)
        if stitches is not None:
            solver.energy = StitchEnergy(solver.energy, stitches[0], stitches[1], float(head["stitch_k"]),
                                         torch.empty(0, dtype=torch.long, device=dev), 0.0)
        self.solver = solver
        self.state = State(torch.tensor(to_n(a["x"]), **f32).contiguous(), torch.tensor(to_n(a["v"]), **f32).contiguous())
        self.prev_body = torch.tensor(to_n(a["body"]), **f32).contiguous()
        self.last_x = a["x"].astype(np.float32)
        self.last_v = a["v"].astype(np.float32)
        return {"vertices": int(len(rest)), "hinges": int(len(hinges)), "body_vertices": int(len(a["body"]))}

    def step(self, head: dict, a: dict) -> tuple[dict, dict]:
        torch = self.torch
        from nedo.state import Control  # ty: ignore[import-not-found]

        f32 = dict(device=self.dev, dtype=torch.float32)
        s, state = self.solver, self.state
        x, v = a["x"].astype(np.float32), a["v"].astype(np.float32)
        changed = False
        # Orrun FX may have moved the cloth since the last step (a reset, a checkpoint, a force's velocity kick):
        # load what it sent; a resident CUDA graph keeps its own copy, so it reloads too
        if not np.array_equal(x, self.last_x):
            state.positions = torch.tensor(to_n(x), **f32).contiguous()
            changed = True
        if not np.array_equal(v, self.last_v):
            state.velocity = torch.tensor(to_n(v), **f32).contiguous()
            changed = True
        if changed and getattr(s, "iteration_graph", None) is not None:
            s.iteration_graph.resident = None
        body = torch.tensor(to_n(a["body"]), **f32).contiguous()
        pins = a.get("pins")
        pins = torch.tensor(to_n(pins), **f32).contiguous() if pins is not None and len(pins) else None
        s.step(state, Control(self.prev_body, body, pins, None), compute_energy=False)
        self.prev_body = body
        xo = from_n(state.positions.detach().cpu().numpy()).astype(np.float32)
        vo = from_n(state.velocity.detach().cpu().numpy()).astype(np.float32)
        self.last_x, self.last_v = xo, vo
        return {}, {"x": xo, "v": vo}


def serve(inp, out, session) -> None:
    """Answer messages until ``close`` or the pipe closes. An error answers ``{"error": ...}`` and carries on."""
    while True:
        try:
            head, arrays = read_msg(inp)
        except EOFError:
            return
        op = head.get("op")
        try:
            if op == "close":
                write_msg(out, {"ok": True})
                return
            if op == "hello":
                write_msg(out, session.hello())
            elif op == "setup":
                write_msg(out, session.setup(head, arrays))
            elif op == "step":
                h, arr = session.step(head, arrays)
                write_msg(out, h, arr)
            else:
                write_msg(out, {"error": f"unknown op {op!r}"})
        except Exception:  # noqa: BLE001 - the host decides what an error means (it falls back to VBD)
            write_msg(out, {"error": traceback.format_exc(limit=8)})


def main() -> None:
    # stdout carries the messages: anything NeDO, PyTorch or Triton print goes to stderr instead
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    root = os.environ.get("ORRUNFX_NEDO_ROOT", "")
    serve(sys.stdin.buffer, out, Session(root))


if __name__ == "__main__":
    main()
