# SPDX-License-Identifier: GPL-3.0-or-later
"""NeDO preview backend on the CPU: the mapping into NeDO, the rules that hand a scene to VBD, the worker's
protocol, and the host's step loop against a stand-in worker (no PyTorch here; the real NeDO runs in
test_cloth_nedo_gpu.py)."""

import io
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from orrunfx.core import simulation as S
from orrunfx.scene.scene import Attachment, Garment, Hardware, Panel, Scene, Seam, Settings, Strap
from orrunfx.solvers import cloth_nedo as N
from orrunfx.solvers import nedo_worker as W
from orrunfx.solvers.cloth_vbd import ClothSolver, backend_available

SUB = 24
DT = 1 / 24 / SUB


# -- frames and mapping ----------------------------------------------------------------------------------------------
def test_frame_turn_is_a_rotation_that_sends_down_to_nedos_down():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(50, 3))
    assert np.allclose(W.from_n(W.to_n(p)), p)
    R = W.to_n(np.eye(3))  # rows: images of x, y, z
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)  # proper: no mirroring
    assert np.allclose(W.to_n(np.array([0.0, 0.0, -9.81])), [0.0, -9.81, 0.0])  # our -z gravity is NeDO's -y
    assert np.allclose(np.linalg.norm(W.to_n(p), axis=1), np.linalg.norm(p, axis=1))


def test_hinge_weight_is_vbd_edge_stiffness_times_rest_length():
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]], float)
    # Newton's edges (either order) with their ke; NeDO's hinges: (opposite, opposite, edge a, edge b)
    edges = np.array([[2, 1], [1, 3], [0, 1]])
    ke = np.array([3.0, 5.0, 7.0])
    hinges = np.array([[0, 3, 1, 2], [2, 4, 3, 1], [9, 9, 0, 3]])  # the last edge is not bent in Newton
    w = W.hinge_weights(hinges, rest, edges, ke)
    assert w[0] == pytest.approx(3.0 * np.sqrt(2))  # edge (1, 2): sqrt(2) long
    assert w[1] == pytest.approx(5.0 * 1.0)  # edge (1, 3)
    assert w[2] == 0.0
    assert W.hinge_weights(hinges, rest, np.zeros((0, 2)), np.zeros(0)).tolist() == [0.0, 0.0, 0.0]


def test_a_constant_force_is_a_velocity_kick_and_pins_do_not_move():
    v = np.zeros((3, 3), np.float32)
    f = np.array([[1.0, 0, 0], [0, 2.0, 0], [5.0, 5.0, 5.0]])
    inv_m = np.array([0.5, 1.0, 0.0])
    out = N.kick(v, f, inv_m, 0.01)
    assert np.allclose(out, [[0.005, 0, 0], [0, 0.02, 0], [0, 0, 0]])
    # implicit Euler's inertial target x + h v + h^2 f/m equals x + h (v + h f/m): the kick is exact
    x = np.ones(3)
    assert np.allclose(x + 0.01 * v[0] + 0.01**2 * f[0] * inv_m[0], x + 0.01 * out[0])


# -- the worker's protocol ---------------------------------------------------------------------------------------------
def test_messages_round_trip_with_every_dtype_and_shape():
    buf = io.BytesIO()
    arrays = {"x": np.arange(12, dtype=np.float32).reshape(4, 3), "i": np.array([[1, 2]], np.int64),
              "b": np.array([True, False]), "empty": np.zeros((0, 3), np.float32), "skip": None}
    W.write_msg(buf, {"op": "step", "h": 0.5}, arrays)
    buf.seek(0)
    head, got = W.read_msg(buf)
    assert head == {"op": "step", "h": 0.5}
    assert set(got) == {"x", "i", "b", "empty"}
    for k in got:
        assert got[k].dtype == arrays[k].dtype and np.array_equal(got[k], arrays[k])
    with pytest.raises(EOFError):
        W.read_msg(buf)


class _Echo:
    def hello(self):
        return {"cuda": True}

    def setup(self, head, a):
        return {"vertices": len(a["x"])}

    def step(self, head, a):
        if a["x"][0, 0] < 0:
            raise ValueError("bad input")
        return {}, {"x": a["x"] + 1, "v": a["v"]}


def test_worker_answers_errors_and_carries_on():
    inp, out = io.BytesIO(), io.BytesIO()
    x = np.zeros((2, 3), np.float32)
    for head, arr in [({"op": "hello"}, {}), ({"op": "step"}, {"x": x - 1, "v": x}), ({"op": "step"}, {"x": x, "v": x}),
                      ({"op": "nonsense"}, {}), ({"op": "close"}, {}), ({"op": "hello"}, {})]:
        W.write_msg(inp, head, arr)
    inp.seek(0)
    W.serve(inp, out, _Echo())
    out.seek(0)
    answers = []
    while True:
        try:
            answers.append(W.read_msg(out))
        except EOFError:
            break
    assert answers[0][0] == {"cuda": True}
    assert "bad input" in answers[1][0]["error"]
    assert np.array_equal(answers[2][1]["x"], x + 1)
    assert "unknown op" in answers[3][0]["error"]
    assert answers[4][0] == {"ok": True}
    assert len(answers) == 5  # nothing after close


# A stand-in worker: explicit Euler under gravity (our frame), pins held at their targets. It speaks the real
# protocol through the real serve loop, so the host's step loop runs end to end without PyTorch.
FAKE = textwrap.dedent('''
    import sys, os
    import numpy as np
    sys.path.insert(0, {src!r})
    from orrunfx.solvers import nedo_worker as W

    class Fake:
        def hello(self):
            return {{"cuda": True, "torch": "fake"}}

        def setup(self, head, a):
            self.h, self.g = head["dt"], head["gravity"]
            self.pins = np.flatnonzero(a["pinned"])
            if os.environ.get("FAKE_DIE") == "setup":
                os._exit(3)
            return {{"vertices": len(a["rest"])}}

        def step(self, head, a):
            if os.environ.get("FAKE_DIE") == "hang":
                import time
                time.sleep(60)
            if os.environ.get("FAKE_DIE") == "step":
                print("dying on purpose", file=sys.stderr, flush=True)
                os._exit(4)
            x, v = a["x"].astype(float), a["v"].astype(float)
            v[:, 2] -= self.h * self.g
            v[self.pins] = 0.0
            x = x + self.h * v
            if a.get("pins") is not None:
                x[self.pins] = a["pins"]
            return {{}}, {{"x": x.astype(np.float32), "v": v.astype(np.float32)}}

    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    print("noise on stdout goes to stderr")
    W.serve(sys.stdin.buffer, out, Fake())
''')


@pytest.fixture
def fake_worker(tmp_path, monkeypatch):
    """NeDO 'installed' (files present), with the stand-in worker instead of the real one."""
    import orrunfx

    root = tmp_path / "nedo"
    (root / "nedo").mkdir(parents=True)
    (root / "nedo" / "__init__.py").write_text("")
    (root / W.WEIGHTS).parent.mkdir(parents=True)
    (root / W.WEIGHTS).write_bytes(b"w")
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE.format(src=str(__import__("pathlib").Path(orrunfx.__file__).parents[1])))
    monkeypatch.setenv("ORRUNFX_NEDO_PYTHON", sys.executable)
    monkeypatch.setenv("ORRUNFX_NEDO_ROOT", str(root))
    monkeypatch.setattr(N, "WORKER", script)
    return script


def test_available_needs_the_component(monkeypatch, tmp_path):
    monkeypatch.delenv("ORRUNFX_NEDO_PYTHON", raising=False)
    monkeypatch.delenv("ORRUNFX_NEDO_ROOT", raising=False)
    ok, why = N.available()
    assert not ok and "orrunfx-components install nedo" in why
    assert backend_available("nedo") == (ok, why)
    monkeypatch.setenv("ORRUNFX_NEDO_PYTHON", sys.executable)
    monkeypatch.setenv("ORRUNFX_NEDO_ROOT", str(tmp_path))
    ok, why = N.available()
    assert not ok and "weights" in why
    with pytest.raises(ValueError, match="NedoClothSolver"):
        ClothSolver(backend="nedo")


def test_process_talks_and_reports_a_crash(fake_worker, monkeypatch):
    p = N.NedoProcess.start()
    try:
        assert p.request({"op": "hello"})[0]["cuda"] is True
        with pytest.raises(N.NedoError, match="unknown op"):
            p.request({"op": "what"})
    finally:
        p.close()
    assert p.p.returncode == 0
    monkeypatch.setenv("FAKE_DIE", "step")
    p = N.NedoProcess.start()
    try:
        with pytest.raises(N.NedoError, match="dying on purpose"):
            p.request({"op": "step"}, {"x": np.zeros((1, 3), np.float32)})
    finally:
        p.close()


# -- which scenes NeDO takes -------------------------------------------------------------------------------------------
def _square(material="cotton", name="sheet", z=1.0, size=0.3):
    h = size / 2
    return Garment(name, [Panel("p", [(-h, -h), (h, -h), (h, h), (-h, h)], position=(0, 0, z), material=material)], [],
                   resolution=0.05, sew_time=0.0)


def _soft_scene(**settings):
    s = Scene(settings=Settings(device="cpu", **settings))
    s.garments.append(_square())
    s.attachments.append(Attachment("sheet", "p:0", "world"))
    return s


def test_soft_garments_are_taken():
    assert N.scene_refusal(_soft_scene()) is None
    s = _soft_scene()
    s.garments.append(_square("wool", "cloak", z=1.2))
    s.garments.append(_square("canvas", "apron", z=1.4))  # canvas: the stiffest sheet let in
    assert N.scene_refusal(s) is None


@pytest.mark.parametrize("change, why", [
    (lambda s: setattr(s.settings, "repeatable", True), "repeatable"),
    (lambda s: s.hardware.append(Hardware("buckle", (0, 0, 0.5), (0.02, 0.004, 0.02), material="brass")), "hardware"),
    (lambda s: s.straps.append(Strap("belt", (0, 0, 1), (0, 0, 0.8), material="leather")), "leather is too stiff"),
    (lambda s: s.straps.append(Strap("belt", (0, 0, 1), (0, 0, 0.8), material="nylon_webbing")), "too stiff"),
    (lambda s: setattr(s.garments[0].panels[0], "material", "leather"), "too stiff"),
    (lambda s: s.garments.append(_square("silk", "veil", z=1.3)) or s.garments.append(_square("canvas", "c", z=1.5)),
     "too different"),
    (lambda s: s.attachments.append(Attachment("sheet", "p:2", "world", release=0.5)), "let go"),
    (lambda s: s.attachments.append(Attachment("sheet", "p:2", "world", path=((0, 0, 0, 1), (1, 0, 0, 1)))), "drags"),
    (lambda s: s.attachments.append(Attachment("sheet", "p:2", "world", stiffness=500.0)), "springy"),
    (lambda s: s.coupling.append({"source": "gas", "target": "cloth", "mode": "field"}), "gas field"),
    (lambda s: setattr(s.settings, "gravity", (0.0, -9.81, 0.0)), "gravity"),
    (lambda s: s.garments[0].seams.append(Seam("p", 0, "p", 2, stitch={"gap": 0.01})), "laced"),
])
def test_what_nedo_cannot_do_goes_to_vbd(change, why):
    s = _soft_scene()
    change(s)
    got = N.scene_refusal(s)
    assert got is not None and why in got, got


def test_auto_picks_nedo_only_for_previews_on_cuda(monkeypatch):
    s = _soft_scene(cloth_backend="auto")
    monkeypatch.setattr(N, "available", lambda: (True, "test"))
    # on the CPU, or not a preview, or repeatable: never NeDO
    assert S.resolve_cloth_backend(s, preview=True) != "nedo"
    monkeypatch.setattr(S, "default_device", lambda requested=None: "cuda:0")
    assert S.resolve_cloth_backend(s, preview=False) != "nedo"
    assert S.resolve_cloth_backend(s, preview=True) == "nedo"
    s.settings.repeatable = True
    assert S.resolve_cloth_backend(s, preview=True) != "nedo"
    s.settings.repeatable = False
    s.straps.append(Strap("belt", (0, 0, 1), (0, 0, 0.8), material="leather"))
    assert S.resolve_cloth_backend(s, preview=True) != "nedo"
    assert S.resolve_cloth_backend(s, "nedo", preview=False) == "nedo"  # asked for by name: NeDO (VBD inside it)


def test_only_the_apps_live_view_previews():
    from pathlib import Path

    from orrunfx.core.commands import Engine

    assert Engine().preview is False  # agents, gates, tests and bakes
    app = Path(S.__file__).parents[1] / "app" / "main_window.py"
    assert "self.engine.preview = True" in app.read_text(encoding="utf-8")
    assert "e.preview = False" in Path(S.__file__).with_name("simworker.py").read_text(encoding="utf-8")


def test_auto_chooses_again_when_the_build_refuses_nedo(monkeypatch):
    """"auto" picked NeDO, but the built solver cannot run it (here: the CPU): auto's own pick runs instead."""
    import types

    monkeypatch.setattr(N, "available", lambda: (True, "test"))
    c = N.NedoClothSolver(substeps=SUB)
    got = S.Simulation._build_auto_nedo(types.SimpleNamespace(device="cpu"), c, _hanging(), SUB)
    assert type(got) is ClothSolver and got.model is not None


def test_stride_divides_the_substeps():
    assert N.NedoClothSolver(substeps=48).stride == 4
    assert N.NedoClothSolver(substeps=30).stride == 3
    assert N.NedoClothSolver(substeps=7).stride == 1


# -- the solver ------------------------------------------------------------------------------------------------------
def _hanging(material="cotton", hardware=False):
    s = _soft_scene()
    s.garments[0].panels[0].material = material
    if hardware:
        s.hardware.append(Hardware("weight", (0, 0, 0.5), (0.02, 0.02, 0.02), material="brass"))
    return s


def test_without_nedo_it_is_vbd_step_for_step(monkeypatch):
    monkeypatch.delenv("ORRUNFX_NEDO_PYTHON", raising=False)
    a = ClothSolver(substeps=SUB)
    b = N.NedoClothSolver(substeps=SUB)
    for c in (a, b):
        c.build(_hanging(), "cpu")
        for _ in range(SUB * 3):
            c.step(DT)
    assert "not installed" in b.fallback
    assert np.array_equal(a.positions(), b.positions())  # VBD, bit for bit
    st = b.stats()
    assert st["backend"] == "vbd" and "not installed" in st["nedo"]["fallback"]


def test_the_cloth_goes_in_exactly(fake_worker):
    c = N.NedoClothSolver(substeps=SUB)
    s = _hanging()
    c.build(s, "cpu")
    assert "CUDA" in c.fallback  # on the CPU it stays VBD ...
    c._body_shapes()  # ... but the mapping is the same on any device
    head, a = c.nedo_inputs(4 * DT)
    m = c.model
    o = c.objects["sheet"]
    assert np.allclose(a["rest"][o["start"]:o["start"] + o["count"]], o["flat"])
    assert np.array_equal(a["mass"], m.particle_mass.numpy().astype(np.float64))
    pinned = a["pinned"]
    assert pinned.any() and np.array_equal(pinned, m.particle_mass.numpy() <= 0)  # world pins: mass 0
    assert np.all(c._inv_mass[pinned] == 0) and np.allclose(c._inv_mass[~pinned], 1 / a["mass"][~pinned])
    assert np.array_equal(a["edges"], m.edge_indices.numpy()[:, 2:4])
    assert np.array_equal(a["edge_ke"], m.edge_bending_properties.numpy()[:, 0])
    tm, area = m.tri_materials.numpy(), m.tri_areas.numpy()
    assert head["mu"] == pytest.approx((tm[:, 0] * area).sum() / area.sum())
    assert head["gravity"] == pytest.approx(9.81) and head["dt"] == pytest.approx(4 * DT)
    assert np.allclose(c.pins_now(), m.particle_q.numpy()[pinned])  # world pins stay where they are
    assert len(a["body_faces"]) >= 2  # the floor


def _nedo_on_cpu(scene, substeps=SUB):
    """A NeDO solver stepping on the CPU against the stand-in worker (the CUDA check lifted)."""
    c = N.NedoClothSolver(substeps=substeps)
    c.build(scene, "cpu")
    assert "CUDA" in c.fallback
    c._body_shapes()
    c.fallback = None
    return c


def test_steps_go_through_the_worker_every_stride(fake_worker):
    c = _nedo_on_cpu(_hanging())
    try:
        x0 = c.positions().copy()
        for _ in range(SUB):  # one frame: 24 substeps, a NeDO step every 4
            c.step(DT)
        assert c.fallback is None and c.nedo_steps == SUB // N.STRIDE
        x = c.positions()
        free = c.model.particle_mass.numpy() > 0
        assert np.all(x[free, 2] < x0[free, 2])  # fell under gravity (the stand-in's explicit Euler)
        assert np.array_equal(x[~free], x0[~free])  # pins held
        st = c.stats()
        assert st["backend"] == "nedo" and st["nedo"]["steps"] == SUB // N.STRIDE
        assert st["nedo"]["worker"]["torch"] == "fake"
        c.reset()
        assert np.array_equal(c.positions(), x0)
        c.step(DT)
    finally:
        c.close()


def test_a_dying_worker_hands_the_cloth_to_vbd(fake_worker, monkeypatch):
    monkeypatch.setenv("FAKE_DIE", "step")
    c = _nedo_on_cpu(_hanging())
    for _ in range(SUB):
        c.step(DT)
    assert c.fallback.startswith("NeDO stopped") and "dying on purpose" in c.fallback
    assert c.proc is None and np.isfinite(c.positions()).all()
    assert c.stats()["backend"] == "vbd"


def test_a_hanging_worker_is_stopped_and_vbd_carries_on(fake_worker, monkeypatch):
    import time

    monkeypatch.setenv("FAKE_DIE", "hang")
    monkeypatch.setattr(N, "FIRST_TIMEOUT", 2.0)
    c = _nedo_on_cpu(_hanging())
    t0 = time.perf_counter()
    for _ in range(SUB):
        c.step(DT)
    assert "did not answer within 2 s" in c.fallback
    assert time.perf_counter() - t0 < 30  # one wait, then VBD
    assert np.isfinite(c.positions()).all()


def test_reset_sets_nedo_up_again(fake_worker):
    c = _nedo_on_cpu(_hanging())
    try:
        for _ in range(N.STRIDE):
            c.step(DT)
        assert c._h is not None
        c.reset()
        assert c._h is None  # the worker's last collider pose is from before the reset
        for _ in range(N.STRIDE):
            c.step(DT)
        assert c.fallback is None and c.nedo_steps == 2
    finally:
        c.close()


def test_named_nedo_with_a_buckle_runs_vbd_and_health_says_why(fake_worker):
    from orrunfx.core.commands import Engine

    e = Engine(_hanging(hardware=True))
    e.scene.settings.cloth_backend = "nedo"
    e.step(1)
    st = e.get_scene_stats()["cloth"]
    assert st["backend"] == "vbd" and st["nedo"]["fallback"]
    issues = e.sim_health()["issues"]
    assert any("instead of NeDO" in i["what"] for i in issues)


def test_worker_file_runs_without_orrunfx():
    """The worker runs in NeDO's environment, where Orrun FX is not installed: it imports only the standard
    library and numpy at the top."""
    code = (f"import runpy, sys; sys.modules['orrunfx'] = None; "
            f"m = runpy.run_path({str(N.WORKER)!r}, run_name='check'); print(sorted(k for k in m if k.isupper()))")
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "PROTOCOL" in out.stdout
