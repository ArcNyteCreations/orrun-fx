"""FR4 on Slang (the real-time viewport frame) against the retired Warp renderer's FR4 on CPU (frozen
once: warp_ref.py, tests/data/warp_ref/rt_*.npz), on Mesa lavapipe: the cache
layout on brick facings is the same, the cache learns the same light, the denoised 1-spp frame is as close to the
converged picture as Warp's, AgX matches display.py, and a moving instance gets the right motion vectors."""
from __future__ import annotations

import numpy as np
import pytest

spy = pytest.importorskip("slangpy")


def _vulkan_ok() -> bool:
    try:
        spy.Device(type=spy.DeviceType.vulkan).close()
        return True
    except Exception:  # noqa: BLE001  (no Vulkan driver at all, not even lavapipe)
        return False


pytestmark = pytest.mark.skipif(not _vulkan_ok(), reason="no Vulkan device (install mesa-vulkan-drivers)")

FRAMES = 30


def _scene(size=48):
    from orrunrender.bench.field import scene_for, u0_bricks

    return scene_for("hard", size, "diffuse", bricks=u0_bricks("hard"))


def _warp_fr4(sc) -> dict:
    """The retired Warp renderer's FR4 on CPU over the same frames (captured once: warp_ref.py)."""
    from orrunrender.denoise import Denoiser
    from orrunrender.render import Renderer

    w = Renderer(sc, device="cpu", cache=True)
    dn = Denoiser(w)
    wi = None
    for f in range(FRAMES):
        w.update_cache()
        w.reset()
        w.render(1, seed=f, chunk=1, _image=False)
        wi = dn()
    d, fc = w.cache.data, w.cache.field
    n = fc.n_entries
    return {"layout": np.array([fc.res, fc.n_entries, fc.n_samples]),
            "e": d.e.numpy()[2 * d.f_base:2 * (d.f_base + n)][0::2], "cnt": d.cnt.numpy()[2 * d.f_base:2 * (d.f_base + n)][0::2],
            "denoised": np.asarray(wi)}


@pytest.fixture(scope="module")
def pair(view_dev):
    from warp_ref import warp_ref

    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    sc = _scene()
    rf = RealtimeFrame(SlangRenderer(sc, "vulkan", device=view_dev))
    for _ in range(FRAMES):
        rf.frame()
    w = warp_ref("rt_fr4_hard48", lambda: _warp_fr4(sc))
    ref = SlangRenderer(sc, "vulkan", device=view_dev).render(256, seed=7)
    return rf, w, w["denoised"], ref


def test_cache_layout_matches_warp(pair):
    rf, w, _, _ = pair
    assert (rf.layout.res, rf.layout.n_entries, rf.layout.n_samples) == tuple(int(v) for v in w["layout"])


def test_cache_learns_the_same_light(pair):
    rf, w, _, _ = pair
    ew, cw = w["e"], w["cnt"]
    n = len(ew)
    es = rf.cache_irradiance()
    m = (cw > 0) & (es[:, 3] > 0)
    assert m.sum() > 0.4 * n
    rel = np.abs(es[m, :3].mean(0) - ew[m].mean(0)) / ew[m].mean(0)
    assert rel.max() < 0.01, rel


def test_denoised_frame_as_close_to_converged_as_warp(pair):
    rf, _, wi, ref = pair
    si = rf.linear()
    assert abs(si.mean() - wi.mean()) / wi.mean() < 0.01
    es = np.abs(si - ref).mean() / ref.mean()
    ew = np.abs(wi - ref).mean() / ref.mean()
    assert es < 1.2 * ew + 0.002, (es, ew)


def test_agx_display_matches_numpy(pair):
    from orrunrender.display import to_display8

    rf, _, _, _ = pair
    want = to_display8(rf.linear())
    got = rf.image()[..., :3]
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_moving_instance_motion_vectors(view_dev):
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    sc = _scene(40)
    rf = RealtimeFrame(SlangRenderer(sc, "vulkan", device=view_dev))
    for _ in range(4):
        rf.frame()
    m = np.array(rf.r.inst_mats[0], np.float64)
    shift = np.array([0.05, 0.0, 0.0])
    m2 = m.copy()
    m2[:, 3] += shift
    rf.move_instance(0, m2)
    rf.frame()
    mv = rf.motion()
    ins = rf.rt_bufs["gb_ins"].to_numpy().view(np.int32).reshape(mv.shape[:2])
    pos = rf.rt_bufs["gb_pos"].to_numpy().view(np.float32).reshape(*mv.shape[:2], 4)[..., :3]
    cam = sc.camera
    p0, right, up, fwd = (np.asarray(v, np.float64) for v in cam.basis())
    th = np.tan(np.radians(cam.fov_deg) / 2)
    h, w = mv.shape[:2]

    def px(x):
        v = x - p0
        z = v @ fwd
        return np.stack([((v @ right) / (z * th) + 1) * 0.5 * w - 0.5,
                         (1 - (v @ up) / (z * th * h / w)) * 0.5 * h - 0.5], -1)

    on = ins == 0
    assert on.sum() > 50
    want = px(pos[on] - shift) - px(pos[on])
    assert np.abs(mv[on] - want).max() < 0.05
    # the next frame, with no new motion, has none
    rf.frame()
    assert np.abs(rf.motion()[rf.rt_bufs["gb_ins"].to_numpy().view(np.int32).reshape(h, w) == 0]).max() < 1e-3


# --- FR5: levels of detail and the frame loop ---------------------------------------------------------------------
def _far_sphere(res=64, dist=30.0, fov=4.0):
    import math

    from orrunrender.field import from_sdf
    from orrunrender.scene import Camera, Scene

    R, CELL = 0.8, 0.01  # 80 cells across the radius: 5 levels
    c = np.zeros(3)
    bs = from_sdf(lambda p: np.linalg.norm(p - c, axis=1) - R, c - R, c + R, CELL)
    s = Scene(camera=Camera(position=(0.0, -dist, 0.0), target=(0, 0, 0), fov_deg=fov, width=res, height=res),
              environment=(0.15, 0.17, 0.2), max_bounces=3)
    s.add_lamp("sun", power=3.0, angle=math.radians(2.0))
    s.add_field("s", bs, s.add_material((0.7, 0.55, 0.4)))
    expect = math.log2(2 * math.tan(math.radians(fov / 2)) / res * (dist - R - 5 * CELL) / CELL)
    return s, expect


def test_camera_rays_pick_the_level_of_their_footprint(view_dev):
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.realtime import RealtimeFrame

    sc, expect = _far_sphere()
    out = {}
    for lod in (False, True):
        rf = RealtimeFrame(SlangRenderer(sc, "vulkan", device=view_dev, field_lod=lod))
        for _ in range(12):
            rf.frame()
        ins = rf.rt_bufs["gb_ins"].to_numpy().view(np.int32).reshape(64, 64)
        lv = rf.rt_bufs["gb_pos"].to_numpy().view(np.float32).reshape(64, 64, 4)[..., 3][ins >= 0]
        out[lod] = (ins >= 0).sum(), lv, rf.linear()
    n0, lv0, im0 = out[False]
    n1, lv1, im1 = out[True]
    assert (lv0 == 0).all()
    # a pixel is 3.2 level-0 cells where the rays reach the store: levels 1 and 2, dithered to a mean of log2(3.2)
    assert set(np.unique(lv1)) == {1, 2} and abs(lv1.mean() - expect) < 0.05
    assert abs(int(n1) - int(n0)) <= 0.01 * n0  # silhouette pixels only
    assert abs(im1.mean() - im0.mean()) / im0.mean() < 0.01  # coarse hits shade from level 0


def test_still_view_converges_to_the_full_paths(view_dev):
    from orrunrender.slang import SlangRenderer
    from orrunrender.slang.viewport import SlangViewport

    sc = _scene(40)
    ref = SlangRenderer(sc, "vulkan", device=view_dev).render(256, seed=11)
    vp = SlangViewport(sc, api="vulkan", device=view_dev, warm=8)
    info = vp.frame()
    assert info.moving
    e_moving = np.abs(vp.linear() - ref).mean() / ref.mean()
    for _ in range(64):
        info = vp.frame()
    assert not info.moving and info.still_n == 64
    e_still = np.abs(vp.linear() - ref).mean() / ref.mean()
    assert e_still < 0.5 * e_moving and e_still < 0.03, (e_still, e_moving)
    # a camera move is a moving frame again (and a new size resizes the frame)
    cam = vp.scene.camera
    cam2 = type(cam)(position=tuple(np.asarray(cam.position) * 1.01), target=cam.target, fov_deg=cam.fov_deg,
                     width=32, height=24)
    vp.set_camera(cam2)
    info = vp.frame()
    assert info.moving and vp.image8().shape == (24, 32, 3)


def test_a_still_flat_face_shows_no_specks(view_dev):
    """The owner, 2026-12-21: a plain box looked rough close up. The first full paths of a still view were shown raw,
    one or two bright specks a few pixels apart; they are filtered until enough have gathered."""
    from orrunrender.principled import Principled
    from orrunrender.scene import Camera, Lamp, Material, Scene, Sky
    from orrunrender.slang.viewport import SlangViewport

    sc = Scene()  # the studio light on the default plastic, as the box was
    sc.camera = Camera(position=(0.0, -1.2, 1.0), target=(0.0, 0.0, 1.0), up=(0.0, 0.0, 1.0), fov_deg=9.0,
                       width=64, height=48)
    sc.materials = [Material(albedo=(0.32, 0.32, 0.34), bsdf=Principled(roughness=0.35))]
    sc.sky = Sky(zenith=(0.13, 0.14, 0.16), horizon=(0.34, 0.345, 0.355), ground=(0.07, 0.07, 0.072))
    sc.lamps = [Lamp(kind="sun", power=3.2, rotation=(0.9224, 0.2989, 0.2445, 0.0), angle=0.035)]
    face = np.array([[-0.2, 0, 0], [0.2, 0, 0], [0.2, 0, 1.8], [-0.2, 0, 1.8]], float)
    sc.add_mesh("face", face, np.array([[0, 1, 2], [0, 2, 3]]), 0)
    floor = np.array([[-20, -20, 0], [20, -20, 0], [20, 20, 0], [-20, 20, 0]], float)
    sc.add_mesh("floor", floor, np.array([[0, 1, 2], [0, 2, 3]]), 0)
    vp = SlangViewport(sc, api="vulkan", device=view_dev, warm=2)
    vp.frame()
    for _ in range(12):
        vp.frame()
    g = vp.linear().mean(-1)
    near = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]) / 4
    assert g.mean() > 0.0 and (g[1:-1, 1:-1] - near).std() < 0.02 * g.mean()


def test_the_warmer_knows_every_program_a_view_makes(monkeypatch):
    """warm.PROGRAMS is what a helper process compiles before the app's window binds it: a program left out would
    be compiled on the window's thread, which stops answering meanwhile (2026-12-21)."""
    from orrunrender.bench.scenes import live_lights
    from orrunrender.slang import make_device, warm
    from orrunrender.slang.viewport import SlangViewport

    made: list = []
    real = spy.Device.create_compute_kernel

    def note(self, program, *a, **k):
        made.append(sorted(e.name for e in program.layout.entry_points))
        return real(self, program, *a, **k)

    monkeypatch.setattr(spy.Device, "create_compute_kernel", note)
    sc = live_lights(16)  # a field, meshes and lamps: ReSTIR's program too
    dev = make_device("vulkan")  # its own: a device keeps its kernels, so a shared one may have them all
    vp = SlangViewport(sc, device=dev, warm=0)
    vp.close()
    assert {e for es in made for e in es} == {e for _, e, _ in warm.PROGRAMS}
    made.clear()
    again = SlangViewport(live_lights(16), device=dev, warm=0)  # a changed light or shot: a new renderer
    again.close()
    assert not made, "a second view compiles nothing: the driver would stop the window for a minute"
    assert again.r.kernel is vp.r.kernel
    del vp, again
    dev.close()
    assert not warm.wants_neural(sc) and not warm.wants_neural(sc, "neural"), "no textures: nothing can go neural"


def test_budget_steps_cache_rays_down():
    from orrunrender.slang.viewport import RAYS_STEPS, SlangViewport

    vp = SlangViewport(_scene(24), api="vulkan", warm=0, target_fps=1.0e6)  # every frame is over budget
    rays = []
    for k in range(3):
        vp.move_field(0, np.asarray(vp.r.inst_mats[0]) + np.array([[0, 0, 0, 0.001 * (k + 1)]] * 3))
        rays.append(vp.frame().cache_rays)
    assert rays[-1] == RAYS_STEPS[-1]


def test_still_view_hands_over_to_the_film_preview(tmp_path, monkeypatch):
    """A still view starts film mode in a worker process (film_preview.py): its pictures (denoised when the oidn component
    is there) replace the real-time frames, sharpen with more samples, and a camera move goes back to real time. The
    worker warms up as the view opens (its compiled shaders kept in the shader cache) and reports where its start went."""
    import time

    monkeypatch.setenv("ORRUN_SHADER_CACHE", str(tmp_path / "shaders"))

    from orrunrender.slang.viewport import FILM_AFTER, SlangViewport

    vp = SlangViewport(_scene(32), api="vulkan", warm=4, film_preview={"max_spp": 4})
    try:
        spp, t0 = [], time.perf_counter()
        while (not spp or spp[-1] < 4) and time.perf_counter() - t0 < 300.0:
            info = vp.frame()
            if info.still_n >= FILM_AFTER and info.film_spp:
                spp.append(info.film_spp)
            else:
                time.sleep(0.05)
        assert not vp.film.status.startswith("no "), vp.film.status
        assert spp and spp[-1] == 4 and spp == sorted(spp), spp
        shown = vp.film.latest(vp.scene.camera)
        assert np.allclose(vp.linear(), shown.rgb, atol=1e-5)  # the frame shows the preview's picture
        assert np.isfinite(shown.rgb).all() and shown.rgb.mean() > 0.01
        tm = vp.film.timings
        assert {"compile_s", "ready_s", "first_frame_s"} <= tm.keys(), tm
        assert tm["ready_s"] <= tm["first_frame_s"], tm
        assert any((tmp_path / "shaders").iterdir())  # the worker's device keeps its compiled shaders
        t0 = time.perf_counter()
        while vp.film_busy() and time.perf_counter() - t0 < 30.0:
            time.sleep(0.05)
        assert not vp.film_busy(), vp.film.status
        cam = vp.scene.camera
        vp.set_camera(type(cam)(position=tuple(np.asarray(cam.position) * 1.01), target=cam.target,
                                fov_deg=cam.fov_deg, width=cam.width, height=cam.height))
        info = vp.frame()
        assert info.moving and info.film_spp == 0 and vp.film.latest(vp.scene.camera) is None
    finally:
        vp.close()


def test_film_preview_follows_a_new_camera():
    """A new camera drops the old job (FilmRenderer.abort between slices) and the next picture is of the new one."""
    import time

    from orrunrender.slang.film_preview import FilmPreview

    sc = _scene(32)
    fp = FilmPreview(sc, slice_ms=1.0e-3, max_spp=64)  # 64-pixel slices: many dispatches a sample
    try:
        fp.want(sc.camera)
        t0 = time.perf_counter()
        while fp.latest(sc.camera) is None and time.perf_counter() - t0 < 300.0:
            time.sleep(0.05)
        assert fp.latest(sc.camera) is not None, fp.status
        cam2 = type(sc.camera)(position=tuple(np.asarray(sc.camera.position) * 1.02), target=sc.camera.target,
                               fov_deg=sc.camera.fov_deg, width=sc.camera.width, height=sc.camera.height)
        fp.want(cam2)
        t0 = time.perf_counter()
        while fp.latest(cam2) is None and time.perf_counter() - t0 < 300.0:
            time.sleep(0.05)
        f = fp.latest(cam2)
        assert f is not None and f.spp >= 1 and fp.latest(sc.camera) is None
    finally:
        fp.close()


def test_film_preview_takes_a_new_scene():
    """set_scene: the worker draws another scene (here a mesh under a point lamp, which the real-time core can't
    take) without a restart, and pictures of the old scene are dropped."""
    import copy
    import time

    from orrunrender.slang.film_preview import FilmPreview

    sc = _scene(32)
    fp = FilmPreview(sc, max_spp=4, denoise=False)

    def picture(cam):
        t0 = time.perf_counter()
        while fp.latest(cam) is None and time.perf_counter() - t0 < 300.0:
            time.sleep(0.05)
        f = fp.latest(cam)
        assert f is not None, fp.status
        return f.rgb

    try:
        fp.want(sc.camera)
        a = picture(sc.camera)
        sc2 = copy.copy(sc)
        sc2.fields, sc2.materials, sc2.lamps, sc2.meshes = [], [], [], []
        sc2.environment = (0.0, 0.0, 0.0)
        m = sc2.add_material(albedo=(0.8, 0.2, 0.1))
        tgt = np.asarray(sc.camera.target, float)
        v = tgt + np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float) * 4.0
        sc2.add_mesh("floor", v, np.array([[0, 1, 2], [0, 2, 3]]), material=m)
        sc2.add_lamp("point", position=tuple(tgt + (0.0, 0.0, 1.0)), power=200.0)
        fp.set_scene(sc2)
        assert fp.latest(sc.camera) is None  # the old scene's picture is gone
        fp.want(sc.camera)
        b = picture(sc.camera)
        assert not np.allclose(a, b) and b[..., 0].mean() > b[..., 2].mean()  # red floor under the lamp
    finally:
        fp.close()


def test_film_preview_pipe_skips_junk():
    """Native code in the worker writes to its stdout too (Windows can't redirect that): the picture pipe skips text
    before a message and a false start marker."""
    import io

    from orrunrender.slang import film_preview as F

    b = io.BytesIO()
    b.write(b"[WARN] Slang compiler warnings\n")
    F._send(b, ("frame", 1, np.ones((4, 4, 3), np.float16)))
    b.write(F.MAGIC + b"not a message")
    F._send(b, ("status", "done"))
    b.seek(0)
    rd = F._Reader(io.BufferedReader(b))
    assert rd.recv()[0] == "frame" and rd.recv() == ("status", "done")


def test_a_scene_goes_to_the_film_preview_without_copying_its_arrays():
    """A painted object's arrays are gigabytes. Pickled into one message they kept Python's lock, and so the app's
    window, while they were copied (and past MAX_MSG the worker never got them), so they follow the message as they are."""
    import io

    from orrunrender.slang import film_preview as F

    class Pipe(io.BytesIO):
        wrote: list = []

        def write(self, b):
            self.wrote.append(b)
            return super().write(b)

    b = Pipe()
    big = np.arange(3 << 16, dtype=np.uint32).reshape(-1, 3)
    msg = ("scene", 4, {"tiles": big, "again": big, "odd": big[:, ::2], "small": np.arange(5)})
    F._send(b, msg, apart=True)
    F._send(b, ("want", 5, None))
    assert len(b.wrote[0]) < 1 << 20
    assert any(isinstance(x, memoryview) and np.shares_memory(np.asarray(x), big) for x in b.wrote)
    b.seek(0)
    rd = F._Reader(io.BufferedReader(b))
    kind, gen, got = rd.recv()
    assert (kind, gen) == ("scene", 4) and rd.recv() == ("want", 5, None)
    for k, v in msg[2].items():
        assert got[k].dtype == v.dtype and np.array_equal(got[k], v)


def test_scenes_painted_over_before_the_view_is_still_are_not_sent():
    from orrunrender.slang.film_preview import FilmPreview

    sent = []
    fp = FilmPreview.__new__(FilmPreview)
    fp._want_key = fp._latest = fp._next_scene = None
    fp._gen, fp._key_of, fp.status = 0, {}, "done"
    fp._post = sent.append
    cam = _scene(32).camera
    a, b = _scene(32), _scene(32)
    fp.set_scene(a)
    fp.set_scene(b)
    assert [m[0] for m in sent] == ["stop", "stop"]
    fp.want(cam)
    fp.want(cam)
    assert [m[0] for m in sent[2:]] == ["scene", "want"]
    assert sent[2][2].fields is b.fields and sent[2][1] == sent[3][1] == 3


def test_a_new_scene_waits_for_the_painter_to_pause_and_keeps_the_worker(monkeypatch):
    """Loading a scene in the film preview's worker holds the GPU for every program, so a new scene goes there only once
    the view has been still for FILM_SETTLE_S; until then the view keeps asking for frames. A view made anew takes
    over the worker instead of starting one."""
    from orrunrender.slang import viewport as V

    class Film:
        alive, busy, scenes, wants, closed = True, False, 0, 0, False

        def set_scene(self, scene):
            self.scenes += 1

        def want(self, camera):
            self.wants += 1

        def latest(self, camera):
            return None

        def stop(self):
            pass

        def close(self):
            self.closed = True

    clock = [100.0]
    film = Film()
    vp = V.SlangViewport(_scene(32), api="vulkan", warm=1, film_preview=film)
    monkeypatch.setattr(V.time, "perf_counter", lambda: clock[0])
    vp.set_film_scene(_scene(32))
    for _ in range(V.FILM_AFTER + 4):
        vp.frame()
    assert film.scenes == 2 and film.wants == 0 and vp.film_busy()
    clock[0] += V.FILM_SETTLE_S
    vp.frame()
    assert film.wants == 1 and not vp.film_busy()
    assert vp.take_film() is film and vp.film is None and vp.take_film() is None
    vp.release()
    assert not film.closed
    vp.close()
    film.alive = False
    vp = V.SlangViewport(_scene(32), api="vulkan", warm=1, film_preview=film)
    assert vp.take_film() is None
    vp.release()
    assert film.closed  # a stopped worker is not handed on


def test_a_still_draws_the_same_picture_with_the_unused_code_left_out(view_dev):
    """render_picture's program (still=True) leaves out what the scene has none of: same bits as the full one, which the
    view's tests share. (Two scenes; all were compared on 2026-12-22.)"""
    from test_slang import _still_scenes

    import orrunrender.slang as SR

    for name in ("glossy", "hair"):
        scene, _uses = _still_scenes()[name]
        full = SR.SlangRenderer(scene, device=view_dev)
        with SR.SlangRenderer(scene, "vulkan", still=True) as still:  # a device of its own, where no view made the full one
            assert len(still.still_switches()) and still.kernel is not full.kernel
            assert np.array_equal(still.render(4, seed=3), full.render(4, seed=3)), name
        assert SR.SlangRenderer(scene, device=view_dev, still=True).kernel is full.kernel  # made already: nothing more
