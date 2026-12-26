# SPDX-License-Identifier: GPL-3.0-or-later
"""The same modelling jobs in Orrastra and in Blender's signed-distance-field grid nodes (OpenVDB), measured against
exact answers. The numbers in docs/SDF_MODELER_COMPARISON.md come from this script's JSON.

    python scripts/compare_sdf_modelers.py --bpy /path/to/a/python/with/bpy [--out result.json]

Blender runs in a Python of its own (``pip install bpy==5.3.1 numpy`` in a fresh environment). Both sides keep the
result at the same cell size and both are read trilinearly at the same points, so neither gets credit for the other's
resolution. Errors are in cells."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

H = 0.004  # the cell size, metres
SEED = 7


# -- the jobs, exactly ------------------------------------------------------------------------------------------------
def box(p, size, at=(0, 0, 0)):
    q = np.abs(p - np.asarray(at)) - 0.5 * np.asarray(size)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def ball(p, r, at):
    return np.linalg.norm(p - np.asarray(at), axis=1) - r


BLOCK = (0.3, 0.3, 0.2)
BITES = [([float(v) for v in c], 0.03) for c in np.c_[
    np.random.default_rng(SEED).uniform(-0.13, 0.13, (20, 2)), np.full(20, 0.1)]]  # fmt: skip
FILLET = 0.03
PLATE, WALL = (0.3, 0.3, 0.06), (0.3, 0.06, 0.3)


def exact(job, p):
    if job == "cut":
        return np.maximum(box(p, BLOCK), -ball(p, 0.08, (0, 0, 0.1)))
    if job == "offset":
        return box(p, BLOCK) - 5 * H
    if job == "twenty cuts":
        d = box(p, BLOCK)
        for c, r in BITES:
            d = np.maximum(d, -ball(p, r, c))
        return d
    raise KeyError(job)


def slopes(f, p):
    e = np.eye(3) * H
    n = len(p)
    v = f(np.concatenate([p + s * e[k] for s in (1, -1) for k in range(3)])).reshape(2, 3, n)
    return np.linalg.norm((v[0] - v[1]) / (2 * H), axis=0)


def questions() -> dict:
    """Where each job is asked: points exactly on the true surface, on its creases, and near it off the creases."""
    rng = np.random.default_rng(SEED)
    out = {}
    for job in ("cut", "offset", "twenty cuts"):
        p = rng.uniform(-0.19, 0.19, (400_000, 3))
        d = exact(job, p)
        p = p[np.abs(d) < 2 * H][:40_000]
        near = p[np.abs(slopes(lambda q, j=job: exact(j, q), p) - 1) < 1e-3][:15_000]
        s = p[:15_000]
        for _ in range(30):
            e = np.eye(3) * 1e-6
            g = np.stack([exact(job, s + v) - exact(job, s - v) for v in e], 1) / 2e-6
            s = s - (exact(job, s) / np.maximum((g * g).sum(1), 0.25))[:, None] * g
        out[job] = {"surface": s[np.abs(exact(job, s)) < 1e-8], "near": near}
    a = rng.uniform(0, 2 * np.pi, 4000)
    r = np.sqrt(0.08**2 - 0.0)
    out["cut"]["crease"] = np.c_[r * np.cos(a), r * np.sin(a), np.full(4000, 0.1)]  # the bowl's rim
    a = rng.uniform(np.pi, 1.5 * np.pi, 8000)
    c = 0.03 + FILLET
    out["fillet"] = {"surface": np.c_[rng.uniform(-0.1, 0.1, 8000), c + FILLET * np.cos(a), c + FILLET * np.sin(a)]}
    v = rng.normal(size=(8000, 3))
    out["smooth"] = {"surface": 0.1 * v / np.linalg.norm(v, axis=1)[:, None]}
    return out


def score(job, q, f) -> dict:
    out = {}
    for k in ("surface", "crease"):
        if k in q:
            e = np.abs(f(q[k])) / H
            out[f"{k}_p99"], out[f"{k}_max"] = round(float(np.percentile(e, 99)), 4), round(float(e.max()), 4)
    if "near" in q:
        s = slopes(f, q["near"])
        out["slope_p1"], out["slope_p99"] = (round(float(v), 4) for v in np.percentile(s, [1, 99]))
    if job == "smooth":
        out["radius_change"] = round(-float(np.mean(f(q["surface"]))) / H, 4)
    return out


# -- Orrastra -----------------------------------------------------------------------------------------------------
def ours(qs: dict) -> dict:
    from orrunfx.core.commands import Engine
    from orrunfx.unified import bricks as B

    e = Engine()

    def add(kind, inputs=(), **params):
        n = e.create_node(kind, params=params)["id"]
        for src, sock in inputs:
            e.connect(src, "field", n, sock)
        return n

    def minus(a, r, at):
        b = add("field_sphere", radius=r, center=list(at))
        return add("field_boolean", [(a, "a"), (b, "b")], mode="subtract")

    block = add("field_box", size=list(BLOCK))
    many = block
    for c, r in BITES:
        many = minus(many, r, c)
    cross = add("field_boolean", [(add("field_box", size=list(PLATE)), "a"), (add("field_box", size=list(WALL)), "b")],
                mode="union")  # fmt: skip
    nodes = {
        "cut": minus(block, 0.08, (0, 0, 0.1)),
        "offset": add("field_offset", [(block, "field")], amount=5 * H),
        "twenty cuts": many,
        "fillet": add("field_filter", [(cross, "field")], filter="fillet", radius=FILLET, cell=H),
        "smooth": add("field_filter", [(add("field_sphere", radius=0.1), "field")], filter="laplacian", steps=20, cell=H),
    }  # fmt: skip
    out = {}
    for job, n in nodes.items():
        t = time.perf_counter()
        f = e.field(n)
        st = B.build(f, H)
        took = time.perf_counter() - t
        out[job] = {**score(job, qs[job], lambda p, st=st: np.asarray(st.sample_sdf(p)[0] if isinstance(
            st.sample_sdf(p[:1]), tuple) else st.sample_sdf(p))), "seconds": round(took, 3),
            "recipe": score(job, qs[job], f.distance)}  # fmt: skip
    return out


# -- Blender --------------------------------------------------------------------------------------------------------
def blender(qs: dict) -> dict:
    import bpy  # isort: skip - it is what makes bmesh importable
    import bmesh

    bpy.ops.wm.read_factory_settings(use_empty=True)

    def mesh(name, make):
        me, bm = bpy.data.meshes.new(name), bmesh.new()
        make(bm)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        return ob

    def cube(size):
        def make(bm):
            bmesh.ops.create_cube(bm, size=1.0)
            for v in bm.verts:
                v.co = [a * b for a, b in zip(v.co, size, strict=True)]

        return make

    def sphere(r, at):  # facets lie within 0.001 cells of the true ball
        def make(bm):
            bmesh.ops.create_icosphere(bm, subdivisions=6, radius=r)
            for v in bm.verts:
                v.co = [a + b for a, b in zip(v.co, at, strict=True)]

        return make

    def grid_of(tree, ob):
        info = tree.nodes.new("GeometryNodeObjectInfo")
        info.inputs["Object"].default_value = ob
        g = tree.nodes.new("GeometryNodeMeshToSDFGrid")
        g.inputs["Voxel Size"].default_value = H
        g.inputs["Band Width"].default_value = 8  # as wide as Orrastra's bricks keep
        tree.links.new(info.outputs["Geometry"], g.inputs["Mesh"])
        return g.outputs[0]

    def run(build, p):
        """The grid ``build`` makes, read at points p: (values, seconds)."""
        tree = bpy.data.node_groups.new("job", "GeometryNodeTree")
        tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gin, gout = tree.nodes.new("NodeGroupInput"), tree.nodes.new("NodeGroupOutput")
        at = tree.nodes.new("GeometryNodeInputPosition")
        read = tree.nodes.new("GeometryNodeSampleGrid")
        store = tree.nodes.new("GeometryNodeStoreNamedAttribute")
        store.inputs["Name"].default_value = "d"
        tree.links.new(build(tree), read.inputs["Grid"])
        tree.links.new(at.outputs[0], read.inputs["Position"])
        tree.links.new(gin.outputs[0], store.inputs["Geometry"])
        tree.links.new(read.outputs[0], store.inputs["Value"])
        tree.links.new(store.outputs[0], gout.inputs[0])
        me = bpy.data.meshes.new("points")
        me.vertices.add(len(p))
        me.vertices.foreach_set("co", np.asarray(p, np.float32).ravel())
        ob = bpy.data.objects.new("points", me)
        bpy.context.scene.collection.objects.link(ob)
        ob.modifiers.new("job", "NODES").node_group = tree
        t = time.perf_counter()
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        v = np.empty(len(p), np.float32)
        ev.data.attributes["d"].data.foreach_get("value", v)
        took = time.perf_counter() - t
        bpy.data.objects.remove(ob)
        return v.astype(float), took

    def boolean(tree, a, b, op):
        n = tree.nodes.new("GeometryNodeSDFGridBoolean")
        n.operation = op
        ins = [s for s in n.inputs if s.enabled]
        tree.links.new(a, ins[0])
        tree.links.new(b, ins[1] if len(ins) > 1 else ins[0])
        return n.outputs[0]

    def one(kind, src, tree, **vals):
        n = tree.nodes.new(f"GeometryNodeSDFGrid{kind}")
        for k, v in vals.items():
            n.inputs[k].default_value = v
        tree.links.new(src, n.inputs["Grid"])
        return n.outputs[0]

    block = mesh("block", cube(BLOCK))
    bowl = mesh("bowl", sphere(0.08, (0, 0, 0.1)))
    bites = [mesh(f"bite{i}", sphere(r, c)) for i, (c, r) in enumerate(BITES)]
    plate, wall, orb = mesh("plate", cube(PLATE)), mesh("wall", cube(WALL)), mesh("orb", sphere(0.1, (0, 0, 0)))

    def many(tree):
        g = grid_of(tree, block)
        for b in bites:
            g = boolean(tree, g, grid_of(tree, b), "DIFFERENCE")
        return g

    def fillet(steps):
        return lambda t: one("Fillet", boolean(t, grid_of(t, plate), grid_of(t, wall), "UNION"), t, Iterations=steps)

    jobs = {
        "cut": lambda t: boolean(t, grid_of(t, block), grid_of(t, bowl), "DIFFERENCE"),
        "offset": lambda t: one("Offset", grid_of(t, block), t, Distance=5 * H),
        "twenty cuts": many,
        "smooth": lambda t: one("Laplacian", grid_of(t, orb), t, Iterations=20),
    }
    # its fillet has a number of steps, not a radius: the number that comes nearest to the asked radius
    tried = {n: score("fillet", qs["fillet"], lambda p, n=n: run(fillet(n), p)[0]) for n in (5, 10, 20, 40, 80, 160)}
    best = min(tried, key=lambda n: tried[n]["surface_p99"])
    jobs["fillet"] = fillet(best)
    out = {}
    for job, build in jobs.items():
        took = run(build, np.zeros((1, 3)))[1]
        out[job] = {**score(job, qs[job], lambda p, b=build: run(b, p)[0]), "seconds": round(took, 3)}
    out["fillet"]["steps"] = best
    out["version"] = bpy.app.version_string
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--bpy", help="a Python that has bpy")
    a.add_argument("--out", help="write the JSON here as well")
    a.add_argument("--blender-side", help=argparse.SUPPRESS)
    o = a.parse_args()
    if o.blender_side:
        with open(o.blender_side, "w", encoding="utf-8") as fh:
            json.dump(blender(questions()), fh)
        return
    res = {"cell": H, "orrun": ours(questions())}
    if o.bpy:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "blender.json")
            subprocess.run([o.bpy, "-I", os.path.abspath(__file__), "--blender-side", path], check=True,
                           stdout=subprocess.DEVNULL)  # fmt: skip
            with open(path, encoding="utf-8") as fh:
                res["blender"] = json.load(fh)
    text = json.dumps(res, indent=1)
    if o.out:
        with open(o.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
