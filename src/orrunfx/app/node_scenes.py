# SPDX-License-Identifier: GPL-3.0-or-later
"""One small scene for each family of nodes in docs/VALUES.md: tests/render/test_node_scenes.py renders them with nothing but the
engine, and app/node_shots.py in the app's window. ``build(send, name)`` makes one; ``send(command, **arguments)``."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NodeScene:
    nodes: dict  # name: (type, settings)
    wires: tuple  # "node.output node.input"
    without: str  # the wire whose loss has to change the picture
    eye: tuple = (0.0, -6.0, 2.4)
    target: tuple = (0.0, 0.0, 0.8)
    fov: float = 34.0


def _row(*names: str) -> tuple:
    return tuple(f"{n}.geometry all.geometry" for n in names)


_ALL = {"all": ("merge_geometry", {}), "shown": ("effect_output", {})}
_SHOW = ("all.geometry shown.geometry",)


def _ball(x: float, r: float = 0.75) -> tuple:
    return ("sphere_mesh", {"radius": r, "rows": 48, "columns": 96, "center": [x, 0.0, r]})


SCENES: dict[str, NodeScene] = {
    "materials": NodeScene({
        "ball_1": _ball(-1.7), "ball_2": _ball(0.0), "ball_3": _ball(1.7),
        # marble
        "veins": ("value_noise", {"scale": 2.2, "detail": 9.0, "distortion": 1.6}),
        "marble": ("value_ramp", {"ramp": "0.42: 0.9 0.88 0.84, 0.49: 0.12 0.13 0.16, 0.53: 0.85 0.83 0.8, 1: 0.95 0.94 0.92"}),
        "stone": ("look_surface", {"roughness": 0.12, "coat": 0.5}), "ball_1_look": ("look_output", {}),
        # hammered copper with worn paint
        "dents": ("value_voronoi", {"scale": 9.0, "feature": "smooth_f1"}), "hammer": ("look_bump", {"distance": 0.06}),
        "wear": ("value_noise", {"scale": 3.0, "detail": 6.0}), "edge": ("value_ramp", {"ramp": "0.5: 0 0 0, 0.53: 1 1 1"}),
        "copper": ("look_surface", {"colour": [0.95, 0.5, 0.3], "metallic": 1.0, "roughness": 0.22}),
        "paint": ("look_surface", {"colour": [0.02, 0.22, 0.2], "roughness": 0.45}), "worn": ("look_mix", {}), "ball_2_look": ("look_output", {}),
        # drawn: the light through a ramp
        "light": ("look_light", {}), "steps": ("value_ramp", {"ramp": "0: 0.1 0.03 0.2, 0.08: 0.8 0.16 0.25, 0.5: 1 0.55 0.3", "how": "constant"}),
        "ink": ("look_lobe", {"kind": "glow"}), "ball_3_look": ("look_output", {}), **_ALL}, (
        "veins.value marble.factor", "marble.colour stone.colour", "stone.shader ball_1_look.shader", "ball_1.geometry ball_1_look.geometry",
        "dents.distance hammer.height", "hammer.normal copper.normal", "wear.value edge.factor", "edge.number worn.factor", "copper.shader worn.a",
        "paint.shader worn.b", "worn.shader ball_2_look.shader", "ball_2.geometry ball_2_look.geometry", "light.brightness steps.factor",
        "steps.colour ink.colour", "ink.shader ball_3_look.shader", "ball_3.geometry ball_3_look.geometry",
        *_row("ball_1_look", "ball_2_look", "ball_3_look"), *_SHOW), "steps.colour ink.colour"),
    "copies": NodeScene({
        "field": ("grid", {"size": [5.0, 4.0, 0.0], "rows": 26, "columns": 32}),
        "cap": ("sphere_mesh", {"radius": 0.1, "rows": 16, "columns": 32, "center": [0.0, 0.0, 0.1]}),
        "place": ("value_position", {}), "hills": ("value_noise", {"scale": 0.9}), "size": ("value_range", {"from_low": 0.3, "from_high": 0.7, "to_low": 0.25, "to_high": 1.7}),
        "copies": ("instance_on_points", {}), "about": ("look_object", {}), "tint": ("value_ramp", {"ramp": "0: 0.75 0.12 0.05, 0.5: 0.9 0.55 0.1, 1: 0.1 0.35 0.4"}),
        "skin": ("look_surface", {"roughness": 0.3}), "look": ("look_output", {}), "shown": ("effect_output", {})}, (
        "cap.geometry look.geometry", "about.random tint.factor", "tint.colour skin.colour", "skin.shader look.shader",
        "field.geometry copies.points", "look.geometry copies.things", "place.position hills.at", "hills.value size.value", "size.value copies.scale",
        "copies.geometry shown.geometry"), "size.value copies.scale", eye=(0.0, -5.2, 3.2), target=(0.0, 0.0, 0.1)),
    "looking": NodeScene({
        "sheet": ("grid", {"size": [5.0, 4.0, 0.0], "rows": 160, "columns": 200, "center": [0.0, 0.0, 0.08]}), "ball": _ball(0.0, 0.7),
        "near": ("near_surface", {}), "rings": ("value_math", {"operation": "sine"}), "often": ("value_math", {"operation": "multiply", "b": 34.0}),
        "fade": ("value_range", {"from_low": 0.0, "from_high": 1.8, "to_low": 0.06, "to_high": 0.0}), "high": ("value_math", {"operation": "multiply"}),
        "up": ("value_combine", {}), "moved": ("value_position_set", {}), "stored": ("value_store", {"name": "near", "on": "point"}),
        "read": ("value_attribute", {"name": "near"}), "tint": ("value_ramp", {"ramp": "0: 1 0.4 0.08, 0.35: 0.1 0.3 0.6, 1: 0.02 0.05 0.12"}),
        "water": ("look_surface", {"roughness": 0.15}), "look": ("look_output", {}), **_ALL}, (
        "ball.geometry near.target", "near.distance often.a", "often.value rings.a", "near.distance fade.value", "rings.value high.a", "fade.value high.b",
        "high.value up.z", "sheet.geometry stored.geometry", "near.distance stored.value", "stored.geometry moved.geometry", "up.value moved.offset",
        "moved.geometry look.geometry", "read.number tint.factor", "tint.colour water.colour", "water.shader look.shader", *_row("look", "ball"), *_SHOW),
        "up.value moved.offset", eye=(0.0, -5.2, 3.0), target=(0.0, 0.0, 0.2)),
    "volumes": NodeScene({
        "ring": ("curve_shape", {"radius": 0.85, "axis": [0.0, 1.0, 0.0], "position": [0.0, 0.0, 1.2]}), "tube": ("curve_tube", {"radius": 0.3, "sides": 24}),
        "fog": ("volume_from_shape", {"voxel": 0.04, "fade": 0.2}), "gas": ("look_gas", {}), "curls": ("value_noise", {"scale": 3.0, "detail": 6.0, "distortion": 0.6}),
        "holes": ("value_range", {"from_low": 0.4, "from_high": 0.65, "to_low": 0.0, "to_high": 40.0}), "thick": ("value_math", {"operation": "multiply"}),
        "tint": ("value_ramp", {"ramp": "0.35: 0.95 0.5 0.25, 0.65: 0.35 0.5 0.95"}), "filling": ("look_volume", {}), "look": ("look_output", {}),
        "shown": ("effect_output", {})}, (
        "ring.geometry tube.geometry", "tube.geometry fog.geometry", "fog.geometry look.geometry", "curls.value holes.value", "holes.value thick.a",
        "gas.density thick.b", "thick.value filling.density", "curls.value tint.factor", "tint.colour filling.colour", "filling.shader look.shader",
        "look.geometry shown.geometry"), "thick.value filling.density", eye=(0.0, -5.0, 1.9), target=(0.0, 0.0, 1.1)),
    "curves": NodeScene({
        "frame": ("curve_quad", {"width": 2.6, "height": 1.7}), "up": ("transform_geometry", {"rotate": [90.0, 0.0, 0.0], "translate": [0.0, 0.0, 1.1]}),
        "round": ("curve_fillet", {"radius": 0.4}), "even": ("curve_resample", {"by": "count", "count": 400}),
        "sides": ("curve_normal", {"how": "least twist"}), "along": ("curve_info", {}), "turns": ("value_math", {"operation": "multiply", "b": 12.566371}),
        "outline": ("curve_quad", {"width": 0.2, "height": 0.2}), "bar": ("curve_tube", {"radius": 1.0}),
        "gold": ("look_surface", {"colour": [1.0, 0.72, 0.3], "metallic": 1.0, "roughness": 0.2}), "look": ("look_output", {}), "shown": ("effect_output", {})}, (
        "frame.geometry up.geometry", "up.geometry round.geometry", "round.geometry even.geometry", "even.geometry sides.geometry", "along.share turns.a", "turns.value sides.tilt",
        "sides.geometry bar.geometry", "outline.geometry bar.outline", "bar.geometry look.geometry", "gold.shader look.shader", "look.geometry shown.geometry"),
        "turns.value sides.tilt", eye=(0.0, -4.6, 1.6), target=(0.0, 0.0, 1.1)),
    "scene": NodeScene({
        "field": ("grid", {"size": [4.4, 2.6, 0.0], "rows": 6, "columns": 9, "center": [0.0, 0.0, 0.5]}), "card": ("curve_quad", {"width": 0.36, "height": 0.36, "filled": True}),
        "camera": ("scene_camera", {}), "place": ("value_position", {}), "toward": ("value_vector_math", {"operation": "subtract"}),
        "face": ("value_rotation", {"from": "align", "points": "z"}), "cards": ("instance_on_points", {}),
        "about": ("look_object", {}), "heat": ("value_ramp", {"ramp": "0: 1 0.6 0.15, 0.5: 0.85 0.15 0.2, 1: 0.2 0.12 0.55"}),
        "paper": ("look_surface", {"roughness": 0.6}), "look": ("look_output", {}), "shown": ("effect_output", {})}, (
        "camera.position toward.a", "place.position toward.b", "toward.value face.axis", "about.random heat.factor",
        "heat.colour paper.colour", "card.geometry look.geometry", "paper.shader look.shader",
        "field.geometry cards.points", "look.geometry cards.things", "face.value cards.rotation", "cards.geometry shown.geometry"),
        "face.value cards.rotation", eye=(1.6, -5.0, 2.6), target=(0.0, 0.0, 0.5)),
    "text": NodeScene({
        "frame": ("value_time", {}), "number": ("text_from_number", {"whole": True, "digits": 3}), "word": ("text_text", {"text": "Orrun "}),
        "line": ("text_join", {}), "letters": ("text_shape", {"size": 0.95, "deep": 0.22, "across": "middle", "smooth": 12}),
        "up": ("transform_geometry", {"rotate": [90.0, 0.0, 0.0], "translate": [0.0, 0.0, 0.35]}),
        "grain": ("value_wave", {"scale": 1.2, "distortion": 6.0, "detail": 3.0}), "wood": ("value_ramp", {"ramp": "0: 0.2 0.08 0.03, 1: 0.6 0.32 0.14"}),
        "oiled": ("look_surface", {"roughness": 0.3, "coat": 0.3}), "look": ("look_output", {}), "shown": ("effect_output", {})}, (
        "frame.frame number.value", "word.text line.texts", "number.text line.texts", "line.text letters.text", "letters.geometry up.geometry",
        "up.geometry look.geometry", "grain.value wood.factor", "wood.colour oiled.colour", "oiled.shader look.shader", "look.geometry shown.geometry"),
        "number.text line.texts", eye=(1.2, -5.2, 1.7), target=(0.0, 0.0, 0.6)),
    "functions": NodeScene({
        "wall": ("box_mesh", {"size": [3.6, 0.1, 2.2], "center": [0.0, 0.0, 1.1]}), "place": ("value_position", {}),
        # fold space six times over: a pattern no single texture node makes
        "p": ("function_input", {"name": "p", "kind": "vector"}), "folded": ("value_vector_math", {"operation": "absolute"}),
        "shifted": ("value_vector_math", {"operation": "subtract", "b": [0.55, 0.0, 0.42]}),
        "turned": ("value_rotate_vector", {"axis": [0.0, 1.0, 0.0], "angle": 38.0}), "grown": ("value_vector_math", {"operation": "scale", "scale": 1.35}),
        "again": ("function_repeat", {"times": 6, "name": "p"}), "far": ("value_vector_math", {"operation": "length"}),
        "tint": ("value_ramp", {"ramp": "0.1: 1 0.85 0.5, 0.3: 0.9 0.25 0.1, 0.55: 0.1 0.15 0.4, 1: 0.02 0.03 0.08"}),
        "narrow": ("value_math", {"operation": "multiply", "b": 0.5}), "send": ("bundle_put", {"name": "tint"}), "get": ("bundle_take", {"name": "tint"}),
        "glaze": ("look_surface", {"roughness": 0.18}), "look": ("look_output", {}), "shown": ("effect_output", {})}, (
        "p.value folded.a", "folded.value shifted.a", "shifted.value turned.vector", "turned.value grown.a", "grown.value again.function",
        "place.position again.start", "again.value far.a", "far.value narrow.a", "narrow.value tint.factor", "tint.colour send.value", "send.bundle get.bundle",
        "get.value glaze.colour", "glaze.shader look.shader", "wall.geometry look.geometry", "look.geometry shown.geometry"),
        "again.value far.a", eye=(0.9, -5.0, 1.7), target=(0.0, 0.0, 1.05)),
}  # fmt: skip


def _laid_out(s: NodeScene) -> dict:
    """Where each node stands in the Node Editor: a column for each step on the way to the picture."""
    after: dict[str, set] = {n: set() for n in s.nodes}
    for w in s.wires:
        a, b = (x.split(".")[0] for x in w.split())
        after[a].add(b)

    def steps(n: str) -> int:
        return 1 + max(map(steps, after[n]), default=-1)

    far = {n: steps(n) for n in s.nodes}
    most, rows, out = max(far.values()), dict.fromkeys(far.values(), 0), {}
    for n, k in far.items():
        out[n] = [130.0 * (most - k), 105.0 * rows[k]]
        rows[k] += 1
    return out


def build(send, name: str) -> NodeScene:
    s = SCENES[name]
    places = _laid_out(s)
    for node, (kind, settings) in s.nodes.items():
        send("create_node", type=kind, name=node, params=settings, pos=places[node])
    for w in s.wires:
        a, b = w.split()
        (n1, out), (n2, to) = a.split("."), b.split(".")
        send("connect", source=n1, output=out, target=n2, input=to)
    return s


def cut(send, wire: str) -> None:
    """Takes one wire out."""
    a, b = wire.split()
    (n1, out), (n2, to) = a.split("."), b.split(".")
    send("disconnect", source=n1, output=out, target=n2, input=to)
