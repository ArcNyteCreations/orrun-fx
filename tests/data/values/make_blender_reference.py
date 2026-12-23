# SPDX-License-Identifier: GPL-3.0-or-later
"""Writes blender_nodes.json: what Blender 5.3.1's nodes give at fixed points. Run it with a Python that has ``bpy``
(``pip install bpy==5.3.1``, Python 3.13): ``python tests/data/values/make_blender_reference.py``. The test beside it needs
only the JSON."""

import json
from pathlib import Path

import bpy
import numpy as np

N = 48
rng = np.random.default_rng(20261223)
A = np.round(rng.uniform(-3, 3, (N, 3)), 4)
B = np.round(rng.uniform(-3, 3, (N, 3)), 4)
C = np.round(rng.uniform(0.05, 1, (N, 3)), 4)
D = np.round(rng.uniform(0, 1, (N, 3)), 4)
for a in (A, B):  # some easy to get wrong places
    a[0], a[1], a[2] = (0, 0, 0), (1, -1, 2), (-2, 0.5, -0.5)
A[3], B[3] = (2, -3, 1), (2, 2, -2)
SETS = {"a": A, "b": B, "c": C, "d": D}
CASES = []


def case(name, node, out=0, props=None, **inputs):
    CASES.append((name, node, out, props or {}, inputs))


MATH = dict(add="ADD", subtract="SUBTRACT", multiply="MULTIPLY", divide="DIVIDE", multiply_add="MULTIPLY_ADD", power="POWER",
            logarithm="LOGARITHM", square_root="SQRT", inverse_square_root="INVERSE_SQRT", absolute="ABSOLUTE", exponent="EXPONENT",
            minimum="MINIMUM", maximum="MAXIMUM", less_than="LESS_THAN", greater_than="GREATER_THAN", sign="SIGN", compare="COMPARE",
            smooth_minimum="SMOOTH_MIN", smooth_maximum="SMOOTH_MAX", round="ROUND", floor="FLOOR", ceil="CEIL", truncate="TRUNC",
            fraction="FRACT", truncated_modulo="MODULO", floored_modulo="FLOORED_MODULO", wrap="WRAP", snap="SNAP",
            ping_pong="PINGPONG", sine="SINE", cosine="COSINE", tangent="TANGENT", arcsine="ARCSINE", arccosine="ARCCOSINE",
            arctangent="ARCTANGENT", arctan2="ARCTAN2", hyperbolic_sine="SINH", hyperbolic_cosine="COSH", hyperbolic_tangent="TANH",
            to_radians="RADIANS", to_degrees="DEGREES")  # fmt: skip
for k, op in MATH.items():
    case(f"math.{k}", "ShaderNodeMath", 0, {"operation": op}, i0="a.x", i1="b.x", i2="c.x")
VMATH = {k: k.upper() for k in ("add", "subtract", "multiply", "divide", "multiply_add", "absolute", "minimum", "maximum", "floor", "ceil",
                                "fraction", "wrap", "snap", "sine", "cosine", "tangent", "power", "sign", "round", "modulo", "project",
                                "reflect", "refract", "faceforward", "distance", "length", "scale", "normalize")}  # fmt: skip
VMATH |= {"cross": "CROSS_PRODUCT", "dot": "DOT_PRODUCT"}
for k, op in VMATH.items():
    case(f"vector.{k}", "ShaderNodeVectorMath", "Value" if k in ("dot", "distance", "length") else "Vector", {"operation": op},
         i0="a", i1="b", i2="c", Scale="c.x")  # fmt: skip
for k in ("add", "subtract", "multiply", "divide", "multiply_add", "power", "absolute", "negate", "minimum", "maximum", "sign", "divide_round",
          "divide_floor", "divide_ceil", "floored_modulo", "modulo", "greatest_common_divisor", "least_common_multiple"):  # fmt: skip
    op = {"floored_modulo": "FLOORED_MODULO", "greatest_common_divisor": "GCD", "least_common_multiple": "LCM"}.get(k, k.upper())
    case(f"integer.{k}", "FunctionNodeIntegerMath", 0, {"operation": op}, i0="a.x*10", i1="b.x*4", i2="c.x*9")
for k in ("and", "or", "xor", "not", "shift", "rotate"):
    name = {"xor": "exclusive_or"}.get(k, k)
    case(f"integer.bit_{name}", "FunctionNodeBitMath", 0, {"operation": k.upper()}, i0="a.x*10",
         **({"Shift": "b.x*4"} if k in ("shift", "rotate") else {"i1": "b.x*4"}))  # fmt: skip
for k in ("ROUND", "FLOOR", "CEILING", "TRUNCATE"):
    case(f"whole.{ {'CEILING': 'ceil'}.get(k, k.lower()) }", "FunctionNodeFloatToInt", 0, {"rounding_mode": k}, i0="a.x")
BLEND = dict(mix="MIX", darken="DARKEN", multiply="MULTIPLY", burn="BURN", lighten="LIGHTEN", screen="SCREEN", dodge="DODGE", add="ADD",
             overlay="OVERLAY", soft_light="SOFT_LIGHT", linear_light="LINEAR_LIGHT", difference="DIFFERENCE", exclusion="EXCLUSION",
             subtract="SUBTRACT", divide="DIVIDE", hue="HUE", saturation="SATURATION", colour="COLOR", value="VALUE")  # fmt: skip
for k, op in BLEND.items():
    case(f"blend.{k}", "ShaderNodeMix", "Result_Color", {"data_type": "RGBA", "blend_type": op, "clamp_factor": True},
         Factor_Float="a.y", A_Color="c", B_Color="d")  # fmt: skip
for m in ("RGB", "HSV", "HSL"):
    case(f"combine.{m.lower()}", "FunctionNodeCombineColor", 0, {"mode": m}, i0="c.x", i1="c.y", i2="c.z")
    for j, ch in enumerate("xyz"):
        case(f"separate.{m.lower()}.{ch}", "FunctionNodeSeparateColor", j, {"mode": m}, i0="c")
for k in ("LINEAR", "STEPPED", "SMOOTHSTEP", "SMOOTHERSTEP"):
    n = {"SMOOTHSTEP": "smooth", "SMOOTHERSTEP": "smoother"}.get(k, k.lower())
    case(f"range.{n}", "ShaderNodeMapRange", "Result", {"interpolation_type": k, "clamp": False}, Value="a.x", From_Min=-1.0, From_Max=2.0,
         To_Min=3.0, To_Max=-1.0, Steps=5.0)  # fmt: skip
    case(f"range3.{n}", "ShaderNodeMapRange", "Vector", {"interpolation_type": k, "clamp": True, "data_type": "FLOAT_VECTOR"}, Vector="a",
         From_Min_FLOAT3="b", From_Max_FLOAT3="c", To_Min_FLOAT3="d", To_Max_FLOAT3="a", Steps_FLOAT3=(4.0, 5.0, 0.0))  # fmt: skip

# rotations and matrices
case("turn.euler", "FunctionNodeEulerToRotation", 0, i0="a")
case("turn.axis_angle", "FunctionNodeAxisAngleToRotation", 0, Axis="a", Angle="b.x")
case("turn.to_euler", "FunctionNodeRotationToEuler", 0, i0="q")
case("turn.to_axis", "FunctionNodeRotationToAxisAngle", 0, i0="q")
case("turn.to_angle", "FunctionNodeRotationToAxisAngle", 1, i0="q")
for k, ch in enumerate("wxyz"):
    case(f"turn.to_quat.{ch}", "FunctionNodeRotationToQuaternion", k, i0="q")
case("turn.from_quat", "FunctionNodeQuaternionToRotation", 0, W="c.x", X="a.x", Y="a.y", Z="a.z")
case("turn.invert", "FunctionNodeInvertRotation", 0, i0="q")
case("turn.global", "FunctionNodeRotateRotation", 0, {"rotation_space": "GLOBAL"}, i0="q", i1="r")
case("turn.local", "FunctionNodeRotateRotation", 0, {"rotation_space": "LOCAL"}, i0="q", i1="r")
case("turn.vector", "FunctionNodeRotateVector", 0, i0="b", i1="q")
for ax in "XYZ":
    for piv in ("AUTO", "X", "Y", "Z"):
        case(f"turn.align.{ax.lower()}.{piv.lower()}", "FunctionNodeAlignRotationToVector", 0, {"axis": ax, "pivot_axis": piv}, Rotation="q",
             Factor=1.0, Vector="b")  # fmt: skip
case("turn.align.part", "FunctionNodeAlignRotationToVector", 0, {"axis": "Z", "pivot_axis": "AUTO"}, Rotation="q", Factor="c.x", Vector="b")
for p, s in (("X", "Y"), ("Y", "Z"), ("Z", "X"), ("X", "Z"), ("Y", "X"), ("Z", "Y")):
    case(f"turn.axes.{p.lower()}{s.lower()}", "FunctionNodeAxesToRotation", 0, {"primary_axis": p, "secondary_axis": s}, i0="a", i1="b")
case("turn.mix", "ShaderNodeMix", "Result_Rotation", {"data_type": "ROTATION"}, Factor_Float="c.x", A_Rotation="q", B_Rotation="r")
case("matrix.point", "FunctionNodeTransformPoint", 0, i0="b", i1="M")
case("matrix.direction", "FunctionNodeTransformDirection", 0, i0="b", i1="M")
case("matrix.project", "FunctionNodeProjectPoint", 0, i0="b", i1="F")
case("matrix.determinant", "FunctionNodeMatrixDeterminant", 0, i0="F")
case("matrix.inverse_point", "FunctionNodeTransformPoint", 0, i0="b", i1="inv(M)")
case("matrix.transpose_project", "FunctionNodeProjectPoint", 0, i0="b", i1="tr(F)")
case("matrix.multiply_point", "FunctionNodeProjectPoint", 0, i0="b", i1="mul(M,F)")
case("matrix.move", "FunctionNodeSeparateTransform", 0, i0="M")
case("matrix.turn", "FunctionNodeSeparateTransform", 1, i0="M")
case("matrix.scale", "FunctionNodeSeparateTransform", 2, i0="M")
case("matrix.svd_s", "FunctionNodeMatrixSVD", 1, i0="M")

# textures
for d in "1234":
    for t in ("FBM", "MULTIFRACTAL", "HYBRID_MULTIFRACTAL", "RIDGED_MULTIFRACTAL", "HETERO_TERRAIN"):
        case(f"noise.{d}.{t.lower()}", "ShaderNodeTexNoise", 0, {"noise_dimensions": d + "D", "noise_type": t, "normalize": False},
             Vector="a", W="b.x", Scale=2.0, Detail=2.6, Roughness=0.6, Lacunarity=2.1, Offset=0.3, Gain=1.4, Distortion=0.4)  # fmt: skip
    case(f"noise.{d}.colour", "ShaderNodeTexNoise", 1, {"noise_dimensions": d + "D", "normalize": True}, Vector="a", W="b.x", Scale=1.5,
         Detail=3.0, Roughness=0.5, Lacunarity=2.0, Distortion=0.0)  # fmt: skip
    case(f"white.{d}.value", "ShaderNodeTexWhiteNoise", 0, {"noise_dimensions": d + "D"}, Vector="a", W="b.x")
    case(f"white.{d}.colour", "ShaderNodeTexWhiteNoise", 1, {"noise_dimensions": d + "D"}, Vector="a", W="b.x")
    for t in ("F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE", "N_SPHERE_RADIUS"):
        outs = {"DISTANCE_TO_EDGE": ("Distance",), "N_SPHERE_RADIUS": ("Radius",)}.get(t, ("Distance", "Color", "W" if d == "1" else "Position"))
        for o in outs:
            case(f"voronoi.{d}.{t.lower()}.{o.lower()}", "ShaderNodeTexVoronoi", o, {"voronoi_dimensions": d + "D", "feature": t,
                 "normalize": t != "N_SPHERE_RADIUS"}, Vector="a", W="b.x", Scale=1.7, Detail=1.4, Roughness=0.6, Lacunarity=2.2,
                 Smoothness=0.7, Randomness=0.9)  # fmt: skip
for m in ("MANHATTAN", "CHEBYCHEV", "MINKOWSKI"):
    case(f"voronoi.metric.{m.lower()}", "ShaderNodeTexVoronoi", "Distance", {"distance": m}, Vector="a", Scale=2.0, Exponent=0.7, Detail=0.0,
         Randomness=1.0)  # fmt: skip
for d in ("2D", "3D"):
    for o in ("Value", "Phase", "Intensity"):
        case(f"gabor.{d[0]}.{o.lower()}", "ShaderNodeTexGabor", o, {"gabor_type": d}, Vector="a", Scale=1.3, Frequency=2.0, Anisotropy=0.6,
             Orientation_2D=0.7, Orientation_3D=(0.3, 0.5, 0.8))  # fmt: skip
for o in ("Color", "Factor"):
    case(f"brick.{o.lower()}", "ShaderNodeTexBrick", o, {"offset": 0.4, "offset_frequency": 2, "squash": 0.7, "squash_frequency": 3}, Vector="a",
         Color1="c", Color2="d", Mortar=(0.1, 0.2, 0.3), Scale=2.0, Mortar_Size=0.05, Mortar_Smooth=0.4, Bias=0.1, Brick_Width=0.5,
         Row_Height=0.25)  # fmt: skip
case("checker", "ShaderNodeTexChecker", 1, Vector="a", Scale=3.0)
for t in ("LINEAR", "QUADRATIC", "EASING", "DIAGONAL", "SPHERICAL", "QUADRATIC_SPHERE", "RADIAL"):
    case(f"gradient.{t.lower()}", "ShaderNodeTexGradient", 1, {"gradient_type": t}, Vector="d")
for k in range(0, 11, 2):
    case(f"magic.{k}", "ShaderNodeTexMagic", 0, {"turbulence_depth": k}, Vector="a", Scale=1.5, Distortion=1.2)
for t, ways in (("BANDS", ("X", "Y", "Z", "DIAGONAL")), ("RINGS", ("X", "Y", "Z", "SPHERICAL"))):
    for w in ways:
        for pr in ("SIN", "SAW", "TRI"):
            case(f"wave.{t.lower()}.{w.lower()}.{pr.lower()}", "ShaderNodeTexWave", 1, {"wave_type": t, t.lower() + "_direction": w,
                 "wave_profile": pr}, Vector="a", Scale=0.7, Distortion=1.5, Detail=2.0, Detail_Scale=1.2, Detail_Roughness=0.4,
                 Phase_Offset=0.5)  # fmt: skip
for s in (2.0, 5.0, 5.4):
    for r in (0.0, 0.35, 1.0):
        for n in (False, True):
            for o in range(4):
                case(f"radial.{s}.{r}.{int(n)}.{o}", "ShaderNodeRadialTiling", o, {"normalize": n}, Vector="a", Sides=s, Roundness=r)
case("rotate.axis", "ShaderNodeVectorRotate", 0, {"rotation_type": "AXIS_ANGLE"}, Vector="a", Center="b", Axis="c", Angle="d.x")
case("rotate.euler", "ShaderNodeVectorRotate", 0, {"rotation_type": "EULER_XYZ", "invert": True}, Vector="a", Center="b", Rotation="c")
case("curve", "ShaderNodeFloatCurve", 0, {"@curve": [(0, 0), (0.3, 0.8), (0.6, 0.2), (1, 1)]}, Factor=1.0, Value="d.x")

STOPS = [(0.1, (0.9, 0.1, 0.0)), (0.4, (0.0, 0.8, 0.3)), (0.55, (0.2, 0.2, 1.0)), (0.9, (1.0, 0.9, 0.7))]
for k in ("LINEAR", "EASE", "CONSTANT", "B_SPLINE", "CARDINAL"):
    n = {"B_SPLINE": "spline"}.get(k, k.lower())
    case(f"ramp.{n}", "ShaderNodeValToRGB", 0, {"@ramp": (k, STOPS)}, i0="d.x")


class Build:
    def __init__(self):
        self.g = bpy.data.node_groups.new("ref", "GeometryNodeTree")
        self.g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        self.g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        self.geo = self.g.nodes.new("NodeGroupInput").outputs[0]
        self.made = {}

    def link(self, a, b):
        self.g.links.new(a, b)

    def new(self, idname, **props):
        n = self.g.nodes.new(idname)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def source(self, s):
        if s in self.made:
            return self.made[s]
        out = None
        if s in SETS:
            n = self.new("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
            n.inputs["Name"].default_value = "in_" + s
            out = n.outputs[0]
        elif s in ("q", "r"):
            n = self.new("FunctionNodeEulerToRotation")
            self.link(self.source("a" if s == "q" else "b"), n.inputs[0])
            out = n.outputs[0]
        elif s == "M":
            n = self.new("FunctionNodeCombineTransform")
            for k, x in enumerate(("a", "r", "c")):
                self.link(self.source(x), n.inputs[k])
            out = n.outputs[0]
        elif s == "F":  # sixteen different cells
            n = self.new("FunctionNodeCombineMatrix")
            cells = [f"{x}.{ch}" for x in "abcd" for ch in "xyz"] + ["a.x", "b.y", "c.z", "d.x"]
            for k, x in enumerate(cells):
                self.link(self.source(x), n.inputs[k])
            out = n.outputs[0]
        elif s.startswith("inv("):
            n = self.new("FunctionNodeInvertMatrix")
            self.link(self.source(s[4:-1]), n.inputs[0])
            out = n.outputs[0]
        elif s.startswith("tr("):
            n = self.new("FunctionNodeTransposeMatrix")
            self.link(self.source(s[3:-1]), n.inputs[0])
            out = n.outputs[0]
        elif s.startswith("mul("):
            n = self.new("FunctionNodeMatrixMultiply")
            for k, x in enumerate(s[4:-1].split(",")):
                self.link(self.source(x), n.inputs[k])
            out = n.outputs[0]
        elif "*" in s:
            a, b = s.split("*")
            n = self.new("ShaderNodeMath", operation="MULTIPLY")
            self.link(self.source(a), n.inputs[0])
            n.inputs[1].default_value = float(b)
            out = n.outputs[0]
        else:
            a, ch = s.split(".")
            n = self.new("ShaderNodeSeparateXYZ")
            self.link(self.source(a), n.inputs[0])
            out = n.outputs["XYZ".index(ch.upper())]
        self.made[s] = out
        return out


def pick(socks, name):
    if isinstance(name, int):
        return socks[name]
    if name[0] == "i" and name[1:].isdigit():
        return socks[int(name[1:])]
    text = name.replace("_", " ")
    hit = [s for s in socks if s.identifier in (name, text) or s.name == text]
    if hit:  # one that the node's choices hide is not read
        return next((s for s in hit if s.enabled), None)
    raise KeyError(f"{name}: there are {[(s.identifier, s.name) for s in socks]}")


def main():
    me = bpy.data.meshes.new("pts")
    me.from_pydata([tuple(p) for p in A], [], [])
    for k, a in SETS.items():
        me.attributes.new("in_" + k, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", a.astype(np.float32).ravel())
    ob = bpy.data.objects.new("pts", me)
    bpy.context.scene.collection.objects.link(ob)
    b, kinds = Build(), {}
    for name, idname, out, props, inputs in CASES:
        try:
            n = b.new(idname, **{k: v for k, v in props.items() if k[0] != "@"})
            if "@curve" in props:
                c = n.mapping.curves[0]
                pts = props["@curve"]
                while len(c.points) < len(pts):
                    c.points.new(0.5, 0.5)
                for p, xy in zip(c.points, pts):
                    p.location = xy
                n.mapping.update()
            if "@ramp" in props:
                n.color_ramp.interpolation, stops = props["@ramp"]
                while len(n.color_ramp.elements) < len(stops):
                    n.color_ramp.elements.new(0.5)
                for e, (at, c) in zip(n.color_ramp.elements, stops):
                    e.position, e.color = at, (*c, 1.0)
            for k, v in inputs.items():
                s = pick(n.inputs, k)
                if s is None:
                    continue
                if isinstance(v, str):
                    b.link(b.source(v), s)
                elif isinstance(v, tuple) and len(s.default_value) == 4:
                    s.default_value = (*v, 1.0)
                else:
                    s.default_value = v
            o = pick(n.outputs, out)
        except Exception as e:  # noqa: BLE001
            print("SKIPPED", name, e)
            continue
        kind = {"VECTOR": "FLOAT_VECTOR", "RGBA": "FLOAT_COLOR", "ROTATION": "QUATERNION", "INT": "INT", "BOOLEAN": "BOOLEAN"}.get(o.type, "FLOAT")
        st = b.new("GeometryNodeStoreNamedAttribute", data_type=kind, domain="POINT")
        st.inputs["Name"].default_value = f"o{len(kinds)}"
        b.link(b.geo, st.inputs["Geometry"])
        b.link(o, pick(st.inputs, "Value"))
        b.geo = st.outputs[0]
        kinds[name] = kind
    b.link(b.geo, b.g.nodes.new("NodeGroupOutput").inputs[0])
    ob.modifiers.new("n", "NODES").node_group = b.g
    got = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    res = {}
    for k, (name, kind) in enumerate(kinds.items()):
        at = got.attributes[f"o{k}"]
        w, field = {"FLOAT_VECTOR": (3, "vector"), "FLOAT_COLOR": (4, "color"), "QUATERNION": (4, "value")}.get(kind, (1, "value"))
        v = np.zeros(N * w, np.float32 if kind not in ("INT", "BOOLEAN") else np.int32 if kind == "INT" else bool)
        at.data.foreach_get(field, v)
        v = v.reshape(N, w).astype(float)[:, :3 if kind == "FLOAT_COLOR" else w]
        res[name] = [float(f"{x:.7g}") if np.isfinite(x) else None for x in v.ravel()]
    data = {"blender": bpy.app.version_string, "inputs": {k: a.ravel().tolist() for k, a in SETS.items()}, "results": res}
    path = Path(__file__).with_name("blender_nodes.json")
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(len(res), "results,", path.stat().st_size, "bytes")


main()
