# SPDX-License-Identifier: GPL-3.0-or-later
"""Units, axes and names every character package follows.

These match InsideOut's USD character package so either project can open the
other's files: metres, Z up, the character faces -Y, the character's left is +X,
A-pose rest. See docs/format/character-package.md for the full spec.
"""

from __future__ import annotations

FORMAT = "splatchar.package/1"  # written in saved characters: keep the old name
FORMAT_VERSION = "0.2"
READABLE_FORMAT_VERSIONS = ("0.1", "0.2")

METERS_PER_UNIT = 1.0
FRONT = (0.0, -1.0, 0.0)  # the character looks down -Y
LEFT = (1.0, 0.0, 0.0)  # the character's left hand is on +X
REST_POSE = "A-pose"  # Anny's rest pose: arms down about 45 degrees, feet on Z = 0
TIME_CODES_PER_SECOND = 24.0

# Layers of a package, weakest first. The root layer sublayers them strongest first.
LAYERS = ("geo", "rig", "anatomy", "looks")

# Prim layout under the root /<Name> (a SkelRoot)
GEO = "Geo"
BODY = "Body"
PROXY_SUFFIX = "_Proxy"
SKEL = "Skel"
ANATOMY = "Anatomy"
MUSCLES = "Muscles"
JOINTS = "Joints"  # degrees of freedom and limits, one Scope per joint
ORGANS = "Organs"  # soft volumes under the muscles, one Scope each
LIGAMENTS = "Ligaments"  # passive bands between bones (joint limits), one Scope each
FAT = "Fat"  # the field body's fat layer: default, per-owner thickness, skin blend
LOOKS = "Looks"

# Namespaces. InsideOut's attributes keep their names where we share a meaning,
# so its tools and Orrun FX read them unchanged; our additions use splatchar:.
NS = "splatchar"
IO = "insideout"

MAX_INFLUENCES = 8  # skin weights per vertex, same cap as InsideOut

SKIN_SHEET = "SkinSheet"  # /<Name>/Geo/SkinSheet: Points prim, the skin particles (v0.2)
SHEET_EDGES = "primvars:splatchar:sheet:edges"  # int2[], constant: neighbour pairs
SHEET_FAT_DEPTH = "primvars:splatchar:sheet:fatDepth"  # float, vertex: rest depth in the field, metres
SHEET_PINNED = "primvars:splatchar:sheet:pinned"  # bool, vertex

# Body model the package was built from. The file is always metres, Z up, -Y front,
# A-pose; a model with other units or axes (MHR is centimetres, Y up) is converted on load.
BODY_MODEL = "splatchar:bodyModel"
BODY_MODELS = ("mhr", "anny", "stub", "custom")
BODY_PLAN = "splatchar:bodyPlan"  # human (checked against population data) or creature
MUSCLE_SEGMENTS = "splatchar:muscleSegments"  # round cones per muscle in the field body
MUSCLE_TOLERANCE = "splatchar:muscleTolerance"  # metres; > 0: fewest cones per muscle within it (LOD)

FAT_THICKNESS = "primvars:splatchar:fatThickness"  # float per body point, metres
