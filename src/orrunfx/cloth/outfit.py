# SPDX-License-Identifier: GPL-3.0-or-later
"""Outfits from a short spec: a pattern program in the spirit of GarmentCode.

An ``Outfit`` names a body (a few measurements) and the pieces worn on it:
tops (shirt, tunic, dress, robe), skirts, capes and belts, plus rigid items
hung from the belt (pouch, sheath, canteen). ``dress`` drafts real flat
sewing patterns for each piece from the body's measurements, places the
panels around a box mannequin in layers (inner pieces first, each one clear
of the layers under it), sews them and pins or ties what needs holding.

The spec is plain data, so an agent can write it from a sentence or a
picture (see ``describe.parse_outfit`` for plain English and docs/CLOTH.md
for the schema).

Coordinates: z up, the character faces -y and stands on z = 0 at
``Body.position``. The character's left is +x. Angles around the body are in
degrees from the front: +90 is the character's left hip, -90 the right.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from dataclasses import replace as dc_replace

import numpy as np

from ..scene.scene import AnimatedBox, Attachment, Garment, Hardware, Keyframe, Panel, Scene, Seam, Strap
from . import materials as mats
from .pattern import _row_extent, ring_length, arrange, default_edge_counts, euler_from_matrix, euler_matrix, place

GAP = 0.004  # between the arms and the body, and where a limb was measured to end
INTO = 0.02  # each of the dummy's boxes reaches so far into the wider one it joins: cloth caught in a crack between two hangs there
PANTS_MAX_RES = 0.04  # metres: trousers are meshed at least this finely
LAYER_GAP = 0.018  # radial clearance between a garment's start pose and what is under it
LENGTHS = ("shoulder", "waist", "hip", "thigh", "knee", "calf", "ankle")
SLEEVES = ("none", "short", "elbow", "forearm", "long")
NECKLINES = ("round", "v", "boat")
FITS = ("fitted", "regular", "loose")
# how much further round than the body (and what is worn under it) each kind of cut is [m], as tailors' tables give it
EASE = {
    "chest": {"fitted": 0.05, "regular": 0.12, "loose": 0.20},
    "waist": {"fitted": 0.05, "regular": 0.12, "loose": 0.26},
    "hips": {"fitted": 0.05, "regular": 0.09, "loose": 0.20},
    "armhole": {"fitted": 0.035, "regular": 0.065, "loose": 0.10},
    "underarm": {"fitted": 0.015, "regular": 0.025, "loose": 0.04},  # (how far below the armpit the armhole's lowest point is)
    "sleeve": {"fitted": 0.05, "regular": 0.07, "loose": 0.12},
    "wrist": {"fitted": 0.035, "regular": 0.075, "loose": 0.10},
    "leg": {"fitted": 0.04, "regular": 0.09, "loose": 0.18},
}
ITEM_KINDS = ("pouch", "sheath", "canteen")
GARMENT_KINDS = ("top", "skirt", "pants", "cape", "belt", "scarf")
COLLARS = ("none", "stand", "shirt")
OPENINGS = ("none", "front")
CLOSURES = ("none", "buttons", "zipper", "clasp")
CUFFS = ("none", "band", "turned")
PLEATS = ("none", "knife", "box")
HEMS = ("straight", "ragged")
MOST_TOPS = 4
RISES = {"low": 0.03, "mid": 0.06, "high": 0.10}  # waistband height above the hips
DEFAULT_LENGTH = {"pants": "ankle"}  # everything else defaults to hip length
DEFAULT_RISE = {"skirt": "low", "pants": "mid"}


class OutfitError(ValueError):
    pass


# -- spec ---------------------------------------------------------------------------------
@dataclass
class Body:
    """Measurements in metres (circumferences for chest, waist and hips)."""

    height: float = 1.75
    chest: float = 0.96
    waist: float = 0.80
    hips: float = 0.98
    arm_angle: float = 45.0  # A-pose: degrees below horizontal
    position: tuple[float, float] = (0.0, 0.0)


@dataclass
class Item:
    """A rigid piece hung from the belt."""

    kind: str  # pouch, sheath (knife, tool, dagger) or canteen (flask, bottle)
    material: str | None = None  # rigid material; default per kind
    side: str = "auto"  # left, right, front, back or auto


@dataclass
class Piece:
    """One garment. Fields that do not apply to a kind are ignored."""

    kind: str  # top, skirt, pants, cape, belt or scarf
    material: str | None = None  # sheet material; default per kind
    length: str | None = None  # one of LENGTHS (tops, skirts, trousers, capes); default per kind
    sleeves: str = "long"  # tops
    neckline: str = "round"  # tops
    fit: str = "regular"  # tops, skirts and trousers: ease around the body
    flare: float | None = None  # extra hem width per side per metre of length; default per kind and length
    buckle: str | None = "brass"  # belts: rigid material of the buckle, or None
    items: list[Item] = field(default_factory=list)  # belts
    sleeve_fit: str | None = None  # tops: ease in the sleeves (fitted, regular, loose); default the top's fit
    collar: str = "none"  # tops: none or stand
    hood: bool = False  # tops: a two-piece hood sewn into the neckline
    rise: str | None = None  # skirts and trousers: where the waistband sits (low, mid, high); default per kind
    name: str | None = None  # what its garment is called after the outfit (shirt, coat); default the kind
    layer: int | None = None  # tops: which goes over which (0 next to the skin); default the order given
    opening: str = "none"  # tops: none, or front (a coat)
    closure: str = "none"  # of an open front: none, buttons, zipper or clasp
    closed_to: str = "waist"  # how far down buttons or a zipper go: waist or hem
    buttons: int | None = None  # how many; default one every 8.5 cm
    button_style: str | None = None  # one of list_fastener_styles' buttons
    sides: str = "sewn"  # tops: sewn, or open (a tabard)
    cuffs: str = "none"  # tops with sleeves: none, band (gathered in) or turned (folded back)
    pockets: int = 0  # tops: patch pockets, 0 to 4
    pleats: str = "none"  # skirts: none, knife or box
    pleat_count: int | None = None  # on each of the front and the back; default by the waist
    quilt: float = 0.0  # tops: width of the quilting's channels [m] (a gambeson); 0 = none
    binding: str | None = None  # sheet material that binds the open edges
    interfacing: float | None = None  # how wide its closed front is stiffened from inside [m]; default 8 cm, 0 = none
    hem: str = "straight"  # tops, skirts and capes: straight, or ragged (torn into tatters)
    around: bool = False  # capes: all round the shoulders and closed at the neck (a cloak), not pinned to the back
    swept: bool = False  # capes: thrown back, so that it hangs behind the arms and leaves the front free
    colour: tuple[float, float, float] | None = None  # sRGB, 0 to 1; default the material's own

    def __post_init__(self) -> None:
        if self.length is None:
            self.length = DEFAULT_LENGTH.get(self.kind, "hip")
        if self.rise is None:
            self.rise = DEFAULT_RISE.get(self.kind, "mid")


@dataclass
class Outfit:
    name: str = "character"
    body: Body = field(default_factory=Body)
    pieces: list[Piece] = field(default_factory=list)
    resolution: float = 0.03
    motion: str = "still"  # still or sway
    # a mesh body in the scene (import_character) to dress instead of the box mannequin: the body is then
    # measured from it, garments are placed around it, and only hidden anchors stand inside it
    character: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Outfit:
        d = dict(d)
        _only(d, cls, "outfit")
        body = d.pop("body", None) or {}
        if isinstance(body, dict):
            _only(body, Body, "body")
            body = Body(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in body.items()})
        pieces = []
        for p in d.pop("pieces", []) or []:
            if isinstance(p, Piece):
                pieces.append(p)
                continue
            p = dict(p)
            _only(p, Piece, "piece")
            items = []
            for it in p.pop("items", []) or []:
                if isinstance(it, dict):
                    _only(it, Item, "item")
                    it = Item(**it)
                items.append(it)
            pieces.append(Piece(**p, items=items))
        out = cls(body=body, pieces=pieces, **d)
        validate(out)
        return out


def button_styles() -> list[str]:
    from .stitching import FASTENER_STYLES

    return [s.name for s in FASTENER_STYLES.values() if s.kind == "button" or s.name.endswith("clasp")]


def outfit_schema() -> dict:
    """JSON Schema of an outfit spec, for an agent (or a vision model reading a picture) to fill in."""
    sheets, rigids = sorted(mats.SHEETS), sorted(mats.RIGIDS)
    piece = {
        "type": "object",
        "required": ["kind"],
        "additionalProperties": False,
        "properties": {
            "kind": {"enum": list(GARMENT_KINDS)},
            "material": {"enum": [*sheets, None], "description": "sheet material; default per kind"},
            "length": {"enum": list(LENGTHS), "description": "hem level; shoulder: capes that go around (a coif); trousers: thigh (shorts) to ankle"},
            "sleeves": {"enum": list(SLEEVES), "description": "tops"},
            "neckline": {"enum": list(NECKLINES), "description": "tops"},
            "fit": {"enum": list(FITS), "description": "ease around the body: tops, skirts, trousers"},
            "sleeve_fit": {"enum": [*FITS, None], "description": "tops; default the top's fit"},
            "collar": {"enum": list(COLLARS), "description": "tops; not with a hood; shirt folds over"},
            "name": {"type": ["string", "null"], "pattern": "^[a-z][a-z0-9_]*$", "description": "shirt, gambeson, coat ...; needed when there are several tops"},
            "layer": {"type": ["integer", "null"], "minimum": 0, "maximum": 9, "description": "tops: higher goes over lower; default the order given"},
            "opening": {"enum": list(OPENINGS), "description": "tops: front = opens down the front, as a coat"},
            "closure": {"enum": list(CLOSURES), "description": "what holds an open front"},
            "closed_to": {"enum": ["waist", "hem"], "description": "how far down buttons or a zipper go"},
            "buttons": {"type": ["integer", "null"], "minimum": 2, "maximum": 40},
            "button_style": {"enum": [*button_styles(), None], "description": "buttons, or the clasp of a cloak"},
            "sides": {"enum": ["sewn", "open"], "description": "tops: open = a tabard, hanging from the shoulders"},
            "cuffs": {"enum": list(CUFFS), "description": "tops: band = gathered in, turned = folded back"},
            "pockets": {"type": "integer", "minimum": 0, "maximum": 4, "description": "tops: patch pockets"},
            "pleats": {"enum": list(PLEATS), "description": "skirts"},
            "pleat_count": {"type": ["integer", "null"], "minimum": 2, "maximum": 30, "description": "on the front, and again on the back"},
            "quilt": {"type": "number", "minimum": 0.0, "maximum": 0.1, "description": "tops: width of the quilted channels in metres (a gambeson about 0.035)"},
            "binding": {"enum": [*sheets, None], "description": "material that binds the open edges"},
            "interfacing": {"type": ["number", "null"], "minimum": 0.0, "maximum": 0.3,
                            "description": "width in metres stiffened along a front that closes, so that it lies flat; default 0.08, 0 = none"},
            "hem": {"enum": list(HEMS), "description": "tops, skirts and capes: ragged = torn into tatters"},
            "around": {"type": "boolean", "description": "capes: a cloak all round the shoulders, clasped at the neck"},
            "swept": {"type": "boolean", "description": "capes: thrown back behind the arms, leaving the front free"},
            "colour": {"type": ["array", "null"], "items": {"type": "number", "minimum": 0.0, "maximum": 1.0}, "minItems": 3, "maxItems": 3,
                       "description": "red, green, blue, 0 to 1 (sRGB); default the material's own"},
            "hood": {"type": "boolean", "description": "tops and capes that go around; not with a collar"},
            "rise": {"enum": [*RISES, None], "description": "skirts and trousers: where the waistband sits"},
            "flare": {"type": ["number", "null"], "minimum": 0.0, "maximum": 0.6,
                      "description": "extra hem width per side per metre of length"},
            "buckle": {"enum": [*rigids, None], "description": "belts: buckle material, or none"},
            "items": {"type": "array", "maxItems": 5, "description": "belts: what hangs from it", "items": {
                "type": "object", "required": ["kind"], "additionalProperties": False, "properties": {
                    "kind": {"enum": list(ITEM_KINDS)}, "material": {"enum": [*rigids, None]},
                    "side": {"enum": ["auto", "left", "right", "front", "back"]}}}},
        },
    }  # fmt: skip
    body = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "height": {"type": "number", "minimum": 1.2, "maximum": 2.3},
            **{k: {"type": "number", "minimum": 0.5, "maximum": 1.6, "description": "circumference, m"}
               for k in ("chest", "waist", "hips")},
            "arm_angle": {"type": "number", "minimum": 10, "maximum": 80, "description": "degrees below horizontal"},
            "position": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        },
    }  # fmt: skip
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Orrastra outfit",
        "description": "One of each garment kind at most, but up to four tops, each with its own name; trousers and a skirt not together.",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "pattern": "^[A-Za-z0-9_]+$"},
            "body": body,
            "pieces": {"type": "array", "items": piece},
            "resolution": {"type": "number", "minimum": 0.015, "maximum": 0.08},
            "motion": {"enum": ["still", "sway"]},
            "character": {"type": ["string", "null"], "description": "a mesh body from import_character to dress"},
        },
    }


def _only(d: dict, cls, what: str) -> None:
    allowed = {f.name for f in fields(cls)}
    extra = sorted(set(d) - allowed)
    if extra:
        raise OutfitError(f"{what}: unknown field(s) {extra}; allowed: {sorted(allowed)}")


DEFAULT_SHEET = {"top": "linen", "skirt": "wool", "pants": "cotton", "cape": "wool", "belt": "leather", "scarf": "wool"}
DEFAULT_RIGID = {"pouch": "leather", "sheath": "leather", "canteen": "aluminium"}


def _construction(p: Piece) -> None:
    """Refuse construction settings that name nothing, or that this kind of piece doesn't have."""
    what = p.name or p.kind
    if p.name is not None and not (p.name.replace("_", "").isalnum() and p.name.islower()):
        raise OutfitError(f"piece name {p.name!r}: small letters, digits and underscores")
    for k, v, known in (("opening", p.opening, OPENINGS), ("closure", p.closure, CLOSURES), ("closed_to", p.closed_to, ("waist", "hem")),
                        ("sides", p.sides, ("sewn", "open")), ("cuffs", p.cuffs, CUFFS), ("pleats", p.pleats, PLEATS), ("hem", p.hem, HEMS)):  # fmt: skip
        if v not in known:
            raise OutfitError(f"{what}: {k} must be one of {list(known)}")
    if p.kind != "top" and (p.opening != "none" or p.closure != "none" or p.sides != "sewn" or p.cuffs != "none" or p.pockets or p.quilt):
        raise OutfitError(f"{what}: openings, closures, open sides, cuffs, pockets and quilting are for tops")
    if p.kind != "skirt" and p.pleats != "none":
        raise OutfitError(f"{what}: pleats are for skirts")
    if p.pleats != "none" and p.flare:
        raise OutfitError(f"{what}: a pleated skirt widens by its pleats opening; leave flare out")
    if p.hem == "ragged" and (p.kind not in ("top", "skirt", "cape") or p.pleats != "none"):
        raise OutfitError(f"{what}: a ragged hem is for tops, plain skirts and capes")
    if p.around and p.kind != "cape":
        raise OutfitError(f"{what}: only a cape goes around")
    if p.swept and (p.kind != "cape" or p.hood):
        raise OutfitError(f"{what}: only a cape without a hood is thrown back")
    if p.colour is not None:
        if not (isinstance(p.colour, (list, tuple)) and len(p.colour) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1 for v in p.colour)):
            raise OutfitError(f"{what}: colour is [red, green, blue], each from 0 to 1")
        p.colour = (float(p.colour[0]), float(p.colour[1]), float(p.colour[2]))
    if p.kind == "belt" and (p.name or p.binding):
        raise OutfitError(f"{what}: a belt takes no name and no binding")
    if p.closure != "none" and p.opening == "none":
        raise OutfitError(f"{what}: a {p.closure} closure needs opening 'front'")
    if p.sides == "open" and (p.sleeves != "none" or p.opening != "none"):
        raise OutfitError(f"{what}: with open sides it has no sleeves and no front opening")
    if p.cuffs != "none" and p.sleeves not in ("elbow", "forearm", "long"):
        raise OutfitError(f"{what}: cuffs need elbow or long sleeves")
    for k, n, lo, hi in (("buttons", p.buttons, 2, 40), ("pockets", p.pockets, 0, 4), ("pleat_count", p.pleat_count, 2, 30), ("layer", p.layer, 0, 9)):
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or not lo <= n <= hi):
            raise OutfitError(f"{what}: {k} is a whole number from {lo} to {hi}")
    if not (p.quilt == 0 or 0.015 <= p.quilt <= 0.1):
        raise OutfitError(f"{what}: quilting channels are 0.015 to 0.1 m wide (0 = none)")
    if p.interfacing is not None and not 0 <= p.interfacing <= 0.3:
        raise OutfitError(f"{what}: interfacing is 0 to 0.3 m wide (0 = none)")
    if p.binding is not None and (p.binding not in mats.SHEETS or mats.SHEETS[p.binding].lock):
        raise OutfitError(f"{what}: unknown binding material {p.binding!r}; choose from {sorted(mats.SHEETS)}")
    if p.button_style is not None and p.button_style not in button_styles():
        raise OutfitError(f"{what}: unknown button style {p.button_style!r}; choose from {button_styles()}")


def validate(o: Outfit) -> None:
    if not o.name or not o.name.replace("_", "").isalnum():
        raise OutfitError("outfit name must be letters, digits and underscores")
    b = o.body
    if not 1.2 <= b.height <= 2.3:
        raise OutfitError("body height must be between 1.2 and 2.3 m")
    for k in ("chest", "waist", "hips"):
        if not 0.5 <= getattr(b, k) <= 1.6:
            raise OutfitError(f"body {k} must be a circumference between 0.5 and 1.6 m")
    if not 10.0 <= b.arm_angle <= 80.0:
        raise OutfitError("arm_angle must be between 10 and 80 degrees below horizontal")
    if not 0.015 <= o.resolution <= 0.08:
        raise OutfitError("resolution must be between 0.015 and 0.08 m")
    if o.motion not in ("still", "sway"):
        raise OutfitError("motion must be 'still' or 'sway'")
    kinds = [p.kind for p in o.pieces]
    for p in o.pieces:
        if p.kind not in GARMENT_KINDS:
            raise OutfitError(f"unknown piece kind {p.kind!r}; choose from {list(GARMENT_KINDS)}")
        if p.length not in LENGTHS:
            raise OutfitError(f"{p.kind}: length must be one of {list(LENGTHS)}")
        if p.sleeves not in SLEEVES:
            raise OutfitError(f"{p.kind}: sleeves must be one of {list(SLEEVES)}")
        if p.neckline not in NECKLINES:
            raise OutfitError(f"{p.kind}: neckline must be one of {list(NECKLINES)}")
        if p.fit not in FITS:
            raise OutfitError(f"{p.kind}: fit must be one of {list(FITS)}")
        if p.sleeve_fit is not None and p.sleeve_fit not in FITS:
            raise OutfitError(f"{p.kind}: sleeve_fit must be one of {list(FITS)}")
        if p.collar not in COLLARS:
            raise OutfitError(f"{p.kind}: collar must be one of {list(COLLARS)}")
        if p.rise not in RISES:
            raise OutfitError(f"{p.kind}: rise must be one of {list(RISES)}")
        if p.kind == "top" and p.hood and p.collar != "none":
            raise OutfitError("top: a hood and a collar together are not supported; pick one")
        if p.kind != "top" and (p.hood and not (p.kind == "cape" and p.around) or p.collar != "none"):
            raise OutfitError(f"{p.kind}: hoods and collars go on tops, and a hood on a cloak that goes around")
        _construction(p)
        if p.length == "shoulder" and not (p.kind == "cape" and p.around):
            raise OutfitError(f"{p.kind}: shoulder length is for a coif or a cape that goes around")
        if p.flare is not None and not 0.0 <= p.flare <= 0.6:
            raise OutfitError(f"{p.kind}: flare must be between 0 and 0.6")
        m = p.material or DEFAULT_SHEET[p.kind]
        if m not in mats.SHEETS:
            raise OutfitError(f"{p.kind}: unknown sheet material {m!r}; choose from {sorted(mats.SHEETS)}")
        if mats.SHEETS[m].lock and (p.kind == "belt" or p.quilt or p.pleats != "none"):
            raise OutfitError(f"{p.kind}: mail can't be a belt, quilted or pleated")
        if p.kind == "belt" and p.buckle is not None and p.buckle not in mats.RIGIDS:
            raise OutfitError(f"belt buckle: unknown rigid material {p.buckle!r}; choose from {sorted(mats.RIGIDS)}")
        if p.items and p.kind != "belt":
            raise OutfitError("items hang from a belt: put them in the belt's items")
        for it in p.items:
            if it.kind not in ITEM_KINDS:
                raise OutfitError(f"unknown item {it.kind!r}; choose from {list(ITEM_KINDS)}")
            if it.side not in ("auto", "left", "right", "front", "back"):
                raise OutfitError("item side must be auto, left, right, front or back")
            im = it.material or DEFAULT_RIGID[it.kind]
            if im not in mats.RIGIDS:
                raise OutfitError(f"{it.kind}: unknown rigid material {im!r}; choose from {sorted(mats.RIGIDS)}")
    for k in GARMENT_KINDS:
        if k == "cape" and kinds.count(k) == 2 and all(p.around for p in o.pieces if p.kind == "cape"):
            continue  # a coif under a cloak
        if kinds.count(k) > (MOST_TOPS if k == "top" else 1):
            raise OutfitError(f"at most {MOST_TOPS} tops in one outfit" if k == "top" else f"one {k} per outfit")
    if "scarf" in kinds and any(p.hood for p in o.pieces):
        raise OutfitError("a scarf and a hood both go round the neck; pick one")
    called = [p.name or p.kind for p in o.pieces]
    if len(set(called)) != len(called):
        raise OutfitError("two pieces have the same name: give each top its own (shirt, gambeson, coat)")
    if "pants" in kinds and "skirt" in kinds:
        raise OutfitError("trousers and a skirt together are not supported yet")
    for p in o.pieces:
        if p.kind == "pants" and p.length in ("waist", "hip"):
            raise OutfitError("trousers: length must be thigh (shorts), knee, calf or ankle")
    if sum(len(p.items) for p in o.pieces) > 5:
        raise OutfitError("at most 5 items on a belt")


# -- mannequin ------------------------------------------------------------------------------
@dataclass
class Frame:
    """Key levels and sizes of the box mannequin, all in world metres."""

    cx: float
    cy: float
    z_shoulder: float
    z_waist: float
    z_crotch: float
    z_knee: float
    z_ankle: float
    torso: tuple[float, float]  # half width, half depth (chest)
    waist: tuple[float, float]
    pelvis: tuple[float, float]
    z_chest: float  # bottom of the chest box, top of the waist box
    z_hip: float  # top of the pelvis box: a belt rests on this ledge
    arm_r: float  # half thickness of the upper arm
    joints: dict[str, np.ndarray]  # "l"/"r": shoulder joint
    arm_dir: dict[str, np.ndarray]  # "l"/"r": unit vector from shoulder to wrist
    arm_len: float
    leg: tuple[float, float, float]  # thigh centre |x| from the body axis, half width, half depth
    parts: list[tuple[str, tuple, tuple, tuple]]  # (part, centre, half_extents, euler degrees)
    skin: np.ndarray | None = field(default=None, kw_only=True)  # a real body's points

    def hem_z(self, length: str) -> float:
        return {
            "shoulder": self.z_shoulder - 0.35 * (self.z_shoulder - self.z_waist),
            "waist": self.z_waist - 0.02,
            "hip": self.z_crotch + 0.02,
            "thigh": 0.5 * (self.z_crotch + self.z_knee),
            "knee": self.z_knee,
            "calf": 0.5 * (self.z_knee + self.z_ankle),
            "ankle": self.z_ankle + 0.03,
        }[length]

    # trouser rows go from lying under the body (the crotch extension) to around the hips between these
    # heights about the crotch: quickly on the box mannequin, whose pelvis box ends at the crotch; more
    # gently on a real body (a quick turn folds the extension over itself)
    crotch_blends = ((-0.005, 0.002),)

    def waist_quarter(self, o: float, sx: float, sy: float, z: float) -> np.ndarray:
        """A quarter of the waist's outline at height z, pushed out by o, about the body axis: from the
        centre line (front or back, ``sy``) round to the side (``sx``)."""
        return _waist_quarter(*self.waist, o, sx, sy)

    def girth(self, z: float) -> float | None:
        """How far round the body is at height ``z``, arms left out (None: a box mannequin)."""
        return None

    def leg_girth(self, z: float) -> float | None:
        """How far round one leg is at height ``z`` (None: a box mannequin)."""
        return None

    def box_z(self, part: str) -> float:
        """How high the middle of a part's box is."""
        return next(float(c[2]) for name, c, _, _ in self.parts if name == part)

    def round_at(self, z: float) -> float:
        """What a tape round the waist or the hips reads at height ``z``, on a box mannequin too."""
        a, b = self.waist if z >= self.z_hip else self.pelvis
        return self.girth(z) or 4.0 * (a + b)

    def arm_path(self, side: str) -> np.ndarray | None:
        """The arm's centre line from the shoulder joint, as rows of (distance along it, x, y, z, reach
        from it), where the arm is not simply straight along ``arm_dir`` (None: it is)."""
        return None

    def shoulder_top(self, x: float) -> float | None:
        """How high the shoulder is this far out from the body axis (None: a box mannequin's are square)."""
        return None

    def over_shoulder(self, x: float) -> float | None:
        """How far it is from the shoulder's top, this far out from the body axis, down to the waist along the body (None: a box mannequin)."""
        return None

    def neck_base(self) -> float | None:
        """Half the neck's width where it meets the shoulders (None: a box mannequin's neck is a thin post)."""
        return None

    def arm_reach(self, side: str, t0: float, t1: float) -> float:
        """How far the arm reaches from its line (joint along arm_dir) between t0 and t1 along it."""
        return self.arm_r * math.sqrt(2.0)  # the box arm's corners

    def leg_at(self, z: float) -> tuple[float, float, float, float]:
        """The left thigh's box at height z: centre |x| from the body axis, centre y, half width, half depth."""
        return self.leg[0], self.cy, self.leg[1], self.leg[2]

    @property
    def z_seat(self) -> float:
        """Where the hips are widest, about: from there down a flared hem widens."""
        return 0.6 * self.z_crotch + 0.4 * self.z_hip

    def body_radius(self, z: np.ndarray) -> np.ndarray:
        """Largest distance from the body axis of the torso, pelvis, neck and legs at each height (arms excluded, but for where they join)."""
        z = np.asarray(z, float)
        r = np.full(z.shape, 0.0)
        r = np.where((z >= self.z_chest) & (z <= self.z_shoulder + 0.01), np.hypot(*self.torso), r)
        r = np.where((z >= self.z_hip) & (z < self.z_chest), np.hypot(*self.waist), r)
        r = np.where((z >= self.z_crotch) & (z < self.z_hip), np.hypot(*self.pelvis), r)
        r = np.where(z > self.z_shoulder + 0.01, 0.075, r)
        leg = np.hypot(self.leg[0] + self.leg[1], self.leg[2])
        return np.where(z < self.z_crotch, leg, r)

    def trunk_radius(self, z: np.ndarray) -> np.ndarray:
        """The same without the arms where they join: what a front and a back, which pass before and behind the arms, start clear of."""
        return self.body_radius(z)


def frame(b: Body) -> Frame:
    H = b.height
    cx, cy = b.position
    zs, zw, zc, zk, za = 0.818 * H, 0.62 * H, 0.47 * H, 0.285 * H, 0.04 * H
    # a box whose perimeter is the circumference, 1.6 times as wide as deep
    torso = (b.chest * 0.1538, b.chest * 0.0962)
    waist = (b.waist * 0.1538, b.waist * 0.0962)
    pelvis = (b.hips * 0.1538, b.hips * 0.0962)
    zch, zh = 0.70 * H, zw - 0.03  # the waist box runs from the hip ledge to the chest
    ar = 0.026 * H  # upper arm half thickness (0.045 at 1.75 m)
    fr = 0.92 * ar  # the arm's boxes, of one thickness: a sleeve drawn up over the elbow hooks on a step there
    phi = math.radians(b.arm_angle)
    parts = [
        ("torso", (cx, cy, 0.5 * (zch - INTO + zs)), (torso[0], torso[1], 0.5 * (zs - zch + INTO)), (0.0, 0.0, 0.0)),
        ("waist", (cx, cy, 0.5 * (zh - INTO + zch)), (waist[0], waist[1], 0.5 * (zch - zh + INTO)), (0.0, 0.0, 0.0)),
        ("pelvis", (cx, cy, 0.5 * (zc + zh)), (pelvis[0], pelvis[1], 0.5 * (zh - zc)), (0.0, 0.0, 0.0)),
    ]
    neck_top = 0.87 * H
    parts.append(("neck", (cx, cy, 0.5 * (zs - INTO + neck_top)), (0.029 * H, 0.029 * H, 0.5 * (neck_top - zs + INTO)), (0, 0, 0)))
    parts.append(("head", (cx, cy + 0.01, 0.5 * (neck_top - INTO + H)), (0.043 * H, 0.054 * H, 0.5 * (H - neck_top + INTO)), (0, 0, 0)))
    joints, dirs = {}, {}
    upper, fore = 0.186 * H, 0.146 * H + 0.04 * H
    for side, sx in (("l", 1.0), ("r", -1.0)):
        j = np.array([cx + sx * (torso[0] + ar + GAP), cy, zs - ar - GAP])
        d = np.array([sx * math.cos(phi), 0.0, -math.sin(phi)])
        joints[side], dirs[side] = j, d
        rot = (0.0, math.degrees(phi), 0.0) if sx > 0 else (0.0, -math.degrees(phi), 0.0)
        parts.append((f"upper_arm_{side}", tuple(j + d * upper / 2), (upper / 2, fr, fr), rot))
        parts.append((f"forearm_{side}", tuple(j + d * (upper + GAP + (fore - INTO) / 2)), ((fore + INTO) / 2, fr, fr), rot))
    # legs stand a little apart (a 6 cm gap between the thighs), so trouser legs can close around each one
    leg_a, leg_b = 0.037 * H, 0.04 * H
    leg_x = leg_a + 0.03
    for side, sx in (("l", 1.0), ("r", -1.0)):
        x = cx + sx * leg_x
        parts.append((f"thigh_{side}", (x, cy, 0.5 * (zk + GAP + zc + INTO)), (leg_a, leg_b, 0.5 * (zc - zk - GAP + INTO)), (0, 0, 0)))
        parts.append((f"shin_{side}", (x, cy, 0.5 * (za + zk + INTO)), (0.8 * leg_a, 0.8 * leg_b, 0.5 * (zk + INTO - za)), (0, 0, 0)))
    return Frame(cx, cy, zs, zw, zc, zk, za, torso, waist, pelvis, zch, zh, ar, joints, dirs, upper + GAP + fore,
                 (leg_x, leg_a, leg_b), parts)  # fmt: skip


def _rz(deg: float) -> np.ndarray:
    return euler_matrix((0.0, 0.0, deg))


def motion_keys(kind: str) -> list[tuple[float, tuple[float, float, float], float]]:
    """Root motion as (time, offset, yaw degrees). 'sway' waits for sewing, then steps aside, turns and settles."""
    if kind == "still":
        return [(0.0, (0.0, 0.0, 0.0), 0.0)]
    return [(0.0, (0, 0, 0), 0.0), (1.0, (0, 0, 0), 0.0), (1.6, (0.2, 0.0, 0.0), 12.0), (2.3, (-0.08, 0.0, 0.0), -8.0),
            (2.8, (0, 0, 0), 0.0)]  # fmt: skip


def mannequin(o: Outfit, f: Frame | None = None) -> tuple[Frame, list[AnimatedBox]]:
    """The mannequin's boxes. ``f`` is a frame read off a real body (cloth/fit.mesh_frame): then the boxes
    are anchors inside that body, and parts it lays out only (its head) are not built."""
    f = f or frame(o.body)
    root = np.array([f.cx, f.cy, 0.0])
    boxes = []
    for part, c, he, rot in f.parts:
        if part in getattr(f, "layout_only", ()):
            continue
        keys = []
        for t, off, yaw in motion_keys(o.motion):
            rz = _rz(yaw)
            p = root + np.asarray(off) + rz @ (np.asarray(c) - root)
            keys.append(Keyframe(t, tuple(float(x) for x in p), euler_from_matrix(rz @ euler_matrix(rot))))
        boxes.append(AnimatedBox(f"{o.name}_{part}", tuple(float(x) for x in he), keys))
    return f, boxes


# -- layering -------------------------------------------------------------------------------
class Profile:
    """How far out each layer reaches at each height: the body first, then each garment placed."""

    def __init__(self, f: Frame):
        self.z = np.linspace(0.0, f.z_shoulder + 0.25, 600)
        self.r = f.body_radius(self.z)
        self.trunk = f.trunk_radius(self.z)
        self.one_by_one = getattr(f, "wearer", None) is not None  # a person's clothes go on one after the other

    def need(self, z_of_v, r_of_v, v: np.ndarray, trunk: bool = False) -> float:
        """Smallest scale on ``r_of_v`` that clears this profile (with LAYER_GAP) over the heights of v. ``trunk``: but for the arms."""
        z, r = z_of_v(v), r_of_v(v)
        inner = np.interp(z, self.z, self.trunk if trunk else self.r)
        return float(np.max((inner + LAYER_GAP) / np.maximum(r, 1e-9)))

    def add(self, z_of_v, r_of_v, v: np.ndarray, sewn: np.ndarray | None = None) -> None:
        """``sewn``: how far round the piece is at each ``v`` once it is sewn. What goes over it on a person starts clear of that, not of
        the wide ring the piece itself started in: from there mail and narrow coats stand open at the sides, and what is under them hangs out."""
        z, r = z_of_v(v), r_of_v(v)
        order = np.argsort(z)
        span = (self.z >= z[order[0]]) & (self.z <= z[order[-1]])
        for name in ("r", "trunk"):
            was, out = getattr(self, name), r
            if sewn is not None and self.one_by_one:
                out = np.minimum(r, np.maximum(np.interp(z, self.z, was) + 0.01, 1.15 * sewn / (2 * math.pi)))
            setattr(self, name, np.where(span, np.maximum(was, np.interp(self.z, z[order], out[order])), was))


def _frame_matrix(x, y, z) -> tuple[float, float, float]:
    return euler_from_matrix(np.column_stack([x, y, z]))


def _wrap_panel(name, outline, material, f: Frame, front: bool, R: float, apex: float | None, z_top_v: float, z_top: float):
    """A panel centred on u = 0, rolled around the body axis (cylinder, or cone with apex) on the front or back."""
    up = np.array([0.0, 0.0, 1.0])
    out = np.array([0.0, -1.0, 0.0]) if front else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, out)
    rot = _frame_matrix(x, up, out)
    # radius at v = 0 for place(): for a cone R is given at v = 0 too
    ref = place(np.array([[0.0, z_top_v]]), (0.0, 0.0, 0.0), rot, R, apex)[0]
    pos = (float(f.cx + out[0] * R), float(f.cy + out[1] * R), float(z_top - ref[2]))
    return Panel(name, [tuple(map(float, p)) for p in outline], position=pos, rotation=rot, wrap_radius=float(R), material=material,
                 cone_apex=apex)  # fmt: skip


def _cone_r(R0: float, apex: float | None):
    """Radius at v of a panel rolled with wrap radius R0 (at v = 0) and an optional cone apex."""
    if apex is None:
        return lambda v: np.full(np.shape(v), R0)
    k = R0 / apex
    return lambda v: k * (apex - np.asarray(v))


def _cone_z(R0: float, apex: float | None, z_base: float):
    if apex is None:
        return lambda v: z_base + np.asarray(v)
    k = R0 / apex
    c = math.sqrt(1.0 - k * k)
    return lambda v: z_base + apex - (apex - np.asarray(v)) * c


# -- pieces ---------------------------------------------------------------------------------
@dataclass
class Built:
    garments: list[Garment] = field(default_factory=list)
    straps: list[Strap] = field(default_factory=list)
    hardware: list[Hardware] = field(default_factory=list)
    attachments: list[Attachment] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _edges(names: list[str]) -> dict[str, int]:
    return {n: i for i, n in enumerate(names)}


def _neck(half: float, h: float, depth: float, kind: str, n: int = 4) -> list[tuple[float, float]]:
    """Neckline points strictly between (half, h) and (-half, h), right to left."""
    if kind == "v":
        return [(0.0, h - depth)]
    if kind == "boat":
        depth = min(depth, 0.03)
    pts = []
    for i in range(1, n):
        a = math.pi * i / n
        pts.append((half * math.cos(a), h - depth * math.sin(a)))
    return pts


ARMHOLE = 0.44  # round the shoulder and under the arm, as a share of the chest (tailors' tables: 37 cm on a chest of 85)


@dataclass
class Block:
    """The measures a top is drafted from: half the front's and back's width, heights, neckline, armhole and sleeve."""

    h: float  # hem to the neck's side point, over the shoulder
    z_top: float
    hw: float  # half a panel's width under the arms
    va: float  # height of the armpit
    fh: float  # extra half width at the hem
    inset: float  # from the side in to the shoulder's tip
    drop: float  # of the shoulder seam
    neck_half: float
    depth_f: float
    depth_b: float
    wc: float  # width of the sleeve under its cap
    cap_h: float
    wrist: float
    sleeve: float  # length from hem to armpit
    scale: float = 1.0  # the wearer's height, 1 for 1.75 m
    side: tuple[tuple[float, float], tuple[float, float]] | None = None  # what bends the side seams in at the waist (None: straight)
    nip: tuple[float, float] | None = None  # half width and height where the side seams turn, at the waist (None: one bend from hem to armpit)
    low: tuple[tuple[float, float], tuple[float, float]] | None = None  # what bends them below it
    v_waist: float | None = None  # height of the wearer's waist on the pattern, once it is sewn
    dart: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # the two at the waist of the front and of the back: height of the middle, width there, length

    def half(self, v: float) -> float:
        """Half a panel's width at height ``v``, hem to armpit."""
        if self.side is None:
            return self.hw + self.fh * (1.0 - min(max(v / self.va, 0.0), 1.0))
        stops = [(self.hw + self.fh, 0.0), *([self.nip] if self.nip else []), (self.hw, self.va)]
        bends = [*([self.low] if self.nip else []), self.side]
        t = _cubic(np.linspace(0.0, 1.0, 60))
        line = np.concatenate([t @ np.array([a, *c, b]) for a, c, b in zip(stops[:-1], bends, stops[1:], strict=True)])
        return float(np.interp(v, line[:, 1], line[:, 0]))

    def sewn(self, v: float) -> float:
        """How far round the top is at height ``v`` once its seams and darts are closed."""
        return 4 * self.half(v) - 2 * sum(wide * max(0.0, 1.0 - abs(v - at) / (long / 2)) for at, wide, long in self.dart.values())

    def seam(self, way: float, tag: str = "") -> tuple[list[tuple[float, float]], list[str]]:
        """A side seam from the hem's corner up to the armpit, on the +u side (``way`` 1) or, coming down, on the other (-1): its points and
        its edges' names. It turns at the waist where the top is taken in there."""
        pts = [(way * (self.hw + self.fh), 0.0), *([(way * self.nip[0], self.nip[1])] if self.nip else []), (way * self.hw, self.va)]
        names = [*(["side_low" + tag] if self.nip else []), "side" + tag]
        return (pts, names) if way > 0 else (pts[::-1], names[::-1])

    def darts(self, panel: str) -> list[tuple[float, float, float, float]] | None:
        """``Panel.inner_darts`` of a front or back: one on each side of its middle."""
        if panel.split("_")[0] not in self.dart:
            return None
        at, wide, long = self.dart[panel.split("_")[0]]
        return [(round(s * 0.48 * self.half(at), 5), at, wide, long) for s in {"front_l": (1,), "front_r": (-1,)}.get(panel, (-1, 1))]

    def bends(self, names: list[str]) -> list[tuple[float, float, float, float, float]]:
        """``Panel.curves`` for the side seams of a front or back with these edges (side: to +u, side_n: to -u, coming down)."""
        out = []
        for i, n in enumerate(names):
            bent = self.low if n.startswith("side_low") else self.side
            if bent is None or not n.startswith("side"):
                continue
            (a, va), (c, vc) = bent
            out.append((i, -c, vc, -a, va) if n.endswith("_n") else (i, a, va, c, vc))
        return out

    @property
    def tip(self) -> tuple[float, float]:
        return self.hw - self.inset, self.h - self.drop

    @property
    def apex(self) -> float | None:
        """Of the cone the side seams are generators of."""
        return (self.va + self.hw * self.va / self.fh) if self.fh > 1e-6 else None


MAIL_OPENS = 1.41  # mail hangs with its rings this far open across, all but as far as they go: it is cut that much narrower
LEAST_PUSH = 0.5  # a sleeve starts pushed together along the arm to no less than this share of its length
SLIT = 0.02  # left open at the seam where a piece starts all but closed round what is under it [m]
CUFF = 0.07  # how tall a cuff is, on a person 1.75 m tall [m]


def _cubic(t) -> np.ndarray:
    t = np.asarray(t, float)
    return np.stack([(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t**2, t**3], -1)


BENDS = (0.15, 1 / 3, 0.5, 0.7)  # how far along a side seam its two ends can keep their direction
TAKE = 0.035  # [m] the most a side seam takes in at the waist on each of its two edges: more, and the cloth can't lie flat round the turn
LEG_BENDS = (1 / 3,)  # a leg's seams stay plain: bent harder they cut into the inner thigh


def least_curve(need: Callable, long: float, end: float, bends: tuple[float, ...] = BENDS, start: float | None = None, least: float = 0.0) -> tuple[float, tuple[float, float], tuple[float, float]] | None:
    """The narrowest cubic that is nowhere narrower than ``need(v)``, from v = 0 up to ``long``, where it is ``end`` wide: how wide it
    starts (at least ``least``, at most ``start``), and the two points (width, v) that bend it. None: there is none."""
    from scipy.optimize import linprog

    B = _cubic(np.linspace(0.0, 1.0, 40))
    best, found = np.inf, None
    for a in bends:
        for c in bends:
            v = long * (B @ (0.0, a, 1.0 - c, 1.0))
            if np.any(np.diff(v) <= 1e-4 * long):
                continue
            w = np.gradient(v)
            got = linprog(w @ B[:, :3], A_ub=-B[:, :3], b_ub=1e-6 + B[:, 3] * end - need(v), bounds=[(least, start), (0, None), (0, None)])
            if got.success and got.fun + w @ B[:, 3] * end < best - 1e-6:
                best = float(got.fun + w @ B[:, 3] * end)
                found = float(got.x[0]), (float(got.x[1]), a * long), (float(got.x[2]), (1.0 - c) * long)
    return found


def _at(curve: tuple, long: float, end: float, v: float) -> float:
    """How wide one of ``least_curve``'s is at ``v``."""
    line = _cubic(np.linspace(0.0, 1.0, 60)) @ np.array([(curve[0], 0.0), *curve[1:], (end, long)])
    return float(np.interp(v, line[:, 1], line[:, 0]))


def round_limb(f: Frame, path: np.ndarray | None, t0: float, t1: float) -> float:
    """How far round a real arm is at its widest between ``t0`` and ``t1`` along it (0: no real arm)."""
    if path is None or f.skin is None:
        return 0.0
    from scipy.spatial import ConvexHull

    most = 0.0
    for t in np.arange(t0, t1, 0.01):
        c, on = (np.array([np.interp(a, path[:, 0], path[:, k]) for k in (1, 2, 3)]) for a in (t, t + 0.005))
        d = (on - c) / np.linalg.norm(on - c)
        y = f.skin - c
        y = y[(np.abs(y @ d) < 0.006) & (np.linalg.norm(y, axis=1) < 1.8 * np.interp(t, path[:, 0], path[:, 4]))]
        if len(y) > 5:
            u = np.cross(d, (0.0, 1.0, 0.0))
            u /= np.linalg.norm(u)
            most = max(most, float(ConvexHull(np.column_stack([y @ u, y @ np.cross(d, u)])).area))
    return most


def block(o: Outfit, p: Piece, f: Frame, trunk: float = 0.0, arm: float = 0.0, below: Callable | None = None) -> Block:
    """``trunk``, ``arm``: how thick the tops worn under this one are there [m]; it is cut that much wider, as a coat is for a jacket.
    ``below``: how far round they are at a height [m], which it has to go over."""
    opens = MAIL_OPENS if (p.material or "").startswith("mail") else 1.0
    W = ((o.body.chest + EASE["chest"][p.fit]) / 2 + math.pi * trunk) / opens
    z_top = f.z_shoulder + 0.04
    z_hem = f.hem_z(p.length or "hip")
    # the length is measured down the front from the shoulder seam, which ends up on top of the
    # shoulders: the panel also has to reach over the shoulder, half the body's depth
    h = z_top - z_hem + f.torso[1]
    z_top += max(0.0, 0.03 - (z_top - h))  # a floor-length cut starts a little higher, clear of the floor
    neck_half = {"round": 0.08, "v": 0.08, "boat": 0.12}[p.neckline] * o.body.height / 1.75
    base = f.neck_base()
    if base is not None:  # the opening clears the neck where it meets the shoulders, or the whole garment hangs from it
        neck_half = max(neck_half, base + (0.022 if p.collar == "none" else 0.034) + trunk)  # a collar has to go round the neck's foot, closed
    sleeves = p.sleeves != "none"
    # from the shoulder to the waist over the fullest part, wherever that lies between the neck and the opening's edge (one tape
    # alone slips past it, or reads a centimetre short)
    down = max((d for x in np.linspace(min((base or 0.0) + 0.015, neck_half), neck_half, 7) if (d := f.over_shoulder(float(x))) is not None), default=None)
    if down is not None and z_hem < f.z_waist:  # cut longer than the body is, the cloth lies in rolls round the waist
        h = f.z_waist - z_hem + down + 0.012 + 1.5 * trunk
    # shoulder point: with sleeves just past the body's edge, so the cap sits on the arm; without, just
    # inside it, so the shoulder seam does not catch on the arm while it closes
    shoulder_x = f.torso[0] + ((0.035 if base is None else 0.045) if sleeves else -0.012) + trunk
    inset = max(0.02, W / 2 - shoulder_x)
    # the shoulder seam slopes as the shoulders do: cut squarer, it hangs from the shoulder's tip and stands open at the neck
    drop, high, low = 0.03, f.shoulder_top(neck_half), f.shoulder_top(W / 2 - inset)
    if high is not None and low is not None:
        drop = min(max(high - low, 0.03), 0.12)
    # sleeve cut first: the armhole is drafted to take the sleeve cap
    scale, snug, under = o.body.height / 1.75, p.sleeve_fit or p.fit, 2 * math.pi * arm
    wc = (8 * f.arm_r + EASE["sleeve"][snug] + under) / opens
    cap_h = 0.08
    wrist = wc * (0.85 if p.sleeves == "long" else 0.97)
    if base is not None:  # a real shoulder: the armhole goes round it with room to move, and the sleeve's cap is cut to the armhole
        half = (ARMHOLE * o.body.chest + EASE["armhole"][p.fit] * scale) / 2 + math.pi * max(trunk, arm)
        half /= math.sqrt(opens)  # (across the arm it opens, along it it doesn't)
        cap_h = min(max(math.sqrt(max(half * half - wc * wc / 4, 0.0)), cap_h), 0.15 * scale)
        # cut no higher than the armpit, or it pulls there once the arms come down; the sleeve's cap gets taller by as much, not the sleeve wider
        under_arm = f.z_chest + 0.04 - EASE["underarm"][p.fit] * scale - f.z_waist
        deep = h - drop - (f.z_waist - z_hem + under_arm) - math.sqrt(max(half * half - inset * inset, 0.0))
        if sleeves and deep > 0 and down is not None and z_hem < f.z_waist:
            half = math.hypot(math.sqrt(max(half * half - inset * inset, 0.0)) + deep, inset)
            cap_h += deep
        wc = max(wc, 2 * math.sqrt(half * half - cap_h * cap_h))
    cap = math.hypot(wc / 2, cap_h)
    dv = math.sqrt(max(cap * cap - inset * inset, 0.0)) if sleeves else 0.20
    dv = max(dv, 0.15)
    va = h - drop - dv
    if va < 0.08:
        raise OutfitError(f"top: length {p.length!r} is too short for the armholes")
    flare = p.flare if p.flare is not None else {"waist": 0.0, "hip": 0.0, "thigh": 0.03 if p.fit != "fitted" else 0.0, "knee": 0.08, "calf": 0.12, "ankle": 0.15}[p.length or "hip"]
    length = {"none": 0.0, "short": 0.16 * scale, "elbow": 0.24 * scale, "forearm": 0.26 * scale, "long": f.arm_len - 0.20}[p.sleeves]
    if base is not None and p.sleeves == "long":  # the cap's top lies at the shoulder joint; a bent elbow takes up a little
        length = f.arm_len - cap_h + (0.03 - (CUFF if p.cuffs == "band" else 0.0)) * scale
    path = f.arm_path("l") if f.skin is not None else None
    if path is not None and length:  # down a real arm the sleeve narrows as the arm does, past the elbow to the wrist
        room, wrist = EASE["wrist"][snug] + under, 0.0
        for v in np.arange(0.0, 0.85 * length, 0.02):
            t, share = length + cap_h - v, v / length
            round_it = max((round_limb(f, f.arm_path(s), t, t + 0.01) for s in ("l", "r") if f.arm_path(s) is not None), default=0.0) if t < f.arm_len else 0.0
            wrist = max(wrist, ((round_it + room) / opens - wc * share) / (1.0 - share) if round_it else 0.0)
        wrist = min(max(wrist, 0.5 * wc), wc)
    b = Block(h, z_top, W / 2, va, flare * va, inset, drop, neck_half, {"round": 0.09, "v": 0.15, "boat": 0.03}[p.neckline], 0.03,
              wc, cap_h, wrist, length, scale)  # fmt: skip
    if f.girth(f.z_waist) is not None and p.sides != "open":
        _shape(b, p, f, z_hem, trunk, flare, opens, below)
    return b


def _shape(b: Block, p: Piece, f: Frame, z_hem: float, trunk: float, flare: float, opens: float, below: Callable | None = None) -> None:
    """Take a top in at the waist and let it out over the hips, as a tailor's side seams do."""
    b.v_waist = f.z_waist - z_hem
    levels = [f.z_hip - 0.10 * b.scale, f.z_waist, f.z_chest + 0.02]
    z = np.linspace(z_hem, z_hem + b.va, 60)
    round_it = np.array([f.girth(h) for h in z])
    seat = z < f.z_hip  # below the hips it hangs from them
    if seat.any():
        round_it[seat] = np.maximum.accumulate(round_it[seat][::-1])[::-1]
    ease = np.interp(z, levels, [EASE[k][p.fit] for k in ("hips", "waist", "chest")])
    need = (round_it + ease) / 4 + math.pi / 2 * trunk + flare * np.clip(f.z_seat - z, 0.0, None)
    if below is not None:
        need = np.maximum(need, np.array([below(h) for h in z]) / 4)
    need /= opens
    need = np.minimum(need, np.where(z - z_hem > 0.8 * b.va, b.hw, np.inf))
    darts = not p.quilt and opens == 1.0  # (they take in what the side seams can't, so the hem needn't swing out for the waist's sake)
    at_v = lambda v: np.interp(z_hem + v, z, need)  # noqa: E731
    most = float(need[0]) + 0.005 if darts else None
    got = least_curve(at_v, b.va, b.hw, start=most)
    if b.v_waist > 0.08 and b.va - b.v_waist > 0.08:  # one bend can't go in at the waist and out over the hips: the seam turns there
        near = np.linspace(b.v_waist - 0.02, min(b.v_waist + 0.07, b.va - 0.08), 19)
        v = float(near[np.argmin(at_v(near))])  # (many are narrowest above where the waist is measured)
        hips = float(at_v(np.linspace(0.0, v, 30)).max())
        w = max(float(at_v(v)), (hips + (b.hw - hips) * v / b.va) - TAKE * b.scale / opens)
        low = least_curve(lambda u: np.maximum(at_v(u), w), v, w, start=max(most, w) if most else None)
        top = least_curve(lambda u: np.maximum(at_v(v + u), w), b.va - v, b.hw, start=w, least=w)
        if low is not None and top is not None and (got is None or w < _at(got, b.va, b.hw, v) - 0.004):
            got, b.nip, b.low = low, (w, v), (low[1], low[2])
            b.side = (top[1][0], v + top[1][1]), (top[2][0], v + top[2][1])
    if got is not None:
        b.fh = got[0] - b.hw
        if b.nip is None:
            b.side = got[1:]
        # what the side seams can't take in at a narrow waist over wide hips, darts do
        if not darts:
            return
        for panel in ("front", "back"):
            above = 0.03 * b.scale if p.pockets and panel == "front" else 0.0  # (the pockets lie below the waist)
            at = (b.nip[1] if b.nip else b.v_waist) + above
            long = min((0.16 if above else 0.28) * b.scale, 2 * (at - 0.04), 2 * (b.va - at - 0.02))
            wide = min(b.half(at) - float(np.interp(z_hem + at, z, need)), 0.05 * b.scale, 0.25 * long)
            if wide > 0.012:
                b.dart[panel] = round(at, 5), round(wide, 5), round(long, 5)


def wrap_top(b: Block, prof: Profile, gap: float = 0.0) -> tuple[float, Callable, Callable]:
    """The smallest radius (at the hem) a top's panels can start rolled at, clear of what is under them, and the radius and
    height of each pattern height there. ``gap``: room left open at each side for sleeves under it to come through."""
    v = np.linspace(0.0, b.h, 60)

    def shape(R_):
        return _cone_r(R_, b.apex), _cone_z(R_, b.apex, 0.0)

    # find the smallest wrap radius (at the hem) that clears what is under the top; the cone's
    # height mapping depends on it only weakly, so a few rounds settle it
    R = 0.15
    for _ in range(5):
        r_of, z_of = shape(R)
        zoff = b.z_top - float(z_of(np.array([b.h]))[0])
        need = prof.need(lambda vv: z_of(vv) + zoff, r_of, v, trunk=True)  # noqa: B023
        # the front and back must each wrap under half way round at the armpit, so the side seams have a gap
        r_arm = float(r_of(np.array([b.va]))[0])
        need = max(need, b.hw / (0.46 * math.pi) / r_arm, (b.hw + gap / 2) / (0.5 * math.pi) / r_arm if gap else 0.0)
        R *= need
    r_of, z_of = shape(R)
    zoff = b.z_top - float(z_of(np.array([b.h]))[0])
    return R, r_of, lambda vv: z_of(vv) + zoff


def _top(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built) -> None:
    h_res = o.resolution
    mat = p.material or DEFAULT_SHEET["top"]
    b = block(o, p, f)
    h, neck_half, z_top = b.h, b.neck_half, b.z_top
    pts_common = lambda depth: [  # noqa: E731
        b.seam(-1)[0][-1], *b.seam(1)[0], b.tip, (neck_half, h),
        *_neck(neck_half, h, depth, p.neckline), (-neck_half, h), (-b.tip[0], b.tip[1]), *b.seam(-1)[0][:-1],
    ]  # fmt: skip
    nn = len(_neck(neck_half, h, b.depth_f, p.neckline))
    names = ["hem", *b.seam(1, "_p")[1], "arm_p", "shoulder_p", *[f"neck{i}" for i in range(nn + 1)], "shoulder_n", "arm_n", *b.seam(-1, "_n")[1]]
    E = _edges(names)
    R, r_of, z_of = wrap_top(b, prof)
    front = _wrap_panel("front", pts_common(b.depth_f), mat, f, True, R, b.apex, h, z_top)
    back = _wrap_panel("back", pts_common(b.depth_b), mat, f, False, R, b.apex, h, z_top)
    front.curves, back.curves = b.bends(names), b.bends(names)
    front.inner_darts, back.inner_darts = b.darts("front"), b.darts("back")
    if float(z_of(np.array([0.0]))[0]) < 0.02:
        raise OutfitError(f"top: length {p.length!r} reaches the floor on this body")
    panels = [front, back]
    # front +u is the character's left (+x); back +u is the right
    seams = [
        *(Seam("front", E[n + a], "back", E[n + b_]) for n in b.seam(1)[1] for a, b_ in (("_p", "_n"), ("_n", "_p"))),
        Seam("front", E["shoulder_p"], "back", E["shoulder_n"]), Seam("front", E["shoulder_n"], "back", E["shoulder_p"]),
    ]  # fmt: skip
    if o.character and out.garments:
        from . import tailor

        own = max(lay_sleeve(p, f, b, s)[2] for s in ("l", "r")) if p.sleeves != "none" else 0.0
        tailor.round_what_is_under(f, b, panels, z_of, own)
    if p.sleeves != "none":
        holes = {"l": (("front", E["arm_p"]), ("back", E["arm_n"])), "r": (("front", E["arm_n"]), ("back", E["arm_p"]))}
        _sleeves(p, f, b, mat, holes, panels, seams)
    _orient(panels, seams)  # the collar's and hood's seams are oriented by construction below
    neck = {"front": [], "back": []}  # (edge index, length) of each neckline edge, from the panel's +u end
    for pn, depth in (("front", b.depth_f), ("back", b.depth_b)):
        pts = np.array(pts_common(depth), float)
        for i in range(nn + 1):
            e = E[f"neck{i}"]
            neck[pn].append((e, float(np.linalg.norm(pts[(e + 1) % len(pts)] - pts[e]))))
    r_neck = float(r_of(np.array([h]))[0])
    if p.collar == "stand":
        _collar(o, mat, f, neck, r_neck, z_top, panels, seams)
    if p.hood:
        _hood(o, mat, f, neck, z_top, panels, seams, prof)
    g = Garment(f"{o.name}_{p.name or 'top'}", panels, seams, resolution=h_res, sew_time=1.0 if p.hood else 0.7)
    out.garments.append(g)
    v = np.linspace(0.0, h, 60)
    prof.add(z_of, r_of, v, np.array([b.sewn(x) for x in v]))


def lay_sleeve(p: Piece, f: Frame, b: Block, side: str) -> tuple[float, float, float]:
    """How far down the arm a sleeve starts, clear of the body (the seams pull it up), how far it is pushed together along the arm (1: not),
    and how wide its tube starts: a bent arm fits in. On a real arm a long sleeve starts pushed up, its end short of the hand: a tube
    as wide as the hand stands far open, and its seam closes round the hand instead of the wrist."""
    j, d = f.joints[side], f.arm_dir[side]
    long = b.sleeve + b.cap_h
    t0, clear = (0.035, 0.014 + (0.004 if p.quilt else 0.0)) if p.sleeves == "long" and f.arm_path(side) is not None else (0.09, 0.02)
    if p.sleeves == "short":  # its hem starts above the belt line, so a belt can start inside it
        hem_low = j[2] + d[2] * (t0 + long) - b.wc / (2 * math.pi) * math.sqrt(max(1 - d[2] ** 2, 0.0))
        t0 = max(0.03, t0 - max(0.0, f.z_hip + 0.07 - hem_low) / max(-d[2], 0.2))
    below = CUFF + 0.01 if p.cuffs == "band" else 0.0  # the cuff starts past the hem, as wide as the sleeve
    push = 1.0
    if clear < 0.02:
        tall = CUFF * b.scale + 0.008 if p.cuffs == "band" else 0.0
        t0 += 0.02  # pushed up, its widest row would come into the armpit
        push = min(1.0, max(0.6, (f.arm_len - 0.02 - tall - t0) / long))
        long, below = push * long, tall
    return t0, push, max(f.arm_reach(side, t0, t0 + long + below) + clear, b.wc / (2 * math.pi * 0.9))


def _sleeves(p: Piece, f: Frame, b: Block, mat: str, holes: dict, panels: list, seams: list, least: float = 0.0, under_arm: float = 0.0) -> dict:
    """Both sleeves, sewn into ``holes`` (side: the front's and the back's (panel, edge)). ``least``: how wide the tubes start at least,
    over sleeves under them; ``under_arm``: how thick the clothes beneath lie at the armpit. Returns each side's (tube radius, height along the arm of its hem)."""
    wc, cap_h, wrist, length = b.wc, b.cap_h, b.wrist, b.sleeve
    q = [(-wrist / 2, 0.0), (wrist / 2, 0.0), (wc / 2, length), (0.0, length + cap_h), (-wc / 2, length)]
    laid = {}
    for side in ("l", "r"):
        j, d = f.joints[side], f.arm_dir[side]
        t_side, push, r_s = lay_sleeve(p, f, b, side)
        r_s, end = max(r_s, least), t_side + push * (length + cap_h)
        path = f.arm_path(side)
        if least and path is not None:
            # over other sleeves the tube is wide, and cloth is bagged at the armpit: it starts further down the arm, pushed together more
            lean = np.abs(np.gradient(path[:, 3], path[:, 0]))
            hits = np.abs(path[:, 1] - f.cx) - r_s * np.minimum(lean, 1.0) < f.torso[0] + under_arm
            clear = float(path[hits & (path[:, 0] < 0.5 * end), 0].max(initial=0.0))
            t_side = min(max(t_side, clear - push * cap_h), end - LEAST_PUSH * (length + cap_h))
            push = (end - t_side) / (length + cap_h)
        n = np.array([-d[2], 0.0, d[0]]) if d[0] > 0 else np.array([d[2], 0.0, -d[0]])
        n = (n if n[2] > 0 else -n) / np.linalg.norm(n)  # up and out
        yv = -d
        xv = np.cross(yv, n)
        rot = _frame_matrix(xv, yv, n)
        pos = j + d * end + n * r_s
        sleeve = Panel(f"sleeve_{side}", [tuple(map(float, x)) for x in q], position=tuple(map(float, pos)),
                       rotation=rot, wrap_radius=r_s, material=mat)  # fmt: skip
        if path is not None:
            # on a real arm the tube follows the arm's own line, round the elbow: the row at pattern
            # height v goes round the arm (end - push * v) along it from the shoulder
            sleeve.spine = spine(path, end, t_side, push)
            if least or not mat.startswith("mail"):
                # half open, its end slides off beside the wrist and is sewn shut there, and a sleeve under this one hangs out below the
                # arm. So the tube starts all but closed, wider than it is cut, and draws in (mail only as wide as its rings open). At the armpit it
                # stays open
                low = length - 0.12 * b.scale
                sleeve.wide = [*((v, round_tube(r_s, wrist + (wc - wrist) * v / length)) for v in (0.0, 0.5 * low, low)), (low + 0.10 * b.scale, 1.0)]
                sleeve.wide = [(v, min(w, widest_start(mat))) for v, w in sleeve.wide]
        panels.append(sleeve)
        seams.append(Seam(f"sleeve_{side}", 1, f"sleeve_{side}", 4))  # underarm
        # cap halves to the front and back armholes of this side
        cap_pts = arrange(np.array(q, float), sleeve)
        mid2 = 0.5 * (cap_pts[2] + cap_pts[3])  # edge 2 runs from q2 to q3
        mid3 = 0.5 * (cap_pts[3] + cap_pts[4])
        to_front = mid2[1] < mid3[1]  # (not against the body's axis: an arm may reach forward)
        (front, e_front), (back, e_back) = holes[side]
        seams.append(Seam(f"sleeve_{side}", 2 if to_front else 3, front, e_front))
        seams.append(Seam(f"sleeve_{side}", 3 if to_front else 2, back, e_back))
        laid[side] = (r_s, end)
    return laid


def widest_start(material: str) -> float:
    """How many times wider than cut a panel of this may start: cloth draws in again, mail's rings only open so far."""
    return 0.94 * mats.sheet(material).open_weft if material.startswith("mail") else math.inf


def round_tube(r: float, width: float) -> float:
    """How many times wider than cut a row ``width`` across starts, to go round a tube of radius ``r`` but for a slit."""
    return round(max(1.0, (2 * math.pi * r - SLIT) / width), 4)


def spine(path: np.ndarray, hem: float, start: float, push: float = 1.0) -> list[tuple[float, float, float, float]]:
    """The line a sleeve is rolled round: the row at pattern height v goes round the arm ``hem - push * v`` along
    it from the shoulder."""
    along = np.unique(np.concatenate([path[:, 0], [max(start - 0.04, 0.0), min(hem + 0.04, path[-1, 0])]]))
    along = along[(along >= start - 0.04) & (along <= hem + 0.04)]
    at = [np.interp(along, path[:, 0], path[:, k]) for k in (1, 2, 3)]
    return [(round(float((hem - a) / push), 5), round(float(x), 5), round(float(y), 5), round(float(z), 5)) for a, x, y, z in zip(along, *at, strict=True)]


def _collar(o: Outfit, mat: str, f: Frame, neck: dict, r_neck: float, z_top: float, panels: list, seams: list) -> None:
    """A stand (mandarin) collar: a front and a back band, joined at the shoulders.

    Each band's bottom edge is cut in segments as long as the neckline edges it is sewn to, and its top
    is a little shorter, so the band stands up and leans in to the neck. It starts rolled around the
    body just above the neckline.
    """
    hc = 0.045 * o.body.height / 1.75
    for pn, front in (("front", True), ("back", False)):
        lengths = [ln for _, ln in neck[pn]]
        L = sum(lengths)
        Lt = 0.9 * L
        # bottom from -u to +u; the neckline edges run from +u, so bottom edge j takes neckline edge m-1-j
        cuts = np.concatenate([[0.0], np.cumsum(lengths[::-1])]) - L / 2
        outline = [(float(u), 0.0) for u in cuts] + [(Lt / 2, hc), (-Lt / 2, hc)]
        name = f"collar_{pn}"
        panels.append(_wrap_panel(name, outline, mat, f, front, r_neck, None, hc, z_top + 0.015 + hc))
        m = len(lengths)
        for j in range(m):
            # the band's edge runs to +u and the neckline's to -u
            seams.append(Seam(name, j, pn, neck[pn][m - 1 - j][0], reverse=True))
    m = len(neck["front"])
    # front +u is the character's left; back +u is the right: the bands' ends meet left to left, one
    # end running up and the other down
    seams.append(Seam("collar_front", m, "collar_back", m + 2, reverse=True))
    seams.append(Seam("collar_front", m + 2, "collar_back", m, reverse=True))


def _hood(o: Outfit, mat: str, f: Frame, neck: dict, z_top: float, panels: list, seams: list, prof: Profile) -> None:
    """A two-piece hood: each half's bottom edge is cut in segments as long as the neckline edges from
    the centre front, over the shoulder, to the centre back on its side, and the halves are sewn along
    the back and over the crown. They start upright on either side of the head.
    """
    k = len(neck["front"]) // 2
    sc = o.body.height / 1.75
    head = next(pt for pt in f.parts if pt[0] == "head")
    (_hx, hy, hz), (ha, hb, hh) = head[1], head[2]
    # front +u is the character's left; back +u is the right. Each half's run from the centre front:
    halves = {
        "l": [*neck["front"][:k][::-1], *neck["back"][k:][::-1]],
        "r": [*neck["front"][k:], *neck["back"][:k]],
    }
    Lh = sum(ln for _, ln in halves["l"])
    D = max(0.30 * sc, 2 * hb + 0.08, Lh + 0.05)  # front to back
    # neckline to over the crown, measured from the lowest the neckline sits (the front of a round neck)
    Hh = max(0.40 * sc, hz + hh - f.z_shoulder + 0.14)
    # the back of the hood rounds over the back of the head to the crown and comes forward to the face
    back = [(Lh + 0.02, 0.08 * sc), (D, 0.20 * sc), (D, Hh - 0.12 * sc), (0.75 * D, Hh - 0.015), (0.40 * D, Hh), (0.03, Hh - 0.04)]
    y_face = hy - hb - 0.025
    xh = ha + 0.03
    rot = _frame_matrix(np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    for side, sx in (("l", 1.0), ("r", -1.0)):
        cuts = np.concatenate([[0.0], np.cumsum([ln for _, ln in halves[side]])])
        outline = [(float(u), 0.0) for u in cuts] + back
        pos = (float(f.cx + sx * xh), float(y_face), float(z_top + 0.02))
        panels.append(Panel(f"hood_{side}", outline, position=pos, rotation=rot, material=mat))
        for j, (e, _) in enumerate(halves[side]):
            # the hood's edges run from the centre front to the back; the left half takes the neckline
            # edges against their direction, the right half along it
            seams.append(Seam(f"hood_{side}", j, "front" if j < k else "back", e, reverse=side == "l"))
    n = 2 * k
    for e in range(n, n + len(back)):  # from the centre back up over the crown to the face
        seams.append(Seam("hood_l", e, "hood_r", e, reverse=False))
    # what goes on over the top (a cape) clears the hood
    r_hood = float(np.hypot(xh, max(abs(y_face - f.cy), abs(y_face + D - f.cy)))) + 0.01
    v = np.linspace(0.0, Hh, 20)
    prof.add(lambda vv: z_top + 0.02 + np.asarray(vv), lambda vv: np.full(np.shape(vv), r_hood), v)


def _orient(panels: list[Panel], seams: list[Seam]) -> None:
    """Set each seam's direction from where its two edges start: the nearer ends are sewn together."""
    pos = {}
    for p in panels:
        pos[p.name] = arrange(np.array(p.outline, float), p)
    for s in seams:
        pa, pb = pos[s.a], pos[s.b]
        a0, a1 = pa[s.a_edge], pa[(s.a_edge + 1) % len(pa)]
        b0, b1 = pb[s.b_edge], pb[(s.b_edge + 1) % len(pb)]
        s.reverse = bool(np.linalg.norm(a0 - b1) + np.linalg.norm(a1 - b0) < np.linalg.norm(a0 - b0) + np.linalg.norm(a1 - b1))


def _skirt(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built, waist_box: str) -> None:
    mat = p.material or DEFAULT_SHEET["skirt"]
    z_top = f.z_hip + RISES[p.rise]  # the waistband sits on the waist, above the hips
    z_hem = f.hem_z(p.length if p.length != "waist" else "hip")
    h = z_top - z_hem
    if h < 0.15:
        raise OutfitError("skirt: too short")
    flare = p.flare if p.flare is not None else {"fitted": 0.12, "regular": 0.25, "loose": 0.4}[p.fit]
    # waist radius just clear of the hips; each panel takes under half of the waist so the side seams start open
    v = np.linspace(0.0, h, 60)
    R_w = float(np.max(np.interp(np.linspace(z_hem, z_top, 60), prof.z, prof.r))) + LAYER_GAP
    for _ in range(4):
        ww = 0.49 * math.pi * R_w
        fh = flare * h
        apex = h + ww * h / fh if fh > 1e-6 else None
        R0 = R_w * apex / (apex - h) if apex else R_w  # radius at the hem
        r_of, z_of = _cone_r(R0, apex), _cone_z(R0, apex, 0.0)
        zoff = z_top - float(z_of(np.array([h]))[0])
        need = prof.need(lambda vv: z_of(vv) + zoff, r_of, v)
        if need <= 1.0 + 1e-6:
            break
        R_w *= need
    outline = [(-ww - fh, 0.0), (ww + fh, 0.0), (ww, h), (-ww, h)]
    E = _edges(["hem", "side_p", "waist", "side_n"])
    front = _wrap_panel("front", outline, mat, f, True, R0, apex, h, z_top)
    back = _wrap_panel("back", outline, mat, f, False, R0, apex, h, z_top)
    seams = [Seam("front", E["side_p"], "back", E["side_n"]), Seam("front", E["side_n"], "back", E["side_p"])]
    _orient([front, back], seams)
    g = Garment(f"{o.name}_{p.name or 'skirt'}", [front, back], seams, resolution=o.resolution, sew_time=0.5)
    out.garments.append(g)
    # waistband: the waist (all but its corners, which the side seams close) is pinned to the waist
    # and gathered in to it while sewing, like a drawstring
    _waistband(g, [("front", E["waist"]), ("back", E["waist"])], waist_box, f, out)
    prof.add(lambda vv: z_of(vv) + zoff, r_of, v)


def _waist_quarter(a: float, b: float, o: float, sx: float, sy: float) -> np.ndarray:
    """A quarter of the waist box's outline pushed out by ``o``: from the centre line (front or back,
    ``sy``) round the corner to the side (``sx``)."""
    corner = [(sx * (a + o * math.sin(t)), sy * (b + o * math.cos(t))) for t in np.linspace(0.0, math.pi / 2, 7)]
    return np.array([(0.0, sy * (b + o)), *corner, (sx * (a + o), 0.0)])


def _waistband(g: Garment, edges: list[tuple[str, int]], box: str, f: Frame, out: Built) -> None:
    """Pin waist edges to the waist box and draw them onto it while sewing, like a drawstring.

    The panels start around the hips with their waists too wide for the waist. Each waist point slides
    to the waist box's outline (pushed out 1.2 cm), at the same share of the way along as it is along
    its edge, so the waist is neither gathered nor stretched between the pins, and every panel covers
    its share of the body (a skirt panel half of it, a trouser panel a quarter), so the side seams
    meet. The end points stay free for the seams.
    """
    from .pattern import build_garment

    gm = build_garment(g.panels, g.seams, g.resolution)
    names = [p.name for p in g.panels]
    z_box = f.box_z("waist")
    for pn, e in edges:
        ids = gm.panel_edges[names.index(pn)][e]
        x = gm.positions[ids, 0] - f.cx
        sy = -1.0 if pn.startswith("front") else 1.0
        zw = float(gm.positions[ids, 2].mean())
        if np.ptp(np.sign(np.round(x, 3))) > 1:  # spans both sides: a half panel, side to side
            path = np.vstack([f.waist_quarter(0.012, -1.0, sy, zw)[::-1], f.waist_quarter(0.012, 1.0, sy, zw)[1:]])
            if x[0] > x[-1]:
                path = path[::-1]
        else:  # a quarter: from the centre line to the side
            sx = 1.0 if x.mean() > 0 else -1.0
            path = f.waist_quarter(0.012, sx, sy, zw)
            if abs(x[0]) > abs(x[-1]):
                path = path[::-1]
        run = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gm.rest[ids], axis=0), axis=1))])
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        t = run / run[-1] * arc[-1]
        px, py = np.interp(t, arc, path[:, 0]), np.interp(t, arc, path[:, 1])
        for i in range(1, len(ids) - 1):
            target = (float(px[i]), float(py[i]), float(gm.positions[ids[i], 2] - z_box))
            out.attachments.append(Attachment(g.name, f"{pn}:{e}:{i}", box, slide_to=tuple(round(v, 5) for v in target)))


def _through_itself(g: Garment) -> bool:
    from ..solvers.skin_folds import folded_over
    from .pattern import build_garment

    m = build_garment(g.panels, g.seams, g.resolution)
    return bool(folded_over(m.positions, np.asarray(m.triangles), np.ones(len(m.positions), bool)).any())


def _leg_line(f: Frame, z_hem: float, x: list, X: float, ease: float, flare: float) -> list[tuple[float, float, float, float, float]]:
    """Bend a trouser leg's outer seam and inseam round the thigh, the knee and the calf. Moves the hem's corners in ``x`` and returns
    the two curves, on the wearer's left front."""
    (_, _), (_, _), (top_out, L), *_, (top_in, low) = x
    lines = []
    for end, top, sg in ((top_out, L, 1.0), (top_in, low, -1.0)):
        far = sg * (end - X)  # the seam's distance from the leg's middle at the crotch, where it goes over into the seat
        v = np.linspace(0.0, top, 60)
        half = np.array([f.leg_girth(z) + ease for z in z_hem + v]) / 4 + flare * np.clip(L - v, 0.0, None) / 2
        half = np.minimum(half, np.where(v > 0.8 * top, far, np.inf))
        got = least_curve(lambda at, v=v, half=half: np.interp(at, v, half), top, far, LEG_BENDS)
        if got is None:
            return []
        lines.append((X + sg * got[0], *((X + sg * u, at) for u, at in got[1:])))
    (o0, o1, o2), (i0, i1, i2) = lines
    x[0], x[1] = (i0, 0.0), (o0, 0.0)
    return [(1, *o1, *o2), (len(x) - 1, *i2, *i1)]


def _hip_line(f: Frame, z_seat: float, z_top: float, hips: float, waist: float) -> tuple | None:
    """Bend a trouser panel's side in from its width at the seat to that at the waistband, as the body goes in there: the two points
    (width, height over the seat) that do. Straight up from the seat, a woman's trousers were 34 cm wider than she is under the waist."""
    long = z_top - z_seat
    v = np.linspace(0.0, long, 40)
    round_it = np.array([f.girth(z) for z in z_seat + v])
    need = round_it / 4 + np.interp(v, [0.0, long], [hips - round_it[0] / 4, waist - round_it[-1] / 4])
    got = least_curve(lambda at: np.interp(at, v, need), long, waist, start=hips, least=hips)
    return got and got[1:]


def _pants(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built, waist_box: str) -> None:
    """Trousers: a front and a back panel per leg, rolled around the body before sewing.

    The inseams close between the legs and the crotch seams under the hips. The waist is gathered onto
    the waist like the skirt's.
    """
    mat = p.material or DEFAULT_SHEET["pants"]
    ease = EASE["leg"][p.fit]
    X, la, lb = f.leg
    z_top = f.z_hip + RISES[p.rise]
    z_hem = f.hem_z(p.length) - (0.02 if p.length == "ankle" else 0.0)  # worn, they ride up a little: down to the shoe, not short of it
    L = f.z_crotch - z_hem  # inseam
    if L < 0.08:
        raise OutfitError("trousers: too short")
    rise_hip, rise = f.z_hip - f.z_crotch, z_top - f.z_crotch
    t = (f.z_crotch - z_hem) / max(f.z_crotch - f.z_ankle, 1e-6)  # how far down the leg the hem is
    thigh, ankle = f.leg_girth(f.z_crotch - 0.02), f.leg_girth(f.z_ankle)
    real = thigh is not None and ankle is not None
    if thigh is None or ankle is None:
        thigh, ankle = 4 * (la + lb), 3.2 * (la + lb)
    thigh = (thigh + ease) / 2  # front (or back) half of the leg, at the crotch
    hem_w = thigh + ((ankle + ease) / 2 - thigh) * min(t, 1.0) + (p.flare or 0.0) * L
    c = 0.006  # the centre seams start this far from the middle
    hip_out = (o.body.hips + EASE["hips"][p.fit]) / 4
    # the waistband is drawn 1.2 cm outside the waist (_waistband), and a body is longer round the front than round the back
    band = {side: float(np.linalg.norm(np.diff(f.waist_quarter(0.012, 1.0, sy, z_top), axis=0), axis=1).sum()) for side, sy in (("front", -1.0), ("back", 1.0))}
    middle = 0.5 * sum(band.values())
    # The crotch extension (past the centre line, as on a paper pattern) is the cloth that goes under
    # the body from the crotch point to the front or back. It is as long as the hips are deep, and
    # it starts out laid under the hips (see the seat ring below). The back takes a little more (seat).
    seat = {"front": 0.0, "back": 0.03}
    drop = 0.04  # the crotch point hangs this far below the hips
    pa, pb = f.pelvis
    ha, hb = pa * 2**0.25 + LAYER_GAP, pb * 2**0.25 + LAYER_GAP
    ext = hb
    v_hip, hip_line = L + rise_hip, None
    if real:
        z_seat = min(max(f.z_seat, f.z_crotch + 0.02), z_top - 0.08)
        v_hip, hip_line = z_seat - z_hem, _hip_line(f, z_seat, z_top, hip_out, c + middle)
        if hip_line is None:
            v_hip = L + rise_hip
    outlines, bent = {}, {}
    for side in ("front", "back"):
        waist_out = c + band[side]
        more = band[side] - middle  # the hips give and take as much, so the side seams stay the same length
        leg_out = max(c - ext + thigh + seat[side], hip_out)  # at the crotch: the leg and the cloth under the body, or the hips, widest there
        x = [
            (max(X - hem_w / 2, c + 0.01), 0.0), (max(X + hem_w / 2, c + 0.01 + hem_w), 0.0), (leg_out, L),
            ((hip_out if hip_line else max(hip_out, leg_out)) + more, v_hip), (waist_out, L + rise), (c, L + rise), (c, L + 0.45 * rise),
            (c, L + 0.05), (c - 0.36 * ext, L + 0.001), (c - ext, L - 0.005), (c - ext, L - drop),
        ]  # fmt: skip
        outlines[side] = x
        if real:
            bent[side] = _leg_line(f, z_hem, x, X, ease, p.flare or 0.0)
            if hip_line:
                bent[side].append((3, *(q for u, at in hip_line for q in (u + more, v_hip + at))))
    E = _edges(["hem", "out_low", "out_hip", "out_waist", "waist", "centre", "crotch", "crotch_turn", "crotch_under", "crotch_low", "inseam"])
    v = np.linspace(0.0, L + rise, 60)
    R = float(np.max(np.interp(np.linspace(z_hem, z_top, 60), prof.z, prof.r))) + LAYER_GAP
    widest = max(abs(u) for u, _ in outlines["back"])
    R = max(R, widest / (0.46 * math.pi))
    # Each panel starts with its rows laid around the body's parts: below the crotch around its own
    # leg, so the inseam begins between the legs instead of having to pass between them while sewing,
    # and from the tops of the thighs up around the hips, blending between the two in the crotch. The
    # rings hug the boxes (superellipses), so the two legs' rings do not touch.
    ta = la * 2**0.25 + 0.008
    if X - ta < 0.004:
        raise OutfitError("trousers: the legs are too close together to dress")
    # angles (degrees, 0 = +x, 90 = back) at a row's smallest and largest u
    legs = {("front", "l"): (180.0, 360.0), ("back", "l"): (0.0, 180.0), ("front", "r"): (180.0, 360.0), ("back", "r"): (0.0, 180.0)}
    hips = {("front", "l"): (270.0, 360.0), ("back", "l"): (0.0, 90.0), ("front", "r"): (180.0, 270.0), ("back", "r"): (90.0, 180.0)}
    # the seat ring, just under the hips, starts (or ends) with the crotch extension laid from under
    # the middle of the body out to the front or back
    lead = {("front", "l"): (0.97, 0.0), ("back", "l"): (0.0, 0.97), ("front", "r"): (0.0, 0.97), ("back", "r"): (0.97, 0.0)}
    panels: list[Panel] = []
    laid: list[tuple] = []
    for leg, sx in (("l", 1.0), ("r", -1.0)):
        for side, front in (("front", True), ("back", False)):
            # front panels: u is world x; back panels: u is -x
            sign = sx if front else -sx
            outline = [(sign * xx, vv) for xx, vv in outlines[side]]
            pn = _wrap_panel(f"{side}_{leg}", outline, mat, f, front, R, None, L + rise, z_top - (0.008 if real else 0.0))  # (a crotch is found to the next centimetre up)
            if bent.get(side):
                pn.curves = [(e, sign * a, va, sign * b_, vb) for e, a, va, b_, vb in bent[side]]
            lx, ly, a, b = f.leg_at(f.z_crotch - drop - 0.035)
            leg_ring = (f.cx + sx * lx, ly, a * 2**0.25 + 0.008, b * 2**0.25 + 0.012, *legs[side, leg])
            # each half's ring sits a little to its own side, so the two halves' crotch extensions,
            # which lie on the middle plane, start apart
            hip_ring = (f.cx + sx * 0.004, f.cy, ha, hb, *hips[side, leg])
            seat_ring = (*hip_ring, *lead[side, leg])
            # the seat ring is made deep enough for its widest row, so every row across the crotch is laid
            # on the same path: rows on paths of different depths fold the crotch extension over itself
            widest_row = max(np.subtract(*_row_extent(outline, vv)[::-1]) for vv in np.linspace(L - drop, L, 9))
            d = hb
            while ring_length((*seat_ring[:3], d, *seat_ring[4:])) < widest_row and d < 4 * hb:
                d *= 1.02
            seat_ring = (*seat_ring[:3], d, *seat_ring[4:])
            # down the leg the rows follow the leg, which on a real body leans out towards the feet
            lower = []
            for vv in np.linspace(0.0, L - drop - 0.07, 5) if L - drop - 0.07 > 0.05 else []:
                lx, ly, a, b = f.leg_at(z_hem + vv)
                lower.append((float(vv), f.cx + sx * lx, ly, a * 2**0.25 + 0.008, b * 2**0.25 + 0.012, *legs[side, leg]))
            laid.append((pn, [*lower, (L - drop - 0.035, *leg_ring), (L - drop, *seat_ring)], seat_ring, hip_ring))
            panels.append(pn)
    seams = []
    for leg in ("l", "r"):
        for e in ("out_low", "out_hip", "out_waist", "inseam"):
            seams.append(Seam(f"front_{leg}", E[e], f"back_{leg}", E[e]))
    for side in ("front", "back"):
        for e in ("centre", "crotch", "crotch_turn", "crotch_under", "crotch_low"):
            seams.append(Seam(f"{side}_l", E[e], f"{side}_r", E[e]))
    _orient(panels, seams)
    # the cloth between the legs has to fold through the gap between the thighs: coarser triangles than
    # this lock up there while the waistband draws in
    g = Garment(f"{o.name}_{p.name or 'pants'}", panels, seams, resolution=min(o.resolution, PANTS_MAX_RES), sew_time=0.8)
    for lo_b, hi_b in f.crotch_blends:  # the first that doesn't lay the cloth through itself (it depends on how the mesh's rows fall)
        for pn, rings, seat_ring, hip_ring in laid:
            pn.rings = [*rings, (L + lo_b, *seat_ring), (L + hi_b, *hip_ring)]
        if len(f.crotch_blends) == 1 or not _through_itself(g):
            break
    out.garments.append(g)
    _waistband(g, [(pn.name, E["waist"]) for pn in panels], waist_box, f, out)
    prof.add(lambda vv: z_hem + np.asarray(vv), lambda vv: np.full(np.shape(vv), R), v, np.zeros(len(v)))


def _cape(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built, torso_box: str) -> None:
    mat = p.material or DEFAULT_SHEET["cape"]
    z_top = f.z_shoulder + 0.06
    z_hem = f.hem_z(p.length if p.length != "waist" else "hip")
    k = p.flare if p.flare is not None else 0.3  # sine of the cone's half angle
    k = min(max(k, 0.05), 0.6)
    half_angle = math.radians(62.0)  # covers the back, clear of the arms
    cos_a = math.sqrt(1 - k * k)
    Ls = (z_top - z_hem) / cos_a  # slant length
    r_top = 0.2
    for _ in range(6):
        rho_t = r_top / k
        rho_b = rho_t + Ls
        apex = rho_b
        R0 = k * rho_b
        r_of, z_of = _cone_r(R0, apex), _cone_z(R0, apex, 0.0)
        h_c = Ls
        zoff = z_top - float(z_of(np.array([h_c]))[0])
        v = np.linspace(0.0, h_c, 60)
        need = prof.need(lambda vv: z_of(vv) + zoff, r_of, v)
        if need <= 1.0 + 1e-6:
            break
        r_top *= need * 1.001
    phi = k * half_angle  # flat sector half angle
    n_arc = 8
    hem = [(rho_b * math.sin(a), apex - rho_b * math.cos(a)) for a in np.linspace(-phi, phi, n_arc + 1)]
    top = [(rho_t * math.sin(a), apex - rho_t * math.cos(a)) for a in np.linspace(phi, -phi, n_arc + 1)]
    outline = hem + top
    panel = _wrap_panel("cape", outline, mat, f, False, R0, apex, h_c, z_top)
    g = Garment(f"{o.name}_{p.name or 'cape'}", [panel], [], resolution=o.resolution, sew_time=0.0)
    out.garments.append(g)
    first_top = n_arc + 1  # edges from top[0] to top[-1]
    for e in range(first_top, first_top + n_arc):
        out.attachments.append(Attachment(g.name, f"cape:{e}", torso_box))
    prof.add(lambda vv: z_of(vv) + zoff, r_of, v)


SLOTS = {"left": [100.0, 60.0, 140.0], "right": [-100.0, -60.0, -140.0], "front": [-25.0, 25.0], "back": [180.0, 155.0, -155.0]}
AUTO = [-50.0, 100.0, -110.0, 55.0, 160.0]
ITEM_SIZE = {"pouch": (0.055, 0.025, 0.06), "sheath": (0.02, 0.012, 0.11), "canteen": (0.05, 0.03, 0.075)}
ITEM_DENSITY = {"pouch": 600.0, "sheath": None, "canteen": 1050.0}  # filled pouch, full canteen (kg/m^3 overall)


def _girdle(f: Frame, out: Built, z_lo: float, z_hi: float) -> Callable:
    """The tightest line round a real body and everything on it between two heights, as a radius by angle from the front.

    Tops start open at the sides, where the arms come through: a circle round their fronts would run through the arms.
    """
    from scipy.spatial import ConvexHull

    from .pattern import build_garment

    a = np.linspace(0.0, 2 * math.pi, 48, endpoint=False)
    body = float(np.max(f.body_radius(np.linspace(z_lo, z_hi, 10))))
    pts = [np.column_stack([f.cx + body * np.sin(a), f.cy - body * np.cos(a)])]
    for g in out.garments:
        gm = build_garment(g.panels, g.seams, g.resolution)
        trunk = np.array([not q.name.startswith(("sleeve", "cuff", "hood")) for q in g.panels])[gm.vertex_panel]
        near = trunk & (gm.positions[:, 2] > z_lo - g.resolution) & (gm.positions[:, 2] < z_hi + g.resolution)
        pts.append(gm.positions[near, :2])
    q = np.concatenate(pts)
    q = (q[:, None] + LAYER_GAP * np.column_stack([np.sin(a), np.cos(a)])[None]).reshape(-1, 2)
    q = q[ConvexHull(q).vertices]
    ang = np.arctan2(q[:, 0] - f.cx, f.cy - q[:, 1])
    q = q[np.argsort(ang)]
    edge = np.roll(q, -1, axis=0) - q
    c = np.array([f.cx, f.cy])

    def radius(t):
        d = np.stack([np.sin(t), -np.cos(t)], -1)
        # the hull is convex and holds the middle: the ray leaves through the nearest edge line in front of it
        n = np.column_stack([edge[:, 1], -edge[:, 0]])
        out_ = np.einsum("ij,ij->i", n, q - c)
        n, out_ = n * np.sign(out_)[:, None], np.abs(out_)
        along = np.asarray(d) @ n.T
        return np.min(np.where(along > 1e-12, out_ / np.maximum(along, 1e-12), np.inf), axis=-1)

    return radius


def _under_sleeves(out: Built, f: Frame, girdle: Callable, z_hi: float) -> float:
    """How far a belt must start below its place to pass under the sleeves (a child's arms are close to the waist)."""
    from .pattern import build_garment

    low = z_hi
    for g in out.garments:
        gm = build_garment(g.panels, g.seams, g.resolution)
        sleeve = np.array([q.name.startswith(("sleeve", "cuff")) for q in g.panels])[gm.tri_panel]
        t = gm.positions[gm.triangles[sleeve]]
        if not len(t):
            continue
        w = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)]) / 6.0
        x = np.einsum("wk,tkc->twc", w, t).reshape(-1, 3)
        r = np.hypot(x[:, 0] - f.cx, x[:, 1] - f.cy)
        inside = r < girdle(np.arctan2(x[:, 0] - f.cx, f.cy - x[:, 1])) + LAYER_GAP
        low = min(low, float(x[inside, 2].min(initial=np.inf)) - LAYER_GAP)
    return min(z_hi - low, 0.08)


def _belt(o: Outfit, p: Piece, f: Frame, prof: Profile, out: Built) -> None:
    """A belt round the hips. With a buckle the band is threaded through it, as a real belt is.

    The buckle is a frame (cloth/hardware.py) standing at the front across the belt, its opening along
    the belt, with a prong across the opening. One end of the band is tied to the frame's bar; the band
    goes once round the body and its other end passes out through the opening and on over the first
    end, a little further out. The prong goes through a hole punched in the band where it passes
    through, which is all that holds it, as on a real belt. Sewing shrinks the band to the waist, so the
    belt cinches against the prong. Without a buckle the two ends are sewn together.
    """
    mat = p.material or DEFAULT_SHEET["belt"]
    hb = 0.04
    zc = f.z_hip + hb / 2 + 0.006  # just above the hip ledge it settles on
    z_lo, z_hi = zc - hb / 2, zc + hb / 2
    zz = np.linspace(z_lo, z_hi, 10)
    R = float(np.max(np.interp(zz, prof.z, prof.r))) + LAYER_GAP
    girdle = _girdle(f, out, z_lo, z_hi) if f.arm_path("l") is not None else None
    if girdle is not None:
        drop = _under_sleeves(out, f, girdle, z_hi)
        if drop > 0:
            zc, z_lo, z_hi = zc - drop, z_lo - drop, z_hi - drop
            girdle = _girdle(f, out, z_lo, z_hi)
        R = float(girdle(0.0))
    # cinch to the waist plus room for what lies between (the clothes under it, and the folds they gather into), but never
    # so wide that it could drop over the hips once those folds settle
    waist, hips = f.round_at(zc), max(f.round_at(z) for z in np.linspace(f.z_crotch + 0.01, zc, 16))
    under = sum(max(mats.sheet(q.material).thickness for q in g.panels) for g in out.garments)
    target = waist + min(0.25, max(0.08, 0.6 * (hips - waist))) + 2 * math.pi * under
    up = np.array([0.0, 0.0, 1.0])
    out_v = np.array([0.0, 1.0, 0.0])
    rot = _frame_matrix(np.cross(up, out_v), up, out_v)
    if p.buckle:
        rise, tail, bar, gap = 0.009, 0.07, 0.004, 0.007
        # the band's line: from its tied end just past the buckle, once round the back, out through
        # the buckle (rising by ``rise`` as it comes to the front) and on over its first end
        s_a = gap / R  # angle from the front of the tied end
        phis = np.linspace(s_a, 2 * math.pi + tail / (R + rise), 400)
        ramp = np.clip((phis - (2 * math.pi - 0.45)) / 0.35, 0.0, 1.0)
        r = (R if girdle is None else girdle(phis)) + rise * (3 * ramp**2 - 2 * ramp**3)
        path = np.column_stack([f.cx + r * np.sin(phis), f.cy - r * np.cos(phis)])  # angle 0 = front, +x next
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        L = float(arc[-1]) - 1e-4
        shrink = min(1.0, max(0.3, target / (L - tail)))
        outline = [(-L / 2, 0.0), (L / 2, 0.0), (L / 2, hb), (-L / 2, hb)]
        s_through = float(np.interp(2 * math.pi, phis, arc))  # where the band passes through the frame
        prong, hole = 0.003, 0.007
        panel = Panel("band", outline, position=(f.cx, f.cy + R, z_lo), rotation=rot, material=mat,
                      path=[tuple(round(float(c), 6) for c in q) for q in path],
                      holes=[(round(s_through - L / 2, 6), hb / 2, hole)])  # fmt: skip
        g = Garment(f"{o.name}_belt", [panel], [], resolution=min(o.resolution, 0.02), sew_time=0.6, shrink_weft=shrink)
        out.garments.append(g)
        # the frame: standing across the belt at the front, its opening along the belt (local z = +x),
        # the band's width along local x (up), and the tail centred in its opening (local y = out, -y)
        he = (hb / 2 + bar + 0.004, bar + 0.006, 0.002)
        name = f"{o.name}_buckle"
        frot = euler_from_matrix(np.column_stack([up, -out_v, np.cross(up, -out_v)]))
        out.hardware.append(Hardware(name, (f.cx, f.cy - (R + rise), zc), he, frot, material=p.buckle, shape="frame",
                                     bar=bar, prong=prong))  # fmt: skip
        out.attachments.append(Attachment(g.name, "band:3", name))  # the tied end; the prong holds the rest
        tail_at = phis > 2 * math.pi - 0.45 if girdle is not None else np.hypot(path[:, 0] - f.cx, path[:, 1] - f.cy) > R + 1e-4
    else:
        L = 0.97 * 2 * math.pi * R  # leaves a gap at the front where the ends are sewn
        path = None
        if girdle is not None:
            phis = np.linspace(0.02 * math.pi, 1.98 * math.pi, 400)
            r = girdle(phis)
            path = np.column_stack([f.cx + r * np.sin(phis), f.cy - r * np.cos(phis)])
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
            L, tail_at = float(arc[-1]) - 1e-4, np.zeros(len(phis), bool)
        shrink = min(1.0, max(0.3, target / L))
        outline = [(-L / 2, 0.0), (L / 2, 0.0), (L / 2, hb), (-L / 2, hb)]
        panel = Panel("band", outline, position=(f.cx, f.cy + R, z_lo), rotation=rot, wrap_radius=R, material=mat,
                      path=None if path is None else [tuple(round(float(c), 6) for c in q) for q in path])  # fmt: skip
        g = Garment(f"{o.name}_belt", [panel], [Seam("band", 1, "band", 3)], resolution=min(o.resolution, 0.02),
                    sew_time=0.6, shrink_weft=shrink)  # fmt: skip
        _orient([panel], g.seams)
        out.garments.append(g)
    # belt items: tied to the points of the belt's lower edge behind them
    n = default_edge_counts(outline, g.resolution)[0]
    us = -L / 2 + L * np.arange(n + 1) / n
    if path is None:
        ang_of_u = 180.0 + np.degrees(us / R)  # degrees from the front; u = 0 is at the back, +u towards the right
    else:  # along the threaded band: the angle of its line there (the tail, past a full turn, is left out)
        x, y = np.interp(us + L / 2, arc, path[:, 0]) - f.cx, np.interp(us + L / 2, arc, path[:, 1]) - f.cy
        ang_of_u = np.degrees(np.arctan2(x, -y))
    ang_of_u = (ang_of_u + 180.0) % 360.0 - 180.0
    if path is not None:
        ang_of_u[np.interp(us + L / 2, arc, tail_at.astype(float)) > 0] = np.nan  # never tie an item to the tail
    used: list[float] = []
    for i, it in enumerate(p.items):
        pool = AUTO if it.side == "auto" else SLOTS[it.side]
        ang = next((a for a in pool if all(abs(_adiff(a, u)) > 30 for u in used)), None)
        if ang is None:
            raise OutfitError(f"no room left on the belt for the {it.kind}")
        used.append(ang)
        _item(o, it, i, ang, R if girdle is None else float(girdle(math.radians(ang))), z_lo, g.name, ang_of_u, out, f)


def _adiff(a: float, b: float) -> float:
    return (a - b + 180.0) % 360.0 - 180.0


def _item(o: Outfit, it: Item, i: int, ang: float, R: float, z_belt_lo: float, belt: str, ang_of_u, out: Built, f: Frame):
    he = ITEM_SIZE[it.kind]
    material = it.material or DEFAULT_RIGID[it.kind]
    a = math.radians(ang)
    d = np.array([math.sin(a), -math.cos(a), 0.0])  # outward at this angle
    c = np.array([f.cx, f.cy, 0.0])
    yaw = ang  # turn the item so its thin side faces out
    name = f"{o.name}_{it.kind}{i}"
    ring_he = (0.012, 0.004, 0.010)
    half_w = he[0] if it.kind != "canteen" else ring_he[0]
    reach = math.degrees(half_w / R)
    ks = [k for k, u in enumerate(ang_of_u) if abs(_adiff(u, ang)) <= reach]
    if not ks:
        ks = [int(np.nanargmin(np.abs([_adiff(u, ang) for u in ang_of_u])))]
    if it.kind in ("pouch", "sheath"):
        overlap = 0.02  # the item's top rises this far up the front of the belt
        pos = c + d * (R + 0.006 + he[1]) + np.array([0, 0, z_belt_lo + overlap - he[2]])
        out.hardware.append(Hardware(name, tuple(map(float, pos)), he, (0.0, 0.0, yaw), material=material,
                                     density=ITEM_DENSITY[it.kind]))  # fmt: skip
        out.attachments += [Attachment(belt, f"band:0:{k}", name) for k in ks]
        return
    # canteen: a ring tied to the belt, a short strap from the ring, the canteen on its end
    ring = f"{name}_ring"
    rpos = c + d * (R + 0.006 + ring_he[1]) + np.array([0, 0, z_belt_lo - ring_he[2] + 0.004])
    out.hardware.append(Hardware(ring, tuple(map(float, rpos)), ring_he, (0.0, 0.0, yaw), material="steel"))
    out.attachments += [Attachment(belt, f"band:0:{k}", ring) for k in ks]
    s0 = rpos - np.array([0, 0, ring_he[2] + 0.003])
    s1 = s0 - np.array([0, 0, 0.12])
    across = np.array([math.cos(a), math.sin(a), 0.0])  # tangent to the belt
    strap = f"{name}_strap"
    out.straps.append(Strap(strap, tuple(map(float, s0)), tuple(map(float, s1)), width=0.015, material="leather",
                            across=tuple(map(float, across)), resolution=0.01))  # fmt: skip
    cpos = c + d * (R + 0.006 + he[1]) + np.array([0, 0, s1[2] - he[2] - 0.003])
    out.hardware.append(Hardware(name, tuple(map(float, cpos)), he, (0.0, 0.0, yaw), material=material,
                                 density=ITEM_DENSITY[it.kind]))  # fmt: skip
    out.attachments += [Attachment(strap, "start", ring), Attachment(strap, "end", name)]


ORDER = {"pants": 0, "skirt": 0, "top": 1, "belt": 2, "cape": 3, "scarf": 4}


def build(o: Outfit, f: Frame | None = None) -> tuple[list[AnimatedBox], Built]:
    """Draft, place and connect every piece; inner layers first. ``f``: a frame read off a real body."""
    validate(o)
    f, boxes = mannequin(o, f)
    prof = Profile(f)
    out = Built()
    from . import tailor

    made = tailor.tailored(o)
    tops = sorted((p for p in o.pieces if p.kind == "top"), key=lambda p: p.layer if p.layer is not None else o.pieces.index(p))
    # a coat worn open goes over the belt
    over = tops[-1:] if len(tops) > 1 and tops[-1].opening == "front" and tops[-1].closure in ("none", "clasp") else []
    under = 0.0  # radius of the widest sleeve so far
    for p in sorted(o.pieces, key=lambda p: ORDER[p.kind]):
        if p.kind == "skirt":
            if p.pleats != "none":
                tailor.pleated_skirt(o, p, f, prof, out, f"{o.name}_waist")
            else:
                _skirt(o, p, f, prof, out, f"{o.name}_waist")
                tailor.trim(out.garments[-1], p)
        elif p.kind == "pants":
            _pants(o, p, f, prof, out, f"{o.name}_waist")
            tailor.trim(out.garments[-1], p)
        elif p.kind == "top" and not made:
            _top(o, p, f, prof, out)
            tailor.trim(out.garments[-1], p)
        elif p.kind == "top" and p is next(q for q in o.pieces if q.kind == "top"):  # all of them at once: their sleeves share the arm
            under = tailor.tops(o, [q for q in tops if q not in over], f, prof, out, under)
        elif p.kind == "belt":
            _belt(o, p, f, prof, out)
        if over and p is max((q for q in o.pieces if q.kind != "cape"), key=lambda q: ORDER[q.kind]):
            tailor.belted(f, prof, out)
            tailor.tops(o, over, f, prof, out, under)
    for p in sorted((p for p in o.pieces if p.kind == "cape"), key=lambda p: p.length != "shoulder"):  # a coif goes under a cloak
        if p.around or f.neck_base() is not None:  # (a cape pinned in place stands off a real person's back)
            tailor.cloak(o, p, f, prof, out, f.skin)
        else:
            _cape(o, p, f, prof, out, f"{o.name}_torso")
            tailor.trim(out.garments[-1], p)
    for p in o.pieces:
        if p.kind == "scarf":  # over everything
            tailor.scarf(o, p, f, out)
        elif p.hem == "ragged":
            tailor.ragged(next(g for g in out.garments if g.name == f"{o.name}_{p.name or p.kind}"), out.attachments)
    for g in out.garments:
        if any(mats.SHEETS[q.material].lock for q in g.panels):
            g.contact_offset = max(g.contact_offset, 0.003)  # rings stand out of the sheet
    for i, g in enumerate(out.garments if made else ()):  # the solver keeps them in this order
        g.layer = i
    return boxes, out


def owned(scene: Scene, name: str) -> list[str]:
    """Names of the scene objects an outfit called ``name`` made."""
    return [n for n in scene.object_names() if n.startswith(f"{name}_")]


def character_frame(scene: Scene, o: Outfit) -> Frame | None:
    """For an outfit on a real character: its frame read off the body mesh, with o.body set to its measures."""
    if not o.character:
        return None
    from ..solvers.cloth_bodies import body_frames
    from .fit import mesh_frame

    mc = next((m for m in scene.mesh_colliders if m.name == o.character), None)
    who = next((c for c in scene.characters if c.name == o.character), None)
    if mc is not None:
        times, frames, tris, _ = body_frames(dc_replace(mc, hold=0.0))
    elif who is not None:  # a person made in the app: cut around their body at rest, fitted to the shot afterwards
        from .worn import body_mesh

        try:
            skin, tris = body_mesh(who)
        except (OSError, ValueError) as e:
            raise OutfitError(f"cannot dress {o.character!r}: {e}") from None
        times, frames = np.zeros(1), (skin + np.asarray(who.position, float))[None]
    else:
        raise OutfitError(f"nobody named {o.character!r} in the scene; make a person, or add a body with import_character")
    if o.motion != "still":
        raise OutfitError("an outfit on a real character is dressed still; the character's own animation moves it")
    try:
        f, m = mesh_frame(frames[0], tris)
    except ValueError as e:
        raise OutfitError(f"cannot measure {o.character!r}: {e}") from None
    if f.arm_path("l") is None:
        for p in o.pieces:
            if p.kind == "top" and p.sleeves in ("elbow", "forearm", "long"):
                # without the arm's own line a sleeve starts as a straight tube, which a bent elbow leaves
                raise OutfitError(f"{o.character!r}: its arms could not be followed, so {p.sleeves} sleeves cannot be laid; use short or none")
    m.pop("levels")
    o.body = Body(**{**m, "position": tuple(m["position"])})
    f.motion = (mc, times, frames) if len(times) > 1 else None
    f.wearer = who if mc is None else None
    f.skin = frames[0]
    if f.wearer is not None and who is not None and who.armor and all(p.kind in ("cape", "scarf") for p in o.pieces):  # cut to go over the plates
        from .worn import _alone, plates

        f.skin = np.concatenate([f.skin, plates(who, _alone(who, []), [0.0])[0][0] + np.asarray(who.position, float)])
    return f


def _best_fit(rest: np.ndarray, cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation taking centred ``rest`` points onto ``cur`` (Kabsch)."""
    c = cur.mean(0)
    h = rest.T @ (cur - c)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, c


def follow_body(boxes: list[AnimatedBox], mc, times: np.ndarray, frames: np.ndarray, hold: float) -> None:
    """Key the anchor boxes to ride an animated body: hold the first pose for ``hold`` seconds (the
    outfit is sewn on then), then follow the shot.

    Each box takes the rigid motion that best fits the body's points around it (the torso's for the
    torso box, the hips' for the pelvis box), so a waistband slid onto the waist anchor, or a cape
    pinned to the torso anchor, goes where that part of the body goes.
    """
    mc.hold = float(hold)
    t = np.concatenate([[0.0], np.asarray(times, float) + hold])
    rest = frames[0]
    for b in boxes:
        c = np.asarray(b.keys[0].position, float)
        he = np.asarray(b.half_extents, float)
        reach = 2.5 * max(he[0], he[1]) + 0.05
        near = (np.abs(rest[:, 2] - c[2]) <= he[2] + 0.01) & (np.hypot(rest[:, 0] - c[0], rest[:, 1] - c[1]) < reach)
        if near.sum() < 4:
            raise OutfitError(f"cannot follow the body around {b.name!r}: too few of its points are near it")
        r0 = rest[near]
        m0 = r0.mean(axis=0)
        keys = [Keyframe(0.0, b.keys[0].position, b.keys[0].rotation)]
        for tk, fk in zip(t[1:], frames, strict=True):
            r, ctr = _best_fit(r0 - m0, fk[near])
            pos = r @ (c - m0) + ctr
            rot = euler_from_matrix(r @ euler_matrix(b.keys[0].rotation))
            keys.append(Keyframe(round(float(tk), 6), tuple(round(float(v), 6) for v in pos), tuple(round(float(v), 4) for v in rot)))
        b.keys = keys


def _onto(who, boxes: list[AnimatedBox], b: Built) -> None:
    """Hold to a person what was drafted to hold to the mannequin's boxes: the same places, on their own body."""
    at = {x.name: np.asarray(x.keys[0].position, float) - np.asarray(who.position, float) for x in boxes}
    turn = {x.name: euler_matrix(x.keys[0].rotation) for x in boxes}
    for a in b.attachments:
        if a.target in at:
            if a.slide_to is not None:
                x, y, z = turn[a.target] @ np.asarray(a.slide_to, float) + at[a.target]
                a.slide_to = (round(float(x), 5), round(float(y), 5), round(float(z), 5))
            a.target = who.name


def _coloured(scene: Scene, o: Outfit, made: set[str]) -> None:
    """Each piece in its colour, as the object's look, where it can be changed like anything else's."""
    from ..core import scene_objects as SO

    looks = {f"{o.name}_{p.name or p.kind}": None if p.colour is None else {"colour": list(p.colour)} for p in o.pieces}
    graph = dict(scene.graph or {"nodes": {}, "links": []})
    for name in made & set(looks):
        SO.put(graph, name, look=looks[name])
    if graph != (scene.graph or {"nodes": {}, "links": []}):
        scene.graph = graph


def dress(scene: Scene, o: Outfit, replace: bool = True) -> dict:
    """Add the mannequin (or, on a real character, its hidden anchors) and the outfit to ``scene``."""
    from .tailor import topstitch
    from .worn import make_room, room_worn
    from .worn import shift as move_pieces

    f = character_frame(scene, o)
    boxes, b = build(o, f)
    motion = getattr(f, "motion", None)
    if motion is not None:  # an animated character: sew the outfit on its first pose, then play the shot
        mc, times, frames = motion
        follow_body(boxes, mc, times, frames, max((g.sew_time for g in b.garments), default=0.0) + 0.5)
        b.notes.append(f"{mc.name!r} holds its first pose for {mc.hold:.1f} s while the outfit is sewn on, then its shot plays")
    who = getattr(f, "wearer", None)
    if who is not None:
        _onto(who, boxes, b)
        boxes = []
        colours = {f"{o.name}_{p.name or p.kind}": p.colour for p in o.pieces}
        for g in b.garments:
            topstitch(g, colours.get(g.name))
        from ..character.outfits import OUTFITS

        ready = set(OUTFITS.get(who.outfit.get("outfit", ""), {}).get("pieces", {})) - set(who.outfit.get("without", []))
        if ready - {"boots", "shoes"}:  # (shoes go with sewn clothes)
            b.notes.append(f"{who.name!r} also wears the ready outfit {who.outfit.get('outfit', '')!r}, which is not simulated and shows through; "
                           "take it off with character_outfit(outfit=\"none\")")  # fmt: skip
    other = next((r["character"] for r in scene.outfits if r["name"] == o.name and (who is None or r["character"] != who.name)), None)
    if other is not None:
        raise OutfitError(f"{o.name!r} is what {other!r} wears; give this outfit another name")
    was = [r for r in scene.outfits if r["name"] == o.name or (who is not None and r["character"] == who.name)]
    room = room_worn(scene, who.name) if who is not None else None
    joined = [n for r in was for n in r.get("joined", []) if n in r["pieces"] and n in scene.object_names()]  # placed by hand
    old = [n for r in was for n in r["pieces"] if n in scene.object_names() and n not in joined] if was else owned(scene, o.name)
    if old and not replace:
        raise OutfitError(f"the scene already holds {o.name!r}; pass replace or pick another name")
    scene.outfits = [r for r in scene.outfits if not any(r is w for w in was)]  # first: the arms stay up while clothes are changed
    for n in old:
        scene.remove(n)
    gone = set(old)
    scene.attachments = [a for a in scene.attachments if a.object not in gone]
    new = [*boxes, *b.garments, *b.straps, *b.hardware]
    taken = set(scene.object_names())
    for obj in new:
        if obj.name in taken:
            raise OutfitError(f"object {obj.name!r} already exists")
        scene.add(obj)
    scene.attachments += b.attachments
    _coloured(scene, o, {g.name for g in b.garments})
    source = "anim" if who is None else "character"
    if not any(r["source"] == source and r["target"] == "cloth" for r in scene.coupling):
        scene.coupling.append({"source": source, "target": "cloth", "mode": "one_way"})
    if who is not None:
        if joined:
            by = np.asarray(who.position, float) - np.asarray(was[0]["at"], float)
            move_pieces(scene.garments, scene.straps, scene.hardware, set(joined), by)
            b.notes.append(f"{', '.join(joined)}: placed by hand, so kept with the new outfit")
        scene.outfits.append({"name": o.name, "character": who.name, "at": [float(v) for v in who.position], "spec": o.to_dict(),
                              "pieces": [*(x.name for x in new), *joined], "joined": joined, "fit": {}})
        make_room(scene, who.name, room)
    return {
        "outfit": o.to_dict(),
        "body": [x.name for x in boxes],
        "garments": [g.name for g in b.garments],
        "straps": [s.name for s in b.straps],
        "hardware": [h.name for h in b.hardware],
        "attachments": len(b.attachments),
        "notes": b.notes,
    }


def clearance(scene: Scene, h: float | None = None) -> dict:
    """Start-pose clearances: the closest points between different cloth objects, and cloth inside a body box.

    A contact solver refuses a start pose with overlaps, so ``dress`` is checked with this in the tests.
    """
    from scipy.spatial import cKDTree

    from .pattern import build_garment

    pts, owner = [], []
    for g in scene.garments:
        gm = build_garment(g.panels, g.seams, h or g.resolution)
        pts.append(gm.positions)
        owner += [g.name] * len(gm.positions)
    for s in scene.straps:
        pts.append(np.linspace(s.start, s.end, 10))
        owner += [s.name] * 10
    x = np.concatenate(pts)
    owner = np.array(owner)
    tree = cKDTree(x)
    worst_pair = (np.inf, None)
    for i, j in tree.query_pairs(0.05):
        if owner[i] != owner[j]:
            d = float(np.linalg.norm(x[i] - x[j]))
            if d < worst_pair[0]:
                worst_pair = (d, (owner[i], owner[j]))
    inside = []
    for box in scene.animated_boxes:
        k = box.keys[0]
        local = (x - np.asarray(k.position)) @ euler_matrix(k.rotation)
        hit = np.all(np.abs(local) < np.asarray(box.half_extents) + 0.003, axis=1)
        if hit.any():
            inside += [(box.name, n) for n in sorted(set(owner[hit]))]
    return {"closest": worst_pair[0], "between": worst_pair[1], "inside": inside}
