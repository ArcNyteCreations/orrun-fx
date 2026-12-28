# SPDX-License-Identifier: GPL-3.0-or-later
"""Plain English to an outfit spec.

    parse_outfit("a knee-length linen tunic with long sleeves, a leather belt with a brass buckle,
                  a pouch and a knife, and a wool cloak")

The parser is small and predictable on purpose: it knows garment, length,
sleeve, neckline, fit and material words, applies modifiers to the piece they
follow, and reports every word it did not use, so an agent (or a person) can
see what was left out and fill the spec in directly. An agent that reads a
picture writes the spec itself; the schema is in docs/CLOTH.md.
"""

from __future__ import annotations

import re
from typing import Any

from ..character.outfits import COLOURS
from .outfit import DEFAULT_SHEET, MOST_TOPS, Item, Outfit, Piece, validate

# garment word -> (kind, defaults)
GARMENTS: dict[str, tuple[str, dict]] = {
    "shirt": ("top", {"length": "hip"}),
    "blouse": ("top", {"length": "hip", "material": "silk"}),
    "top": ("top", {"length": "hip"}),
    "tee": ("top", {"length": "hip", "sleeves": "short", "material": "cotton"}),
    "tshirt": ("top", {"length": "hip", "sleeves": "short", "material": "cotton"}),
    "tunic": ("top", {"length": "thigh"}),
    "smock": ("top", {"length": "thigh", "fit": "loose"}),
    "chemise": ("top", {"length": "knee"}),
    "jerkin": ("top", {"length": "hip", "sleeves": "none", "material": "leather"}),
    "vest": ("top", {"length": "hip", "sleeves": "none"}),
    "waistcoat": ("top", {"length": "hip", "sleeves": "none", "material": "wool"}),
    "jacket": ("top", {"length": "hip", "material": "canvas"}),
    "coat": ("top", {"length": "knee", "material": "wool"}),
    "dress": ("top", {"length": "knee"}),
    "gown": ("top", {"length": "ankle", "fit": "loose"}),
    "robe": ("top", {"length": "ankle", "fit": "loose"}),
    "gambeson": ("top", {"length": "thigh", "material": "canvas", "quilt": 0.035, "opening": "front", "closure": "buttons", "collar": "stand", "fit": "fitted"}),
    "doublet": ("top", {"length": "hip", "material": "wool", "opening": "front", "closure": "buttons", "collar": "stand", "fit": "fitted"}),
    "tabard": ("top", {"length": "knee", "sleeves": "none", "sides": "open"}),
    "surcoat": ("top", {"length": "calf", "sleeves": "none"}),
    "cardigan": ("top", {"length": "hip", "material": "wool", "opening": "front", "closure": "buttons", "neckline": "v"}),
    "kaftan": ("top", {"length": "ankle", "fit": "loose"}),
    "hoodie": ("top", {"length": "hip", "material": "cotton", "hood": True}),
    "parka": ("top", {"length": "thigh", "material": "canvas", "hood": True, "fit": "loose"}),
    "anorak": ("top", {"length": "hip", "material": "canvas", "hood": True}),
    "skirt": ("skirt", {"length": "knee"}),
    "trousers": ("pants", {}),
    "pants": ("pants", {}),
    "slacks": ("pants", {"material": "wool"}),
    "jeans": ("pants", {"material": "denim"}),
    "breeches": ("pants", {"length": "knee"}),
    "culottes": ("pants", {"length": "calf", "fit": "loose"}),
    "shorts": ("pants", {"length": "thigh"}),
    "leggings": ("pants", {"fit": "fitted", "material": "spandex"}),
    "kilt": ("skirt", {"length": "knee", "material": "wool", "fit": "fitted", "pleats": "knife"}),
    "cape": ("cape", {"length": "hip"}),
    "mantle": ("cape", {"length": "hip"}),
    "cloak": ("cape", {"length": "knee"}),
    "hauberk": ("top", {"length": "knee", "material": "mail", "fit": "fitted"}),
    "haubergeon": ("top", {"length": "thigh", "sleeves": "elbow", "material": "mail", "fit": "fitted"}),
    "byrnie": ("top", {"length": "hip", "sleeves": "short", "material": "mail", "fit": "fitted"}),
    "chausses": ("pants", {"material": "mail", "fit": "fitted"}),
    "coif": ("cape", {"name": "coif", "length": "shoulder", "material": "mail", "around": True, "hood": True}),
    "scarf": ("scarf", {}),
    "snood": ("scarf", {}),
    "belt": ("belt", {}),
    "girdle": ("belt", {}),
    "sash": ("belt", {"material": "silk", "buckle": None}),
}
ITEMS = {
    "pouch": "pouch", "purse": "pouch", "bag": "pouch", "satchel": "pouch",
    "knife": "sheath", "dagger": "sheath", "sheath": "sheath", "scabbard": "sheath", "tool": "sheath",
    "holster": "sheath", "wrench": "sheath", "hammer": "sheath",
    "canteen": "canteen", "flask": "canteen", "waterskin": "canteen", "bottle": "canteen",
}  # fmt: skip
SHEET_WORDS = {
    "cotton": "cotton", "linen": "linen", "wool": "wool", "woolen": "wool", "woollen": "wool", "felt": "wool",
    "silk": "silk", "satin": "silk", "silken": "silk", "denim": "denim", "leather": "leather", "canvas": "canvas",
    "nylon": "cryosuit_shell", "spandex": "spandex", "lycra": "spandex", "rubber": "rubber", "webbing": "nylon_webbing",
    "chainmail": "mail", "mail": "mail", "maille": "mail", "ringmail": "mail",
}  # fmt: skip
RIGID_WORDS = {
    "brass": "brass", "gold": "brass", "golden": "brass", "bronze": "brass", "steel": "steel", "iron": "steel",
    "silver": "steel", "metal": "steel", "aluminium": "aluminium", "aluminum": "aluminium", "tin": "aluminium",
    "titanium": "titanium", "plastic": "plastic", "wood": "wood", "wooden": "wood", "leather": "leather",
}  # fmt: skip
LENGTH_WORDS = {
    "cropped": "waist", "waist": "waist", "hip": "hip", "thigh": "thigh", "mini": "thigh", "knee": "knee",
    "midi": "calf", "calf": "calf", "tea": "calf", "ankle": "ankle", "floor": "ankle", "maxi": "ankle", "full": "ankle",
}  # fmt: skip
FIT_WORDS = {
    "fitted": "fitted", "tight": "fitted", "slim": "fitted", "narrow": "fitted", "pencil": "fitted", "straight": "fitted",
    "loose": "loose", "baggy": "loose", "flowing": "loose", "oversized": "loose", "flared": "loose", "full": "loose",
    "regular": "regular",
}  # fmt: skip
NECK_WORDS = {"v": "v", "vneck": "v", "round": "round", "crew": "round", "scoop": "round", "boat": "boat", "bateau": "boat", "wide": "boat"}
SIDE_WORDS = {"left": "left", "right": "right", "front": "front", "back": "back"}
UNSUPPORTED = {
    "hat", "boots", "shoes", "sandals", "gloves", "armor", "armour", "necklace", "helmet", "mask", "socks",
    "apron", "harness", "backpack", "bandolier",
}  # fmt: skip
HEM_WORDS = {"ragged", "torn", "tattered", "tatters", "frayed", "shredded"}
HOOD_WORDS = {"hood", "hooded", "cowl"}
COLLAR_WORDS = {"collar", "collared", "mandarin", "nehru", "band"}
OPEN_WORDS = {"open", "unbuttoned", "unzipped"}
BUTTON_STYLES = {"horn": "horn_button", "wood": "wood_button", "wooden": "wood_button", "bone": "bone_button", "brass": "brass_button",
                 "gold": "brass_button", "golden": "brass_button", "pewter": "pewter_button", "silver": "pewter_button", "steel": "pewter_button"}  # fmt: skip
COUNTS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12}
MADE_WORDS = {"button", "buttons", "buttoned", "toggle", "toggles", "zip", "zipper", "zipped", "pocket", "pockets", "cuff", "cuffs", "cuffed",
              "binding", "bound", "trim", "trimmed", "edged", "edging", "quilted", "quilting", "padded", "clasp", "clasped"}  # fmt: skip
COLOUR_WORDS = {"gray": "grey", "crimson": "red", "scarlet": "red", "burgundy": "wine", "maroon": "wine", "tan": "sand", "beige": "sand", "ivory": "cream",
                "violet": "purple", "yellow": "mustard"}  # fmt: skip
SHADES = {"dark": 0.35, "darker": 0.35, "light": 1.0, "pale": 1.0}
BACK_WORDS = {"thrown", "swept"}
RISE_WORDS = {"high": "high", "highwaisted": "high", "low": "low", "lowrise": "low", "hipster": "low", "mid": "mid"}
LOWER = ("skirt", "pants")
STOP = {
    "a", "an", "the", "and", "with", "plus", "of", "on", "in", "at", "to", "her", "his", "their", "its", "some", "length",
    "sleeve", "sleeves", "sleeved", "neck", "neckline", "necked", "buckle", "fit", "cut", "wearing", "wears", "worn",
    "over", "under", "hanging", "from", "by", "side", "made", "character", "outfit", "simple", "plain", "line",
    "is", "has", "who", "that", "dressed", "one", "pair", "style", "rise", "waisted", "up", "down",
}  # fmt: skip
LONG = {"top": "knee", "skirt": "ankle", "cape": "ankle", "pants": "ankle"}
SHORT = {"top": "waist", "skirt": "thigh", "cape": "hip", "pants": "thigh"}


def _words(text: str) -> list[str]:
    t = text.lower().replace("t-shirt", "tshirt").replace("v-neck", "vneck").replace("a-line", "flared")
    t = re.sub(r"high[- ]waist(ed)?", "highwaisted", t)
    t = re.sub(r"low[- ]rise", "lowrise", t)
    t = re.sub(r"[-/]", " ", t)
    t = re.sub(r"\b(chain|ring) ?(mail|maille)\b", "mail", t)
    return re.findall(r"[a-z]+", t)


def _clauses(text: str) -> list[list[str]]:
    text = re.sub(r"\b(edged|bound|trimmed) (?:with|in) ([\w -]+?)\s*(?=[,;.]|\b(?:and|with|plus|over|under)\b|$)", r", \2 binding, ", text.lower())
    parts = re.split(r",|;|\.|\band\b|\bwith\b|\bplus\b|\bover\b|\bunder\b", text.lower())
    return [w for w in (_words(p) for p in parts) if w]


def _colour(words: list[str], piece: Piece) -> list[str]:
    """The colour a piece is said to be: a colour, two words of one ("dark brown"), or a darker or lighter shade of it or of its cloth. The words used."""
    from ..look import LIBRARY
    from . import materials as mats

    names = [COLOUR_WORDS.get(w, w) for w in words]
    i = next((i for i, n in enumerate(names) if n in COLOURS or n in SHADES), None)
    if i is None:
        return []
    pair = " ".join(names[i : i + 2])
    if pair in COLOURS:
        piece.colour = COLOURS[pair]
        return words[i : i + 2]
    if names[i] in COLOURS:
        piece.colour = COLOURS[names[i]]
        return [words[i]]
    used, own = [words[i]], None
    if i + 1 < len(names) and names[i + 1] in COLOURS:
        used, own = words[i : i + 2], COLOURS[names[i + 1]]
    if own is None:
        if names[i] == "light":  # a light linen shirt: how heavy it is
            return []
        cloth = next((SHEET_WORDS[w] for w in words if w in SHEET_WORDS), None) or piece.material or DEFAULT_SHEET[piece.kind]
        look = LIBRARY.get(mats.sheet(cloth).look or cloth)
        own = (0.6, 0.55, 0.48) if look is None else look.display_rgb()
    share = SHADES[names[i]]
    r, g, b = (round(v * share if share < 1 else 0.5 * (1.0 + v), 4) for v in own)
    piece.colour = (r, g, b)
    return used


SHIRTS = ("shirt", "blouse", "coat", "jacket")  # their collar folds over; elsewhere it stands


def _made(piece: Piece, words: list[str], head: str | None) -> list[str]:
    """How a piece is made (openings, buttons, cuffs, pockets, pleats, quilting, bound edges): sets it and returns the words used."""
    has = set(words)
    out: list[str] = []

    def take(*names: str) -> bool:
        got = [w for w in words if w in names]
        out.extend(got)
        return bool(got)

    if piece.kind == "top":
        if "open" in words and has & {"side", "sides"}:  # sewn at the shoulders only, like a tabard
            piece.sides, piece.sleeves, piece.opening = "open", "none", "none"
            take("open", "side", "sides")
        elif piece.sides != "open" and take(*OPEN_WORDS):
            piece.opening, piece.closure = "front", "none"
            take("front")
        elif piece.sides != "open" and take("button", "buttons", "buttoned", "toggle", "toggles"):
            piece.opening, piece.closure = "front", "buttons"
            count = next((w for w in words if w in COUNTS and COUNTS[w] > 1), None)
            if count and has & {"buttons", "toggles"}:
                piece.buttons = COUNTS[count]
                out.append(count)
            style = next((w for w in words if w in BUTTON_STYLES), None)
            if has & {"toggle", "toggles"}:
                piece.button_style = "wood_toggle"
            elif style and head is None:
                piece.button_style = BUTTON_STYLES[style]
            if style and head is None:
                out.append(style)
        elif piece.sides != "open" and take("zip", "zipper", "zipped"):
            piece.opening, piece.closure = "front", "zipper"
        if has & {"cuff", "cuffs", "cuffed"} and piece.sleeves in ("elbow", "forearm", "long"):
            piece.cuffs = "turned" if has & {"turned", "folded"} else "band"
            take("cuff", "cuffs", "cuffed", "turned", "folded")
        if take("pocket", "pockets"):
            count = next((w for w in words if w in COUNTS), None)
            piece.pockets = min(COUNTS[count], 4) if count else 2
            if count:
                out.append(count)
        if take("quilted", "quilting", "padded"):
            piece.quilt = piece.quilt or 0.035
    if piece.kind == "skirt" and take("pleat", "pleats", "pleated"):
        piece.pleats = "box" if take("box") else "knife"
        take("knife")
    if piece.kind == "cape" and has & BACK_WORDS and not has & {"hood", "hooded"}:  # (then it is the hood that is thrown back)
        piece.swept = True
        take(*BACK_WORDS, "back", "behind", "shoulder", "shoulders", "arms")
    if piece.kind == "cape" and has & {"clasp", "clasped"}:
        piece.around = True
        take("clasp", "clasped")
        metal = next((w for w in words if w in RIGID_WORDS), None) if head is None else None
        if metal:
            piece.button_style = "brass_clasp" if RIGID_WORDS[metal] == "brass" else "steel_clasp"
            out.append(metal)
    if head is None and piece.kind in ("top", "cape") and has & {"binding", "bound", "trim", "trimmed", "edged", "edging"}:
        cloth = next((w for w in words if w in SHEET_WORDS), None)
        piece.binding = SHEET_WORDS[cloth] if cloth else "leather"
        take("binding", "bound", "trim", "trimmed", "edged", "edging", "edge", "edges", *([cloth] if cloth else []))
    return out


def parse_outfit(text: str, name: str = "character") -> tuple[Outfit, dict]:
    """An ``Outfit`` from a sentence, and a report of what was used, assumed and ignored."""
    pieces: list[Piece] = []
    used: list[str] = []
    ignored: list[str] = []
    notes: list[str] = []
    first_top = ""
    called: dict[int, str] = {}  # the garment word of each piece

    def last(kind: str | None = None) -> Piece | None:
        for p in reversed(pieces):
            if kind is None or p.kind == kind:
                return p
        return None

    for words in _clauses(text):
        head = next((w for w in words if w in GARMENTS), None)
        if head is None and (last() is None or len(set(words) - STOP) == 1):  # "in chainmail": the shirt of it
            m = next((i for i, w in enumerate(words) if SHEET_WORDS.get(w) == "mail"), None)
            if m is not None:
                head = words[m] = "hauberk"
        item = next((w for w in words if w in ITEMS), None)
        sleeve_clause = any(w.startswith("sleeve") for w in words) or "sleeveless" in words
        neck_clause = any(w in ("neck", "neckline", "necked", "vneck") for w in words)
        buckle_clause = "buckle" in words
        piece: Piece | None = None
        if head:
            kind, words_for = GARMENTS[head]
            defaults: dict[str, Any] = dict(words_for)
            alike = [p for p in pieces if p.kind == kind]
            if kind == "top" and 0 < len(alike) < MOST_TOPS and head not in [first_top, *(p.name for p in alike)]:  # worn in layers
                defaults = {**defaults, "name": head}
                if alike[0].name is None:
                    alike[0].name = first_top
            elif kind == "cape" and len(alike) == 1 and "coif" in (head, alike[0].name):  # a coif under a cloak
                defaults = {**defaults, "name": head, "around": True}
                alike[0].around = True
                alike[0].name = alike[0].name or "cloak"
            elif alike:
                notes.append(f"a second {kind} ({head}) was left out: " + (f"up to {MOST_TOPS} different tops go together" if kind == "top" else f"one {kind} per outfit"))
                ignored.append(head)
                continue
            if kind in LOWER and any(p.kind in LOWER for p in pieces):
                notes.append(f"{head} was left out: trousers and a skirt together are not supported yet")
                ignored.append(head)
                continue
            piece = Piece(kind=kind, **defaults)
            if kind == "top" and not alike:
                first_top = head
            pieces.append(piece)
            called[id(piece)] = head
            used.append(head)
        elif item:
            belt = last("belt")
            if belt is None:
                belt = Piece(kind="belt")
                pieces.append(belt)
                notes.append(f"added a leather belt to carry the {item}")
            side = next((SIDE_WORDS[w] for w in words if w in SIDE_WORDS), "auto")
            mat = next((RIGID_WORDS[w] for w in words if w in RIGID_WORDS), None)
            belt.items.append(Item(ITEMS[item], material=mat, side=side))
            used.append(item)
            used += [w for w in words if w in SIDE_WORDS or w in RIGID_WORDS]
            ignored += [w for w in words if w not in ITEMS and w not in SIDE_WORDS and w not in RIGID_WORDS and w not in STOP]
            continue
        elif sleeve_clause or neck_clause:
            piece = last("top")
        elif buckle_clause:
            piece = last("belt")
        elif any(w in MADE_WORDS or w in COLLAR_WORDS for w in words) or "pleats" in words:
            piece = last("skirt" if "pleats" in words else "cape" if "clasp" in words and last("cape") else "top") or last()
        else:
            piece = last()
        if piece is None:
            ignored += [w for w in words if w not in STOP]
            continue
        made = _made(piece, words, head)
        if head or all(w in STOP or w in COLOURS or w in COLOUR_WORDS or w in SHADES for w in words):  # "with light stitching" is not the shirt's colour
            made += _colour(words, piece)
        used += made
        for i, w in enumerate(words):
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if w == head or w in made:
                continue
            if w in UNSUPPORTED:
                ignored.append(w)
                notes.append(f"{w}: not supported yet")
            elif w in HEM_WORDS and piece.kind in ("top", "skirt", "cape"):
                piece.hem = "ragged"
                used.append(w)
            elif w in HOOD_WORDS:
                if piece.kind == "cape" or (piece.kind == "top" and piece.collar == "none"):
                    piece.around = piece.kind == "cape"  # a hooded cloak goes all round
                    piece.hood = True
                    used.append(w)
                else:
                    ignored.append(w)
                    notes.append(f"{w}: hoods go on tops and cloaks (not on a {piece.kind}, nor with a collar)")
            elif w in COLLAR_WORDS or (w == "stand" and nxt == "collar"):
                if piece.kind == "top" and not piece.hood:
                    piece.collar = "shirt" if called.get(id(piece)) in SHIRTS else "stand"
                    used.append(w)
                else:
                    ignored.append(w)
                    notes.append(f"{w}: collars go on tops for now (not on a {piece.kind}, nor with a hood)")
            elif w in RISE_WORDS and piece.kind in LOWER and (w not in ("high", "low", "mid") or nxt in ("rise", "waisted", "waist")):
                piece.rise = RISE_WORDS[w]
                used.append(w)
            elif sleeve_clause and w in FIT_WORDS and piece.kind == "top":
                piece.sleeve_fit = FIT_WORDS[w]
                used.append(w)
            elif w == "sleeveless" or (w == "no" and nxt.startswith("sleeve")):
                piece.sleeves = "none"
                used.append(w)
            elif sleeve_clause and w in ("long", "short", "elbow", "forearm", "three", "quarter"):
                piece.sleeves = {"long": "long", "short": "short", "elbow": "elbow"}.get(w, "forearm")
                used.append(w)
            elif w in NECK_WORDS and (neck_clause or w == "vneck"):
                piece.neckline = NECK_WORDS[w]
                used.append(w)
            elif buckle_clause and piece.kind == "belt" and w in RIGID_WORDS:
                piece.buckle = RIGID_WORDS[w]
                used.append(w)
            elif w in ("buckleless", "unbuckled") or (w == "no" and nxt == "buckle"):
                piece.buckle = None
                used.append(w)
            elif w in SHEET_WORDS and not buckle_clause:
                piece.material = SHEET_WORDS[w]
                used.append(w)
            elif w in LENGTH_WORDS and piece.kind != "belt" and not (w == "full" and nxt != "length"):
                piece.length = LENGTH_WORDS[w]
                used.append(w)
            elif w in ("long", "short") and piece.kind in LONG:
                dress_like = head in ("dress", "gown", "robe", "kaftan", "chemise", "coat")
                piece.length = "ankle" if (w == "long" and dress_like) else (LONG if w == "long" else SHORT)[piece.kind]
                used.append(w)
            elif w in FIT_WORDS:
                piece.fit = FIT_WORDS[w]
                used.append(w)
            elif w not in STOP and w not in ("no",):
                ignored.append(w)
    if not pieces:
        raise ValueError("no garment found in the description; try words like tunic, dress, skirt, cloak or belt")
    out = Outfit(name=name, pieces=pieces)
    validate(out)
    return out, {"used": used, "ignored": sorted(set(ignored)), "notes": notes}
