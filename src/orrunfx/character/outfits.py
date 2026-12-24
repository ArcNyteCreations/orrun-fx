# SPDX-License-Identifier: GPL-3.0-or-later
"""The ready outfits, as plain numbers (``wardrobe.py`` cuts them). Pieces are listed from the skin outwards: a shirt before
the trousers is tucked in, after them it hangs over. Nothing here is underwear or swimwear, so each suits any age."""

from __future__ import annotations

COLOURS = {  # sRGB 0..1
    "white": (0.93, 0.92, 0.89), "cream": (0.90, 0.84, 0.70), "sand": (0.76, 0.66, 0.50), "brown": (0.36, 0.24, 0.16),
    "dark brown": (0.20, 0.13, 0.09), "black": (0.07, 0.07, 0.08), "charcoal": (0.20, 0.21, 0.23), "grey": (0.52, 0.53, 0.55),
    "navy": (0.10, 0.14, 0.27), "blue": (0.20, 0.36, 0.62), "sky": (0.55, 0.71, 0.86), "teal": (0.10, 0.40, 0.42),
    "green": (0.20, 0.42, 0.24), "olive": (0.36, 0.38, 0.20), "forest": (0.11, 0.24, 0.16), "mustard": (0.78, 0.56, 0.16),
    "orange": (0.82, 0.40, 0.14), "rust": (0.56, 0.24, 0.13), "red": (0.66, 0.12, 0.12), "wine": (0.34, 0.07, 0.13),
    "pink": (0.88, 0.62, 0.66), "purple": (0.36, 0.20, 0.46), "lilac": (0.70, 0.62, 0.82), "denim blue": (0.19, 0.27, 0.42),
}  # fmt: skip
FABRICS = ("cotton", "linen", "wool", "denim", "silk", "leather", "canvas", "spandex", "polyester", "rubber")

# every setting of each kind of piece, with its usual value (limits: wardrobe.LIMITS)
_TOP = {"make": "top", "sleeve": 0.56, "hem": 0.24, "ease": 0.012, "flare": 0.0, "neck": "round"}
_LEGS = {"make": "legs", "leg": 1.88, "rise": 0.0, "ease": 0.010, "flare": 0.0}
_SKIRT = {"make": "skirt", "to": 1.0, "rise": 0.0, "ease": 0.008, "flare": 0.5, "folds": 0.6, "open": 0.0}
_SHOES = {"make": "shoes", "top": 0.10, "ease": 0.002, "sole": 0.013}
PIECES: dict[str, dict] = {
    "top": _TOP,
    "trousers": _LEGS,
    "skirt": _SKIRT,
    "shoes": _SHOES,
    "boots": {**_SHOES, "top": 0.62, "ease": 0.006, "sole": 0.018},
    "cloak": {"make": "cloak", "to": 1.45, "ease": 0.02, "flare": 0.45, "folds": 0.7, "open": 95.0},
    "belt": {"make": "belt", "wide": 0.036, "rise": 0.0},
    "scarf": {"make": "scarf", "wide": 0.055},
}


def _p(kind: str, colour: str, fabric: str, **more) -> dict:
    return {"kind": kind, "colour": colour, "fabric": fabric, **more}


_TRAINERS = _p("shoes", "white", "canvas", ease=0.006, sole=0.022)
_LEATHER_SHOES = _p("shoes", "dark brown", "leather")
OUTFITS: dict[str, dict] = {
    "t-shirt and jeans": {"about": "everyday", "pieces": {
        "trousers": _p("trousers", "denim blue", "denim"), "top": _p("top", "sky", "cotton", ease=0.014), "shoes": _TRAINERS}},
    "shirt and trousers": {"about": "smart, shirt tucked in", "pieces": {
        "top": _p("top", "white", "cotton", sleeve=1.93, neck="high"), "trousers": _p("trousers", "charcoal", "wool"),
        "belt": _p("belt", "dark brown", "leather", wide=0.030), "shoes": _p("shoes", "black", "leather")}},
    "jumper and jeans": {"about": "warm, everyday", "pieces": {
        "trousers": _p("trousers", "navy", "denim"), "top": _p("top", "mustard", "wool", sleeve=1.93, ease=0.022, neck="high"),
        "shoes": _p("shoes", "brown", "leather", top=0.22)}},
    "tracksuit": {"about": "sport and home", "pieces": {
        "trousers": _p("trousers", "grey", "cotton", ease=0.018), "top": _p("top", "grey", "cotton", sleeve=1.93, ease=0.024),
        "shoes": _TRAINERS}},
    "t-shirt and shorts": {"about": "summer, sport", "pieces": {
        "trousers": _p("trousers", "navy", "cotton", leg=0.86, ease=0.020), "top": _p("top", "orange", "cotton", ease=0.016), "shoes": _TRAINERS}},
    "summer dress": {"about": "short sleeves, knee length", "pieces": {
        "dress": _p("top", "sky", "cotton", hem=0.04, ease=0.004), "dress skirt": _p("skirt", "sky", "cotton", to=1.02, flare=0.75, folds=0.8),
        "shoes": _p("shoes", "white", "canvas", top=0.04)}},
    "jumper and skirt": {"about": "school or office", "pieces": {
        "top": _p("top", "wine", "wool", sleeve=1.93, ease=0.014, hem=0.16), "skirt": _p("skirt", "charcoal", "wool", to=1.05, flare=0.4, rise=-0.10),
        "shoes": _p("shoes", "black", "leather", top=0.05)}},
    "pyjamas": {"about": "loose, long sleeves", "pieces": {
        "trousers": _p("trousers", "sky", "cotton", ease=0.022), "top": _p("top", "sky", "cotton", sleeve=1.9, ease=0.022)}},
    "winter coat": {"about": "long coat, scarf and boots", "pieces": {
        "trousers": _p("trousers", "charcoal", "wool"), "boots": _p("boots", "dark brown", "leather", top=0.45),
        "coat": _p("top", "navy", "wool", sleeve=1.93, hem=0.10, ease=0.024, neck="high"),
        "coat skirt": _p("skirt", "navy", "wool", to=1.0, flare=0.35, folds=0.35, ease=0.016), "scarf": _p("scarf", "red", "wool")}},
    "evening gown": {"about": "floor length, silk", "pieces": {
        "gown": _p("top", "wine", "silk", sleeve=0.56, hem=0.04, ease=0.002),
        "gown skirt": _p("skirt", "wine", "silk", to=1.9, flare=0.6, folds=1.0, ease=0.004), "shoes": _p("shoes", "black", "leather", top=0.03)}},
    "villager": {"about": "tunic, belt and boots", "pieces": {
        "trousers": _p("trousers", "brown", "linen", ease=0.016), "boots": _p("boots", "dark brown", "leather", top=0.42),
        "tunic": _p("top", "olive", "linen", sleeve=1.88, hem=0.10, ease=0.018),
        "tunic skirt": _p("skirt", "olive", "linen", to=0.5, flare=0.45, folds=0.45), "belt": _p("belt", "dark brown", "leather")}},
    "village dress": {"about": "long dress and apron", "pieces": {
        "shoes": _LEATHER_SHOES, "dress": _p("top", "rust", "linen", sleeve=1.85, hem=0.04, ease=0.010),
        "dress skirt": _p("skirt", "rust", "linen", to=1.75, flare=0.65, folds=0.8),
        "apron": _p("skirt", "cream", "linen", to=1.35, flare=0.6, folds=0.4, open=215.0), "belt": _p("belt", "cream", "linen", wide=0.028)}},
    "traveller": {"about": "tunic, boots and a long cloak", "pieces": {
        "trousers": _p("trousers", "charcoal", "wool"), "boots": _p("boots", "brown", "leather"),
        "tunic": _p("top", "sand", "linen", sleeve=1.9, hem=0.10, ease=0.014),
        "tunic skirt": _p("skirt", "sand", "linen", to=0.4, flare=0.4, folds=0.4), "belt": _p("belt", "brown", "leather"),
        "cloak": _p("cloak", "forest", "wool")}},
    "ranger": {"about": "leather jerkin over a long shirt, boots", "pieces": {
        "shirt": _p("top", "forest", "linen", sleeve=1.92, ease=0.014), "trousers": _p("trousers", "dark brown", "leather", ease=0.007),
        "jerkin": _p("top", "brown", "leather", sleeve=0.05, hem=0.30, ease=0.012), "belt": _p("belt", "dark brown", "leather", wide=0.045),
        "boots": _p("boots", "dark brown", "leather", top=0.8)}},
    "mage robe": {"about": "floor length robe with a sash", "pieces": {
        "shoes": _LEATHER_SHOES, "robe": _p("top", "purple", "wool", sleeve=1.9, hem=0.06, ease=0.022, neck="high", flare=0.6),
        "robe skirt": _p("skirt", "purple", "wool", to=1.85, flare=0.45, folds=0.7, ease=0.014),
        "sash": _p("belt", "mustard", "silk", wide=0.07)}},
    "noble": {"about": "fitted doublet, tall boots and a short cape", "pieces": {
        "trousers": _p("trousers", "black", "wool", ease=0.006), "boots": _p("boots", "black", "leather", top=0.85),
        "doublet": _p("top", "wine", "silk", sleeve=1.93, hem=0.26, ease=0.008, neck="high"), "belt": _p("belt", "black", "leather"),
        "cape": _p("cloak", "black", "wool", to=0.7, open=150.0)}},
}  # fmt: skip


def colour_of(v) -> tuple[float, float, float]:
    """A colour's sRGB (0..1): a name of ``COLOURS``, or three numbers."""
    if isinstance(v, str):
        if v not in COLOURS:
            raise ValueError(f"no colour {v!r}; there is {', '.join(COLOURS)}, or give three numbers from 0 to 1")
        return COLOURS[v]
    if not isinstance(v, (list, tuple)) or len(v) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1 for x in v):
        raise ValueError("a colour is a name or three numbers from 0 to 1")
    r, g, b = (float(x) for x in v)
    return r, g, b
