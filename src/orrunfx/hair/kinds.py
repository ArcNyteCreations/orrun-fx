# SPDX-License-Identifier: GPL-3.0-or-later
"""Kinds of fibre: hair, fur and every other thing that grows out of a skin.

Every appendage is a fibre (a rod of points) with a cross-section, a taper, a stiffness from a
real material and a rest shape. Feathers are a stiff rachis with a vane (a flat ribbon), scales
are one-segment plates, quills and spines are short straight rods on a hinge, tendrils are thick
soft rods. One groom tool, one solver and one renderer cover all of them (docs/HAIR.md).

Values are typical measured ones (keratin unless noted). Radii are radii, not diameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

SECTIONS = ("round", "ribbon", "plate")


@dataclass(frozen=True)
class Kind:
    name: str
    label: str
    radius_root: float  # m
    radius_tip: float  # m
    length: float  # m, default length
    segments: int  # points per fibre minus one
    youngs: float  # Pa
    density: float  # kg/m^3
    section: str = "round"  # round | ribbon (feather vane) | plate (scale)
    width: float = 0.0  # m, full width of a ribbon or plate (0 for round)
    straight: bool = False  # grows straight from its root (stiff kinds) instead of following the field
    lift: float = 10.0  # degrees above the skin at the root
    volume: float = 0.01  # m, how far the fibres stand off the skin once they lie down
    erect: float = 0.0  # degrees above the skin when fully raised (piloerection, raise = 1); 0 = cannot rise
    help: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def radius_at(self, u):
        """Radius along the fibre, u = 0 at the root to 1 at the tip (linear taper)."""
        return self.radius_root + (self.radius_tip - self.radius_root) * u


KINDS: dict[str, Kind] = {k.name: k for k in (
    Kind("hair", "Hair", 40e-6, 30e-6, 0.20, 16, 3.5e9, 1300.0, lift=25.0, volume=0.012,
         erect=45.0, help="Human scalp hair"),
    Kind("fur", "Fur", 20e-6, 8e-6, 0.025, 6, 3.0e9, 1300.0, lift=35.0, volume=0.008,
         erect=70.0, help="Dense short animal coat"),
    Kind("mane", "Mane", 75e-6, 50e-6, 0.40, 24, 4.0e9, 1300.0, lift=20.0, volume=0.02,
         erect=40.0, help="Long heavy hair that hangs in clumps (horse mane, lion mane, beard)"),
    Kind("whisker", "Whisker", 100e-6, 10e-6, 0.06, 8, 3.0e9, 1300.0, straight=True, lift=15.0, volume=0.0,
         erect=40.0, help="Stiff tapered sensing hair"),
    Kind("feather", "Feather", 1e-3, 0.2e-3, 0.15, 8, 2.5e9, 1150.0, section="ribbon", width=0.025, lift=12.0,
         volume=0.015, erect=45.0, help="Rachis with a flat vane; the vane faces away from the skin"),
    Kind("quill", "Quill", 1e-3, 0.3e-3, 0.07, 4, 1.5e9, 600.0, straight=True, lift=30.0, volume=0.0,
         erect=85.0, help="Porcupine-style hollow spike (foam core), hinged at the root so it can rise"),
    Kind("spine", "Spine", 2.5e-3, 0.2e-3, 0.04, 4, 3.0e9, 1300.0, straight=True, lift=60.0, volume=0.0,
         erect=80.0, help="Short dermal spike"),
    Kind("scale", "Scale", 0.25e-3, 0.25e-3, 0.015, 1, 2.0e9, 1300.0, section="plate", width=0.012,
         straight=True, lift=10.0, volume=0.0, erect=30.0, help="Flat plate that overlaps the next one"),
    Kind("tendril", "Tendril", 6e-3, 1.5e-3, 0.30, 24, 5.0e4, 1050.0, lift=40.0, volume=0.03,
         help="Thick soft muscular rod (tentacle beard); can curl on command"),
)}


def kind(name: str) -> Kind:
    try:
        return KINDS[name]
    except KeyError:
        raise ValueError(f"unknown fibre kind {name!r}; one of {', '.join(KINDS)}") from None
