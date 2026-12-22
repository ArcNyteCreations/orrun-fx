# SPDX-License-Identifier: GPL-3.0-or-later
"""Structural materials: how solid parts break, bend and sound.

Starting points from engineering tables (rounded, SI), as listed in docs/SIM_READY_MODELING.md:

* ``density``     kg/m^3
* ``youngs``      Pa, Young's modulus
* ``poisson``     Poisson ratio
* ``tensile``     Pa, stress at which the material cracks when pulled apart
* ``compressive`` Pa, stress at which it crushes
* ``shear``       Pa, stress at which it cracks when sheared (about half to one tensile for brittle solids)
* ``yield_stress`` Pa, where ductile metal starts to bend for good (0 for brittle materials)
* ``behaviour``   rigid, brittle (shatters), ductile (bends, dents, tears), splinter (wood), crumble (concrete)
* ``style``       the fracture pattern the material breaks into by default (see fracture.py)
* ``sound``       acoustic material name in the sound engine (audio/modal/materials.py)
* ``cross_grain`` wood: glue strength across the grain as a share of along it (oak about 0.1: it splits
                  along the fibres long before it snaps across them)
* ``fibre``       wood: how much longer than wide its splinters run, and fibres on broken faces

Strengths are those of the bulk material. A glued piece holds with ``strength x facet area``, so a
wall of fist-sized concrete chunks takes the force a real wall would. Shots that want an easier break
scale it down per object (``Breakable.strength``), as an artist would in any destruction tool.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

BEHAVIOURS = ("rigid", "brittle", "ductile", "splinter", "crumble")


@dataclass(frozen=True)
class StructuralMaterial:
    name: str
    density: float
    youngs: float
    poisson: float
    tensile: float
    compressive: float
    shear: float
    behaviour: str
    style: str
    sound: str
    yield_stress: float = 0.0
    friction: float = 0.6
    restitution: float = 0.1
    look: str = ""
    interior: str = ""  # look of freshly broken faces
    # wood: glue across the grain as a share of along it (1 = the same both ways), and how long and thin its
    # splinters run (grain stretch of the fracture cells and the fibres on broken faces; 0 = the style's own)
    cross_grain: float = 1.0
    fibre: float = 0.0
    # burning (solids that feed the gas solver's fire; docs/FIELD_MODELING.md, F3c-3): how fast the char front
    # eats in once burning [m/s] (0 = does not burn), the surface temperature it catches at [K], and the heat
    # its gases give burning [J/kg]. Wood: EN 1995-1-2 one-dimensional charring rates (softwood 0.65 mm/min,
    # hardwood 0.5), piloted ignition near 300 C, effective heat of combustion of its volatiles about 15 MJ/kg.
    char_rate: float = 0.0
    ignition: float = 573.0
    heat_of_combustion: float = 1.5e7
    # melting (FS2, fields/melt.py): melting point [K] (0 = does not melt; wood burns instead), specific heat
    # [J/(kg K)] and latent heat of fusion [J/kg]. Metals from engineering tables (rounded): carbon steel about
    # 1,783 K, 490 J/(kg K), 270 kJ/kg; aluminium 933 K, 900, 397 kJ/kg; titanium 1,941 K, 523, 295 kJ/kg.
    melting_point: float = 0.0
    specific_heat: float = 0.0
    latent_heat: float = 0.0
    # erosion (FS2, fields/melt.py erode): how fast a water jet wears the surface, rate = erodibility x
    # (pressure - critical_pressure) [m/s per Pa], 0 = does not wear. Chosen so a 20 m/s jet cuts sandstone at
    # about a millimetre a second and granite fifty times slower: a look calibration, not a table value.
    erodibility: float = 0.0
    critical_pressure: float = 0.0
    # acid (fields/melt.py acid): how fast strong acid dissolves the surface [m/s at strength 1], 0 = resists.
    # A look calibration (strong acid on steel at about a millimetre a minute); the order follows real
    # corrosion resistance: aluminium and iron dissolve fastest, cement paste next, quartz sandstone and fired
    # brick slowly, granite and titanium barely, glass and wood not at all (no HF, no charring here).
    acid_rate: float = 0.0
    # heat (FS3, fields/fuse.py: welds, freezing): thermal conductivity [W/(m K)] from engineering tables
    # (rounded; aluminium as a common alloy, titanium as Ti-6Al-4V), 0 = not given
    conductivity: float = 0.0
    # the liquid's specific heat [J/(kg K)] and conductivity near melting (0 = the solid's): water 4,186 and 0.6
    # against ice 2,100 and 2.2; liquid metals from casting and melt-pool tables (rounded)
    liquid_specific_heat: float = 0.0
    liquid_conductivity: float = 0.0
    # rust (FS6, fields/grow.py): how fast it rusts in air against carbon steel (1), 0 = does not rust. ISO 9223
    # gives the first-year rate of carbon steel per corrosivity category; cast iron is taken the same (a guess)
    rust_rate: float = 0.0


STRUCTURAL: dict[str, StructuralMaterial] = {
    m.name: m
    for m in [
        StructuralMaterial("concrete", 2400.0, 3.0e10, 0.20, 3.0e6, 3.0e7, 3.0e6, "crumble", "concrete", "concrete",
                           friction=0.7, look="concrete", interior="concrete_broken",
                           erodibility=1.5e-09, critical_pressure=50000.0, acid_rate=8e-06, conductivity=1.7),
        StructuralMaterial("brick", 1900.0, 1.5e10, 0.20, 2.0e6, 2.0e7, 2.0e6, "brittle", "concrete", "stone",
                           friction=0.7, look="brick", interior="brick_broken",
                           erodibility=2.5e-09, critical_pressure=30000.0, acid_rate=2e-06, conductivity=0.7),
        StructuralMaterial("stone", 2700.0, 5.0e10, 0.25, 8.0e6, 1.0e8, 6.0e6, "brittle", "stone", "stone",
                           friction=0.6, look="granite", interior="granite_broken",
                           erodibility=1e-10, critical_pressure=200000.0, acid_rate=2e-07, conductivity=2.8),
        StructuralMaterial("sandstone", 2300.0, 1.5e10, 0.25, 1.0e6, 4.0e7, 1.0e6, "brittle", "stone", "stone",
                           friction=0.7, look="stone", interior="stone", erodibility=5.5e-9,
                           critical_pressure=2.0e4, acid_rate=1e-06, conductivity=2.5),
        StructuralMaterial("glass", 2500.0, 7.0e10, 0.22, 4.0e7, 1.0e9, 3.0e7, "brittle", "glass", "glass",
                           friction=0.4, restitution=0.2, look="glass", interior="glass", conductivity=1.0),
        StructuralMaterial("cast_iron", 7200.0, 1.0e11, 0.26, 2.0e8, 8.0e8, 2.0e8, "brittle", "voronoi", "iron",
                           friction=0.4, look="cast_iron", interior="cast_iron_broken",
                           melting_point=1473.0, specific_heat=460.0, latent_heat=270000.0, acid_rate=2e-05, conductivity=52.0, liquid_specific_heat=840.0, liquid_conductivity=30, rust_rate=1.0),
        StructuralMaterial("timber", 600.0, 1.1e10, 0.30, 4.0e7, 3.0e7, 8.0e6, "splinter", "wood", "wood",
                           friction=0.5, look="oak", interior="oak_split", char_rate=0.65e-3 / 60.0, conductivity=0.13),
        StructuralMaterial("oak", 750.0, 1.2e10, 0.30, 9.0e7, 5.0e7, 1.0e7, "splinter", "wood", "wood",
                           friction=0.5, look="oak", interior="oak_split", cross_grain=0.1, fibre=8.0,
                           char_rate=0.5e-3 / 60.0, conductivity=0.17),
        StructuralMaterial("pine", 500.0, 9.0e9, 0.30, 6.0e7, 3.5e7, 7.0e6, "splinter", "wood", "wood",
                           friction=0.5, look="pine", interior="oak_split", cross_grain=0.08, fibre=10.0,
                           char_rate=0.65e-3 / 60.0, conductivity=0.12),
        StructuralMaterial("steel", 7850.0, 2.0e11, 0.29, 6.0e8, 6.0e8, 3.6e8, "ductile", "voronoi", "steel",
                           yield_stress=3.5e8, friction=0.4, look="brushed_steel", interior="steel_torn",
                           melting_point=1783.0, specific_heat=490.0, latent_heat=270000.0, acid_rate=1.7e-05, conductivity=50.0, liquid_specific_heat=820.0, liquid_conductivity=33, rust_rate=1.0),
        StructuralMaterial("spring_steel", 7850.0, 2.05e11, 0.29, 1.5e9, 1.5e9, 9.0e8, "ductile", "voronoi", "steel",
                           yield_stress=1.2e9, friction=0.4, look="brushed_steel", interior="steel_torn",
                           melting_point=1783.0, specific_heat=490.0, latent_heat=270000.0, acid_rate=1.7e-05, conductivity=45.0, liquid_specific_heat=820.0, liquid_conductivity=33, rust_rate=1.0),
        StructuralMaterial("plasterboard", 700.0, 2.0e9, 0.20, 1.0e6, 3.0e6, 1.0e6, "brittle", "concrete", "plastic",
                           friction=0.6, look="plaster", interior="gypsum", conductivity=0.25),
        StructuralMaterial("sheet_steel", 7850.0, 2.0e11, 0.29, 4.0e8, 4.0e8, 2.4e8, "ductile", "voronoi", "steel",
                           yield_stress=2.5e8, friction=0.4, look="brushed_steel", interior="steel_torn",
                           melting_point=1783.0, specific_heat=490.0, latent_heat=270000.0, acid_rate=1.7e-05, conductivity=50.0, liquid_specific_heat=820.0, liquid_conductivity=33, rust_rate=1.0),
        StructuralMaterial("aluminium", 2700.0, 6.9e10, 0.33, 2.0e8, 2.0e8, 1.2e8, "ductile", "voronoi", "aluminium",
                           yield_stress=1.5e8, friction=0.4, look="anodized_aluminium", interior="aluminium_torn",
                           melting_point=933.0, specific_heat=900.0, latent_heat=397000.0, acid_rate=3e-05, conductivity=170.0, liquid_specific_heat=1180.0, liquid_conductivity=91),
        StructuralMaterial("titanium", 4500.0, 1.1e11, 0.34, 9.0e8, 9.0e8, 5.5e8, "ductile", "voronoi", "titanium",
                           yield_stress=8.0e8, friction=0.4, look="titanium", interior="titanium_torn",
                           melting_point=1941.0, specific_heat=523.0, latent_heat=295000.0, acid_rate=2e-07, conductivity=6.7, liquid_specific_heat=830.0, liquid_conductivity=30),
        # ice (FS3 ice coats, fields/fuse.py): brittle and slippery; it melts back to water at 273 K
        StructuralMaterial("ice", 917.0, 9.0e9, 0.33, 1.0e6, 5.0e6, 0.7e6, "brittle", "glass", "glass",
                           friction=0.05, restitution=0.1, look="ice", interior="ice", melting_point=273.15,
                           specific_heat=2100.0, latent_heat=334000.0, conductivity=2.2, liquid_specific_heat=4186.0, liquid_conductivity=0.6),
        # growth layers (FS6, fields/grow.py). rust: FeOOH from the steel it eats, 3 times its volume, so its
        # density keeps the iron (7850 x 88.85 / 55.85 / 3); weak and flaky (strengths are guesses)
        StructuralMaterial("rust", 4160.0, 1.0e9, 0.25, 1.0e6, 5.0e6, 0.5e6, "crumble", "concrete", "stone",
                           friction=0.7, look="rust", interior="rust"),
        # frost: loose ice crystals, 50 to 400 kg/m^3 measured (200 used); melts like ice
        StructuralMaterial("frost", 200.0, 1.0e6, 0.2, 1.0e4, 5.0e4, 1.0e4, "crumble", "concrete", "plastic",
                           friction=0.1, look="frost", interior="frost", melting_point=273.15,
                           specific_heat=2100.0, latent_heat=334000.0, conductivity=0.1),
        # moss: a damp mat (density and stiffness are guesses); burns like wood once dry
        StructuralMaterial("moss", 300.0, 1.0e5, 0.3, 1.0e4, 1.0e4, 1.0e4, "crumble", "concrete", "rubber",
                           friction=0.8, look="moss", interior="moss", conductivity=0.2),
        # crystals: halite (rock salt) and quartz, from mineral tables (rounded)
        StructuralMaterial("salt", 2170.0, 4.0e10, 0.25, 2.0e6, 2.0e7, 2.0e6, "brittle", "glass", "stone",
                           friction=0.5, look="salt", interior="salt", melting_point=1074.0, specific_heat=880.0,
                           latent_heat=482000.0, conductivity=6.0),
        StructuralMaterial("quartz", 2650.0, 9.5e10, 0.08, 5.0e7, 1.1e9, 4.0e7, "brittle", "glass", "glass",
                           friction=0.5, restitution=0.2, look="quartz", interior="quartz", conductivity=8.0),
    ]
}


def structural(name: str, **overrides) -> StructuralMaterial:
    """A structural material by name, optionally with some values changed."""
    try:
        m = STRUCTURAL[name]
    except KeyError:
        raise KeyError(f"unknown structural material {name!r}; choose from {sorted(STRUCTURAL)}") from None
    return replace(m, **overrides) if overrides else m


def library() -> dict:
    return {k: asdict(v) for k, v in STRUCTURAL.items()}


# what a breaking bond throws out (destruction/debris.py)
CHUNKS_PER_BREAK = 3
DUST_PER_BREAK = 24
# how dusty each material breaks, against concrete: glass shatters clean, plaster is all dust
DUST = {"concrete": 1.0, "brick": 1.2, "stone": 0.6, "glass": 0.0, "cast_iron": 0.05, "timber": 0.25,
        "plasterboard": 2.0, "sheet_steel": 0.0, "aluminium": 0.0, "titanium": 0.0}


def dust_share(material: str) -> float:
    return DUST.get(material, 0.5)
