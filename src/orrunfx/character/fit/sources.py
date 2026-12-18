# SPDX-License-Identifier: GPL-3.0-or-later
"""Where character look and shape values come from: every measured source a fit or a gate uses.

Each entry says what the data is, its licence, and how we use it. Only sources whose licence allows a derived
model in a commercial product are used to *fit* shipped values (``use = "fit"``); the rest are validation only
or literature numbers quoted in a constant's note. The source data itself never ships, except the small
public-domain NIST table the skin gate reads (``data/nist_skin_forearm.npz``).

Build tools that download a source say which entry it is; ``tests/character/test_fit.py`` checks that every
catalogued constant names a source listed here.
"""

from __future__ import annotations

from dataclasses import dataclass

USES = ("fit", "validation", "literature", "judgement")


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    licence: str  # SPDX id, or the licence's own words
    url: str  # only a link checked by hand; empty when none was
    use: str  # "fit" (shipped values are fitted to it), "validation" (gates only), "literature" (a published value)
    note: str = ""


SOURCES = {s.key: s for s in (
    Source("nist_skin", "NIST skin reflectance, 100 inner forearms, 250-2500 nm (Cooksey, Tsai, Allen, "
           "J. Res. NIST 122:026, 2017)", "NIST open data (US Government work)",
           "https://doi.org/10.18434/M38597", "fit",
           "data/nist_skin_forearm.npz: the 100 subjects' average spectra, 400-700 nm every 5 nm"),
    Source("usc_hand_mri", "USC Hand MRI dataset, 4 adults x 12 poses (Wang, Matcuk, Barbic 2020)", "CC-BY-4.0",
           "https://viterbi-web.usc.edu/~jbarbic/hand-mri-dataset/", "fit",
           "grown hand skin field and bones (packages/splatchar/tools/grown_hand/mri)"),
    Source("smithsonian_casts", "Smithsonian 3D life casts of hands (Lincoln and others)", "CC0-1.0",
           "", "validation"),
    Source("commons_photos", "Three Wikimedia Commons skin photos (fingertip macro, skin close-up, back of hand)",
           "CC0 / CC BY / CC BY-SA (per photo)", "https://commons.wikimedia.org", "validation",
           "uncalibrated light and camera: statistics only (bench/look_gate.py, FR7 finger gate)"),
    Source("ohler_cummins", "Friction ridge breadth (Ohler and Cummins; Moore 1989 review)", "published values",
           "", "literature"),
    Source("oresajo_2016", "Nail plate surface roughness Ra 2-10 um (Oresajo et al. 2016)", "published values",
           "", "literature"),
    Source("jung_2015", "Fingernail sizes of adults (Jung et al. 2015)", "published values",
           "", "literature"),
    Source("murdan_ijcs", "Nail plate transverse curvature (Murdan et al., Int. J. Cosmet. Sci.)", "published values",
           "", "literature"),
    Source("greiner_1991", "Hand anthropometry of US Army personnel (Greiner 1991)", "US Government work",
           "", "validation"),
    Source("jacques_2013", "Optical properties of biological tissues: a review (Jacques 2013)", "published values",
           "https://doi.org/10.1088/0031-9155/58/11/R37", "literature"),
    Source("jscc_1981", "Variation of skin colour in different areas of the body, J. Soc. Cosmet. Chem. 32(1)",
           "published values", "", "literature"),
    Source("otberg_2004", "Variations of hair follicle size and distribution in different body sites (Otberg et al., "
           "J. Invest. Dermatol. 2004)", "published values", "", "literature"),
    Source("cummins_midlo", "Finger pattern frequencies (Cummins and Midlo, Finger Prints, Palms and Soles)",
           "published values", "", "literature"),
    Source("adult_anatomy", "General adult anatomy and dermatology texts (thicknesses, sizes)", "published values",
           "", "literature", "a value quoted from textbooks, no single measured set"),
    Source("judges", "Set by eye in a judge or owner look round", "n/a", "", "judgement",
           "not data: a value awaiting a fit (data-fitted-humans plan, D1/D2)"),
)}
