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
    Source("commons_back_of_hand", "Light skin and hair (Helena Paffen, Wikimedia Commons), back of hand macro",
           "CC BY-SA 3.0", "https://commons.wikimedia.org/wiki/File:Light_skin_and_hair.jpg", "fit",
           "statistics only, quoted as measured facts (the photo never ships): the skin's own chromaticity spread "
           "at 0.2-0.4 mm, light and shading regressed out (bench/skin_patch.py); the fine mottle octave"),
    Source("ohler_cummins", "Friction ridge breadth (Ohler and Cummins; Moore 1989 review)", "published values",
           "", "literature"),
    Source("oresajo_2016", "Nail plate surface roughness Ra 2-10 um (Oresajo et al. 2016)", "published values",
           "", "literature"),
    Source("jung_2015", "Nail width, length and transverse radius per finger, 300 adults (Jung et al., Arch. Plast. "
           "Surg. 42(6):753, 2015)", "published measured values (article text CC BY-NC 3.0; only its numbers are "
           "used, quoted as facts with the citation)", "https://doi.org/10.5999/aps.2015.42.6.753", "fit",
           "fit.nails.JUNG_2015: nail size shares fitted to it (D1)"),
    Source("murdan_ijcs", "Nail plate transverse curvature, 182 adults (Murdan et al., Int. J. Cosmet. Sci.)",
           "published values", "https://discovery.ucl.ac.uk/id/eprint/1351489/", "validation",
           "fit.nails.MURDAN: second curvature reference (gate nail_size)"),
    Source("xiao_2017", "Skin colour of 960 people in 4 groups at forehead, cheek, back of hand and inner arm "
           "(Xiao et al., Skin Res. Technol. 23:21, 2017)", "CC-BY (open access)",
           "https://eprints.whiterose.ac.uk/id/eprint/100718/", "fit",
           "fit.colour.XIAO_2017 (table 2 means and SDs): back-of-hand colour multipliers (D1)"),
    Source("flament_2015", "Facial skin pores: a multiethnic study (Flament et al., Clin. Cosmet. Investig. Dermatol. "
           "8:85, 2015)", "CC BY-NC (open access; only its numbers are used, quoted as facts with the citation)",
           "https://pmc.ncbi.nlm.nih.gov/articles/PMC4337418", "literature",
           "cheek pore density (/cm^2), size (mm^2) and cover by group and age (Tables 3-5): recipe_maps.FOLLICLES[cheek]"),
    Source("scan_heads", "Three scanned heads fitted to the biophysical skin (Lee Perry-Smith, Infinite-Realities, CC BY 3.0; "
           "Marcus, Digital Reality Lab sample, free with credit; 3D Scan Store free head)", "statistics only: no scan "
           "data ships", "", "fit",
           "tools/slang/head_measure.py: per face zone the semivariogram of the fitted ln melanin and ln blood and the "
           "hair cover (data/fitted/face_detail_scans.json): skin_maps face octaves, grown_face hair cover"),
    Source("greiner_1991", "Hand anthropometry of US Army personnel (Greiner 1991)", "US Government work",
           "", "validation"),
    Source("jacques_2013", "Optical properties of biological tissues: a review (Jacques 2013)", "published values",
           "https://doi.org/10.1088/0031-9155/58/11/R37", "literature"),
    Source("jscc_1981", "Variation of skin colour in different areas of the body, J. Soc. Cosmet. Chem. 32(1), 1981",
           "published measured values", "https://library.scconline.org/v032n01/3", "fit",
           "fit.colour.JSCC_1981: palm minus inner forearm, table III (100 people) fits, table II (11) checks (D1)"),
    Source("otberg_2004", "Variations of hair follicle size and distribution in different body sites (Otberg et al., "
           "J. Invest. Dermatol. 2004)", "published values", "", "literature"),
    Source("cummins_midlo", "Finger pattern frequencies (Cummins and Midlo, Finger Prints, Palms and Soles)",
           "published values", "", "literature"),
    Source("adult_anatomy", "General adult anatomy and dermatology texts (thicknesses, sizes)", "published values",
           "", "literature", "a value quoted from textbooks, no single measured set"),
    Source("judges", "Set by eye in a judge or owner look round", "n/a", "", "judgement",
           "not data: a value awaiting a fit (data-fitted-humans plan, D1/D2)"),
)}
