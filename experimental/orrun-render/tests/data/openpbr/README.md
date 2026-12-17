# OpenPBR reference data

From the Academy Software Foundation's OpenPBR repository (https://github.com/AcademySoftwareFoundation/OpenPBR),
Apache-2.0 (LICENSE here): `open_pbr_surface.mtlx` is the reference node definition (spec v1.1.2, the parameter
names, types and defaults that `orrunrender.openpbr.OpenPBR` must match) and the other files are its example
materials, many with measured values (metals, plastics, liquids, skin types I-VI). `tests/test_openpbr.py` reads
them all. Unchanged copies, from commit 51b14a8afa42441881254d22a5fe807a95f35591.
