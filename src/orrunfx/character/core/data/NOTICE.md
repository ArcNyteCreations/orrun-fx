# Data files shipped with the character core

The character core's code is GPL-3.0-or-later. These data files ship inside the package (and inside the
Orrastra app) under their own licences, all compatible with GPL-3.0-or-later and safe for commercial
use. Each JSON file also names its licence in its `license` field; `tests/test_core_split.py` checks
that this list and those fields agree.

| File | Licence | Source and attribution |
| --- | --- | --- |
| `anny_skeleton.json` | CC0-1.0 | Anny 0.6.2 default rig (MPFB2 `rig.default.json`), with tongue, breast, facial-expression and zero-weight bones removed. |
| `grown_body_ansur.json` | public-domain | Population statistics for skeletons grown from traits: sex-specific means and SDs, the pooled within-sex correlation and its Cholesky factor of 20 skeletal measures from ANSUR II, the 2012 US Army anthropometric survey (Gordon et al. 2014; 4,082 men, 1,986 women), a work of the US government. Heritabilities with their sources (twin studies: Chinappen-Horsley et al. 2008, PLoS ONE, CC BY; Dupae et al. 1982; Perola et al. 2007) are cited numbers, not copied data. Built by `tools/grown_body/build_ansur.py`. |
| `mhr_neutral.json` | Apache-2.0 | MHR, Copyright (c) Meta Platforms, Inc. and affiliates, Apache License 2.0, https://github.com/facebookresearch/MHR |
| `mhr_lod1.npz` | Apache-2.0 | MHR, Copyright (c) Meta Platforms, Inc. and affiliates, Apache License 2.0, https://github.com/facebookresearch/MHR. Changes: only the LOD 1 rest mesh, its 45 identity shapes and skin weights (half floats) and the neutral skeleton are kept, in metres with Z up. Used to measure joints and skin weights on an imported body (`orrunfx.character.core.bodyrig`). |
| `skin_optics.npz` | BSD-3-Clause (tables); free to use (haemoglobin) | CIE 1931 2-degree colour matching functions and the CIE D65 illuminant, 360-830 nm, as tabulated in Mitsuba 3 (BSD-3-Clause; the CIE tables themselves are published standards); molar extinction of HbO2 and Hb compiled by S. Prahl from W. B. Gratzer and N. Kollias (https://omlc.org/spectra/hemoglobin/). The same tables as Orrastra Render's `cie.npz` and `haemoglobin.npz`. |
| `muscle_atlas.json` | GPL-3.0-or-later | Muscle attachments and actions compiled by Orrastra contributors from standard anatomy; names follow Terminologia Anatomica 2 as listed by Z-Anatomy (CC BY-SA 4.0). No Z-Anatomy geometry. |
| `zanatomy_mhr.json` | CC-BY-SA-4.0 | Derived from Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy), CC BY-SA 4.0, itself based on BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 JP. Changes: retargeted to MHR's skeleton and reduced to round-cone chains. The non-commercial Z-Anatomy parts (internal ear, kidney) are not used. |

Nothing from SMPL, SMPL-X, SKEL or FLAME is used. The full MHR assets (about 700 MB, Apache-2.0)
are never bundled.
