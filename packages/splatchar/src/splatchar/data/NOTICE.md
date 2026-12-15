# Data files shipped with splatchar

splatchar's code is GPL-3.0-or-later. These data files ship inside the package (and inside the
Orrun FX app) under their own licences, all compatible with GPL-3.0-or-later and safe for commercial
use. Each JSON file also names its licence in its `license` field; `tests/test_core_split.py` checks
that this list and those fields agree.

| File | Licence | Source and attribution |
| --- | --- | --- |
| `anny_skeleton.json` | CC0-1.0 | Anny 0.6.2 default rig (MPFB2 `rig.default.json`), with tongue, breast, facial-expression and zero-weight bones removed. |
| `family_presets.json` | GPL-3.0-or-later | Face and body presets for family traits, written by splatchar contributors. |
| `grown_hand_bones.npz` | CC-BY-SA-4.0 | The left hand's bones for hands grown from anatomy. Phalanges of the index to little fingers (mean shape and principal modes): OpenHands (https://github.com/abel-research/OpenHands), CC BY-SA 4.0, Munyebvu et al. 2024, "OpenHands: An Open-Source Statistical Shape Model of the Finger Bones", Annals of Biomedical Engineering, doi:10.1007/s10439-024-03560-7. Carpals, metacarpals, thumb phalanges and the wrist end of the radius and ulna: Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy), CC BY-SA 4.0, itself based on BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 JP. Changes: OpenHands phalanges fitted onto Z-Anatomy's hand and laid out straight, all bones moved into a hand frame, joint centres and axes fitted, cut forearm bones capped. Built by `tools/grown_hand/`. |
| `mhr_neutral.json` | Apache-2.0 | MHR, Copyright (c) Meta Platforms, Inc. and affiliates, Apache License 2.0, https://github.com/facebookresearch/MHR |
| `skin_optics.npz` | BSD-3-Clause (tables); free to use (haemoglobin) | CIE 1931 2-degree colour matching functions and the CIE D65 illuminant, 360-830 nm, as tabulated in Mitsuba 3 (BSD-3-Clause; the CIE tables themselves are published standards); molar extinction of HbO2 and Hb compiled by S. Prahl from W. B. Gratzer and N. Kollias (https://omlc.org/spectra/hemoglobin/). The same tables as Orrun Render's `cie.npz` and `haemoglobin.npz`. |
| `muscle_atlas.json` | GPL-3.0-or-later | Muscle attachments and actions compiled by splatchar contributors from standard anatomy; names follow Terminologia Anatomica 2 as listed by Z-Anatomy (CC BY-SA 4.0). No Z-Anatomy geometry. |
| `zanatomy_mhr.json` | CC-BY-SA-4.0 | Derived from Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy), CC BY-SA 4.0, itself based on BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 JP. Changes: retargeted to MHR's skeleton and reduced to round-cone chains. The non-commercial Z-Anatomy parts (internal ear, kidney) are not used. |

Nothing from SMPL, SMPL-X, SKEL or FLAME is used. The full MHR assets (about 700 MB, Apache-2.0)
are never bundled: pods get them in the `splatchar-gpu-runner` image and the app downloads them on
demand.
