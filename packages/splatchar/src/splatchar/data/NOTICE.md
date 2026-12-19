# Data files shipped with splatchar

splatchar's code is GPL-3.0-or-later. These data files ship inside the package (and inside the
Orrun FX app) under their own licences, all compatible with GPL-3.0-or-later and safe for commercial
use. Each JSON file also names its licence in its `license` field; `tests/test_core_split.py` checks
that this list and those fields agree.

| File | Licence | Source and attribution |
| --- | --- | --- |
| `anny_skeleton.json` | CC0-1.0 | Anny 0.6.2 default rig (MPFB2 `rig.default.json`), with tongue, breast, facial-expression and zero-weight bones removed. |
| `family_presets.json` | GPL-3.0-or-later | Face and body presets for family traits, written by splatchar contributors. |
| `grown_body_ansur.json` | public-domain | Population statistics for skeletons grown from traits: sex-specific means and SDs, the pooled within-sex correlation and its Cholesky factor of 20 skeletal measures from ANSUR II, the 2012 US Army anthropometric survey (Gordon et al. 2014; 4,082 men, 1,986 women), a work of the US government. Heritabilities with their sources (twin studies: Chinappen-Horsley et al. 2008, PLoS ONE, CC BY; Dupae et al. 1982; Perola et al. 2007) are cited numbers, not copied data. Built by `tools/grown_body/build_ansur.py`. |
| `grown_hand_bones.npz` | CC-BY-SA-4.0 | The left hand's bones for hands grown from anatomy. Phalanges of the index to little fingers (mean shape and principal modes): OpenHands (https://github.com/abel-research/OpenHands), CC BY-SA 4.0, Munyebvu et al. 2024, "OpenHands: An Open-Source Statistical Shape Model of the Finger Bones", Annals of Biomedical Engineering, doi:10.1007/s10439-024-03560-7. Carpals, metacarpals, thumb phalanges and the wrist end of the radius and ulna: Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy), CC BY-SA 4.0, itself based on BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 JP. Changes: OpenHands phalanges fitted onto Z-Anatomy's hand and laid out straight, all bones moved into a hand frame, joint centres and axes fitted, cut forearm bones capped. Built by `tools/grown_hand/`. |
| `grown_hand_skin.npz` | CC0-1.0 | The skin template grown hands register to their bones: MakeHuman's base mesh left hand and forearm with its default skin weights and joint cubes, from the MPFB2 assets bundled with Anny (https://github.com/naver/anny, `src/anny/data/mpfb2`; assets CC0 1.0, Anny's code Apache 2.0; Anny's optional SMPL-X topology, non-commercial, is not used). Changes: cropped 6 cm up the forearm, quads split, weights grouped by hand part, metres. Built by `tools/grown_hand/build_hand_skin.py`. |
| `grown_hand_skin_field.npz` | CC-BY-4.0 | The grown hand's skin as a field: the mean skin level set of real hands in the rest space of the reference grown skeleton (signed distance on a grid; no mesh). Derived from: Bohan Wang, George Matcuk, Jernej Barbic: Hand MRI dataset, University of Southern California, 2020, http://www.jernejbarbic.com/hand-mri-dataset (CC BY 4.0), flat-pose scans. Changes: skin level sets extracted, pulled back through registered grown bones, averaged across subjects (`tools/grown_hand/mri`). |
| `mhr_neutral.json` | Apache-2.0 | MHR, Copyright (c) Meta Platforms, Inc. and affiliates, Apache License 2.0, https://github.com/facebookresearch/MHR |
| `skin_optics.npz` | BSD-3-Clause (tables); free to use (haemoglobin) | CIE 1931 2-degree colour matching functions and the CIE D65 illuminant, 360-830 nm, as tabulated in Mitsuba 3 (BSD-3-Clause; the CIE tables themselves are published standards); molar extinction of HbO2 and Hb compiled by S. Prahl from W. B. Gratzer and N. Kollias (https://omlc.org/spectra/hemoglobin/). The same tables as Orrun Render's `cie.npz` and `haemoglobin.npz`. |
| `muscle_atlas.json` | GPL-3.0-or-later | Muscle attachments and actions compiled by splatchar contributors from standard anatomy; names follow Terminologia Anatomica 2 as listed by Z-Anatomy (CC BY-SA 4.0). No Z-Anatomy geometry. |
| `zanatomy_mhr.json` | CC-BY-SA-4.0 | Derived from Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy), CC BY-SA 4.0, itself based on BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 JP. Changes: retargeted to MHR's skeleton and reduced to round-cone chains. The non-commercial Z-Anatomy parts (internal ear, kidney) are not used. |

Nothing from SMPL, SMPL-X, SKEL or FLAME is used. The full MHR assets (about 700 MB, Apache-2.0)
are never bundled: pods get them in the `splatchar-gpu-runner` image and the app downloads them on
demand.
