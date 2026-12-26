# Build the grown hand's skin field from hand MRI

Builds `src/orrunfx/character/core/data/grown_hand_skin_field.npz`: the mean skin level set of real hands, stored in the rest
space of the reference grown skeleton (`orrunfx.character.core.grown.skin_field`). Run once; only the field ships. No mesh of
any scan is kept.

Source: Bohan Wang, George Matcuk, Jernej Barbic: Hand MRI dataset, University of Southern California, 2020,
http://www.jernejbarbic.com/hand-mri-dataset (CC BY 4.0). We use each subject's pose 01 (flat open hand).

Build-time tool: SAM 2.1 small (code and weights Apache 2.0), `pip install sam2 torch`. Nothing of it ships.
On a CPU it takes about 50 minutes per scan.

| Step | Script | What it does |
| --- | --- | --- |
| 1 | `download.sh` | The 48 scans. The site asks for a name and organisation (`NAME`, `ORG`). |
| 2 | `load_scan.py` / `load_scan_big.py` | PNG slices to a 0.5 mm volume. Subjects 3 and 4 are stored as 1674 x 1644 palm-plane images at 256/1644 mm per pixel (not documented by the dataset: calibrated from finger cross-section shape against subjects 1 and 2). |
| 3 | `skin_level_set.py` | Tissue mask, largest piece, signed distance: the skin as a level set. |
| 4 | `trace_bones.py` | SAM 2 video tracking of the five finger rays' bones through the slices across the hand. Starting clicks come from the scan: slices where four finger cross-sections are separate, and where the thumb is a separate piece beside the palm. Of SAM's three answers to a click the smallest is the bone. |
| 5 | `ray_profiles.py` | Centre line, area and brightness of each traced ray. |
| 6 | `grown_rest.py`, `bone_ends.py` | Joints are narrow dark gaps in the bone's core where the traced tube is wide. Picked with the grown bones' lengths as a prior, twice (the second time with the hand's own scale). |
| 7 | `register.py` | One affine map per grown bone onto its scanned bone (shortest turn, stretch along the bone, whole-hand scale across it), blended with smooth weights; the scan's skin level set pulled back to the rest grid. Left or right hand is detected. |
| 8a | `average.py` | Robust mean over subjects (a value counts less the further it lies from the others, smoothly, so one person's mould marks, touching fingers or lost fingertip barely mark the field and no steps appear), a 1.2 mm filter that removes the casting mould's texture (the plain mean, kept for comparison). |
| 8b | `align.py` | The shipped field: the subjects' skins lined up skin to skin (smooth displacement fields that sum to zero over the group), robust mean, the 1.2 mm mould filter, saved on a 1 mm grid as `grown_hand_skin_field.npz`. |
| 9a | `find_palm.py` | Bent hands (poses 2 to 12): the open hand's metacarpal block found in a bent scan of the same person (random rotations with FFT correlation, then local refinement). Two starts that agree near 0.5 mean found. |
| 9b | `fit_bones.py` | Every bone of the open-hand scan fitted into the bent scan, joint by joint from the palm out, by correlation of a tight patch around the bone. |
| 9c | `pull_back.py` | The bent scan's skin pulled into the rest space through its bones, against the same person's open hand, with each joint's turn. |
| 9d | `pose_changes.py` | The skin's change with pose fitted per joint over all bent scans (robust ridge), written into the field file as `pose` (read by `SkinField.pose_change`). `--hold` leaves one scan out and prints its error. |
| 9e | `knuckle_valleys.py` | How far real knuckles stand out in a bent scan (tissue over each metacarpal head, valley depth between knuckle tops), measured the way the grown fist's knuckle gate measures it. Real fists: valleys 0.1 to 1.8 mm, about 0.8 mm on average per fist. |

What did not work, so nobody retries it: placing the skeleton from the skin alone (7 mm off in the palm);
fitting bones on image brightness; 3D thresholding of marrow (leaks through thin cortex); chaining single SAM
clicks from slice to slice (swells to the finger or collapses).
