# Bone relief prototype (P3 detail layer, build-time, CPU)

Real Z-Anatomy bone surfaces placed inside a grown member's skin at CT-measured depths, and the skin relief
they cause. Prototype scripts, not yet wired into the skin field (see docs/plans/grown-body-detail.md).

1. `../build_bone_surfaces.py zdump.npz ../../src/splatchar/data/mhr_neutral.json /tmp/p3/bones.npz`
   (Z-Anatomy dump: tools/zanatomy/README.md step 1).
2. `../remote_zip.py` + `../ct_bone_depth.py` on the 20 TotalSegmentator CTs (plan lists them) give per-subject
   depths; `ct_depth_fit.json` is the fit of depth against waist girth (Theil-Sen; readings under 3 mm, 5 mm on
   the back, dropped as arm or table contact; `floor` = the slimmest valid reading).
   `../build_bone_surfaces.py --muscles zdump.npz <mhr_neutral.json> /tmp/p3/muscles.npz`: 384 muscles, tendons
   and aponeuroses (no fasciae, bursae, head or hand), rest frame; a member carries them with the skin's weights.
3. From the repo root, `PYTHONPATH=src:packages/splatchar/src python <this dir>/member.py woman|man|lean|heavy`
   writes /tmp/p3/<member>.pkl (skin, bones, muscles, regional fat).
4. `python -I pipeline.py <member>`: fits bone groups to the CT depths (fit_bones.py), scales the tissue model's
   regional fat to the CT belly fat at the member's waist (capped by the CT tissue over bones), places muscles under
   that fat (muscle_fit.py), grows the relief (relief.py), checks the lumpiness gate and writes CPU views to /tmp/p3.
   Owner 2026-12-20: subtle only. Relief is capped at 1 mm and kept to bones that sit just under the skin; the
   gate (rms curvature away from those bones vs the base body) must stay at 1.0.
