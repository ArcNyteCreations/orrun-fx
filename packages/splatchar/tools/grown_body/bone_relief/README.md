# Bone relief prototype (P3 detail layer, build-time, CPU)

Real Z-Anatomy bone surfaces placed inside a grown member's skin at CT-measured depths, and the skin relief
they cause. Prototype scripts, not yet wired into the skin field (see docs/plans/grown-body-detail.md).

1. `../build_bone_surfaces.py zdump.npz ../../src/splatchar/data/mhr_neutral.json /tmp/p3/bones.npz`
   (Z-Anatomy dump: tools/zanatomy/README.md step 1).
2. `../remote_zip.py` + `../ct_bone_depth.py` on the 20 TotalSegmentator CTs (plan lists them) give per-subject
   depths; `ct_depth_fit.json` is the fit of depth against waist girth (Theil-Sen; readings under 3 mm, 5 mm on
   the back, dropped as arm or table contact; `floor` = the slimmest valid reading).
3. `PYTHONPATH=src:packages/splatchar/src python member.py woman|man|lean|heavy` writes /tmp/p3/<member>.pkl.
4. `python -I pipeline.py <member>`: fits bone groups (fit_bones.py) to the targets, grows the relief
   (relief.py) and writes CPU views (view.py) to /tmp/p3.
