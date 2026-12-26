# Data files shipped with the flesh simulation

Orrastra's code is GPL-3.0-or-later. These data files ship inside the package and the app under their own licences, both
compatible with GPL-3.0-or-later and safe for commercial use.

| File | Licence | Source and attribution |
| --- | --- | --- |
| `atlas_bp3d.npz` | CC-BY-4.0 | BodyParts3D, (c) The Database Center for Life Science, CC BY 4.0, https://dbarchive.biosciencedbc.jp/en/bodyparts3d/ (`isa_BP3D_4.0_obj_99.zip`). Changes: 109 bones and most of the 212 muscles kept, joined, thinned and laid out in metres with Z up; a skin with our rig's weights laid round them. |
| `atlas_z.npz` | CC-BY-SA-4.0 | Z-Anatomy (https://github.com/Z-Anatomy/Models-of-human-anatomy), CC BY-SA 4.0, itself based on BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 JP. The muscles BodyParts3D lacks: latissimus dorsi, rectus abdominis, internal oblique, transversus abdominis, quadratus lumborum, multifidus. Changes: moved with their bones onto the BodyParts3D skeleton, thinned, faces turned outwards. |

Both are built by `scripts/flesh_atlas/build.py`.
