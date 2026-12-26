# The character core

Bones, muscles, fat and skin of a character, its joint limits and posing, and the field modeling and paint
code the app shares. It is being moved into `src/orrunfx` (owner 2026-12-25); add nothing new here.

> **Part of Orrun FX.** This package moved here on 12 December 2026 from the private repo
> `ToraEch/Anatomical-splat-character`, with its history (`git log -- packages/splatchar`). PR numbers
> in the imported commit messages are written as `ToraEch/Anatomical-splat-character#N` and refer to
> that repo, not to orrun-fx. Its docs are in [docs/characters](../../docs/characters/), its CI is the
> `char-*` workflows in `.github/workflows/` (they run only when files here change).

It is a library: the commands that worked on character files outside the scene, its command line and its own
agent server, family trees by command, the splat painter for Blender and fitting splats to pictures were
taken out on 2026-12-26. `git log -- packages/splatchar` has them.

| Path (`src/splatchar/`) | What |
| --- | --- |
| `package.py`, `conventions.py` | Versioned USD character packages ([format](../../docs/characters/format/character-package.md)) |
| `anatomy.py`, `muscles.py`, `body.py` | Muscles, fat and organs, and the field they make |
| `rig/`, `skinning.py`, `skeleton.py` | Joint limits, posing, IK, retargeting, muscle activation |
| `flesh/`, `sheet.py` | The older skin and fat simulation |
| `bodyrig/` | The rig fitted into an imported body |
| `create/`, `family/`, `grown/` | Body sliders, traits, grown skeletons and hands |
| `model/` | Field modeling: shapes, cages, cuts, contouring |
| `paint/` | Paint layers, masks, bakes and brushes |

Tests: `pytest` here (they share helpers with the app's tests, `tests/orrunfx_*.py`).

Licensed GPL-3.0-or-later. Two data files carry their own licences: `src/splatchar/data/zanatomy_mhr.json` is CC BY-SA 4.0 (derived from Z-Anatomy and BodyParts3D) and `src/splatchar/data/mhr_neutral.json` is Apache-2.0 (Meta MHR). See [docs/anatomy/README.md](../../docs/characters/anatomy/README.md#data-sources-and-licences).
