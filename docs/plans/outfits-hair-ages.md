# Ready outfits, hairstyles, beards and ages for any character

Arc, 2026-12-23 ("push for anything that is left tonight"); the feature judges' top gap. One PR, built on the talking
character work (`docs/plans/talking-character.md`), which has the body, face, bob and short hair.

## Goal
Someone new to 3D picks a character and an outfit, a hairstyle and an age by name. It fits that body and moves with it at once, with
nothing to sew, simulate or groom. Colour and fabric are one choice each.

## Scope
1. **Ages.** `new_person` at any age is as tall as people that age are, with a head of the published share of that height.
   `list_ages` names ready ages (toddler to elder); `change_person` gives an existing person another age, weight, face or
   colours and keeps their clothes, hair and animation.
2. **Outfits.** `character_outfit(name, outfit, colours, fabrics, fit, without, pieces)`: ready sets of pieces (tops, trousers, skirts, dresses, robes,
   cloaks, belts, shoes, boots), each cut from the body it goes on, any piece recoloured, changed, added or left out.
   On people from `new_person`, creator bodies and imported bodies with our skeleton.
3. **Hair.** More styles for `character_hair`, long ones included, which rest on the shoulders as the head turns; beards and
   moustaches, and brow shapes (`character_facial_hair`).
4. Non-UI first. The tray with buttons comes once the UI rebuild is on main.

## Rules
- **Children and teenagers are always dressed.** Under 18 the base layer (T-shirt and shorts) stays part of the body; an outfit goes over
  it and taking the outfit off leaves it on. No outfit here is underwear or swimwear. No beards under 16.
- Body checks are numbers. Any picture made while building is of a dressed character.

## Data
| What | Source | Licence |
| --- | --- | --- |
| Height at 2 to 20 years | CDC 2000 growth charts, stature-for-age median | US government, public domain |
| Head share of height, 2 to 15 years | Domljan, Iliev, Jurčević Lulić 2024, Applied Sciences 14(16) 7185, Table 4 (a study of 1,307 children; the 13 rows used hold 1,244) | CC BY 4.0, values cited |
| Height at 1 year | rounded from the usual length-for-age median, only to carry the curve below 2; not checked against the table | - |
| Height lost after 30 | Sorkin, Muller, Andres 1999, Am J Epidemiol 150(9) | values cited |
| Shapes | MakeHuman age targets, as in the talking character work | CC0 |

These are averages from published tables; no scan of a child and nobody's own measurements are used.

## Method
- An age picks the artists' shape whose head is the published share of its height, then that shape is scaled to the published height.
- Tops, trousers: a layer over the body's surface, smoothed so it spans hollows as cloth does, with ease that grows along the
  limb. Skirts, shoes, boots, cloaks, belts: rings round the cut of the body, falling straight from its widest place, with folds.
  Each point takes the body's own joint weights, then is kept outside the legs and arms as they move.
- What an outfit hides of the body isn't drawn, so nothing pokes through.
- It is not the cloth solver: no swing or fluttering. `dress` still makes sewn, simulated clothes on imported bodies.

## Blender's settings for this area, and ours
Blender has no clothes, hairstyle or age presets of its own. The parts it has for making them:

| Blender | Here |
| --- | --- |
| Cloth simulation | not on a ready outfit; the cloth solver and `dress` are unchanged (`docs/CLOTH.md`) |
| Shrinkwrap offset | `ease`, and the outfit's `fit` |
| Data Transfer of weights | automatic |
| Solidify thickness | fixed: hems are folded in, not a setting |
| Hair length, count (density), curl, wave, profile | `length`, `count`, `curl`, `wave`, `volume` |
| Hair clump, noise, frizz | built into each style, not settings |
| Combing hair by hand | not on these styles |
| Fabric patterns painted or mapped on cloth | not on an outfit; one colour a piece |

## Acceptance
- **A1** height within 1 % of the CDC median at 2 to 20 years, both sexes; heads tall within 0.35 of each row of the published table.
- **A2** older packages keep the body they were made with.
- **O1** every outfit builds on ages 3, 8, 14, 30 and 75, both sexes, with under 0.1 % of cloth points inside skin that is drawn (over 1 mm) at rest.
- **O2** in a walk stride, a sit and raised arms, under 0.5 % of an outfit's points are inside skin that is drawn. (Changed while building: cloth spans
  the body's detail, so it lies inside hidden skin by design; what is hidden isn't drawn.)
- **O3** under 18 the base layer is in the package, in every state of the outfit.
- **H1** every style: no guide deeper than 2 mm in the head, none across the eyes unless it is a fringe; long hair stays out of the
  shoulders when the head turns 60 degrees.
- **H2** a beard grows on the jaw, cheeks and lip only, and rides the jaw.
- **P** a fresh check against this file; dressed test pictures looked at.

## Results (2026-12-24)
All 16 outfits on ages 3, 8, 14, 30 and 75, both sexes, in five poses (800 cases), share of cloth points over 1 mm inside drawn skin:

| Pose | Worst | Cases at or over the limit |
| --- | --- | --- |
| At rest (limit 0.1 %) | 0.17 %, evening gown on a man of 30 | 4 of 160 |
| Sitting (0.5 %) | under 0.5 % | 0 of 160 |
| Arms raised (0.5 %) | 0.55 %, evening gown on a man of 75 | 2 of 160 |
| Walk stride (0.5 %) | 1.64 %, T-shirt and shorts at 3 | 28 of 160 |
| Arms hanging close (0.5 %) | 2.04 %, T-shirt and shorts at 3 | 33 of 160 |

**O1 and O2 are missed in those 67 cases.** In the walk and hanging-arm cases looked at one by one (ages 3, 30 and 75), nearly all of it is a bare
arm pressed against the side of the clothes: the body's own arm and trunk overlap in those poses too, undressed, because nothing makes them give
way. The arm covers the cloth there. The few cases at rest are the gown and the summer dress on men.
