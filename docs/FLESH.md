# Simulated flesh: muscle, fat and skin

Gives a character real bones and muscles, fat that moves, and skin that folds and slides over them. Plan and measurements:
[plans/flesh-sim.md](plans/flesh-sim.md).

## Setting it up

1. Bring a human body in with File > Import Body. The import gives it our skeleton, which the flesh is fitted to.
2. Open the **Flesh** verb and press **Set up flesh**. It fits 109 bones and 200 muscles inside the body and fills the rest
   with tissue. There is nothing to place by hand. It takes about a minute the first time and is kept beside the character.
3. Bake or play.

**Draft** uses 12 mm pieces for quick looks, **Final** 8 mm. Final takes 1.6 to 2.1 s a frame on an RTX 4090 for a
body of average detail.

People made by age (`new_person`) work too: the package keeps no skin under their clothes, so the flesh is made in the body they
were made from and carries the clothes. The bones and muscles are an adult's, so people under 18 are refused, and making a person
younger than that switches their flesh off.

It works on human bodies only. Head, hands and feet have no simulated flesh; they follow the skeleton.

## Layers

Skin, Fat, Soft parts (breasts, and male genitals when the mesh has them), Muscles, Bones. Turn the skin off to look underneath. The layers only show things; they change nothing.
Where muscle shows through the fat, it lies right under the skin.

## Feel: the whole body

| Slider | What it does |
|---|---|
| Flex strength | How much muscles tighten and bulge with the motion |
| Muscle firmness | Relaxed to rock hard |
| Fat softness | Lean and tight to very soft |
| Skin tension | Loose to tight |
| Gravity | How much the flesh shifts when the body leans or lies down. A standing body does not sag: it was made hanging |
| Fold smoothing | Off keeps every crease the simulation makes |

## One part

With the skin off, click a muscle or a breast, or pick it from the list. Its settings go on top of the whole body's. Left and
right change together unless you untick that. **Back to usual** drops the part's own settings.

| Part | Settings |
|---|---|
| Muscle | Size 0.7 to 1.3, Firmness 0.25 to 4, Flex strength 0 to 2 |
| Breast | Size 0.7 to 1.3, Firmness 0.4 to 4, Support 0 (bare) to 1 (firm bra), Bounce 0 to 1.3 (1 is natural) |
| Male genitals | Firmness 0.4 to 4, Support 0 to 1, Bounce 0 to 1.3 |

Breasts are found from the shape of the skin. A chest that does not fall back below its foremost point has none, and keeps its
full chest muscle. A breast is never made larger than 1.1 litres. Male genitals are found
where the skin stands out in front of the thighs below the pubic bone; they hang from the pelvis. A smooth body has none.

## Test poses

Arms to the side, forward, down, elbows bent, squat, lying on the back and on one side (2 cm into a floor). Each plays on the flesh, measures it, says in words what is wrong, and
offers a fix. Nothing in the scene changes.

## Lying down, and things that press

Gravity is the scene's own setting, seen against the way the body hung when it was made: lying on the back, breasts and belly
settle toward the floor. The ground (z = 0) flattens the flesh that lies on it, and rigid and animated boxes dent it (the 16
nearest). Pose the body so that it lies a centimetre or two into the floor or the box; the flesh gives by that much. It is one
way: the flesh does not lift the body or hold a box back. **Floor presses** switches the ground off for a body that is meant to
stand below it.

A body that lies or hangs from another side than it was made in gets up to twice the substeps set, by itself: all its flesh is pulled at
once, and with the usual number thighs and belly kept swinging. Such frames take about half again as long.

## For scripts and agents

`flesh_setup`, `flesh_set`, `flesh_part`, `flesh_test`, `flesh_remove`, `flesh_info`. In a scene file it is a character with
`"tier": "tissue"` and its settings in `"flesh"`; a part's own settings are in `"flesh": {"parts": {"Left breast": {...}}}`.

## Where the anatomy comes from

BodyParts3D (CC BY 4.0) and Z-Anatomy (CC BY-SA 4.0); see `src/orrunfx/flesh/data/NOTICE.md`.
