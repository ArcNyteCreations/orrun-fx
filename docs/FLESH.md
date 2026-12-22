# Simulated flesh: muscle, fat and skin

Gives a character real bones and muscles, fat that moves, and skin that folds and slides over them. Plan and measurements:
[plans/flesh-sim.md](plans/flesh-sim.md).

## Setting it up

1. Bring a human body in with File > Import Body. The import gives it our skeleton, which the flesh is fitted to.
2. Open the **Flesh** verb and press **Set up flesh**. It fits 109 bones and 200 muscles inside the body and fills the rest
   with tissue. There is nothing to place by hand. It takes about a minute the first time and is kept beside the character.
3. Bake or play.

**Draft** uses 12 mm pieces for quick looks, **Final** 8 mm. Final takes about 1.4 s a frame on an RTX 4080.

It works on human bodies only. Head, hands and feet have no simulated flesh; they follow the skeleton.

## Layers

Skin, Fat, Breasts, Muscles, Bones. Turn the skin off to look underneath. The layers only show things; they change nothing.
Where muscle shows through the fat, it lies right under the skin.

## Feel: the whole body

| Slider | What it does |
|---|---|
| Flex strength | How much muscles tighten and bulge with the motion |
| Muscle firmness | Relaxed to rock hard |
| Fat softness | Lean and tight to very soft |
| Skin tension | Loose to tight |
| Fold smoothing | Off keeps every crease the simulation makes |

## One part

With the skin off, click a muscle or a breast, or pick it from the list. Its settings go on top of the whole body's. Left and
right change together unless you untick that. **Back to usual** drops the part's own settings.

| Part | Settings |
|---|---|
| Muscle | Size 0.7 to 1.3, Firmness 0.25 to 4, Flex strength 0 to 2 |
| Breast | Size 0.7 to 1.3, Firmness 0.4 to 4, Support 0 (bare) to 1 (firm bra), Bounce 0 to 1.3 (1 is natural) |

Breasts are found from the shape of the skin. A chest that does not fall back below its foremost point has none, and keeps its
full chest muscle. A breast is never made larger than 1.1 litres.

## Test poses

Arms to the side, forward, down, elbows bent, squat. Each plays on the flesh, measures it, says in words what is wrong, and
offers a fix. Nothing in the scene changes.

## For scripts and agents

`flesh_setup`, `flesh_set`, `flesh_part`, `flesh_test`, `flesh_remove`, `flesh_info`. In a scene file it is a character with
`"tier": "tissue"` and its settings in `"flesh"`; a part's own settings are in `"flesh": {"parts": {"Left breast": {...}}}`.

## Where the anatomy comes from

BodyParts3D (CC BY 4.0) and Z-Anatomy (CC BY-SA 4.0); see `src/orrunfx/flesh/data/NOTICE.md`.
