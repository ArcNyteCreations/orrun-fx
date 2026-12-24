# Plants, scattering, climate and signs of life

Arc 2026-12-23: Earth plants for every user, alien and magical ones, a scatter tool for any story, climate as plain data,
one map of your own, fallen trees and animal trails. One PR. The full plan with sources is the project doc "Vegetation
plan"; Blender's list is project file `orrun-fx/vegetation/BLENDER-LIST.md`.

## Goal

A user picks a species or makes one, says what the area's climate is, scatters it over land, and renders a close-up or a
forest. Nothing an artist can set in Blender for this is missing without being named in `docs/PLANTS.md`.

## Decisions

1. **Wood is field, leaves are sheets.** Trunk and branches down to about two cells bake to a brick store. Thinner twigs
   are tubes in the same mesh as the leaves, because a brick can't hold them.
2. **Two ways to branch.** `grow`: buds compete for space and light inside a crown that widens with age (Palubicki 2009,
   Runions 2007), so shade, neighbours, pruning and hand edits all matter. `rules`: Weber and Penn 1995 with every setting
   Sapling has. A species is numbers only; two species blend by mixing their numbers.
3. **Size comes from data.** Height, crown and trunk by age follow curves whose ends lie in Tallo's measured range for the
   species (Zenodo 6637599, CC BY 4.0). A small table of quantiles ships, not the database.
4. **Leaves are made here**: outline, lobes, teeth, veins, fold and curl from settings; colour by pigment amounts
   (chlorophyll, carotenoids, anthocyanin, brown), so autumn and alien colours use one model. Pictures from CC0 sites can
   replace it.
5. **One shape drawn many times.** The film renderer gets mesh copies: a BLAS per shape, a row per copy. Looks read which
   copy they are on.
6. **Scatter is general** (`orrunfx.scatter`): any geometry or field on terrain, mesh, field, curve or in a volume; rules;
   layers; painted and pinned items. The terrain's own rock scatter stays as it is (rocks thread).
7. **Climate is data on an area**: a named climate (warmth, wet, seasons), optional change with height and slope, blended
   areas, and a date. Species have ranges. Nothing is simulated.
8. **Your own map**: none exists until added. It has the user's name; it is painted, drawn as lines, set by spots or filled
   from the land; anything can read it as an attribute.
9. **Signs of life** use the same parts: a fallen tree is a grown tree with a break or a root plate and a decay age; an
   animal trail is a line (drawn, or the easiest way between points) that scatter and ground read.
10. **Distance levels**: full, reduced (fewer, larger leaves with the same area and colour), far (a soft field).
11. **Wind**: bending modes from the skeleton (stiffness from radius); a forest shares a few moving poses.

## Scope and build order

1. `orrunfx/plants`: skeleton growth, rules, species, leaves, wood, herbs, seasons, checks against Tallo.
2. Renderer mesh copies and leaf look. Measure memory.
3. `orrunfx/scatter`, climate, own map, trails, fallen trees.
4. Nodes, commands, Library entries, panel, drawing on the map card, brushes.
5. Distance levels and wind.
6. Alien and magical presets, guide (`docs/PLANTS.md`), app shots.

## Out of scope

Growing plants by a simulated ecosystem over years; soil chemistry; any story-specific preset or name; paid assets.

## Done means

- Height, crown width and trunk width at three ages lie within Tallo's 5 to 95 % range for species it covers.
- A test forest of 1 km with grass: memory measured and under 16 GB; the view stays usable on the 4080.
- Reduced and far levels keep mean colour and coverage within 5 % of the full plant at their distance.
- The same plant in Blender (Cycles) and here: ours no slower and no worse, numbers in the PR.
- Every row of the Blender list is covered by a named setting or listed as a gap.
- Old scenes open and render as before; new nodes are in the contract; monkey test covers new actions.
- Arc sees real-app shots before merge.
