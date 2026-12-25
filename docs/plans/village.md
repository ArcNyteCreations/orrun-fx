# Village and ruins builder

Arc 2026-12-23: Blender's village tools are bare bones; who lives there should shape a village; three detail levels from one
house; rules per people and per size. Arc 2026-12-24: build the full version, one PR. The research and reasons are the project
doc "Village and ruins builder: plan"; Blender's list is project file `orrun-fx/village/BLENDER-LIST.md`. The test house Arc
liked (`claude/project-thread-w300wf`) sets the look.

## Goal

Say who lives somewhere and get their settlement on your land, real inside and out, and age any part of it into a ruin.

## Decisions

1. **Three steps, each a wire that can be edited**: people (`village_people`), what they build (`village_list`), where it stands
   (`village_layout`). `village_build` turns that into geometry. A change in one step reaches the later ones; what was pinned stays.
2. **Rules are a table**, not code: a row says what is built, how many, where it likes to stand and why. Users can change it.
3. **A building is a design** (volumes, storeys, openings, rooms, style), made into *pieces* (a shape number, a place, a tone) and
   *members* (wall, post, beam, rafter, roof strip), and each member names what holds it up. Ruins, tests and collapse read that.
4. **Shapes are shared** by the whole scene and drawn as copies; plaster, mortar and earth are sheets, coarse outside hero range.
5. **Detail**: far (soft shapes), village (whole outside, no rooms), hero (rooms, furniture). Each part draws its chance numbers from
   its own name, so the outside of a house is the same at village and hero level.
6. **Styles are data**: timber and stone, mud brick, prefab colony; a user's own is a changed copy.
7. **Age** is one number (new, lived in, worn, abandoned, ruin) and a cause (time, fire, attack). The quick way takes members away by
   weakness, then whatever has lost its hold falls, and rubble is laid on what is under it. The full way hands the pieces to the
   rigid solver once and keeps where they came to rest. A part can be marked preserved.
8. **The land is graded**, not cut by a new tool: one terrain feature holds house platforms and paths at full detail.
9. **Pictures in looks are stored packed** (8 bits a channel, as they came), and held once however many looks use them.

## Scope

People and four sizes (village, town, city, capital); human, elf, dwarf, orc and own peoples; houses, hall, barn, granary, smithy, market
hall, shrine, meeting house, manor, watchtower, mill, well, palisade or wall with gates; floor plans, stairs, furniture; parts as nodes with
the settings of Archimesh, Archipack and Building Tools; ageing and ruins; nodes, commands, Library entries, guide.

After the app's new UI has merged, in this same PR: the panel and on-shot editing. That thread owns the UI files until then.

**Added 2026-12-24 after Arc saw the first 14 places** (the elven village looked human, the orc camp like an outpost, nothing showed that
the mining camp mines, every house in the town was alike): a people's place follows their lore, what a place lives from shows at a
glance, and towns mix ways of building. 20 kinds with no plain walls (`village/folk.py`), three styles, and *Variety*.

## Out of scope

OpenStreetMap import; 2D sections and SVG; people walking about; the Orrun story's own places; paid assets.

## Done means

- Changing the people changes the village as the plan's table says, checked by counts.
- Every house has a door reached by a path, rooms one can walk between, and stairs that fit its people.
- No path steeper than its limit; no building overlaps another or floats.
- In any ruin every piece rests on something.
- 30 houses laid out in under a minute; the whole village fits a 16 GB card and stays usable in the view.
- No daylight through a closed house: rays from inside a room meet a wall, roof or floor.
- Close-ups beside photos, and the same scene in Blender: ours not worse or slower.
- Every row of the Blender list is covered by a named setting or named as a gap in `docs/VILLAGES.md`.
- Old scenes open and render as before. Arc sees real app pictures before it merges.
