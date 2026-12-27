# Places: finished scenes to start from

New from Template, the start screen, Ctrl+K and the Library (*Places*) open these instead of a blank floor. Scripts and agents use
`new_scene(preset="cave")`; `describe_presets` lists them with `group: "Places"`.

| Place | What it is made of |
|---|---|
| Mountain morning (`mountain_morning`) | Terrain nodes (steep young mountains, snow, slate-grey rock), ground built finely where the camera stands, boulders, spruce wood, worn grass, snowy ridges in a low sun, mist lying in the valley |
| Cottage interior (`cottage_interior`) | Walls cut from a field model, floorboards, beams, a hearth with embers, a laid table, sun through the window |
| Old ruin (`old_ruin`) | Fluted columns from one drum, an end wall with an arch, paving, a meadow, a wood behind, morning haze |
| Night by the lake (`night_lake`) | The mountains of Mountain morning with a lake as a sheet of water, a jetty, two lanterns, reeds, a wood, moon and Star Sky |
| Cave (`cave`) | Rooms cut from a block of rock and roughened by noise, stalactites, a pool, mossy boulders, a shaft of daylight, firelight from a side passage |

Nothing in them is locked: they are nodes, lamps (Light), fog (Light > World) and the shot camera. Things to try:

- **Another season or land:** change *Preset* on the Terrain Preset node (`land`); the camera then needs a new spot.
- **Another material everywhere:** each material is one node (`oak`, `plaster`, `old_stone`, `cave_rock` …) that all its things use.
- **Another ruin:** the count on a column's `_drums` node is how high it still stands.
- **Another night:** `stars`, the `moon` lamp and the two `lantern_…` lamps.
- **Your own things:** wire them into `everything`, or put them in from the Library; they stand in the same light.

They are written in `src/orrunfx/core/places.py`. The numbers that fit a place to its ground belong to that terrain preset's first
seed; `tests/core/test_places.py` checks them.
Pictures: `python scripts/library_pictures.py start:` (small, for the Library), `python scripts/place_shots.py` (large).
