# One look for every renderer (`orrunfx.look`)

The Lit viewport, the Cycles export and Orrastra Render read the same materials, lights, world and colour
settings, so a scene looks the same in each. That is the fix for the EEVEE-versus-Cycles gap: one set of
numbers, not three renderers each with its own idea of the scene.

`src/orrunfx/look/` is plain data (dataclasses + JSON, no GL, Qt, Warp, Blender or experimental imports), so
anything may depend on it, including the experimental renderer, without the app depending back.

| Piece | What it holds | Units / names |
|---|---|---|
| `Material` | a Principled BSDF v2 surface | Blender's input names: `base_color`, `roughness`, `metallic`, `ior`, `subsurface_weight/radius/scale`, `transmission_weight`, `coat_*`, `sheen_*`, `emission_color/strength` |
| `Light` | sun, point, spot or area lamp | watts (sun: W/m²), metres, degrees |
| `World` | `const`, `gradient` (the viewport's zenith/horizon/ground sky) or `hdri` | linear colour × strength |
| `Look` | working space (`Rec709` or `ACEScg`), view (`AgX`), exposure in stops, lights, world, floor, per-scene material overrides | as Blender's Colour Management |
| `LIBRARY` | a look for every physical material name the solvers use (cotton, leather, sheet_steel, concrete, glass, skin, …) | base colours are typical measured albedos |

`studio_look()` is the viewport's studio (warm key sun, grey sky, dark floor). The Lit viewport draws with it
(`FilmPipeline.look`); `orrunfx-blender cache.usda --look studio` renders the same lights and sky in Cycles,
and `--look my_look.json` takes any saved look (`Look.to_json`).

Colours are linear in the working space. `display_rgb()` gives the sRGB-encoded value the Lit shaders take.

**Matching.** App CI compares Lit with Cycles. The renderer's own bench (renderer-bench) compares Lit with
Orrastra Render on its bench scenes (FLIP ≤ 0.10 Cornell and colour chart, ≤ 0.15 hybrid and skin; report-only for
the first week), because the app must not import the experimental renderer until it is promoted. Where Lit
cannot match (deep subsurface scattering, caustics) the viewport says so rather than showing a different look.

When a solver gains a new material name, add its look to `LIBRARY`; `tests/look` fails until you do.
