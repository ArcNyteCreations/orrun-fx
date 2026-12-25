# Photo tools: outlines, depth and the camera from a photo

Thread "Build photo matching tools" (2026-12-25), build 4 of the Houdini gap overview. Arc wants a real place made "as exact as
possible" from a photo; this is the part that reads the photo. It joins the next combined PR.

## Goal

Load a photo, find the camera that took it, click something in it and get its outline, and lay that outline on the land as a
painted area that other tools use (snow, a shoreline, a tree line). Everything runs on the user's own PC.

## Scope

1. **Outline.** Clicks (and clicks that take away) or a box go to SAM 2.1 (base plus). The edge is then followed at the photo's
   own size. *Same colour* adds everything that looks like the clicked places, for the hundreds of snow patches no one clicks.
2. **Depth.** Depth Anything V2 Small gives how near each place is. It finds the sky, and once a camera is matched it is fitted to
   the land so that things standing in front of it (bushes, people) are left out of an area.
3. **Camera.** One least-squares fit over whatever is known: points of the photo paired with points of the scene, lines along the
   world's axes (vanishing points), a known length, and the skyline of the land. Focal length, optical centre and distortion are
   each free or held. The answer is written into an ordinary camera (Camera Body and Lens), one undo step.
4. **Onto the land.** The land is seen through that camera; what the photo shows of it takes the outline. The result is an
   `area` mark of My Map (docs/PLANTS.md), rings in metres, one map per material.
5. **Photo window** and commands (`photo_*`, command API 1.36). A *Photo Match* node holds the photo, the points and the outlines,
   so they save with the scene and undo. No change of the scene format.
6. **Models** are an optional download (`photo-models` in components.toml): both Apache-2.0, in ONNX, run by ONNX Runtime, which the
   app already has. Without them the camera, the colour outlines and the projection still work.

## Beside Blender

Blender has no matching of a single photo built in; people use the fSpy add-on for it. Its motion tracker solves moving footage.

| Setting | Blender / fSpy | Here |
|---|---|---|
| Vanishing lines for 1, 2 or 3 axes, any axis either way | fSpy | yes |
| Origin, reference distance along an axis | fSpy | yes |
| Principal point: middle, by hand, from the third axis | fSpy | held, or free (Optical Center) |
| Sensor size | both | yes, the camera's own |
| Refine focal length, optical center, radial distortion | tracker | yes, for one photo |
| Points of known places | add-ons | yes, mixed with lines |
| Weight of a point | tracker | yes |
| Error in pixels, whole and per point | tracker | yes |
| Match to the skyline of the land, any direction | no | yes |
| Match to the shore of level water, finding the place | no | yes |
| Tangential distortion | tracker | no: one photo cannot tell it from the optical centre |

## Out of scope

Building the lake scene; moving footage; a node that runs any model; MoGe-2 (its files are non-commercial); opening GeoTIFF.

## How it is checked

- Made-up cameras are found again from points, lines, mixtures and a skyline: place, angle, lens within tight limits.
- Pixel -> land -> pixel returns to the same pixel; an outline painted on made-up land has the right place and size; ground behind
  a hill stays unpainted.
- Rings are closed, never cross and keep their holes.
- The real models are tested where they are installed; elsewhere the tests go by colour, which needs none.
- Cracker Lake photo (private, not in the repo) against USGS elevation: the camera's skyline error in pixels, the traced shoreline
  against the survey's flat water, and a picture with outlines on the photo and on the land. The numbers go in "As built".

## As built

Cracker Lake photo (2122 x 1415) against the USGS 1 m survey, read every 2 m, on four processor cores:

- Skyline 2.0 px off in the middle, shoreline 2.8 px, 85 % of the lake in the photo and of the lake in the survey together are lake in
  both. Two starts 16 m apart, both about 50 m from the answer, end 0.7 m from each other. The first version only fitted the shore in sight and
  stopped 34 m away behind a rise that hid most of the lake; the place is now searched for with the water's whole shape first.
- From any direction the right heading is found; the shoreline match takes about 20 s, the first look for the sky 10 s.
- Snow by colour: 701 patches, 576,000 m2, laid in 4 s. The part of the lake that the photo shows comes to 124,600 of the survey's 164,600 m2.
