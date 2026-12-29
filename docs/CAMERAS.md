# Cameras

Film cameras made of nodes: a camera body, its lens, what it focuses on, what carries it, the person working it, and what shakes it. A
scene can hold many. Renders, exports and the viewport all look through the same solved path, and moving a camera never runs a simulation
again. The plan and the list of settings against Blender's are in [plans/film-camera.md](plans/film-camera.md).

To find the camera that took a photo, see [PHOTO.md](PHOTO.md).

## Quick start

1. **View > Cameras** (or the Cameras drawer in Stage) lists the scene's cameras. Pick a ready shot, pick what it films, press **New camera**.
2. **Numpad 0** looks through the camera in use and back. **Ctrl+Alt+Numpad 0** moves the camera to where you look from. With
   **Moving the view moves the camera** on, orbiting moves it too.
3. While looking through, **Ctrl+Alt+click** something to focus on it.
4. **Cut here** changes to another camera at the playhead (it adds a timeline marker with the camera's name; renaming the camera breaks the cut). **Render takes** renders the same frames
   once for each camera marked as a take, from one simulation.

An agent does the same with `create_camera`, `focus_camera`, `direct_camera`, `cut_to_camera` and `render_takes`. A described shot ("low and wide
on the giant, then push in as it steps") becomes ordinary nodes to change by hand: no AI model is involved.

## The nodes

Wire them in this order. Each is optional but the body, and each has the settings of the thing it is named after.

| Node | What it adds |
|---|---|
| Camera Body | Place, aim, roll, sensor (full frame, Super 35, IMAX 65 and more), shift, near and far clip, exposure, a shutter of its own |
| Lens | Focal length or angle; perspective, orthographic, three fisheyes, mirror ball, equirectangular, cube face, cylinder, or your own code; squeeze, tilt, bend, colour fringing, dark corners, cat's-eye blur, focus breathing |
| Focus | F-stop, distance, an object, a joint or a point; a pull to another with its own timing; blades, their curve, or a picture that shapes the blur |
| Camera Move | Push in, truck, pedestal, pan, tilt, roll, orbit, rise and look down, dolly zoom, zoom, rack focus, whip pan |
| Rig | Tripod, dolly on a track, crane, Steadicam, car mount, drone: what it follows, its weight, its limits |
| Operator | Follows a subject by hand: starts late, overshoots, corrects, leaves it alone inside a dead zone |
| Shake | Recorded camera movement: strength, speed, push and turn apart, weaker or stronger with the lens |
| Camera Impact Shake | Collisions, footsteps and explosions of the simulation shake the camera when their sound gets there, harder when closer |
| 3D Pair | Two eyes: spacing, the distance that sits at the screen, parallel, off-axis or toe-in, 360° video |
| Camera | Names it, gives it a picture size of its own, marks it as a take |

A value wired into a socket (a [value node](VALUES.md)) drives that setting. Numbers and places can be keyed over time; choices,
switches, names, seeds and a dolly's track hold for the whole shot.

## How it is solved

Lag, overshoot and shake depend on what came before, so a path is solved from the shot's first frame forward and kept. Frame 80 is the same
rendered alone, in a range, or on another machine. Nothing reads a clock. A camera that follows a simulated object reads its recorded
positions: cook or play the shot first, and it says so when a position is missing. `orrunfx.core.render_camera.camera_at(scene, frame)`
gives any other part of the app the camera in use, and `cut_frames(scene)` the frames where it jumps.

Sizes follow real lenses: blur, field of view, squeeze and distortion use the published formulas (OpenLensIO's for distortion). Focus
distances are metres from the camera's place.

### A camera of your own

**Projection** Custom runs **Camera code**, a few lines of [Slang](https://shader-slang.org) that say which way each point of the picture looks.
It gives a place and a direction in camera space (x right, y up, z ahead) and how much light arrives:

```slang
struct Mine : ICamera {
    static CamRay ray(CamIn c) {          // a mirror image with a round picture
        CamRay r;
        r.o = float3(0.0);
        r.d = normalize(float3(-c.ndc.x * c.tan_half, c.ndc.y * c.tan_half, 1.0));
        r.w = length(c.ndc) < 0.5 ? 1.0 : 0.0;
        return r;
    }
};
```

`CamIn` has `ndc` (the point on the frame), `uv` (the same from 0 to 1, from the bottom left), `lens` (two random numbers for blur), `time` (0 to 1
through the shutter), `tan_half`, `lens_r` (the lens's radius), `focus` and `hue` (-1 blue to 1 red). The viewport shows a plain camera for it.

## IMAX, 3D and high frame rate

- The **imax** shot is 1.43:1 at 4096 × 2864, the shape of 15-perforation 70 mm film; **imax digital** is 1.90:1 at 4096 × 2160. Set **Action
  crop** to 2.39 to see what other cinemas will show. These are picture shapes: "Filmed for IMAX" is a programme of its own.
- **3D**: the panel and the render's notes warn when the far distance is more than 1% of the picture's width apart, which turns eyes
  outward on a cinema screen, or when the nearest thing comes out by more than 3% of the picture's width. Files can be separate, side by side, top and bottom, red and cyan, or interlaced.
- **48 fps**: set the scene's frame rate. A shutter of 0.5 frames (180°) then gives half the blur in time, as on film.

## The anime look

Drawn film from the 3D scene, by the method Arc System Works described for Guilty Gear Xrd. Nothing is restyled by AI.

| Node | What it does |
|---|---|
| Cel Shading | Lit and shadow colours with an edge you can move, soften and paint; deep shadow, shine and rim light; lit by one lamp, a direction, or all lamps |
| Outlines | Ink round the outside, along folds and at sharp edges, the same width near and far |
| Set Mesh Normal | Changes how a shape takes light, not the shape: as an egg, evened out, copied from another, or flat |
| Stepped Animation | A new drawing every two or three frames while the camera stays smooth |

Wire Cel Shading into Outlines into a Material Output. Use the **Standard** view in Render Settings, so the picture has exactly the colours
you picked: AgX is made for real light and greys them. Simulated objects and characters have **Stepped Animation** in the Lens, under
Visibility; the simulation runs on underneath, and a held object has no motion blur.

## Which rays see it

Each object has the settings in the Lens, under Visibility: shown in the viewport, shown in renders, seen by the camera, matt surfaces,
shiny surfaces, glass, fog and shadows, holdout, shadow catcher, the lamps that light it and the lamps it shadows. For node geometry the **Seen
By** node does the same for whatever has the look. [BLENDER_OBJECT_PROPS.md](BLENDER_OBJECT_PROPS.md) lists all object settings.

A shadow catcher is rendered twice, once without the things that shade it. Loose grains, points and gas can be hidden, but not
from single kinds of rays.

## Files

The output's ending picks the format: `.png .exr .jpg .tif .webp .avif .dpx .cin .jp2`, or a video with `.mp4 .mov .mkv .webm`. An output that ends in
`.exr` writes the layered EXR and a PNG to look at; every other ending writes that one file. For grading, use `.exr`. The scene, frame, camera and
your note go inside EXR, PNG, JPEG and video files; the other formats don't carry them.

## Saved views

View > Saved Views keeps the view on screen under a name, in the scene (format 46). Alt+1 to Alt+9 go back to the first
nine. Commands: `save_view`, `list_views`, `rename_view`, `remove_view`; each change is one undo step.

## The view

These change what the viewport shows, never a render (`set_view_settings`). The Rendered view uses the camera's lens and exposure, and the light path
and colour settings below, so it looks like the final.

| Setting | Key | What it does | Default | Blender's name |
|---|---|---|---|---|
| Frame: Frame fills | `fill` | How much of the view the camera's picture takes | 0.88 | Camera view zoom |
| Frame: Frame sideways | `offset_x` | As it says | 0.0 | Camera view offset |
| Frame: Frame up | `offset_y` | As it says | 0.0 | Camera view offset |
| Frame: Shaded surround | `surround` | Darkens what the picture leaves out; 1 hides it | 0.5 | Passepartout |
| Frame: Outline | `border` | As it says | on | Camera frame |
| Frame: Name and lens | `say` | As it says | on | Show Name |
| Frame: Action crop | `crop` | A second shape inside the frame: keep the action in 2.39 while the picture is IMAX, or in 9:16 for phones. off, 9:16, 4:5, 1:1, 4:3, 1.43, 16:9, 1.85, 1.90, 2.20, 2.39, 2.76, own | off | ours |
| Frame: Own shape | `crop_own` | Width over height | 2.0 | ours |
| Frame: Crop sits | `crop_y` | -1 at the bottom, 1 at the top | 0.0 | ours |
| Guides: Thirds | `thirds` | As it says | off | Thirds |
| Guides: Centre | `centre` | As it says | off | Center |
| Guides: Centre diagonals | `diagonals` | As it says | off | Center Diagonal |
| Guides: Golden ratio | `golden` | As it says | off | Golden Ratio |
| Guides: Golden triangle A | `golden_a` | As it says | off | Golden Triangle A |
| Guides: Golden triangle B | `golden_b` | As it says | off | Golden Triangle B |
| Guides: Harmony triangle A | `harmony_a` | As it says | off | Harmonious Triangle A |
| Guides: Harmony triangle B | `harmony_b` | As it says | off | Harmonious Triangle B |
| Guides: Guide strength | `guide_strength` | As it says | 0.5 | Composition Guides Color |
| Safe areas: Safe areas | `safe` | Where old and new screens are sure to show text and action | off | Safe Areas |
| Safe areas: Title across | `safe_title_x` | Share of the half picture left free | 0.1 | Title Safe Margins |
| Safe areas: Title up | `safe_title_y` | As it says | 0.05 | Title Safe Margins |
| Safe areas: Action across | `safe_action_x` | As it says | 0.035 | Action Safe Margins |
| Safe areas: Action up | `safe_action_y` | As it says | 0.035 | Action Safe Margins |
| Safe areas: Centre-cut areas | `safe_centre` | The same for the 4:3 middle of a wide picture | off | Center-Cut Safe Areas |
| Safe areas: Centre title across | `safe_centre_title_x` | As it says | 0.175 | Center Title Safe Margins |
| Safe areas: Centre title up | `safe_centre_title_y` | As it says | 0.05 | Center Title Safe Margins |
| Safe areas: Centre action across | `safe_centre_action_x` | As it says | 0.15 | Center Action Safe Margins |
| Safe areas: Centre action up | `safe_centre_action_y` | As it says | 0.05 | Center Action Safe Margins |
| Focus: Show focus | `sharp` | Highlight colours what is sharp, like a camera monitor's peaking; blur is a quick preview of the depth of field. off, highlight, blur | off | Depth of Field (viewport) |
| Focus: Sharp under | `sharp_size` | Of the finished picture: a dot blurred less than this counts as sharp | 1.5 px | ours |
| Focus: Highlight | `sharp_colour` | red, green, blue, yellow, white | red | ours |
| Focus: Focus point and clipping | `limits` | Draws where each camera focuses and where it starts and stops seeing | off | Limits |
| Cameras: Show cameras | `bodies` | As it says | on | Extras |
| Cameras: Drawn size | `body_size` | As it says | 0.4 m | Display Size |
| Cameras: Names | `names` | As it says | on | Name |
| Cameras: Path | `paths` | The line the camera in use takes over the play range | on | Motion Path |
| Cameras: Sensor outline | `sensor` | Its whole sensor in the camera's view, when the picture is a part of it | off | Sensor |
| Cameras: 3D: depth point plane | `stereo_plane` | As it says | off | Convergence Plane |
| Cameras: 3D: what both eyes see | `stereo_volume` | As it says | off | Convergence Volume |
| Cameras: 3D: look with | `eye` | middle, left, right, red cyan glasses | middle | Stereo 3D eye |
| Lamps: Show lamps | `lamps` | Draws every lamp where it stands; a click picks it | on | Extras |
| Picture: Picture | `picture` | A file, a numbered sequence (name_####.png) or a video: a storyboard or real footage to match | empty | Background Images |
| Picture: In front | `picture_front` | As it says | off | Depth |
| Picture: Strength | `picture_strength` | As it says | 0.5 | Opacity |
| Picture: Fits by | `picture_fit` | stretch, fit, crop | fit | Frame Method |
| Picture: Sideways | `picture_x` | As it says | 0.0 | Offset |
| Picture: Up | `picture_y` | As it says | 0.0 | Offset |
| Picture: Turn | `picture_turn` | As it says | 0.0 ° | Rotation |
| Picture: Scale | `picture_scale` | As it says | 1.0 × | Scale |
| Picture: Mirror sideways | `picture_flip_x` | As it says | off | Flip X |
| Picture: Mirror upside down | `picture_flip_y` | As it says | off | Flip Y |
| Picture: Starts at frame | `picture_start` | The scene's frame that shows the sequence's or video's first picture | 0 | Start Frame |

## Render settings

In **Render Settings > All settings** and `set_render_settings`. The main settings (size, samples, noise, denoiser, bounces, motion blur, view) are on
the first tab and in [RENDERING.md](RENDERING.md). A setting left alone changes nothing: such a render is the same, bit for bit, as before
these existed.

| Setting | Key | What it does | Default | Blender's name |
|---|---|---|---|---|
| Frame: Size | `percent` | Percent of the width and height: 50 for quick tests | 100 | Resolution % |
| Frame: Pixel shape | `pixel_aspect` | A pixel's width over its height, for old video and squeezed scope files | 1.0 | Aspect X / Y |
| Frame: Render a region | `region` | Only the part of the picture set below | off | Render Region |
| Frame: Crop to the region | `region_crop` | The file holds the region alone | off | Crop to Render Region |
| Frame: Region left | `region_x0` | As it says | 0.0 | Border Min X |
| Frame: Region top | `region_y0` | As it says | 0.0 | Border Max Y |
| Frame: Region right | `region_x1` | As it says | 1.0 | Border Max X |
| Frame: Region bottom | `region_y1` | As it says | 1.0 | Border Min Y |
| Time: Every | `frame_step` | Renders every so many frames | 1 | Step |
| Time: Stretch from | `time_old` | 100 to 200 plays the shot at half speed | 100 | Time Remapping Old |
| Time: Stretch to | `time_new` | As it says | 100 | Time Remapping New |
| Motion blur: Shutter opens | `shutter_at` | start, centre, end | centre | Position |
| Motion blur: Shutter curve | `shutter_curve` | time:open pairs, e.g. 0:0 0.2:1 0.8:1 1:0; empty is open throughout | empty | Shutter Curve |
| Motion blur: Smoke and water | `blur_flow` | How far smoke, fire, water and sand blur: 1 is their true speed, 0 keeps them sharp | 1.0 × | Velocity Scale |
| Motion blur: Rolling shutter | `rolling` | off, top_bottom, bottom_top, left_right, right_left | off | Rolling Shutter |
| Motion blur: Line time | `rolling_share` | As it says | 0.1 | Rolling Shutter Duration |
| Film: Floor | `floor` | The solid floor the lighting brings, in the Lit and Rendered views and in renders. Off: what is under height zero shows | on |  |
| Film: See-through sky | `transparent` | The background is left out and the file says where | off | Transparent |
| Film: See-through glass | `transparent_glass` | Glass lets the empty background show | off | Transparent Glass |
| Film: Up to roughness | `glass_roughness` | As it says | 0.1 | Roughness Threshold |
| Film: Pixel filter | `filter` | How samples near a pixel's edge count: box is as sharp as it gets, Blackman-Harris is Blender's. box, gaussian, blackman_harris | box | Pixel Filter |
| Film: Filter width | `filter_width` | As it says | 1.5 px | Width |
| Film: Film exposure | `film_exposure` | Multiplies the light in every file, layered EXR too | 1.0 × | Film Exposure |
| Sampling: Light threshold | `light_threshold` | Lamps that add less than this are sampled by chance: faster with many lamps | 0.0 | Light Threshold |
| Sampling: New noise every frame | `animate_seed` | The seed changes with the frame, so noise doesn't stick to the screen | off | Animate Seed |
| Sampling: Denoiser quality | `denoise_quality` | high, balanced, fast | high | Quality |
| Sampling: Denoiser sees | `denoise_guides` | What else it looks at to keep edges and textures. colour and normals, colour, nothing | colour and normals | Passes |
| Sampling: Denoise Prefilter | `denoise_prefilter` | Accurate cleans what it looks at first, by itself; fast along with the picture; none trusts it as it is. accurate, fast, none | accurate | Prefilter |
| Sampling: Glass Samples | `glass_samples` | Pixels that show glass go on to this many samples in a final render. Off, or no more than Max Samples: they stop with the rest. 0–65536 | Off | (none: Blender has no such setting) |
| Sampling: Viewport samples | `view_samples` | How far a still view goes on; 0: 1,024 | 0 | Viewport Max Samples |
| Sampling: Denoise the viewport | `view_denoise` | As it says | on | Viewport Denoise |
| Light paths: Matte bounces | `bounces_diffuse` | -1: only the total counts | -1 | Diffuse |
| Light paths: Glossy bounces | `bounces_glossy` | -1: only the total counts | -1 | Glossy |
| Light paths: Glass bounces | `bounces_glass` | -1: only the total counts | -1 | Transmission |
| Light paths: Fog bounces | `bounces_volume` | -1: only the total counts | -1 | Volume |
| Light paths: See-through layers | `bounces_clear` | -1: only the total counts | -1 | Transparent |
| Light paths: Fewest bounces | `min_bounces` | Paths are never cut short by chance before this; 0 is automatic | 0 | Min Light Bounces |
| Light paths: Reflected caustics | `reflective_caustics` | Light that a mirror throws onto something matte | on | Reflective Caustics |
| Light paths: Glass caustics | `refractive_caustics` | Light that glass gathers onto something matte | on | Refractive Caustics |
| Light paths: Blur glossy | `filter_glossy` | Softens sharp reflections after a matte bounce: fewer fireflies | 0.0 | Filter Glossy |
| Light paths: Fast sky light after | `ao_bounces` | After this many bounces the sky's light is guessed from what is near; 0 is off | 0 | Fast GI Bounces |
| Light paths: Fast sky light looks | `ao_distance` | As it says | 10.0 m | Distance |
| Light paths: Fast sky light strength | `ao_factor` | As it says | 1.0 | Factor |
| Colour: Look | `look` | On the display picture only; a layered EXR stays as filmed. none, very low contrast, low contrast, medium low contrast, medium high contrast, high contrast, very high contrast, punchy, greyscale | none | Look |
| Colour: Gamma | `gamma` | As it says | 1.0 | Gamma |
| Colour: Curve | `curve` | in:out pairs from 0 to 1 on the finished picture, e.g. 0:0 0.25:0.2 0.75:0.8 1:1 | empty | Curves |
| Colour: Red curve | `curve_red` | As it says | empty | Curves |
| Colour: Green curve | `curve_green` | As it says | empty | Curves |
| Colour: Blue curve | `curve_blue` | As it says | empty | Curves |
| Colour: White balance | `white_balance` | As it says | off | White Balance |
| Colour: White is | `temperature` | The light that should look white: 3200 for bulbs, 6500 for daylight | 6500.0 K | Temperature |
| Colour: Tint | `tint` | Takes out green (above) or magenta (below) | 10.0 | Tint |
| Files: EXR compression | `exr_codec` | ZIP, PIZ and RLE keep every number; DWAA and B44 are smaller and lose a little. zip, zips, piz, rle, none, pxr24, b44, b44a, dwaa, dwab | zip | Codec |
| Files: Half-size EXR numbers | `exr_half` | 16 bits in place of 32: half the size, fine for grading. Depth and masks stay 32 | off | Color Depth |
| Files: Picture quality | `quality` | JPEG, WebP, AVIF and JPEG 2000 | 90 | Quality |
| Files: Bits a colour | `bits` | PNG and TIFF take 8 or 16, DPX 10 or 16, video 8 or 10. 8, 10, 12, 16 | 8 | Color Depth |
| Files: Video | `video_codec` | ProRes and DNxHR for editing, FFV1 loses nothing. h264, h265, av1, vp9, prores, dnxhr, ffv1 | h264 | Video Codec |
| Files: Video quality | `video_quality` | 100 is as good as the codec gets | 80 | Output Quality |
| Files: Full picture every | `video_keys` | Frames between full pictures: 1 is easiest to scrub | 12 | Keyframe Interval |
| Files: Sound file | `video_sound` | A WAV that goes into the video | empty | Audio |
| Files: Replace files that exist | `overwrite` | As it says | on | Overwrite |
| Files: Mark frames taken | `placeholders` | Writes an empty file first, so several machines can share a shot | off | Placeholders |
| Files: Go on after a stop | `resume` | Keeps the progress of a picture beside it while it renders; after a stop or a crash the same scene goes on from there | on |  |
| Frame: Tile size | `tile_size` | Draws in tiles of at most this many pixels a side, to save graphics memory; 0 tiles only a picture too large to draw whole | 0 | Tile Size |
| Files: Write details into files | `metadata` | Scene, frame, time, camera, lens, samples and render time, in EXR, PNG, JPEG and video files | on | Metadata |
| Files: Burn text into the picture | `burn_in` | As it says | off | Burn Into Image |
| Files: What to burn | `burn_what` | Any of: scene date time frame camera lens focus size samples seconds note | scene frame camera lens | Include |
| Files: Text size | `burn_size` | Of the picture's height | 2.4 % | Font Size |
| Files: Note | `note` | As it says | empty | Note |
| Files: 3D pictures | `stereo_files` | separate files, side by side, top and bottom, red cyan glasses, interlaced lines | separate files | Stereo Mode |

Settings Blender has and we leave out, with the reasons, are in the plan.
