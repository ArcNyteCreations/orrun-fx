# People: where the data comes from

**`people.npz`** (made by `scripts/people_data.py`): the MakeHuman base mesh `hm08` with its age, sex, weight, height and face-type
shapes, by the MakeHuman team, and the ARKit face shapes `faceunits01` made for that mesh. All released as CC0-1.0. Artists
modelled the child shapes; no scan or measurement of a real child is in them. Shapes of the genitals, breasts and buttocks
are left out, and the mesh's own helper pieces too.

**`motions/stand.bvh`**: 18 seconds of `Neutral_ID` from the 100STYLE dataset by Ian Mason, Sebastian Starke and Taku Komura,
CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/), https://doi.org/10.5281/zenodo.8127870. Cut to 18 s and resampled to
30 frames a second.

**`motions/shelf.npz`, `motions/shelf.json`** (made by `scripts/motion_shelf_data.py`), each clip named with its source in `shelf.json`:

- Walks, runs and standing idles: cut from the 100STYLE dataset by Ian Mason, Sebastian Starke and Taku Komura, CC-BY-4.0
  (https://creativecommons.org/licenses/by/4.0/), https://doi.org/10.5281/zenodo.8127870. Joint places only, resampled, looped, feet
  and heads levelled.
- Most actions and poses: cut from the CMU Graphics Lab Motion Capture Database, changed in the same way. "The data used in this
  project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217." It is free for all
  uses and may be included in commercial products, but the motion data itself may not be resold, even in converted form.
- `hug`: made for this project.

**`motions/going.npz`** (made by the same script): whole takes of people starting, walking, turning, running and stopping, as joint places
only, resampled. The ways of walking are from 100STYLE (CC-BY-4.0, as above), the plain walks, turns and runs from the CMU Graphics Lab
Motion Capture Database, under the same terms as above: free for all uses, but the motion data itself may not be resold.

**`../ages.py`**: median heights from the CDC 2000 growth charts (US National Center for Health Statistics, public domain,
https://www.cdc.gov/growthcharts/cdc-data-files.htm); head share of the height from Domljan et al., Applied Sciences 14 (2024) 7185,
https://doi.org/10.3390/app14167185 (CC BY 4.0). Only the numbers named there are used. Outfits and hairstyles are made by our own
code: no outside patterns, meshes or pictures.
