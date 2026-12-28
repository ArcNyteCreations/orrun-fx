# Blender object settings: inventory diff

Every user-facing setting of Blender's `Object` (rna_object.cc) and where it lives in Orrastra, so gaps stay
visible (bible v3 section 6, plan B6). "Have" settings are in the object settings schema
(`src/orrunfx/scene/object_props.py`) and reachable in the Lens trays; the home column says what acts on them
today (renders, the viewport, or "stored": kept in the file and undoable, nothing reads it yet). `tests/app/test_lens_trays.py`
fails when a schema setting has no row in the Lens, and `tests/app/test_object_props_inventory.py` when the schema
names a Blender property this table does not list.

| Blender area | Object property | Status | Orrastra home |
|---|---|---|---|
| Transform | `location` | Have | Data tray (the type's position) |
| Transform | `rotation_euler` | Have | Data tray (rotation where the type has one) |
| Transform | `rotation_quaternion` | Have | rotation_mode QUATERNION (stored; type rotation is Euler today) |
| Transform | `rotation_axis_angle` | Have | rotation_mode AXIS_ANGLE (stored) |
| Transform | `rotation_mode` | Have | Lens > Transform > Transform: Rotation Mode (`rotation_mode`, stored) |
| Transform | `scale` | Have | Data tray (size / half extents per type) |
| Transform | `dimensions` | Have | Data tray (size per type) |
| Delta | `delta_location` | Have | Lens > Transform > Delta Transform: Delta Location (`delta_location`, stored) |
| Delta | `delta_rotation_euler` | Have | Lens > Transform > Delta Transform: Delta Rotation (`delta_rotation`, stored) |
| Delta | `delta_rotation_quaternion` | Have | delta_rotation (Euler only) |
| Delta | `delta_scale` | Have | Lens > Transform > Delta Transform: Delta Scale (`delta_scale`, stored) |
| Locks | `lock_location` | Have | Lens > Transform > Locks: Lock Location (`lock_location`, stored) |
| Locks | `lock_rotation` | Have | Lens > Transform > Locks: Lock Rotation (`lock_rotation`, stored) |
| Locks | `lock_rotation_w` | Gap | gap: no 4D lock (no quaternion rotation yet) |
| Locks | `lock_rotations_4d` | Gap | gap: as above |
| Locks | `lock_scale` | Have | Lens > Transform > Locks: Lock Scale (`lock_scale`, stored) |
| Relations | `parent` | Have | Lens > Object > Relations: Parent (`parent`); Object > Attach (docs/ATTACH.md) |
| Relations | `parent_type` | Have | Lens > Object > Relations: Parent Type (`parent_type`) |
| Relations | `parent_bone` | Have | Lens > Object > Relations: Part (`parent_part`): a joint of a character |
| Relations | `matrix_parent_inverse` | Have | set by Attach (`parent_inverse`) |
| Relations | `constraints[Child Of].use_location_x` | Have | Lens > Object > Relations: Follows Location, Rotation, Scale (`parent_takes`) |
| Relations | `constraints[Child Of].influence` | Have | attach, hand on and let go from a frame on (`parent_later`); gap: a share between 0 and 1 |
| Relations | `parent_vertices` | Have | Part (`parent_part`): 1 or 3 points of a shape's mesh; gap: points of cloth or of a character's skin |
| Relations | `track_axis` | Have | set on the Track To constraint itself (docs/CONSTRAINTS.md) |
| Relations | `up_axis` | Gap | gap: as above |
| Relations | `pass_index` | Have | Lens > Object > Relations: Pass Index (`pass_index`, stored) |
| Collections | `users_collection` | Have | Lens > Object > Groups: Groups (`sets`); Lens > Object > Groups: Layer (`layer`, stored) |
| Instancing | `instance_type` | Have | Lens > Object > Instancing: Instancing (`instancing`, stored) |
| Instancing | `instance_collection` | Have | Lens > Object > Instancing: Instance Set (`instance_collection`, stored) |
| Instancing | `use_instance_faces_scale` | Have | Lens > Object > Instancing: Scale By Face (`instance_scale`, stored) |
| Instancing | `show_instancer_for_viewport` | Gap | gap |
| Instancing | `show_instancer_for_render` | Gap | gap |
| Motion paths | `motion_path` | Have | Lens > Object > Motion Paths: Show Motion Path (`motion_path`, the viewport) |
| Motion paths | `animation_visualization.motion_path.range` | Have | Lens > Object > Motion Paths: Range (`motion_path_range`, stored) |
| Motion paths | `animation_visualization.motion_path.frame_start` | Have | Lens > Object > Motion Paths: Start (`motion_path_start`, stored) |
| Motion paths | `animation_visualization.motion_path.frame_end` | Have | Lens > Object > Motion Paths: End (`motion_path_end`, stored) |
| Motion paths | `animation_visualization.motion_path.frame_step` | Have | Lens > Object > Motion Paths: Step (`motion_path_step`, stored) |
| Visibility | `hide_viewport` | Have | Lens > Visibility > Show In: Viewports (`show_viewport`, the viewport) |
| Visibility | `hide_render` | Have | Lens > Visibility > Show In: Renders (`show_render`, renders) |
| Visibility | `hide_select` | Have | Lens > Visibility > Show In: Selectable (`selectable`) |
| Visibility | `visible_camera` | Have | Lens > Visibility > Ray Visibility: Camera (`ray_camera`, renders) |
| Visibility | `visible_diffuse` | Have | Lens > Visibility > Ray Visibility: Diffuse (`ray_diffuse`, renders) |
| Visibility | `visible_glossy` | Have | Lens > Visibility > Ray Visibility: Glossy (`ray_glossy`, renders) |
| Visibility | `visible_transmission` | Have | Lens > Visibility > Ray Visibility: Transmission (`ray_transmission`, renders) |
| Visibility | `visible_volume_scatter` | Have | Lens > Visibility > Ray Visibility: Volume Scatter (`ray_volume`, renders) |
| Visibility | `visible_shadow` | Have | Lens > Visibility > Ray Visibility: Shadow (`ray_shadow`, renders) |
| Visibility | `is_holdout` | Have | Lens > Visibility > Mask: Holdout (`holdout`, renders) |
| Visibility | `is_shadow_catcher` | Have | Lens > Visibility > Mask: Shadow Catcher (`shadow_catcher`, renders) |
| Visibility | `light_linking` | Have | the two rows below |
| Visibility | `light_linking.receiver_collection` | Have | Lens > Visibility > Light Linking: Lit By (`lit_by`, renders): the lamps that light it, named on the object rather than on the lamp |
| Visibility | `light_linking.blocker_collection` | Have | Lens > Visibility > Light Linking: Shadows From (`shadows_from`, renders) |
| Visibility | `cycles.use_motion_blur` | Have | Lens > Visibility > Movement: Motion Blur (`motion_blur`, renders) |
| Visibility | `none` | Ours | Lens > Visibility > Movement: Stepped Animation (`held_frames`, renders and the viewport) and Counted from frame (`held_from`, renders and the viewport): a new drawing every few frames |
| Viewport display | `show_name` | Have | Lens > Display > Show: Name (`show_name`, the viewport) |
| Viewport display | `show_axis` | Have | Lens > Display > Show: Axes (`show_axes`, the viewport) |
| Viewport display | `show_wire` | Have | Lens > Display > Show: Wireframe (`show_wire`, the viewport) |
| Viewport display | `show_bounds` | Have | Lens > Display > Show: Bounds (`show_bounds`, the viewport) |
| Viewport display | `display_bounds_type` | Have | Lens > Display > Look: Bounds Shape (`bounds_type`, stored) |
| Viewport display | `show_in_front` | Have | Lens > Display > Show: In Front (`show_in_front`, the viewport) |
| Viewport display | `display_type` | Have | Lens > Display > Look: Display As (`display_as`, the viewport) |
| Viewport display | `color` | Have | Lens > Display > Look: Color (`colour`, the viewport) |
| Viewport display | `show_texture_space` | Not needed | not needed: no texture space on fields (parity map: field UV-free texturing) |
| Viewport display | `show_all_edges` | Not needed | not needed: polygon display |
| Line art | `lineart` | Gap | gap: per-object line art; the Outlines look node inks a material's outline and edges |
| Custom properties | `id_properties` | Have | custom (CUSTOM tray) |
| Data | `data` | Have | Data tray (the object's type settings) and Field model |
| Modifiers | `modifiers` | Have | Nodes tray (the Graph chain replaces the stack) |
| Constraints | `constraints` | Have | Object > Constraints (`constraints`): Track To, Follow Path, Lag and the others (docs/CONSTRAINTS.md) |
| Materials | `material_slots` | Gap | gap: Materials tray once the shader graph lands (parity map 3.6) |
| Physics | `rigid_body` | Have | Data tray (rigid box density, velocity) and the Simulate bench |
| Physics | `collision` | Have | Data tray (mesh collider friction, hold) |
| Particles | `particle_systems` | Have | Groom verb (hair) and Simulate bench |
| Shading | `pass_index` | Have | Lens > Object > Relations: Pass Index (`pass_index`, stored) |
