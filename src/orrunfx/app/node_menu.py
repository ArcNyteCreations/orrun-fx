# SPDX-License-Identifier: GPL-3.0-or-later
"""The Node Editor's Add menu: which menu and submenu every node type is in, and what else people call it.

The groups are those of Blender's Add menu for geometry nodes, with its submenus. Below a line come the app's own topics
(fields, simulation, characters, terrain ...). A type that no line names (a person's own asset) is under Asset.
``tests/app/test_node_menu.py`` checks that every node type is in the menu once."""

from __future__ import annotations

LINE = "-"
# (menu, ((submenu or "", "type type ..."), ...)); LINE parts Blender's groups from the app's own
MENU: tuple = (
    ("Attribute", (("", "attribute_create attribute_randomize attribute_promote attribute_transfer attribute_delete value_store near_statistics near_blur "
                        "text_names group_create value_group"),
                   ("Point Attributes", "point_code point_noise point_math point_remap"))),
    ("Input", (("Constant", "value_number value_vector value_colour value_rotation text_text"),
               ("Scene", "value_time scene_camera scene_final scene_bone value_image_info"),
               ("Import", "file_geometry file_shape file_table text_file volume_import library_model reference_image"))),
    ("Output", (("", "output text_warning"),)),
    ("Geometry", (("", "merge_geometry geometry_move"),
                  ("Read", "value_attribute value_position"),
                  ("Sample", "near_surface near_neighbour near_ray near_index near_element"),
                  ("Write", "value_position_set shape_name"),
                  ("Operations", "shape_bounds shape_hull blast shape_repeat list_filter shape_join shape_sort transform_geometry"),
                  ("Material", "material_change material_info"))),
    ("Curve", (("Read", "curve_info curve_point"), ("Sample", "curve_sample"), ("Write", "curve_normal"),
               ("Operations", "curve_to_points curve_tube curve_fillet curve_resample curve_reverse curve_trim curve_make"),
               ("Primitives", "curve_shape curve_quad line hanging_cable hang_along"))),
    ("Instances", (("", "instance_on_points copies_on_parts copies_array copy_to_points copies_vary instance_make instance_to_points instance_realize "
                        "instance_split instance_transform instance_set_transform instance_info"),)),
    ("Mesh", (("Primitives", "box_mesh grid sphere_mesh"), ("Operations", "curve_from_edges volume_from_shape edge_paths_curves"),
              ("Read", "edge_paths edge_paths_on"), ("Write", "shading_normals"), ("UV", "near_uv uv_tangent"))),
    ("Point", (("", "scatter volume_points objects_to_points"),)),
    ("Volume", (("Read", "volume_info"), ("Sample", "volume_sample volume_slope"), ("Write", "volume_outside"),
                ("Operations", "volume_clip volume_combine volume_place"), ("Primitives", "volume_from_value gas_volume"))),
    ("Texture", (("", "value_brick value_checker value_gabor value_gradient value_ies value_image value_magic value_noise value_voronoi value_wave "
                      "value_white_noise"),)),
    ("Utilities", (("", "value_choose value_switch empty"),
                   ("Bundle", "bundle_put bundle_take bundle_join bundle_names"),
                   ("Color", "value_blackbody value_ramp value_colour_adjust value_wavelength"),
                   ("Field", "near_accumulate near_on near_cluster"),
                   ("Function", "function_input function_use function_repeat"),
                   ("List", "list_make list_of list_count"),
                   ("Math", "value_math value_boolean value_integer_math value_compare value_clamp value_curve value_round value_range value_mix value_code"),
                   ("Matrix", "value_matrix value_transform value_matrix_math value_matrix_cells value_matrix_parts value_matrix_apply"),
                   ("Rotation", "value_rotate_rotation value_rotation_parts"),
                   ("Sound", "value_sound"),
                   ("Text", "text_join text_format text_change text_find text_split text_tags text_number text_from_number text_from_points text_shape "
                            "text_along_curve"),
                   ("Vector", "value_vector_math value_combine value_separate value_mapping value_rotate_vector value_radial"))),
    ("Zones", (("", "__zone_simulation__ __zone_foreach__ __zone_repeat__ foreach_begin foreach_end repeat_begin repeat_end sim_begin sim_end bake"),)),
    ("Subnet and Asset", (("", "__subnet__"),)),
    (LINE, ()),
    ("Field Modeling", (("Primitives", "field_box field_sphere field_cylinder field_cone field_torus field_capsule field_half_space field_outline "
                                       "field_profile field_curve field_spline field_nurbs_surface field_cage field_import"),
                        ("Operations", "field_boolean field_transform field_mirror field_array field_radial field_copy_to_points field_shell field_offset "
                                       "field_edge_bevel field_groove field_filter field_edit field_move field_parts"),
                        ("Deform", "field_simple_deform field_lattice_deform field_curve_deform field_shrinkwrap field_wave field_morph"),
                        ("Surface", "field_displace field_texture_displace field_lattice field_material field_inside field_paint"),
                        ("Sculpt", "sculpt_layer sculpt_extract"),
                        ("Welding", "field_weld_bead field_spot_weld field_weld"),
                        ("Weathering", "field_damage field_melt field_erode field_ice field_grow field_harden"),
                        ("Convert", "field_to_mesh field_views field_quad_remesh field_retopo"))),
    ("Simulation", (("Rigid Body", "rigid_box breakable fracture glue fissure rigid_solver"),
                    ("Water", "liquid_body liquid_points tank liquid_solver"),
                    ("Smoke and Fire", "pyro_preset gas_domain gas_source gas_solver"),
                    ("Smoke and Fire Steps", "gas_emit gas_advect gas_buoyancy gas_vorticity gas_diffuse gas_project gas_dissipate"),
                    ("Sand, Snow and Mud", "mpm_domain mpm_body mpm_solver"),
                    ("Particles", "particle_source particle_step particle_collide particle_attract particle_follow_gas particle_kill particle_streaks "
                                  "particle_burst hits flock flock_fight"),
                    ("Force Fields", "__force_push__ __force_wind__ __force_fan__ __force_whirlwind__ __force_whirlpool__ "
                                     "__force_magnet__ __force_spring__ __force_turbulence__ __force_drag__ __force_bend__ force force_solver"),
                    ("Cloth", "__add_garment__"),
                    ("Particle Forces", "force_wind force_fan force_vortex force_turbulence force_drag force_point force_curve force_objects"),
                    ("Weather", "weather weather_solver"),
                    ("Objects", "merge transform array randomize set_density sound_material hold_frames sim_scene"))),
    ("Character", (("", "character_body rig rig_pose"),
                   ("Skin", "skin_output skin_people skin_tone skin_details skin_surface skin_shine skin_freckles skin_moles skin_spots skin_pigment skin_eyes "
                            "skin_hair skin_adjust scan_skin_import"))),
    ("Vehicle", (("", "vehicle suspension vehicle_drive"),)),
    ("Hair", (("Generation", "hair_roots groom_fibres hair_fur curves_duplicate curves_from_splines"),
              ("Guides", "curves_tufts curves_blend curves_clump curves_braid curves_curl curves_twist"),
              ("Deformation", "curves_displace curves_frizz curves_noise curves_kink curves_roll curves_rotate curves_shrinkwrap curves_smooth "
                              "curves_straighten curves_length"),
              ("Groom", "groom_strokes curves_brush"),
              ("Read and Write", "curves_surface curves_profile hair_colour hair_scales"),
              ("Feathers", "feather_shape feather_trace feather_types feather_paint main_feathers feathers_between follow_feathers feather_layering "
                           "feather_strands"),
              ("Simulation", "hair_object hair_sim hair_solver"))),
    ("Terrain", (("Base", "terrain_macro terrain_preset terrain_place terrain_image follow_camera"),
                 ("Shape", "terrain_shape terrain_spline terrain_mask terrain_sculpt terrain_noise terrain_strata terrain_cliffs terrain_amplify"),
                 ("Erosion and Water", "terrain_erode terrain_river terrain_sea terrain_water terrain_snow terrain_climate"),
                 ("Surface", "terrain_material terrain_colour terrain_cover terrain_scatter"),
                 ("Rocks", "rock rock_preset"), ("Convert", "terrain_to_field"))),
    ("Plants", (("", "plant grow_plant plant_change plant_blend plant_trim plant_branches plant_season plant_vine"),
                ("Climate", "climate climate_area climate_ground"),
                ("Landscape", "grow_plants plant_community dead_wood life_sign footprints"),
                ("Animation", "plant_wind plant_react plant_spores"))),
    ("Scatter", (("", "scatter_things scatter_where scatter_near trail press_down"),
                 ("Paint Map", "own_map own_map_line own_map_spot own_map_fill own_map_attribute own_map_mask"))),
    ("Building", (("Village", "village_people village_buildings village_layout village_build"),
                  ("Building", "building building_style building_style_change building_floor building_wall building_roof building_stairs building_fence "
                               "building_furniture"))),
    ("Material", (("Output", "look_output look_pass"),
                  ("Shader", "look_surface look_lobe look_mix look_volume look_cel look_lines look_room look_seen"),
                  ("Input", "look_ao look_bevel look_camera look_fresnel look_gas look_face look_lamp look_path look_object look_place look_edge look_ray"),
                  ("Vector", "look_bump look_displace look_space"), ("Color", "look_light look_falloff"))),
    ("Paint", (("Layer", "paint_fill paint_strokes paint_path paint_folder paint_filter"),
               ("Generator", "mask_edge_wear mask_dirt mask_dust mask_cavity_grime mask_drips mask_gradient mask_facing_soft mask_thin mask_feature_id"),
               ("Mask", "mask_constant mask_curvature mask_ao mask_cavity mask_thickness mask_noise mask_height mask_facing mask_region mask_feature "
                        "mask_flood mask_filter mask_texture mask_data"),
               ("Texture", "tex_value tex_noise tex_cells tex_bump tex_grooves tex_image tex_data tex_position tex_direction tex_mask"),
               ("Adjust", "tex_blend tex_levels tex_hue tex_ramp tex_warp tex_math"))),
    ("Camera", (("", "camera_output camera_body camera_lens camera_focus camera_rig camera_operator camera_move camera_shake camera_impact camera_stereo "
                     "photo_match"),)),
    ("Effects", (("", "effect_output effect_timing lightning shell black_hole star_sky portal energy_surface glow_look gas_glow gas_node_glow"),)),
    ("Screen Windows", (("", "window window_text window_list window_bar window_icon window_line window_buttons window_columns window_group window_graph window_log window_drawing window_lamps"),)),
)
OTHER = "Subnet and Asset"

# other names a node is searched by: Blender's or Houdini's word where the label is another one
# the menus of one craft: a search lists them after the others ("noise" is Noise Texture before a paint layer's noise)
CRAFTS = frozenset(("Material", "Paint", "Hair", "Terrain", "Plants", "Scatter"))
ALIASES = {
    "__add_garment__": "cloth fabric sheet garment vellum",
    "field_texture_displace": "displace", "field_boolean": "boolean hole cut subtract difference union intersect", "field_groove": "panel line cut engrave",
    "field_shell": "solidify thickness hollow", "field_filter": "chamfer round bevel smooth fillet", "field_simple_deform": "bend twist taper stretch",
    "field_radial": "array circular polar", "field_offset": "inflate peak",
    "field_box": "box cube", "field_edge_bevel": "bevel chamfer fillet round",
    "scatter": "scatter distribute points on faces", "point_noise": "displace mountain attribute noise", "point_code": "wrangle vex attribute wrangle", "blast": "blast dissolve",
    "merge_geometry": "merge geometry", "merge": "merge", "curve_tube": "sweep polywire curve to mesh", "curve_resample": "curve resample", "curve_trim": "curve trim carve",
    "list_filter": "filter split", "attribute_delete": "attribute delete", "value_attribute": "attribute bind", "copies_vary": "randomize instances",
    "copies_array": "array duplicate", "near_cluster": "cluster points fuse", "value_rotate_vector": "rotate vector", "text_shape": "string to curves font text",
    "volume_clip": "clip grid", "volume_slope": "grid gradient volume analysis", "volume_place": "transform grid", "volume_outside": "set grid background",
    "volume_combine": "sdf grid boolean vdb combine", "volume_from_shape": "vdb from polygons mesh to sdf grid", "volume_from_value": "volume cube",
    "field_to_mesh": "volume to mesh grid to mesh convert vdb remesh", "look_gas": "volume info", "look_ray": "raycast", "look_light": "shader to color",
    "terrain_strata": "strata terrace heightfield terrace", "terrain_erode": "heightfield erode", "terrain_noise": "heightfield noise", "terrain_macro": "heightfield",
    "terrain_scatter": "heightfield scatter", "scatter_things": "scatter objects copy to points", "instance_on_points": "copy to points", "bake": "file cache",
    "shape_join": "merge by distance fuse", "shape_repeat": "duplicate elements copy", "shading_normals": "normal shade smooth", "geometry_move": "animate",
    "foreach_begin": "for each block", "plant": "tree bush grass flower", "grow_plants": "tree trees forest scatter", "plant_community": "tree trees forest", "shape_bounds": "bound", "transform_geometry": "transform xform", "value_code": "expression formula",
    "look_surface": "principled shader", "box_mesh": "cube", "sphere_mesh": "uv sphere", "material_change": "set material", "rigid_box": "rbd rigid body",
    "breakable": "rbd material fracture", "fracture": "voronoi fracture", "rigid_solver": "rbd solver bullet", "mpm_body": "sand snow mud", "liquid_body": "flip fluid",
    "gas_domain": "pyro smoke domain", "gas_source": "pyro source flow", "flock": "crowd boids", "scene_final": "is viewport", "file_table": "table import",
}  # fmt: skip


def places() -> dict[str, tuple[str, str]]:
    """Where each node type is: its menu and submenu ("" at the top of the menu)."""
    return {k: (menu, sub) for menu, subs in MENU for sub, kinds in subs for k in kinds.split()}


PLACES = places()


def menu_of(kind: str) -> tuple[str, str]:
    """The Add menu and submenu a node type is in."""
    return PLACES.get(kind, (OTHER, ""))


def words(kind: str, label: str) -> str:
    """What a search for a node type matches."""
    return f"{label} {kind} {' '.join(menu_of(kind))} {ALIASES.get(kind, '')}".lower()
