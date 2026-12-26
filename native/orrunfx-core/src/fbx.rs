// SPDX-License-Identifier: GPL-3.0-or-later
//! Reading FBX files (binary and ASCII, FBX 3000 to 7700) through ufbx, the reader Blender and Godot use.
//!
//! ufbx turns the file into metres, Y or Z up as it was, and works out pivots, rotation orders and inherited
//! scale, so what goes to Python is plain: nodes with one matrix a frame, polygon meshes, skins, shapes, cameras and
//! materials. `orrunfx.interchange.fbx_in` makes a `Doc` of it. Files the scene names (textures, caches) are never
//! opened here. There is no numpy twin: `native.COMPILED_ONLY`.

use crate::{count, filled, guard};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::collections::HashMap;

/// Memory ufbx may use for one file: a crafted file must not take the machine down.
const MAX_BYTES: usize = 16 << 30;
const MAX_FRAMES: usize = 100_000;
const NONE: u32 = u32::MAX;

fn bad(msg: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

/// A matrix's 12 numbers, row by row (3 rows of 4).
fn rows(m: &ufbx::Matrix) -> [f64; 12] {
    [
        m.m00, m.m01, m.m02, m.m03, m.m10, m.m11, m.m12, m.m13, m.m20, m.m21, m.m22, m.m23,
    ]
}

fn array<'py, T: numpy::Element>(py: Python<'py>, v: Vec<T>) -> Bound<'py, PyArray1<T>> {
    PyArray1::from_vec(py, v)
}

fn shaped<'py>(py: Python<'py>, v: Vec<f64>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(array(py, v).reshape(shape.to_vec())?.into_any())
}

fn allocator(limit: usize) -> ufbx::AllocatorOpts {
    ufbx::AllocatorOpts {
        memory_limit: limit,
        ..Default::default()
    }
}

/// How much of a channel's shapes to add at `weight`: its keyframes in between, as ufbx applies them.
fn shape_weights(ch: &ufbx::BlendChannel, weight: f64, out: &mut [f64]) {
    let k = &ch.keyframes;
    out.iter_mut().for_each(|w| *w = 0.0);
    if k.is_empty() {
        return;
    }
    // the rest shape sits among the keyframes at weight 0
    let mut stops: Vec<(f64, Option<usize>)> = k
        .iter()
        .enumerate()
        .map(|(i, f)| (f.target_weight, Some(i)))
        .collect();
    stops.push((0.0, None));
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    let hi = stops
        .iter()
        .position(|s| s.0 >= weight)
        .unwrap_or(stops.len() - 1)
        .max(1);
    let (a, b) = (stops[hi - 1], stops[hi]);
    let span = b.0 - a.0;
    let u = if span > 0.0 {
        (weight - a.0) / span
    } else {
        1.0
    };
    if let Some(i) = a.1 {
        out[i] += 1.0 - u;
    }
    if let Some(i) = b.1 {
        out[i] += u;
    }
}

/// The mesh's points at every time: one set when no shape changes over time.
fn mesh_points(mesh: &ufbx::Mesh, anim: &ufbx::Anim, times: &[f64]) -> PyResult<(Vec<f64>, usize)> {
    let n = mesh.num_vertices;
    let channels: Vec<&ufbx::BlendChannel> = mesh
        .blend_deformers
        .iter()
        .flat_map(|d| d.channels.iter().map(|c| &**c))
        .collect();
    let mut weights: Vec<Vec<f64>> = Vec::new();
    for ch in &channels {
        weights.push(
            times
                .iter()
                .map(|&t| ufbx::evaluate_blend_weight(anim, ch, t))
                .collect(),
        );
    }
    let moves = weights.iter().any(|w| w.iter().any(|x| *x != w[0]));
    let frames = if moves { times.len() } else { 1 };
    let mut out = filled(count(&[frames, n, 3], "fbx mesh")?, 0.0f64, "fbx mesh")?;
    for (f, block) in out.chunks_exact_mut((n * 3).max(1)).enumerate() {
        for (q, p) in block
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(mesh.vertices.iter())
        {
            q.copy_from_slice(&[p.x, p.y, p.z]);
        }
        for (ch, w) in channels.iter().zip(&weights) {
            if w[f] == 0.0 {
                continue;
            }
            let mut part = vec![0.0; ch.keyframes.len()];
            shape_weights(ch, w[f], &mut part);
            for (k, u) in ch.keyframes.iter().zip(&part) {
                if *u == 0.0 {
                    continue;
                }
                let s = &k.shape;
                for (&v, d) in s.offset_vertices.iter().zip(s.position_offsets.iter()) {
                    let at = v as usize * 3;
                    if v as usize >= n {
                        continue;
                    }
                    block[at] += u * d.x;
                    block[at + 1] += u * d.y;
                    block[at + 2] += u * d.z;
                }
            }
        }
    }
    Ok((out, frames))
}

fn mesh_dict<'py>(
    py: Python<'py>,
    mesh: &ufbx::Mesh,
    anim: &ufbx::Anim,
    times: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let (pts, frames) = mesh_points(mesh, anim, times)?;
    d.set_item("points", shaped(py, pts, &[frames, mesh.num_vertices, 3])?)?;
    // polygons only: single points and loose edges carry no surface
    let mut counts: Vec<i64> = Vec::new();
    let mut corner: Vec<usize> = Vec::new();
    let mut material: Vec<i64> = Vec::new();
    for (i, f) in mesh.faces.iter().enumerate() {
        if f.num_indices < 3 {
            continue;
        }
        counts.push(f.num_indices as i64);
        corner.extend((f.index_begin..f.index_begin + f.num_indices).map(|c| c as usize));
        material.push(mesh.face_material.get(i).map_or(
            -1,
            |&m| {
                if m == NONE {
                    -1
                } else {
                    m as i64
                }
            },
        ));
    }
    let idx: Vec<i64> = corner
        .iter()
        .map(|&c| mesh.vertex_indices[c] as i64)
        .collect();
    d.set_item("counts", array(py, counts))?;
    d.set_item("indices", array(py, idx))?;
    d.set_item("face_material", array(py, material))?;
    if mesh.vertex_uv.exists {
        let v = &mesh.vertex_uv;
        let out: Vec<f64> = corner
            .iter()
            .flat_map(|&c| {
                let p = v.values[v.indices[c] as usize];
                [p.x, p.y]
            })
            .collect();
        d.set_item("uv", shaped(py, out, &[corner.len(), 2])?)?;
    }
    if mesh.vertex_normal.exists {
        let v = &mesh.vertex_normal;
        let out: Vec<f64> = corner
            .iter()
            .flat_map(|&c| {
                let p = v.values[v.indices[c] as usize];
                [p.x, p.y, p.z]
            })
            .collect();
        d.set_item("normals", shaped(py, out, &[corner.len(), 3])?)?;
    }
    if let Some(skin) = mesh.skin_deformers.iter().next() {
        let s = PyDict::new(py);
        let mut bones: Vec<i64> = Vec::new();
        let mut to_bone: Vec<f64> = Vec::new();
        let mut to_world: Vec<f64> = Vec::new();
        for c in skin.clusters.iter() {
            bones.push(
                c.bone_node
                    .as_ref()
                    .map_or(-1, |n| n.element.typed_id as i64),
            );
            to_bone.extend(rows(&c.geometry_to_bone));
            to_world.extend(rows(&c.bind_to_world));
        }
        let k = bones.len();
        s.set_item("bones", array(py, bones))?;
        s.set_item("geometry_to_bone", shaped(py, to_bone, &[k, 3, 4])?)?;
        s.set_item("bind_to_world", shaped(py, to_world, &[k, 3, 4])?)?;
        let (mut vertex, mut cluster, mut weight) = (Vec::new(), Vec::new(), Vec::new());
        for (i, v) in skin.vertices.iter().enumerate() {
            let a = v.weight_begin as usize;
            let all: &[ufbx::SkinWeight] = skin.weights.as_ref();
            for w in all.get(a..a + v.num_weights as usize).unwrap_or(&[]) {
                vertex.push(i as i64);
                cluster.push(w.cluster_index as i64);
                weight.push(w.weight);
            }
        }
        s.set_item("vertex", array(py, vertex))?;
        s.set_item("cluster", array(py, cluster))?;
        s.set_item("weight", array(py, weight))?;
        d.set_item("skin", s)?;
    }
    let shapes = PyList::empty(py);
    for ch in mesh.blend_deformers.iter().flat_map(|d| d.channels.iter()) {
        // the shape at full weight; the keyframes on the way to it are for the animation
        let Some(k) = ch
            .keyframes
            .iter()
            .max_by(|a, b| a.target_weight.total_cmp(&b.target_weight))
        else {
            continue;
        };
        let (mut at, mut by) = (Vec::new(), Vec::new());
        for (&v, o) in k
            .shape
            .offset_vertices
            .iter()
            .zip(k.shape.position_offsets.iter())
        {
            if (v as usize) < mesh.num_vertices {
                at.push(v as i64);
                by.extend([o.x, o.y, o.z]);
            }
        }
        let s = PyDict::new(py);
        s.set_item("name", ch.element.name.to_string())?;
        let n = at.len();
        s.set_item("vertex", array(py, at))?;
        s.set_item("offset", shaped(py, by, &[n, 3])?)?;
        shapes.append(s)?;
    }
    d.set_item("shapes", shapes)?;
    d.set_item("caches", mesh.cache_deformers.len())?;
    d.set_item("skins", mesh.skin_deformers.len())?;
    Ok(d)
}

fn texture<'py>(py: Python<'py>, m: &ufbx::MaterialMap) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(t) = &m.texture else {
        return Ok(None);
    };
    if !m.texture_enabled {
        return Ok(None);
    }
    // a layered or shader texture is stood for by the first file in it
    let file = if t.has_file {
        Some(&**t)
    } else {
        t.file_textures.iter().next().map(|f| &**f)
    };
    let Some(f) = file else {
        return Ok(None);
    };
    let d = PyDict::new(py);
    d.set_item("name", f.element.name.to_string())?;
    d.set_item("relative", f.relative_filename.to_string())?;
    d.set_item("absolute", f.absolute_filename.to_string())?;
    d.set_item("data", PyBytes::new(py, &f.content))?;
    Ok(Some(d))
}

fn material_dict<'py>(
    py: Python<'py>,
    m: &ufbx::Material,
    ours: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", m.element.name.to_string())?;
    let p = &m.pbr;
    // plain FBX says nothing of metal; our writer keeps it where Blender's does
    let metal = if ours {
        &m.fbx.reflection_factor
    } else {
        &p.metalness
    };
    let one = |x: &ufbx::MaterialMap, other: f64| if x.has_value { x.value_vec4.x } else { other };
    let rgb = |x: &ufbx::MaterialMap, k: f64, other: f64| {
        if x.has_value {
            let v = x.value_vec4;
            if x.value_components == 1 {
                [k * v.x; 3]
            } else {
                [k * v.x, k * v.y, k * v.z]
            }
        } else {
            [other; 3]
        }
    };
    d.set_item("colour", rgb(&p.base_color, one(&p.base_factor, 1.0), 0.8))?;
    d.set_item("metallic", one(metal, 0.0))?;
    d.set_item("roughness", one(&p.roughness, 0.5))?;
    d.set_item("opacity", one(&p.opacity, 1.0))?;
    d.set_item(
        "emission",
        rgb(&p.emission_color, one(&p.emission_factor, 1.0), 0.0),
    )?;
    for (key, map) in [
        ("colour_map", &p.base_color),
        ("normal_map", &p.normal_map),
        ("emission_map", &p.emission_color),
        ("roughness_map", &p.roughness),
        ("metallic_map", metal),
    ] {
        if let Some(t) = texture(py, map)? {
            d.set_item(key, t)?;
        }
    }
    Ok(d)
}

/// The scene in an FBX file, in metres, and whether it came out Y up (else Z up).
fn load(data: &[u8], full: bool) -> Result<(ufbx::SceneRoot, bool), String> {
    let limit = if full { MAX_BYTES } else { 1 << 28 };
    // Z up files stay as they are and all others come out Y up, so that only nodes the file itself turned carry
    // a turn; the caller turns the whole scene
    let look = ufbx::LoadOpts {
        temp_allocator: allocator(limit),
        result_allocator: allocator(limit),
        load_external_files: false,
        ignore_all_content: true,
        file_format: ufbx::FileFormat::Fbx,
        ..Default::default()
    };
    let settings = ufbx::load_memory(data, look).map_err(|e| e.description.to_string())?;
    let y_up = settings.settings.axes.up != ufbx::CoordinateAxis::PositiveZ;
    let opts = ufbx::LoadOpts {
        temp_allocator: allocator(limit),
        result_allocator: allocator(limit),
        load_external_files: false,
        clean_skin_weights: true,
        use_blender_pbr_material: true,
        file_format: ufbx::FileFormat::Fbx,
        geometry_transform_handling: ufbx::GeometryTransformHandling::HelperNodes,
        inherit_mode_handling: ufbx::InheritModeHandling::Compensate,
        space_conversion: ufbx::SpaceConversion::ModifyGeometry,
        target_axes: if y_up {
            ufbx::CoordinateAxes::right_handed_y_up()
        } else {
            ufbx::CoordinateAxes::right_handed_z_up()
        },
        target_unit_meters: 1.0,
        normalize_normals: true,
        ..Default::default()
    };
    let scene = ufbx::load_memory(data, opts).map_err(|e| e.description.to_string())?;
    Ok((scene, y_up))
}

/// Fuzzing entry point (`crate::fuzzing::fbx_load`): the reader and the settings `fbx_scene` uses, with less memory.
/// Returns how many nodes it found; hostile bytes must end in an error.
pub fn load_only(data: &[u8]) -> usize {
    load(data, false).map_or(0, |(s, _)| {
        for n in s.nodes.iter() {
            let x = ufbx::evaluate_transform(&s.anim, n, s.anim.time_begin);
            std::hint::black_box(ufbx::transform_to_matrix(&x));
        }
        s.nodes.len()
    })
}

/// The scene in an FBX file's bytes, as plain dicts and arrays (see the module text). `fps`: how often to sample its
/// animation, None for the file's own rate. Raises ValueError with ufbx's reason for a file it can't read.
#[pyfunction]
#[pyo3(signature = (data, fps=None, clip=None))]
pub fn fbx_scene<'py>(
    py: Python<'py>,
    data: &[u8],
    fps: Option<f64>,
    clip: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    guard("fbx_scene", || {
        let (scene, y_up) = load(data, true).map_err(bad)?;
        // of several clips the fullest is read: some are empty leftovers
        let weigh =
            |s: &ufbx::AnimStack| -> usize { s.layers.iter().map(|l| l.anim_props.len()).sum() };
        let clips: Vec<String> = scene
            .anim_stacks
            .iter()
            .map(|s| s.element.name.to_string())
            .collect();
        let mut best: Option<&ufbx::AnimStack> = None;
        for s in scene.anim_stacks.iter() {
            if clip.map_or(best.is_none_or(|c| weigh(s) > weigh(c)), |n| {
                *s.element.name == *n
            }) {
                best = Some(s);
            }
        }
        if let (Some(n), None) = (clip, best) {
            return Err(bad(format!(
                "it has no clip {n:?}; it has: {}",
                clips.join(", ")
            )));
        }
        let anim = best.map_or(&*scene.anim, |s| &*s.anim);
        let rate = fps.unwrap_or(scene.settings.frames_per_second);
        if !(rate > 0.0 && rate <= 1000.0) {
            return Err(bad("the frame rate must be from 0 to 1000"));
        }
        let (t0, t1) = (anim.time_begin, anim.time_end);
        let animated = !scene.anim_curves.is_empty() && t1 > t0;
        let span = if animated { (t1 - t0) * rate } else { 0.0 };
        if !span.is_finite() || span > MAX_FRAMES as f64 {
            return Err(bad(format!(
                "its animation is {span:.0} frames long (at most {MAX_FRAMES})"
            )));
        }
        let frames = (span - 1e-3).ceil().max(0.0) as usize + 1;
        let times: Vec<f64> = (0..frames).map(|i| t0 + i as f64 / rate).collect();

        let out = PyDict::new(py);
        out.set_item("y_up", y_up)?;
        out.set_item("clips", clips)?;
        out.set_item("clip", best.map(|c| c.element.name.to_string()))?;
        out.set_item("fps", rate)?;
        out.set_item("start", if animated { (t0 * rate).round() } else { 0.0 })?;
        out.set_item("frames", frames)?;
        let materials = PyList::empty(py);
        let creator = &scene.metadata.creator;
        let ours = creator.starts_with("Orrastra") || creator.starts_with("Orrun FX"); // our name, and the old one
        for m in scene.materials.iter() {
            materials.append(material_dict(py, m, ours)?)?;
        }
        out.set_item("materials", materials)?;

        let meshes = PyList::empty(py);
        for m in scene.meshes.iter() {
            meshes.append(mesh_dict(py, m, anim, &times)?)?;
        }
        out.set_item("meshes", meshes)?;

        let nodes = PyList::empty(py);
        let mut seen: HashMap<u32, ()> = HashMap::new();
        for n in scene.nodes.iter() {
            seen.insert(n.element.typed_id, ());
            let d = PyDict::new(py);
            d.set_item("name", n.element.name.to_string())?;
            let parent = n.parent.as_ref().map_or(-1, |p| p.element.typed_id as i64);
            if parent >= 0 && !seen.contains_key(&(parent as u32)) {
                return Err(bad("its nodes are not in order"));
            }
            d.set_item("parent", parent)?;
            d.set_item("root", n.is_root)?;
            // one that comes and goes is kept: the first frame does not speak for the rest
            let blinks = anim.layers.iter().any(|l| {
                l.anim_props.iter().any(|p| {
                    p.element.element_id == n.element.element_id && &*p.prop_name == "Visibility"
                })
            });
            d.set_item("visible", n.visible || blinks)?;
            d.set_item("bone", n.bone.is_some())?;
            let mut m = filled(count(&[frames, 12], "fbx motion")?, 0.0f64, "fbx motion")?;
            for (q, &t) in m.as_chunks_mut::<12>().0.iter_mut().zip(&times) {
                let x = ufbx::evaluate_transform(anim, n, t);
                q.copy_from_slice(&rows(&ufbx::transform_to_matrix(&x)));
            }
            d.set_item("matrix", shaped(py, m, &[frames, 3, 4])?)?;
            d.set_item(
                "rest_world",
                shaped(py, rows(&n.node_to_world).to_vec(), &[3, 4])?,
            )?;
            if let Some(p) = n.bind_pose.as_ref().and_then(|p| {
                p.bone_poses
                    .iter()
                    .find(|b| b.bone_node.element.typed_id == n.element.typed_id)
            }) {
                d.set_item(
                    "bind_world",
                    shaped(py, rows(&p.bone_to_world).to_vec(), &[3, 4])?,
                )?;
            }
            if let Some(mesh) = &n.mesh {
                d.set_item("mesh", mesh.element.typed_id)?;
                let mats: Vec<i64> = n
                    .materials
                    .iter()
                    .map(|m| m.element.typed_id as i64)
                    .collect();
                d.set_item("materials", mats)?;
            }
            if let Some(c) = &n.camera {
                let cd = PyDict::new(py);
                let own = c.focal_length_mm;
                let focal: Vec<f64> = times
                    .iter()
                    .map(|&t| {
                        let p = ufbx::evaluate_prop(anim, &c.element, "FocalLength", t);
                        if p.value_vec4.x > 0.0
                            && c.aperture_mode == ufbx::ApertureMode::FocalLength
                        {
                            p.value_vec4.x
                        } else {
                            own
                        }
                    })
                    .collect();
                cd.set_item("focal", array(py, focal))?;
                // the film back that gives this lens the file's field of view, whatever the aperture mode
                cd.set_item("width", 2.0 * own * (c.field_of_view_tan.x))?;
                cd.set_item("height", 2.0 * own * (c.field_of_view_tan.y))?;
                cd.set_item("near", c.near_plane)?;
                cd.set_item("far", c.far_plane)?;
                cd.set_item(
                    "orthographic",
                    c.projection_mode == ufbx::ProjectionMode::Orthographic,
                )?;
                d.set_item("camera", cd)?;
            }
            nodes.append(d)?;
        }
        out.set_item("nodes", nodes)?;
        Ok(out)
    })
}
