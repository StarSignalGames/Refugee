//! Geometry nodes, evaluated in the engine: Blender's node graphs (exported by the BlenderXPort add-on as `geonodes.json`) turned into
//! meshes on the CPU, one frame at a time. Only the nodes the scenes use are implemented (see [`SUPPORTED`]); a graph that uses
//! another is refused with the node's name, and the exporter bakes that object instead.
//!
//! - [`Library`]: the graphs, the fonts and the material factors an export holds.
//! - [`evaluate`]: a group's geometry at a frame, from its input values.
//! - [`to_mesh`]: that geometry as an engine [`Mesh`] (flat shaded, a submesh per material).

pub mod earcut;
mod eval;
pub mod field;
pub mod geometry;
pub mod ops;
pub mod text;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use glam::Vec3;
use serde_json::Value;

use super::mesh::{Mesh, Submesh, Vertex};
use super::textures::MaterialFactors;
use geometry::{Geometry, NO_MATERIAL};

/// Attributes the engine reads when it makes a mesh (Blender's materials read them in the shader): `fade` scales a face's emission,
/// and `lx` and `edge` reveal a face: it shows where its `lx` (a position along the text) is below `edge` (the front of a wipe).
pub const ENGINE_ATTRS: &[&str] = &["fade", "lx", "edge"];

/// The node types the evaluator implements.
pub const SUPPORTED: &[&str] = &[
    "NodeGroupInput",
    "NodeGroupOutput",
    "GeometryNodeStringToCurves",
    "GeometryNodeInputSceneTime",
    "GeometryNodeInputIndex",
    "GeometryNodeInputPosition",
    "GeometryNodeInputNamedAttribute",
    "ShaderNodeMath",
    "ShaderNodeVectorMath",
    "ShaderNodeMix",
    "ShaderNodeCombineXYZ",
    "ShaderNodeSeparateXYZ",
    "FunctionNodeRandomValue",
    "GeometryNodeTranslateInstances",
    "GeometryNodeStoreNamedAttribute",
    "GeometryNodeRealizeInstances",
    "GeometryNodeBoundBox",
    "GeometryNodeFillCurve",
    "GeometryNodeExtrudeMesh",
    "GeometryNodeSetMaterial",
    "GeometryNodeResampleCurve",
    "GeometryNodeTrimCurve",
    "GeometryNodeCurvePrimitiveCircle",
    "GeometryNodeCurveToMesh",
    "GeometryNodeMeshToCurve",
    "GeometryNodeDeleteGeometry",
    "GeometryNodeTransform",
    "GeometryNodeJoinGeometry",
    "GeometryNodePoints",
    "GeometryNodeSetPosition",
    "GeometryNodeMeshIcoSphere",
    "GeometryNodeInstanceOnPoints",
];

#[derive(Debug, Clone)]
pub enum Input {
    /// A constant (a number, bool, string, or an array for a vector), or an object naming a font or material.
    Value(Value),
    /// The outputs it is linked to: (node index, output identifier).
    Links(Vec<(usize, String)>),
}

#[derive(Debug, Clone)]
pub struct GNode {
    pub name: String,
    pub ty: String,
    pub props: serde_json::Map<String, Value>,
    pub inputs: HashMap<String, Input>,
}

#[derive(Debug, Clone)]
pub struct InputDef {
    pub name: String,
    pub id: String,
}

#[derive(Debug, Clone)]
pub struct Graph {
    pub inputs: Vec<InputDef>,
    pub nodes: Vec<GNode>,
    pub output: usize,
    /// The attribute names a Named Attribute node reads: other stored attributes are for materials, and are skipped.
    pub read_attrs: HashSet<String>,
}

/// The graphs of an export, with the fonts and material factors they use.
#[derive(Debug, Default)]
pub struct Library {
    pub groups: HashMap<String, Graph>,
    pub fonts: HashMap<String, Vec<u8>>,
    pub materials: HashMap<String, [f32; 10]>,
    /// The emission strength of a material that is keyed in Blender: the first frame, and one value per frame from there (the last
    /// holds). It replaces the strength in the material's factors.
    pub strengths: HashMap<String, (i32, Vec<f32>)>,
    /// Groups that could not be read (a node the engine does not have yet), each with the reason.
    pub problems: Vec<String>,
    /// A material's colour texture (its other maps are found by name beside it), when it has one. The meshes the graphs make
    /// carry texture coordinates laid flat across the whole of what they make (see [`to_mesh`]).
    pub textures: HashMap<String, std::path::PathBuf>,
}

/// A value for a group input.
#[derive(Debug, Clone, PartialEq)]
pub enum InputValue {
    Float(f32),
    Vec3(Vec3),
    Text(String),
}

fn parse_graph(name: &str, value: &Value) -> Result<Graph, String> {
    let raw_nodes = value["nodes"].as_array().ok_or_else(|| format!("{name}: no nodes"))?;
    let index: HashMap<&str, usize> = raw_nodes.iter().enumerate().filter_map(|(i, n)| n["name"].as_str().map(|s| (s, i))).collect();
    let mut unsupported: Vec<String> = Vec::new();
    let mut nodes = Vec::with_capacity(raw_nodes.len());
    let mut read_attrs = HashSet::new();
    for raw in raw_nodes {
        let node_name = raw["name"].as_str().unwrap_or("").to_string();
        let ty = raw["type"].as_str().unwrap_or("").to_string();
        if !SUPPORTED.contains(&ty.as_str()) {
            unsupported.push(format!("{node_name} ({ty})"));
        }
        let props = raw["props"].as_object().cloned().unwrap_or_default();
        let mut inputs = HashMap::new();
        for (id, spec) in raw["inputs"].as_object().into_iter().flatten() {
            if let Some(links) = spec["links"].as_array() {
                let mut targets = Vec::new();
                for link in links {
                    let from = link[0].as_str().unwrap_or("");
                    let node = *index.get(from).ok_or_else(|| format!("{name}: {node_name} links to a missing node {from:?}"))?;
                    targets.push((node, link[1].as_str().unwrap_or("").to_string()));
                }
                inputs.insert(id.clone(), Input::Links(targets));
            } else if spec.get("value").is_some() {
                inputs.insert(id.clone(), Input::Value(spec["value"].clone()));
            }
        }
        if ty == "GeometryNodeInputNamedAttribute" {
            if let Some(Input::Value(Value::String(s))) = inputs.get("Name") {
                read_attrs.insert(s.clone());
            }
        }
        nodes.push(GNode { name: node_name, ty, props, inputs });
    }
    if !unsupported.is_empty() {
        return Err(format!("{name}: not supported yet: {}", unsupported.join(", ")));
    }
    let output = nodes.iter().position(|n| n.ty == "NodeGroupOutput").ok_or_else(|| format!("{name}: no group output"))?;
    let inputs = value["inputs"].as_array().map(|a| a.iter().map(|i| InputDef { name: i["name"].as_str().unwrap_or("").to_string(), id: i["id"].as_str().unwrap_or("").to_string() }).collect()).unwrap_or_default();
    Ok(Graph { inputs, nodes, output, read_attrs })
}

impl Library {
    /// Reads `geonodes.json` (its text) from `folder`: the fonts it names are read from there.
    pub fn parse(bytes: &[u8], folder: &Path) -> Result<Library, String> {
        let doc: Value = serde_json::from_slice(bytes).map_err(|e| format!("geonodes.json: {e}"))?;
        let mut lib = Self::from_value(&doc, &|file| std::fs::read(folder.join(file)).map_err(|e| format!("{file}: {e}")))?;
        for (name, file) in doc["textures"].as_object().into_iter().flatten() {
            if let Some(file) = file.as_str() {
                lib.textures.insert(name.clone(), folder.join(file));
            }
        }
        Ok(lib)
    }

    pub fn from_value(doc: &Value, read: &dyn Fn(&str) -> Result<Vec<u8>, String>) -> Result<Library, String> {
        let mut lib = Library::default();
        for (name, file) in doc["fonts"].as_object().into_iter().flatten() {
            lib.fonts.insert(name.clone(), read(file.as_str().unwrap_or(""))?);
        }
        for (name, factors) in doc["materials"].as_object().into_iter().flatten() {
            let list: Vec<f32> = factors.as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect()).unwrap_or_default();
            if list.len() == 10 {
                let mut array = [0.0; 10];
                array.copy_from_slice(&list);
                lib.materials.insert(name.clone(), array);
            }
        }
        for (name, track) in doc["material_strength"].as_object().into_iter().flatten() {
            let values: Vec<f32> = track["values"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect()).unwrap_or_default();
            if !values.is_empty() {
                lib.strengths.insert(name.clone(), (track["frame_start"].as_i64().unwrap_or(1) as i32, values));
            }
        }
        for (name, group) in doc["groups"].as_object().into_iter().flatten() {
            match parse_graph(name, group) {
                Ok(graph) => {
                    lib.groups.insert(name.clone(), graph);
                }
                Err(e) => lib.problems.push(e),
            }
        }
        Ok(lib)
    }
}

/// What a group evaluates to: realized geometry, and the names of the materials its faces refer to.
pub struct Evaluated {
    pub geometry: Geometry,
    pub materials: Vec<String>,
    /// Whether the result depends on the frame it was evaluated at (apart from the materials' keyed strengths).
    pub time_used: bool,
    /// A `min_half_width` up to this leaves the result as it is (infinite when no line is swept).
    pub narrowest: f32,
}

/// Evaluates `group` at `frame` (the scene's frame number, at `fps`) with the given input values, by identifier.
///
/// `min_half_width` is half the narrowest a swept line may be, in the geometry's own space: a line thinner than a pixel flickers.
pub fn evaluate(lib: &Library, group: &str, inputs: &HashMap<String, InputValue>, frame: f32, fps: f32, min_half_width: f32) -> Result<Evaluated, String> {
    let graph = lib.groups.get(group).ok_or_else(|| format!("no node group named {group:?}"))?;
    let mut eval = eval::Eval::new(lib, graph, inputs, frame, fps, min_half_width);
    field::take_time_read();
    let geometry = eval.run()?;
    let time_used = field::take_time_read();
    Ok(Evaluated { geometry: geometry.realized(), materials: eval.materials, time_used, narrowest: eval.narrowest })
}

/// A Blender curve object with a round bevel: its polylines, the bevel's radius and roundness, and the material it is drawn with.
#[derive(Debug, Clone, PartialEq)]
pub struct CurveSpec {
    pub splines: Vec<(Vec<Vec3>, bool)>,
    pub bevel_depth: f32,
    pub resolution: usize,
    pub material: Option<String>,
}

/// The curve as a tube, from the fraction `start` to `end` of its length (Blender's bevel factors: a line that draws itself on).
pub fn evaluate_curve(spec: &CurveSpec, start: f32, end: f32, min_half_width: f32) -> Evaluated {
    let mut curves = geometry::CurveGeo::default();
    for (points, cyclic) in &spec.splines {
        if points.len() >= 2 {
            curves.push_curve(points, *cyclic);
        }
    }
    let drawn = ops::trim_factor(&curves, &|_| start, &|_| end, &|_| true);
    let profile = ops::circle((2 + spec.resolution).max(4), spec.bevel_depth);
    let mut mesh = ops::curve_to_mesh(&drawn, Some(&profile), 1.0, min_half_width);
    let materials: Vec<String> = spec.material.iter().cloned().collect();
    if !materials.is_empty() {
        mesh.face_material.iter_mut().for_each(|m| *m = 0);
    }
    let radius = ops::profile_radius(Some(&profile));
    Evaluated { geometry: Geometry::from_mesh(mesh), materials, time_used: false, narrowest: if radius > 0.0 { radius } else { f32::INFINITY } }
}

impl Library {
    /// The keyed emission strength of `material` at `frame`, if it is keyed.
    pub fn strength_at(&self, material: &str, frame: i32) -> Option<f32> {
        let (start, values) = self.strengths.get(material)?;
        values.get(((frame - start).max(0) as usize).min(values.len() - 1)).copied()
    }
}

fn factors_of(values: &[f32; 10]) -> MaterialFactors {
    MaterialFactors {
        base_color: [values[0], values[1], values[2], values[3]],
        emissive: [values[4], values[5], values[6]],
        emissive_strength: values[7],
        metallic: values[8],
        roughness: values[9],
        transmission: 0.0,
    }
}

/// The evaluated geometry as an engine mesh: flat-shaded triangles, a submesh for each material. A `fade` point attribute scales a
/// face's emission (a material that reads it does so in Blender's shader): faces are grouped by their fade, in sixteenths.
pub fn to_mesh(evaluated: &Evaluated, lib: &Library, name: &str, frame: i32) -> Mesh {
    let mut mesh = Mesh { name: name.to_string(), vertices: Vec::new(), indices: Vec::new(), submeshes: Vec::new() };
    let Some(source) = &evaluated.geometry.mesh else { return mesh };
    let fade = source.point_attrs.get("fade");
    let reveal = source.point_attrs.get("lx").zip(source.point_attrs.get("edge"));
    // Texture coordinates laid flat (the graph's x and y) across the whole of what it made: u from left to right, v from the top
    // down. All its points count, the ones a wipe or a trim leaves out too, so the texture does not slide as they come in.
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &source.positions {
        lo = lo.min(*p);
        hi = hi.max(*p);
    }
    let span = (hi - lo).max(Vec3::splat(1e-6));
    let uv_of = |p: Vec3| [(p.x - lo.x) / span.x, (hi.y - p.y) / span.y];
    // Face groups: (material, fade bucket) -> faces.
    let mut groups: std::collections::BTreeMap<(u32, i32), Vec<usize>> = std::collections::BTreeMap::new();
    for (i, face) in source.faces.iter().enumerate() {
        if face.len() < 3 {
            continue;
        }
        if let Some((lx, edge)) = reveal {
            // A face the wipe has not reached is not there (a face that carries neither attribute has both at 0, and stays).
            let mean = |values: &Vec<f32>| face.iter().map(|&v| values.get(v as usize).copied().unwrap_or(0.0)).sum::<f32>() / face.len() as f32;
            let (x, front) = (mean(lx), mean(edge));
            if (x != 0.0 || front != 0.0) && x > front {
                continue;
            }
        }
        let bucket = match fade {
            Some(values) => {
                let mean = face.iter().map(|&v| values.get(v as usize).copied().unwrap_or(0.0)).sum::<f32>() / face.len() as f32;
                (mean * 16.0).round() as i32
            }
            None => 16,
        };
        if bucket <= 0 {
            continue;
        }
        groups.entry((source.face_material.get(i).copied().unwrap_or(NO_MATERIAL), bucket)).or_default().push(i);
    }
    for ((material, bucket), faces) in groups {
        let first = mesh.indices.len() as u32;
        for &f in &faces {
            let face = &source.faces[f];
            let n = {
                let mut n = Vec3::ZERO;
                for k in 0..face.len() {
                    let (p, q) = (source.positions[face[k] as usize], source.positions[face[(k + 1) % face.len()] as usize]);
                    n += Vec3::new((p.y - q.y) * (p.z + q.z), (p.z - q.z) * (p.x + q.x), (p.x - q.x) * (p.y + q.y));
                }
                n.normalize_or_zero()
            };
            let base = mesh.vertices.len() as u32;
            for &v in face {
                let p = source.positions[v as usize];
                mesh.vertices.push(Vertex { position: p.to_array(), normal: n.to_array(), uv: uv_of(p) });
            }
            for k in 1..face.len() as u32 - 1 {
                mesh.indices.extend([base, base + k, base + k + 1]);
            }
        }
        let material_name = evaluated.materials.get(material as usize);
        let mut factors = material_name.and_then(|m| lib.materials.get(m)).map(factors_of);
        if let (Some(f), Some(strength)) = (factors.as_mut(), material_name.and_then(|m| lib.strength_at(m, frame))) {
            f.emissive_strength = strength;
        }
        if let (Some(f), true) = (factors.as_mut(), fade.is_some()) {
            f.emissive_strength *= bucket as f32 / 16.0;
        }
        let texture = material_name.and_then(|m| lib.textures.get(m));
        mesh.submeshes.push(Submesh {
            texture: texture.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            first_index: first,
            index_count: mesh.indices.len() as u32 - first,
            maps: texture.map(|p| crate::scene::textures::find_maps(p)),
            alpha_mask: None,
            factors,
        });
    }
    mesh
}
