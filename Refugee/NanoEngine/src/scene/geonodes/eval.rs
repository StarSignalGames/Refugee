//! The evaluator: walks a graph from its output, building a geometry for each geometry node and a field (an expression over the
//! elements of a domain) for each value node, memoised, so a node used twice is evaluated once.

use std::collections::HashMap;
use std::rc::Rc;

use glam::{EulerRot, Mat4, Quat, Vec3};
use serde_json::Value;

use super::field::{Ctx, Domain, F, MathOp, Val, VecOp, eval as eval_field};
use super::geometry::{CurveGeo, Geometry, InstanceGeo, MeshGeo};
use super::{GNode, Graph, Input, InputValue, Library, ops, text};

pub struct Eval<'a> {
    lib: &'a Library,
    graph: &'a Graph,
    inputs: &'a HashMap<String, InputValue>,
    frame: f32,
    fps: f32,
    /// Half the narrowest a swept line may be, in the geometry's own space (see `ops::curve_to_mesh`).
    min_half: f32,
    geo_memo: HashMap<usize, Rc<Geometry>>,
    field_memo: HashMap<(usize, String), Rc<F>>,
    /// Material names, in the order faces refer to them.
    pub materials: Vec<String>,
    /// The thinnest sweep's half width before `min_half` (infinite with no sweeps): a `min_half` up to this changes nothing.
    pub narrowest: f32,
}

fn json_val(v: &Value) -> Option<Val> {
    match v {
        Value::Number(n) => n.as_f64().map(|x| Val::F(x as f32)),
        Value::Bool(b) => Some(Val::F(if *b { 1.0 } else { 0.0 })),
        Value::Array(a) if a.len() >= 3 => Some(Val::V(Vec3::new(a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32))),
        _ => None,
    }
}

fn empty() -> Rc<Geometry> {
    Rc::new(Geometry::default())
}

impl<'a> Eval<'a> {
    pub fn new(lib: &'a Library, graph: &'a Graph, inputs: &'a HashMap<String, InputValue>, frame: f32, fps: f32, min_half: f32) -> Self {
        Eval { lib, graph, inputs, frame, fps, min_half, geo_memo: HashMap::new(), field_memo: HashMap::new(), materials: Vec::new(), narrowest: f32::INFINITY }
    }

    pub fn run(&mut self) -> Result<Geometry, String> {
        let graph: &'a Graph = self.graph;
        // The group's output is whatever its output node has linked (the socket is named by the group's interface).
        let node = &graph.nodes[graph.output];
        let linked = node.inputs.get("Geometry").into_iter().chain(node.inputs.values()).find_map(|input| match input {
            Input::Links(links) if !links.is_empty() => Some(links[0].0),
            _ => None,
        });
        match linked {
            Some(source) => Ok((*self.geo_of(source)?).clone()),
            None => Ok(Geometry::default()),
        }
    }

    fn node(&self, i: usize) -> &'a GNode {
        let graph: &'a Graph = self.graph;
        &graph.nodes[i]
    }

    // --- reading a node's inputs ---

    fn geo_in(&mut self, n: usize, id: &str) -> Result<Rc<Geometry>, String> {
        match self.node(n).inputs.get(id) {
            Some(Input::Links(links)) if !links.is_empty() => self.geo_of(links[0].0),
            _ => Ok(empty()),
        }
    }

    fn geo_multi(&mut self, n: usize, id: &str) -> Result<Vec<Rc<Geometry>>, String> {
        let mut parts = Vec::new();
        if let Some(Input::Links(links)) = self.node(n).inputs.get(id) {
            for (node, _) in links {
                parts.push(self.geo_of(*node)?);
            }
        }
        Ok(parts)
    }

    fn linked(&self, n: usize, id: &str) -> bool {
        matches!(self.node(n).inputs.get(id), Some(Input::Links(l)) if !l.is_empty())
    }

    fn field_in(&mut self, n: usize, id: &str, default: Val) -> Result<Rc<F>, String> {
        match self.node(n).inputs.get(id) {
            Some(Input::Links(links)) if !links.is_empty() => self.field_of(links[0].0, &links[0].1),
            Some(Input::Value(v)) => Ok(Rc::new(F::Const(json_val(v).unwrap_or(default)))),
            _ => Ok(Rc::new(F::Const(default))),
        }
    }

    fn single(&mut self, n: usize, id: &str, default: Val) -> Result<Val, String> {
        let f = self.field_in(n, id, default)?;
        Ok(eval_field(&f, &Ctx::single(self.frame, self.fps), 0))
    }

    fn str_in(&mut self, n: usize, id: &str) -> Result<String, String> {
        match self.node(n).inputs.get(id) {
            Some(Input::Links(links)) if !links.is_empty() => {
                let (src, out) = &links[0];
                if self.node(*src).ty == "NodeGroupInput" {
                    Ok(match self.inputs.get(out) {
                        Some(InputValue::Text(s)) => s.clone(),
                        _ => String::new(),
                    })
                } else {
                    Err(format!("{}: a text input must come from a group input", self.node(n).name))
                }
            }
            Some(Input::Value(Value::String(s))) => Ok(s.clone()),
            _ => Ok(String::new()),
        }
    }

    fn menu_in(&self, n: usize, id: &str, default: &str) -> String {
        match self.node(n).inputs.get(id) {
            Some(Input::Value(Value::String(s))) => s.clone(),
            _ => default.to_string(),
        }
    }

    /// The name inside a font or material input: {"font": name} or {"material": name}.
    fn tag_in(&self, n: usize, id: &str, key: &str) -> Option<String> {
        match self.node(n).inputs.get(id) {
            Some(Input::Value(v)) => v[key].as_str().map(str::to_string),
            _ => None,
        }
    }

    fn prop(&self, n: usize, key: &str) -> String {
        self.node(n).props.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string()
    }

    fn flag(&self, n: usize, key: &str) -> bool {
        self.node(n).props.get(key).and_then(|v| v.as_bool()).unwrap_or(false)
    }

    fn material_index(&mut self, name: &str) -> u32 {
        match self.materials.iter().position(|m| m == name) {
            Some(i) => i as u32,
            None => {
                self.materials.push(name.to_string());
                self.materials.len() as u32 - 1
            }
        }
    }

    // --- contexts: a geometry's domains, for evaluating fields ---

    fn mesh_ctx<'b>(&self, m: &'b MeshGeo, domain: Domain) -> Ctx<'b> {
        let count = match domain {
            Domain::Edge => m.edges.len(),
            Domain::Face => m.faces.len(),
            _ => m.positions.len(),
        };
        Ctx { domain, count, positions: Some(&m.positions), point_attrs: Some(&m.point_attrs), ..Ctx::single(self.frame, self.fps) }
    }

    fn curve_ctx<'b>(&self, c: &'b CurveGeo, domain: Domain) -> Ctx<'b> {
        let count = if domain == Domain::Curve { c.curve_count() } else { c.positions.len() };
        Ctx {
            domain,
            count,
            positions: Some(&c.positions),
            point_attrs: Some(&c.point_attrs),
            curve_attrs: Some(&c.curve_attrs),
            curve_starts: Some(&c.starts),
            ..Ctx::single(self.frame, self.fps)
        }
    }

    fn instance_ctx<'b>(&self, i: &'b InstanceGeo) -> Ctx<'b> {
        Ctx { domain: Domain::Instance, count: i.items.len(), instance_attrs: Some(&i.attrs), ..Ctx::single(self.frame, self.fps) }
    }

    fn selection(&mut self, n: usize, ctx: &Ctx) -> Result<Vec<bool>, String> {
        let f = self.field_in(n, "Selection", Val::F(1.0))?;
        Ok((0..ctx.count).map(|i| eval_field(&f, ctx, i).f() > 0.5).collect())
    }

    // --- value nodes: fields ---

    fn field_of(&mut self, n: usize, out: &str) -> Result<Rc<F>, String> {
        if let Some(f) = self.field_memo.get(&(n, out.to_string())) {
            return Ok(f.clone());
        }
        let node = self.node(n);
        let f: F = match node.ty.as_str() {
            "NodeGroupInput" => match self.inputs.get(out) {
                Some(InputValue::Float(x)) => F::Const(Val::F(*x)),
                Some(InputValue::Vec3(v)) => F::Const(Val::V(*v)),
                Some(InputValue::Text(_)) => return Err(format!("{}: a text input used as a number", node.name)),
                None => F::Const(Val::F(0.0)),
            },
            "GeometryNodeInputIndex" => F::Index,
            "GeometryNodeInputPosition" => F::Position,
            "GeometryNodeInputSceneTime" => if out == "Seconds" { F::Seconds } else { F::Frame },
            "GeometryNodeInputNamedAttribute" => F::Attr(self.str_in(n, "Name")?),
            "ShaderNodeMath" => {
                let op = MathOp::parse(&self.prop(n, "operation")).ok_or_else(|| format!("{}: math operation {:?} is not supported", node.name, self.prop(n, "operation")))?;
                let a = self.field_in(n, "Value", Val::F(0.0))?;
                let b = self.field_in(n, "Value_001", Val::F(0.0))?;
                // Times a constant zero is zero, whatever the other side is: it is not evaluated (so an effect turned
                // all the way down does not count as reading the time).
                let zero = |f: &F| matches!(f, F::Const(v) if v.f() == 0.0);
                if matches!(op, MathOp::Multiply) && (zero(&a) || zero(&b)) {
                    F::Const(Val::F(0.0))
                } else {
                    F::Math { op, a, b, c: self.field_in(n, "Value_002", Val::F(0.0))?, clamp: self.flag(n, "use_clamp") }
                }
            }
            "ShaderNodeVectorMath" => {
                let op = VecOp::parse(&self.prop(n, "operation")).ok_or_else(|| format!("{}: vector operation {:?} is not supported", node.name, self.prop(n, "operation")))?;
                F::Vec {
                    op,
                    a: self.field_in(n, "Vector", Val::V(Vec3::ZERO))?,
                    b: self.field_in(n, "Vector_001", Val::V(Vec3::ZERO))?,
                    scale: self.field_in(n, "Scale", Val::F(1.0))?,
                }
            }
            "ShaderNodeCombineXYZ" => F::Combine(self.field_in(n, "X", Val::F(0.0))?, self.field_in(n, "Y", Val::F(0.0))?, self.field_in(n, "Z", Val::F(0.0))?),
            "ShaderNodeSeparateXYZ" => F::Separate(self.field_in(n, "Vector", Val::V(Vec3::ZERO))?, match out { "X" => 0, "Y" => 1, _ => 2 }),
            "FunctionNodeRandomValue" => {
                let vector = self.prop(n, "data_type") == "FLOAT_VECTOR";
                let (lo, hi) = if vector { (Val::V(Vec3::ZERO), Val::V(Vec3::ONE)) } else { (Val::F(0.0), Val::F(1.0)) };
                let id = if self.linked(n, "ID") { Some(self.field_in(n, "ID", Val::F(0.0))?) } else { None };
                F::Random { vector, min: self.field_in(n, "Min", lo)?, max: self.field_in(n, "Max", hi)?, id, seed: self.field_in(n, "Seed", Val::F(0.0))? }
            }
            "ShaderNodeMix" => {
                let vector = self.prop(n, "data_type") == "VECTOR";
                let (a, b) = if vector { ("A_Vector", "B_Vector") } else { ("A_Float", "B_Float") };
                let zero = if vector { Val::V(Vec3::ZERO) } else { Val::F(0.0) };
                F::Mix { vector, factor: self.field_in(n, "Factor_Float", Val::F(0.5))?, a: self.field_in(n, a, zero)?, b: self.field_in(n, b, zero)?, clamp: self.flag(n, "clamp_factor") }
            }
            "GeometryNodeBoundBox" => {
                let g = self.geo_in(n, "Geometry")?.realized();
                let (lo, hi) = g.bounds().unwrap_or((Vec3::ZERO, Vec3::ZERO));
                F::Const(Val::V(if out == "Max" { hi } else { lo }))
            }
            other => return Err(format!("{}: {other} does not produce a value", node.name)),
        };
        let f = Rc::new(f);
        self.field_memo.insert((n, out.to_string()), f.clone());
        Ok(f)
    }

    // --- geometry nodes ---

    fn geo_of(&mut self, n: usize) -> Result<Rc<Geometry>, String> {
        if let Some(g) = self.geo_memo.get(&n) {
            return Ok(g.clone());
        }
        let g = Rc::new(self.build(n)?);
        self.geo_memo.insert(n, g.clone());
        Ok(g)
    }

    fn build(&mut self, n: usize) -> Result<Geometry, String> {
        let node = self.node(n);
        match node.ty.as_str() {
            "GeometryNodeStringToCurves" => {
                let string = self.str_in(n, "String")?;
                let size = self.single(n, "Size", Val::F(1.0))?.f();
                let font_name = self.tag_in(n, "Font", "font").unwrap_or_default();
                let font = self.lib.fonts.get(&font_name).or_else(|| self.lib.fonts.values().next()).ok_or_else(|| format!("{}: the font {font_name:?} was not exported", node.name))?;
                let spacing = self.single(n, "Character Spacing", Val::F(1.0))?.f();
                let word = self.single(n, "Word Spacing", Val::F(1.0))?.f();
                let (ax, ay) = (self.menu_in(n, "Align X", "Left"), self.menu_in(n, "Align Y", "Top Baseline"));
                let glyphs = text::layout(font, &string, size, spacing, word, &ax, &ay)?;
                let mut instances = InstanceGeo::default();
                for glyph in glyphs {
                    let mut curves = CurveGeo::default();
                    for contour in &glyph.contours {
                        let points: Vec<Vec3> = contour.iter().map(|p| Vec3::new(p.x, p.y, 0.0)).collect();
                        curves.push_curve(&points, true);
                    }
                    instances.items.push((Rc::new(Geometry::from_curves(curves)), Mat4::from_translation(Vec3::new(glyph.offset.x, glyph.offset.y, 0.0))));
                }
                Ok(Geometry { instances: Some(instances), ..Default::default() })
            }
            "GeometryNodeTranslateInstances" => {
                let g = self.geo_in(n, "Instances")?;
                let mut out = (*g).clone();
                if let Some(instances) = &g.instances {
                    let ctx = self.instance_ctx(instances);
                    let selected = self.selection(n, &ctx)?;
                    let translation = self.field_in(n, "Translation", Val::V(Vec3::ZERO))?;
                    let local = self.single(n, "Local Space", Val::F(1.0))?.f() > 0.5;
                    let target = out.instances.as_mut().unwrap();
                    for (i, on) in selected.iter().enumerate() {
                        if *on {
                            let t = Mat4::from_translation(eval_field(&translation, &ctx, i).v());
                            let m = &mut target.items[i].1;
                            *m = if local { *m * t } else { t * *m };
                        }
                    }
                }
                Ok(out)
            }
            "GeometryNodeStoreNamedAttribute" => {
                let name = self.str_in(n, "Name")?;
                let g = self.geo_in(n, "Geometry")?;
                // Attributes only a material reads (Blender's shader) are skipped, except the ones the engine turns into emission.
                if !self.graph.read_attrs.contains(&name) && !super::ENGINE_ATTRS.contains(&name.as_str()) {
                    return Ok((*g).clone());
                }
                let value = self.field_in(n, "Value", Val::F(0.0))?;
                let domain = self.prop(n, "domain");
                let mut out = (*g).clone();
                let store = |attrs: &mut HashMap<String, Vec<f32>>, ctx: &Ctx, selected: &[bool]| {
                    let old = attrs.get(&name).cloned();
                    let values: Vec<f32> = (0..ctx.count)
                        .map(|i| if selected[i] { eval_field(&value, ctx, i).f() } else { old.as_ref().and_then(|o| o.get(i)).copied().unwrap_or(0.0) })
                        .collect();
                    attrs.insert(name.clone(), values);
                };
                match domain.as_str() {
                    "INSTANCE" => {
                        if let Some(instances) = &g.instances {
                            let ctx = self.instance_ctx(instances);
                            let selected = self.selection(n, &ctx)?;
                            store(&mut out.instances.as_mut().unwrap().attrs, &ctx, &selected);
                        }
                    }
                    "POINT" => {
                        if let Some(mesh) = &g.mesh {
                            let ctx = self.mesh_ctx(mesh, Domain::Point);
                            let selected = self.selection(n, &ctx)?;
                            store(&mut out.mesh.as_mut().unwrap().point_attrs, &ctx, &selected);
                        }
                        if let Some(curves) = &g.curves {
                            let ctx = self.curve_ctx(curves, Domain::Point);
                            let selected = self.selection(n, &ctx)?;
                            store(&mut out.curves.as_mut().unwrap().point_attrs, &ctx, &selected);
                        }
                    }
                    "CURVE" => {
                        if let Some(curves) = &g.curves {
                            let ctx = self.curve_ctx(curves, Domain::Curve);
                            let selected = self.selection(n, &ctx)?;
                            store(&mut out.curves.as_mut().unwrap().curve_attrs, &ctx, &selected);
                        }
                    }
                    other => return Err(format!("{}: storing on the {other} domain is not supported", node.name)),
                }
                Ok(out)
            }
            "GeometryNodeRealizeInstances" => Ok(self.geo_in(n, "Geometry")?.realized()),
            "GeometryNodeFillCurve" => {
                let g = self.geo_in(n, "Curve")?.realized();
                Ok(g.curves.as_ref().map(|c| Geometry::from_mesh(ops::fill_curves(c))).unwrap_or_default())
            }
            "GeometryNodeExtrudeMesh" => {
                if self.prop(n, "mode") != "FACES" {
                    return Err(format!("{}: only extruding faces is supported", node.name));
                }
                let g = self.geo_in(n, "Mesh")?;
                let offset = self.single(n, "Offset Scale", Val::F(1.0))?.f();
                Ok(g.mesh.as_ref().map(|m| Geometry::from_mesh(ops::extrude_faces(m, offset))).unwrap_or_default())
            }
            "GeometryNodeSetMaterial" => {
                let g = self.geo_in(n, "Geometry")?;
                let mut out = (*g).clone();
                if let (Some(name), Some(mesh)) = (self.tag_in(n, "Material", "material"), &g.mesh) {
                    let id = self.material_index(&name);
                    let ctx = self.mesh_ctx(mesh, Domain::Face);
                    let selected = self.selection(n, &ctx)?;
                    let target = out.mesh.as_mut().unwrap();
                    for (i, on) in selected.iter().enumerate() {
                        if *on {
                            target.face_material[i] = id;
                        }
                    }
                }
                Ok(out)
            }
            "GeometryNodeResampleCurve" => {
                let g = self.geo_in(n, "Curve")?;
                let Some(curves) = &g.curves else { return Ok((*g).clone()) };
                let mode = self.menu_in(n, "Mode", "Count");
                if mode != "Length" {
                    return Err(format!("{}: resampling by {mode} is not supported yet", node.name));
                }
                let length = self.single(n, "Length", Val::F(0.1))?.f();
                let ctx = self.curve_ctx(curves, Domain::Curve);
                let selected = self.selection(n, &ctx)?;
                Ok(Geometry::from_curves(ops::resample_length(curves, length, &|i| selected.get(i).copied().unwrap_or(true))))
            }
            "GeometryNodeTrimCurve" => {
                if self.prop(n, "mode") != "FACTOR" {
                    return Err(format!("{}: only trimming by factor is supported", node.name));
                }
                let g = self.geo_in(n, "Curve")?;
                let Some(curves) = &g.curves else { return Ok((*g).clone()) };
                let (start, end) = (self.field_in(n, "Start", Val::F(0.0))?, self.field_in(n, "End", Val::F(1.0))?);
                let ctx = self.curve_ctx(curves, Domain::Curve);
                let selected = self.selection(n, &ctx)?;
                let starts: Vec<f32> = (0..ctx.count).map(|i| eval_field(&start, &ctx, i).f()).collect();
                let ends: Vec<f32> = (0..ctx.count).map(|i| eval_field(&end, &ctx, i).f()).collect();
                Ok(Geometry::from_curves(ops::trim_factor(curves, &|i| starts[i], &|i| ends[i], &|i| selected[i])))
            }
            "GeometryNodeCurvePrimitiveCircle" => {
                let resolution = self.single(n, "Resolution", Val::F(32.0))?.f().max(3.0) as usize;
                let radius = self.single(n, "Radius", Val::F(1.0))?.f();
                Ok(Geometry::from_curves(ops::circle(resolution, radius)))
            }
            "GeometryNodeCurveToMesh" => {
                let curve = self.geo_in(n, "Curve")?;
                let profile = self.geo_in(n, "Profile Curve")?;
                let scale = self.single(n, "Scale", Val::F(1.0))?.f();
                let radius = ops::profile_radius(profile.curves.as_ref());
                if radius > 0.0 && curve.curves.is_some() {
                    self.narrowest = self.narrowest.min(radius * scale);
                }
                Ok(curve.curves.as_ref().map(|c| Geometry::from_mesh(ops::curve_to_mesh(c, profile.curves.as_ref(), scale, self.min_half))).unwrap_or_default())
            }
            "GeometryNodeMeshToCurve" => {
                let g = self.geo_in(n, "Mesh")?;
                Ok(g.mesh.as_ref().map(|m| Geometry::from_curves(ops::mesh_to_curve(m))).unwrap_or_default())
            }
            "GeometryNodeDeleteGeometry" => {
                let g = self.geo_in(n, "Geometry")?;
                let mut out = (*g).clone();
                if let Some(mesh) = &g.mesh {
                    let domain = self.prop(n, "domain");
                    let (d, delete): (Domain, fn(&MeshGeo, &[bool]) -> MeshGeo) = match domain.as_str() {
                        "EDGE" => (Domain::Edge, ops::delete_edges),
                        "POINT" => (Domain::Point, ops::delete_points),
                        other => return Err(format!("{}: deleting on the {other} domain is not supported", node.name)),
                    };
                    let ctx = self.mesh_ctx(mesh, d);
                    let selected = self.selection(n, &ctx)?;
                    out.mesh = Some(delete(mesh, &selected));
                }
                Ok(out)
            }
            "GeometryNodeTransform" => {
                if self.menu_in(n, "Mode", "Components") != "Components" {
                    return Err(format!("{}: only the Components mode is supported", node.name));
                }
                let g = self.geo_in(n, "Geometry")?;
                let t = self.single(n, "Translation", Val::V(Vec3::ZERO))?.v();
                let r = self.single(n, "Rotation", Val::V(Vec3::ZERO))?.v();
                let s = self.single(n, "Scale", Val::V(Vec3::ONE))?.v();
                let m = Mat4::from_scale_rotation_translation(s, Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x), t);
                Ok(g.transformed(m))
            }
            "GeometryNodeJoinGeometry" => Ok(Geometry::joined(&self.geo_multi(n, "Geometry")?)),
            "GeometryNodePoints" => {
                let count = (self.single(n, "Count", Val::F(1.0))?.f().max(0.0) as usize).min(1_000_000);
                let position = self.field_in(n, "Position", Val::V(Vec3::ZERO))?;
                let ctx = Ctx { count, ..Ctx::single(self.frame, self.fps) };
                let positions = (0..count).map(|i| eval_field(&position, &ctx, i).v()).collect();
                Ok(Geometry::from_mesh(MeshGeo { positions, ..Default::default() }))
            }
            "GeometryNodeSetPosition" => {
                let g = self.geo_in(n, "Geometry")?;
                let position = if self.linked(n, "Position") { self.field_in(n, "Position", Val::V(Vec3::ZERO))? } else { Rc::new(F::Position) };
                let offset = self.field_in(n, "Offset", Val::V(Vec3::ZERO))?;
                let mut out = (*g).clone();
                if let Some(mesh) = &g.mesh {
                    let ctx = self.mesh_ctx(mesh, Domain::Point);
                    let selected = self.selection(n, &ctx)?;
                    out.mesh.as_mut().unwrap().positions = (0..ctx.count)
                        .map(|i| if selected[i] { eval_field(&position, &ctx, i).v() + eval_field(&offset, &ctx, i).v() } else { mesh.positions[i] })
                        .collect();
                }
                if let Some(curves) = &g.curves {
                    let ctx = self.curve_ctx(curves, Domain::Point);
                    let selected = self.selection(n, &ctx)?;
                    out.curves.as_mut().unwrap().positions = (0..ctx.count)
                        .map(|i| if selected[i] { eval_field(&position, &ctx, i).v() + eval_field(&offset, &ctx, i).v() } else { curves.positions[i] })
                        .collect();
                }
                Ok(out)
            }
            "GeometryNodeMeshIcoSphere" => {
                let radius = self.single(n, "Radius", Val::F(1.0))?.f();
                let subdivisions = self.single(n, "Subdivisions", Val::F(1.0))?.f().max(1.0) as usize;
                Ok(Geometry::from_mesh(ops::icosphere(radius, subdivisions)))
            }
            "GeometryNodeInstanceOnPoints" => {
                let points = self.geo_in(n, "Points")?;
                let instance = self.geo_in(n, "Instance")?;
                let scale = self.field_in(n, "Scale", Val::V(Vec3::ONE))?;
                let rotation = self.field_in(n, "Rotation", Val::V(Vec3::ZERO))?;
                let mut out = InstanceGeo::default();
                let (positions, attrs, ctx) = if let Some(mesh) = &points.mesh {
                    (&mesh.positions, &mesh.point_attrs, self.mesh_ctx(mesh, Domain::Point))
                } else if let Some(curves) = &points.curves {
                    (&curves.positions, &curves.point_attrs, self.curve_ctx(curves, Domain::Point))
                } else {
                    return Ok(Geometry::default());
                };
                let selected = self.selection(n, &ctx)?;
                let kept: Vec<usize> = (0..positions.len()).filter(|&i| selected[i]).collect();
                for &i in &kept {
                    let (s, r) = (eval_field(&scale, &ctx, i).v(), eval_field(&rotation, &ctx, i).v());
                    out.items.push((instance.clone(), Mat4::from_scale_rotation_translation(s, Quat::from_euler(EulerRot::ZYX, r.z, r.y, r.x), positions[i])));
                }
                for (name, values) in attrs {
                    out.attrs.insert(name.clone(), kept.iter().map(|&i| values.get(i).copied().unwrap_or(0.0)).collect());
                }
                Ok(Geometry { instances: Some(out), ..Default::default() })
            }
            other => Err(format!("{}: {other} is not a geometry node the engine knows", node.name)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{InputValue, Library, evaluate, to_mesh};
    use serde_json::json;
    use std::collections::HashMap;

    fn library(groups: serde_json::Value) -> Library {
        let doc = json!({ "groups": groups });
        Library::from_value(&doc, &|f| Err(format!("no file {f}"))).expect("a valid library")
    }

    fn node(name: &str, ty: &str, props: serde_json::Value, inputs: serde_json::Value) -> serde_json::Value {
        json!({"name": name, "type": ty, "props": props, "inputs": inputs})
    }

    fn link(node: &str, socket: &str) -> serde_json::Value {
        json!({"links": [[node, socket]]})
    }

    /// Dashed rings, like the HUD: a circle of mesh edges, every other edge deleted, the rest swept into thin tubes.
    #[test]
    fn dashed_rings_come_out_as_tubes() {
        let g = json!({"inputs": [], "nodes": [
            node("Group Output", "NodeGroupOutput", json!({}), json!({"Geometry": link("Mat", "Geometry")})),
            node("Circle", "GeometryNodeCurvePrimitiveCircle", json!({}), json!({"Resolution": {"value": 16}, "Radius": {"value": 2.0}})),
            node("Ring", "GeometryNodeCurveToMesh", json!({}), json!({"Curve": link("Circle", "Curve")})),
            node("Index", "GeometryNodeInputIndex", json!({}), json!({})),
            node("Mod", "ShaderNodeMath", json!({"operation": "MODULO"}), json!({"Value": link("Index", "Index"), "Value_001": {"value": 2.0}})),
            node("Odd", "ShaderNodeMath", json!({"operation": "GREATER_THAN"}), json!({"Value": link("Mod", "Value"), "Value_001": {"value": 0.5}})),
            node("Delete", "GeometryNodeDeleteGeometry", json!({"domain": "EDGE", "mode": "ALL"}), json!({"Geometry": link("Ring", "Mesh"), "Selection": link("Odd", "Value")})),
            node("Back", "GeometryNodeMeshToCurve", json!({}), json!({"Mesh": link("Delete", "Geometry")})),
            node("Profile", "GeometryNodeCurvePrimitiveCircle", json!({}), json!({"Resolution": {"value": 4}, "Radius": {"value": 0.01}})),
            node("Tube", "GeometryNodeCurveToMesh", json!({}), json!({"Curve": link("Back", "Curve"), "Profile Curve": link("Profile", "Curve")})),
            node("Mat", "GeometryNodeSetMaterial", json!({}), json!({"Geometry": link("Tube", "Mesh"), "Material": {"value": {"material": "HUD"}}})),
        ]});
        let lib = library(json!({"Ring": g}));
        let out = evaluate(&lib, "Ring", &HashMap::new(), 1.0, 24.0, 0.0).expect("evaluates");
        let mesh = out.geometry.mesh.as_ref().expect("a mesh");
        // 8 dashes, each one segment swept with 4 sides: 8 x 4 faces.
        assert_eq!(mesh.faces.len(), 32);
        assert_eq!(out.materials, ["HUD"]);
        assert!(mesh.positions.iter().all(|p| (p.truncate().length() - 2.0).abs() < 0.05));
    }

    /// What a result says it depends on: the time only through what is not multiplied by zero, and its thinnest sweep.
    #[test]
    fn a_result_says_what_it_depends_on() {
        let g = json!({"inputs": [{"name": "Amount", "id": "Socket_1"}], "nodes": [
            node("Group Input", "NodeGroupInput", json!({}), json!({})),
            node("Group Output", "NodeGroupOutput", json!({}), json!({"Geometry": link("Move", "Geometry")})),
            node("Circle", "GeometryNodeCurvePrimitiveCircle", json!({}), json!({"Resolution": {"value": 8}, "Radius": {"value": 1.0}})),
            node("Profile", "GeometryNodeCurvePrimitiveCircle", json!({}), json!({"Resolution": {"value": 4}, "Radius": {"value": 0.01}})),
            node("Tube", "GeometryNodeCurveToMesh", json!({}), json!({"Curve": link("Circle", "Curve"), "Profile Curve": link("Profile", "Curve")})),
            node("Time", "GeometryNodeInputSceneTime", json!({}), json!({})),
            node("Jitter", "ShaderNodeMath", json!({"operation": "MULTIPLY"}), json!({"Value": link("Time", "Frame"), "Value_001": link("Group Input", "Socket_1")})),
            node("Offset", "ShaderNodeCombineXYZ", json!({}), json!({"X": link("Jitter", "Value")})),
            node("Move", "GeometryNodeSetPosition", json!({}), json!({"Geometry": link("Tube", "Mesh"), "Offset": link("Offset", "Vector")})),
        ]});
        let lib = library(json!({"G": g}));
        let run = |amount: f32| evaluate(&lib, "G", &HashMap::from([("Socket_1".to_string(), InputValue::Float(amount))]), 3.0, 24.0, 0.0).expect("evaluates");
        assert!(!run(0.0).time_used);
        assert!(run(0.5).time_used);
        assert!((run(0.0).narrowest - 0.01).abs() < 1e-6);
    }

    /// Random points moved by a field, instanced as spheres, with a fade attribute stored on the instances.
    #[test]
    fn points_become_instanced_spheres_with_a_fade() {
        let g = json!({"inputs": [{"name": "Count", "id": "Socket_1"}], "nodes": [
            node("Group Input", "NodeGroupInput", json!({}), json!({})),
            node("Group Output", "NodeGroupOutput", json!({}), json!({"Geometry": link("Real", "Geometry")})),
            node("Points", "GeometryNodePoints", json!({}), json!({"Count": link("Group Input", "Socket_1")})),
            node("Rand", "FunctionNodeRandomValue", json!({"data_type": "FLOAT_VECTOR"}), json!({"Min": {"value": [-1.0, -1.0, -1.0]}, "Max": {"value": [1.0, 1.0, 1.0]}, "Seed": {"value": 7}})),
            node("Move", "GeometryNodeSetPosition", json!({}), json!({"Geometry": link("Points", "Geometry"), "Position": link("Rand", "Value")})),
            node("Ico", "GeometryNodeMeshIcoSphere", json!({}), json!({"Radius": {"value": 0.1}, "Subdivisions": {"value": 1}})),
            node("OnPoints", "GeometryNodeInstanceOnPoints", json!({}), json!({"Points": link("Move", "Geometry"), "Instance": link("Ico", "Mesh")})),
            node("Fade", "GeometryNodeStoreNamedAttribute", json!({"domain": "INSTANCE", "data_type": "FLOAT"}), json!({"Geometry": link("OnPoints", "Instances"), "Name": {"value": "fade"}, "Value": link("Index", "Index")})),
            node("Index", "GeometryNodeInputIndex", json!({}), json!({})),
            node("Real", "GeometryNodeRealizeInstances", json!({}), json!({"Geometry": link("Fade", "Geometry")})),
        ]});
        let lib = library(json!({"P": g}));
        let mut inputs = HashMap::new();
        inputs.insert("Socket_1".to_string(), InputValue::Float(5.0));
        let out = evaluate(&lib, "P", &inputs, 1.0, 24.0, 0.0).expect("evaluates");
        let mesh = out.geometry.mesh.as_ref().unwrap();
        assert_eq!((mesh.positions.len(), mesh.faces.len()), (60, 100));
        // Each sphere carries its own instance's fade (its index) on its points.
        let fade = &mesh.point_attrs["fade"];
        assert_eq!((fade[0], fade[12], fade[48]), (0.0, 1.0, 4.0));
        // The random positions are the same on every evaluation, and not all equal.
        let again = evaluate(&lib, "P", &inputs, 1.0, 24.0, 0.0).unwrap();
        assert_eq!(again.geometry.mesh.unwrap().positions, mesh.positions);
        assert_ne!(mesh.positions[0], mesh.positions[12]);
        let m = to_mesh(&out, &lib, "P", 1);
        assert!(m.validate().is_ok());
    }

    /// Text: instances per character, a glitch jitter reseeded by the frame, and a reveal that trims the outline.
    #[test]
    fn text_is_outlined_and_revealed() {
        let font = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../RefugeeSceneTest/assets/fonts/Unispace.otf"));
        let Ok(font) = font else { return };
        let g = json!({"inputs": [{"name": "String", "id": "Socket_0"}, {"name": "Reveal", "id": "Socket_5"}], "nodes": [
            node("Group Input", "NodeGroupInput", json!({}), json!({})),
            node("Group Output", "NodeGroupOutput", json!({}), json!({"Geometry": link("Mat", "Geometry")})),
            node("Text", "GeometryNodeStringToCurves", json!({}), json!({"String": link("Group Input", "Socket_0"), "Size": {"value": 1.0}, "Font": {"value": {"font": "F"}}, "Align X": {"value": "Center"}, "Align Y": {"value": "Middle"}})),
            node("Real", "GeometryNodeRealizeInstances", json!({}), json!({"Geometry": link("Text", "Curve Instances")})),
            node("Resample", "GeometryNodeResampleCurve", json!({}), json!({"Curve": link("Real", "Geometry"), "Mode": {"value": "Length"}, "Length": {"value": 0.02}})),
            node("Trim", "GeometryNodeTrimCurve", json!({"mode": "FACTOR"}), json!({"Curve": link("Resample", "Curve"), "End": link("Group Input", "Socket_5")})),
            node("Profile", "GeometryNodeCurvePrimitiveCircle", json!({}), json!({"Resolution": {"value": 6}, "Radius": {"value": 0.01}})),
            node("Tube", "GeometryNodeCurveToMesh", json!({}), json!({"Curve": link("Trim", "Curve"), "Profile Curve": link("Profile", "Curve")})),
            node("Mat", "GeometryNodeSetMaterial", json!({}), json!({"Geometry": link("Tube", "Mesh"), "Material": {"value": {"material": "Edge"}}})),
        ]});
        let mut lib = library(json!({"T": g}));
        lib.fonts.insert("F".into(), font);
        let run = |reveal: f32| {
            let mut inputs = HashMap::new();
            inputs.insert("Socket_0".to_string(), InputValue::Text("AB".into()));
            inputs.insert("Socket_5".to_string(), InputValue::Float(reveal));
            evaluate(&lib, "T", &inputs, 1.0, 24.0, 0.0).unwrap()
        };
        let none = run(0.0);
        assert!(none.geometry.mesh.as_ref().is_none_or(|m| m.faces.is_empty()));
        let half = run(0.5).geometry.mesh.unwrap().faces.len();
        let full = run(1.0).geometry.mesh.unwrap().faces.len();
        assert!(half > 0 && full > half, "{half} {full}");
    }

    #[test]
    fn an_unsupported_node_is_refused_by_name() {
        let g = json!({"inputs": [], "nodes": [
            node("Group Output", "NodeGroupOutput", json!({}), json!({})),
            node("Subdivide", "GeometryNodeSubdivisionSurface", json!({}), json!({})),
        ]});
        let doc = json!({"groups": {"X": g}});
        let lib = Library::from_value(&doc, &|_| Err(String::new())).unwrap();
        assert!(lib.groups.is_empty());
        assert!(lib.problems.iter().any(|p| p.contains("Subdivide")), "{:?}", lib.problems);
    }
}
