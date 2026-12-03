//! The geometry a node graph works on: a mesh (points, edges, faces), curves (polylines), and instances (geometry placed many times),
//! with float attributes on their points, curves and instances.

use std::collections::HashMap;
use std::rc::Rc;

use glam::{Mat4, Vec3};

/// Float attributes by name, one value per element of the domain.
pub type Attrs = HashMap<String, Vec<f32>>;

/// A face with no material set.
pub const NO_MATERIAL: u32 = u32::MAX;

#[derive(Debug, Clone, Default)]
pub struct MeshGeo {
    pub positions: Vec<Vec3>,
    pub edges: Vec<[u32; 2]>,
    /// Each face's corners, as indices into `positions`.
    pub faces: Vec<Vec<u32>>,
    /// Per face: an index into the evaluator's material list, or NO_MATERIAL.
    pub face_material: Vec<u32>,
    pub point_attrs: Attrs,
}

/// Curves stored flat: curve `c` is the points `starts[c]..starts[c + 1]`.
#[derive(Debug, Clone, Default)]
pub struct CurveGeo {
    pub positions: Vec<Vec3>,
    pub starts: Vec<usize>,
    pub cyclic: Vec<bool>,
    pub point_attrs: Attrs,
    pub curve_attrs: Attrs,
}

#[derive(Debug, Clone, Default)]
pub struct InstanceGeo {
    pub items: Vec<(Rc<Geometry>, Mat4)>,
    pub attrs: Attrs,
}

#[derive(Debug, Clone, Default)]
pub struct Geometry {
    pub mesh: Option<MeshGeo>,
    pub curves: Option<CurveGeo>,
    pub instances: Option<InstanceGeo>,
}

impl MeshGeo {
    pub fn add_face(&mut self, corners: &[u32], material: u32) {
        self.faces.push(corners.to_vec());
        self.face_material.push(material);
    }
}

impl CurveGeo {
    pub fn curve_count(&self) -> usize {
        self.starts.len().saturating_sub(1)
    }

    pub fn range(&self, c: usize) -> std::ops::Range<usize> {
        self.starts[c]..self.starts[c + 1]
    }

    /// Appends a curve and returns its index.
    pub fn push_curve(&mut self, points: &[Vec3], cyclic: bool) -> usize {
        if self.starts.is_empty() {
            self.starts.push(0);
        }
        self.positions.extend_from_slice(points);
        self.starts.push(self.positions.len());
        self.cyclic.push(cyclic);
        self.starts.len() - 2
    }
}

impl Geometry {
    pub fn from_mesh(mesh: MeshGeo) -> Self {
        Geometry { mesh: Some(mesh), ..Default::default() }
    }

    pub fn from_curves(curves: CurveGeo) -> Self {
        Geometry { curves: Some(curves), ..Default::default() }
    }

    pub fn is_empty(&self) -> bool {
        self.mesh.as_ref().is_none_or(|m| m.positions.is_empty())
            && self.curves.as_ref().is_none_or(|c| c.positions.is_empty())
            && self.instances.as_ref().is_none_or(|i| i.items.is_empty())
    }

    /// The box around every point (including those of instances), or None when there are none.
    pub fn bounds(&self) -> Option<(Vec3, Vec3)> {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut any = false;
        let mut add = |p: Vec3| {
            lo = lo.min(p);
            hi = hi.max(p);
            any = true;
        };
        if let Some(m) = &self.mesh {
            m.positions.iter().for_each(|&p| add(p));
        }
        if let Some(c) = &self.curves {
            c.positions.iter().for_each(|&p| add(p));
        }
        if let Some(i) = &self.instances {
            for (g, m) in &i.items {
                if let Some((l, h)) = g.bounds() {
                    for k in 0..8 {
                        let corner = Vec3::new(if k & 1 == 0 { l.x } else { h.x }, if k & 2 == 0 { l.y } else { h.y }, if k & 4 == 0 { l.z } else { h.z });
                        add(m.transform_point3(corner));
                    }
                }
            }
        }
        any.then_some((lo, hi))
    }

    /// The geometry moved by `m` (instances move as a whole).
    pub fn transformed(&self, m: Mat4) -> Geometry {
        let mut out = self.clone();
        if let Some(mesh) = &mut out.mesh {
            mesh.positions.iter_mut().for_each(|p| *p = m.transform_point3(*p));
        }
        if let Some(curves) = &mut out.curves {
            curves.positions.iter_mut().for_each(|p| *p = m.transform_point3(*p));
        }
        if let Some(instances) = &mut out.instances {
            instances.items.iter_mut().for_each(|(_, t)| *t = m * *t);
        }
        out
    }

    /// Instances turned into real geometry: every item's mesh and curves, moved into place and merged, each point carrying its
    /// instance's attributes.
    pub fn realized(&self) -> Geometry {
        let mut out = Geometry { mesh: self.mesh.clone(), curves: self.curves.clone(), instances: None };
        if let Some(instances) = &self.instances {
            let mut names: Vec<&String> = instances.attrs.keys().collect();
            names.sort();
            for (index, (geo, m)) in instances.items.iter().enumerate() {
                let inner = geo.realized().transformed(*m);
                let attr = |name: &String| instances.attrs[name].get(index).copied().unwrap_or(0.0);
                if let Some(mesh) = inner.mesh {
                    let target = out.mesh.get_or_insert_with(MeshGeo::default);
                    append_mesh(target, mesh, names.iter().map(|n| ((*n).clone(), attr(n))));
                }
                if let Some(curves) = inner.curves {
                    let target = out.curves.get_or_insert_with(CurveGeo::default);
                    append_curves(target, curves, names.iter().map(|n| ((*n).clone(), attr(n))));
                }
            }
        }
        out
    }

    /// The pieces joined into one geometry (meshes, curves and instances each merged).
    pub fn joined(parts: &[Rc<Geometry>]) -> Geometry {
        let mut out = Geometry::default();
        for part in parts {
            if let Some(mesh) = &part.mesh {
                let target = out.mesh.get_or_insert_with(MeshGeo::default);
                append_mesh(target, mesh.clone(), std::iter::empty());
            }
            if let Some(curves) = &part.curves {
                let target = out.curves.get_or_insert_with(CurveGeo::default);
                append_curves(target, curves.clone(), std::iter::empty());
            }
            if let Some(instances) = &part.instances {
                let target = out.instances.get_or_insert_with(InstanceGeo::default);
                let before = target.items.len();
                target.items.extend(instances.items.iter().cloned());
                pad_attrs(&mut target.attrs, before);
                for (name, values) in &instances.attrs {
                    let column = target.attrs.entry(name.clone()).or_insert_with(|| vec![0.0; before]);
                    column.resize(before, 0.0);
                    column.extend(values.iter().copied());
                }
                let total = target.items.len();
                for column in target.attrs.values_mut() {
                    column.resize(total, 0.0);
                }
            }
        }
        out
    }
}

fn pad_attrs(attrs: &mut Attrs, len: usize) {
    for column in attrs.values_mut() {
        column.resize(len, 0.0);
    }
}

/// Appends `src` to `dst`. `extra` gives a constant to store on every appended point (instance attributes being realized).
fn append_mesh(dst: &mut MeshGeo, src: MeshGeo, extra: impl Iterator<Item = (String, f32)>) {
    let base = dst.positions.len() as u32;
    let before = dst.positions.len();
    let added = src.positions.len();
    dst.positions.extend(src.positions);
    dst.edges.extend(src.edges.iter().map(|e| [e[0] + base, e[1] + base]));
    dst.faces.extend(src.faces.iter().map(|f| f.iter().map(|&i| i + base).collect()));
    dst.face_material.extend(src.face_material);
    for (name, values) in src.point_attrs {
        let column = dst.point_attrs.entry(name).or_insert_with(|| vec![0.0; before]);
        column.resize(before, 0.0);
        column.extend(values);
    }
    for (name, value) in extra {
        let column = dst.point_attrs.entry(name).or_insert_with(|| vec![0.0; before]);
        column.resize(before, 0.0);
        column.extend(std::iter::repeat_n(value, added));
    }
    let total = dst.positions.len();
    dst.point_attrs.values_mut().for_each(|c| c.resize(total, 0.0));
}

fn append_curves(dst: &mut CurveGeo, src: CurveGeo, extra: impl Iterator<Item = (String, f32)> + Clone) {
    if src.starts.is_empty() {
        return;
    }
    if dst.starts.is_empty() {
        dst.starts.push(0);
    }
    let before_points = dst.positions.len();
    let before_curves = dst.cyclic.len();
    let added_points = src.positions.len();
    let added_curves = src.cyclic.len();
    dst.positions.extend(src.positions);
    dst.starts.extend(src.starts.iter().skip(1).map(|s| s + before_points));
    dst.cyclic.extend(src.cyclic);
    for (name, values) in src.point_attrs {
        let column = dst.point_attrs.entry(name).or_insert_with(|| vec![0.0; before_points]);
        column.resize(before_points, 0.0);
        column.extend(values);
    }
    for (name, values) in src.curve_attrs {
        let column = dst.curve_attrs.entry(name).or_insert_with(|| vec![0.0; before_curves]);
        column.resize(before_curves, 0.0);
        column.extend(values);
    }
    for (name, value) in extra {
        let column = dst.point_attrs.entry(name).or_insert_with(|| vec![0.0; before_points]);
        column.resize(before_points, 0.0);
        column.extend(std::iter::repeat_n(value, added_points));
    }
    let (points, curves) = (dst.positions.len(), dst.cyclic.len());
    dst.point_attrs.values_mut().for_each(|c| c.resize(points, 0.0));
    dst.curve_attrs.values_mut().for_each(|c| c.resize(curves, 0.0));
    let _ = added_curves;
}
