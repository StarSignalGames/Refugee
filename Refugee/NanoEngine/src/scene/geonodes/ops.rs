//! The geometry operations the nodes use: circles, resampling and trimming curves, sweeping a profile along a curve, filling curves,
//! extruding faces, deleting elements, and the primitives.

use std::collections::HashMap;

use glam::{Vec2, Vec3};

use super::earcut;
use super::geometry::{Attrs, CurveGeo, MeshGeo, NO_MATERIAL};

/// A cyclic circle in the XY plane, `resolution` points, the first on +X.
pub fn circle(resolution: usize, radius: f32) -> CurveGeo {
    let n = resolution.max(3);
    let points: Vec<Vec3> = (0..n)
        .map(|i| {
            let a = std::f32::consts::TAU * i as f32 / n as f32;
            Vec3::new(radius * a.cos(), radius * a.sin(), 0.0)
        })
        .collect();
    let mut curves = CurveGeo::default();
    curves.push_curve(&points, true);
    curves
}

/// Linear interpolation of each attribute between points `a` and `b`.
fn lerp_attrs(src: &Attrs, a: usize, b: usize, t: f32, out: &mut Attrs) {
    for (name, values) in src {
        let (x, y) = (values.get(a).copied().unwrap_or(0.0), values.get(b).copied().unwrap_or(0.0));
        out.entry(name.clone()).or_default().push(x + (y - x) * t);
    }
}

/// A curve's points as a loop or a line, with the length up to each one: (points of the polyline in order, cumulative length).
fn lengths(points: &[Vec3], cyclic: bool) -> Vec<f32> {
    let mut acc = vec![0.0];
    for i in 1..points.len() {
        acc.push(acc[i - 1] + points[i].distance(points[i - 1]));
    }
    if cyclic && points.len() > 1 {
        acc.push(acc[points.len() - 1] + points[0].distance(points[points.len() - 1]));
    }
    acc
}

/// The point at length `d` along the polyline described by `acc` (see `lengths`): (position, point a, point b, t).
fn sample(points: &[Vec3], acc: &[f32], d: f32) -> (Vec3, usize, usize, f32) {
    let n = points.len();
    let segments = acc.len() - 1;
    let mut s = acc.partition_point(|&l| l <= d).saturating_sub(1);
    s = s.min(segments.saturating_sub(1));
    let (a, b) = (s, (s + 1) % n);
    let span = acc[s + 1] - acc[s];
    let t = if span > 0.0 { ((d - acc[s]) / span).clamp(0.0, 1.0) } else { 0.0 };
    (points[a].lerp(points[b], t), a, b, t)
}

/// Replaces each selected curve by points spaced `spacing` apart along it (the last point of an open curve is kept).
pub fn resample_length(curves: &CurveGeo, spacing: f32, selected: &dyn Fn(usize) -> bool) -> CurveGeo {
    let mut out = CurveGeo::default();
    let mut point_attrs = Attrs::new();
    for c in 0..curves.curve_count() {
        let range = curves.range(c);
        let points = &curves.positions[range.clone()];
        if !selected(c) || points.len() < 2 || spacing <= 0.0 {
            let start = out.positions.len();
            out.push_curve(points, curves.cyclic[c]);
            for (name, values) in &curves.point_attrs {
                point_attrs.entry(name.clone()).or_default().extend(values[range.clone()].iter().copied());
            }
            let _ = start;
            continue;
        }
        let cyclic = curves.cyclic[c];
        let acc = lengths(points, cyclic);
        let total = *acc.last().unwrap();
        let mut distances: Vec<f32> = Vec::new();
        let count = (total / spacing).floor() as usize;
        for k in 0..=count {
            let d = k as f32 * spacing;
            if cyclic && d >= total - 1e-6 {
                break;
            }
            distances.push(d);
        }
        if !cyclic && distances.last().is_none_or(|&d| total - d > 1e-6) {
            distances.push(total);
        }
        let mut new_points = Vec::with_capacity(distances.len());
        for d in distances {
            let (p, a, b, t) = sample(points, &acc, d);
            new_points.push(p);
            let local: Attrs = curves.point_attrs.iter().map(|(k, v)| (k.clone(), v[range.clone()].to_vec())).collect();
            lerp_attrs(&local, a, b, t, &mut point_attrs);
        }
        out.push_curve(&new_points, cyclic);
    }
    out.point_attrs = point_attrs;
    out.curve_attrs = curves.curve_attrs.clone();
    out
}

/// Cuts each selected curve to the fraction `start..end` of its length (an empty or reversed range drops the curve).
pub fn trim_factor(curves: &CurveGeo, start: &dyn Fn(usize) -> f32, end: &dyn Fn(usize) -> f32, selected: &dyn Fn(usize) -> bool) -> CurveGeo {
    let mut out = CurveGeo::default();
    let mut point_attrs = Attrs::new();
    let mut curve_attrs = Attrs::new();
    for c in 0..curves.curve_count() {
        let range = curves.range(c);
        let points = &curves.positions[range.clone()];
        let local: Attrs = curves.point_attrs.iter().map(|(k, v)| (k.clone(), v[range.clone()].to_vec())).collect();
        let keep_whole = !selected(c);
        let (s, e) = if keep_whole { (0.0, 1.0) } else { (start(c).clamp(0.0, 1.0), end(c).clamp(0.0, 1.0)) };
        if points.len() < 2 {
            continue;
        }
        if keep_whole {
            out.push_curve(points, curves.cyclic[c]);
            for (name, values) in &local {
                point_attrs.entry(name.clone()).or_default().extend(values.iter().copied());
            }
            for (name, values) in &curves.curve_attrs {
                curve_attrs.entry(name.clone()).or_default().push(values.get(c).copied().unwrap_or(0.0));
            }
            continue;
        }
        if e <= s {
            continue;
        }
        let cyclic = curves.cyclic[c];
        let acc = lengths(points, cyclic);
        let total = *acc.last().unwrap();
        let (d0, d1) = (s * total, e * total);
        if d1 - d0 <= 1e-9 {
            continue;
        }
        let mut new_points = Vec::new();
        let (p, a, b, t) = sample(points, &acc, d0);
        new_points.push(p);
        lerp_attrs(&local, a, b, t, &mut point_attrs);
        for (i, &len) in acc.iter().enumerate().take(points.len()) {
            if len > d0 + 1e-9 && len < d1 - 1e-9 {
                new_points.push(points[i]);
                lerp_attrs(&local, i, i, 0.0, &mut point_attrs);
            }
        }
        let (p, a, b, t) = sample(points, &acc, d1);
        new_points.push(p);
        lerp_attrs(&local, a, b, t, &mut point_attrs);
        let full = s <= 0.0 && e >= 1.0;
        out.push_curve(&new_points, cyclic && full);
        for (name, values) in &curves.curve_attrs {
            curve_attrs.entry(name.clone()).or_default().push(values.get(c).copied().unwrap_or(0.0));
        }
    }
    out.point_attrs = point_attrs;
    out.curve_attrs = curve_attrs;
    out
}

fn polygon_area(points: &[Vec2]) -> f32 {
    let mut a = 0.0;
    for i in 0..points.len() {
        let (p, q) = (points[i], points[(i + 1) % points.len()]);
        a += p.x * q.y - q.x * p.y;
    }
    a * 0.5
}

fn inside(point: Vec2, polygon: &[Vec2]) -> bool {
    let mut result = false;
    let mut j = polygon.len() - 1;
    for i in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[j]);
        if (a.y > point.y) != (b.y > point.y) && point.x < (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x {
            result = !result;
        }
        j = i;
    }
    result
}

/// Fills closed curves (in the XY plane) with triangles: contours inside an odd number of others are holes. Faces face +Z.
pub fn fill_curves(curves: &CurveGeo) -> MeshGeo {
    let mut mesh = MeshGeo::default();
    let contours: Vec<(Vec<Vec2>, f32)> = (0..curves.curve_count())
        .filter(|&c| curves.range(c).len() >= 3)
        .map(|c| {
            let range = curves.range(c);
            let z = curves.positions[range.clone()].iter().map(|p| p.z).sum::<f32>() / range.len() as f32;
            (curves.positions[range].iter().map(|p| Vec2::new(p.x, p.y)).collect(), z)
        })
        .collect();
    let areas: Vec<f32> = contours.iter().map(|(c, _)| polygon_area(c).abs()).collect();
    // The contours that contain each contour (by one of its points).
    let containers: Vec<Vec<usize>> = (0..contours.len())
        .map(|i| (0..contours.len()).filter(|&j| j != i && areas[j] > areas[i] && inside(contours[i].0[0], &contours[j].0)).collect())
        .collect();
    for (i, (outline, z)) in contours.iter().enumerate() {
        if containers[i].len() % 2 == 1 {
            continue; // a hole: cut out of its parent below
        }
        let holes: Vec<usize> = (0..contours.len())
            .filter(|&h| containers[h].len() == containers[i].len() + 1 && containers[h].contains(&i))
            .collect();
        let hole_points: Vec<Vec<Vec2>> = holes.iter().map(|&h| contours[h].0.clone()).collect();
        let tris = earcut::triangulate(outline, &hole_points);
        let base = mesh.positions.len() as u32;
        for p in outline.iter().chain(hole_points.iter().flatten()) {
            mesh.positions.push(Vec3::new(p.x, p.y, *z));
        }
        for t in tris {
            mesh.add_face(&[base + t[0] as u32, base + t[1] as u32, base + t[2] as u32], NO_MATERIAL);
        }
    }
    mesh
}

fn face_normal(positions: &[Vec3], face: &[u32]) -> Vec3 {
    // Newell's method.
    let mut n = Vec3::ZERO;
    for i in 0..face.len() {
        let (p, q) = (positions[face[i] as usize], positions[face[(i + 1) % face.len()] as usize]);
        n += Vec3::new((p.y - q.y) * (p.z + q.z), (p.z - q.z) * (p.x + q.x), (p.x - q.x) * (p.y + q.y));
    }
    n
}

/// Extrudes every face along its normal by `offset`: the faces move, and a side wall joins each edge on the boundary of the faces.
pub fn extrude_faces(mesh: &MeshGeo, offset: f32) -> MeshGeo {
    let mut out = mesh.clone();
    out.faces.clear();
    out.face_material.clear();
    out.edges.clear();
    // Each vertex moves along the sum of its faces' normals.
    let mut normals = vec![Vec3::ZERO; mesh.positions.len()];
    for face in &mesh.faces {
        let n = face_normal(&mesh.positions, face);
        for &v in face {
            normals[v as usize] += n;
        }
    }
    let base = mesh.positions.len() as u32;
    let used: Vec<bool> = {
        let mut u = vec![false; mesh.positions.len()];
        mesh.faces.iter().flatten().for_each(|&v| u[v as usize] = true);
        u
    };
    let mut top = vec![u32::MAX; mesh.positions.len()];
    for v in 0..mesh.positions.len() {
        if used[v] {
            top[v] = base + (out.positions.len() as u32 - base);
            out.positions.push(mesh.positions[v] + normals[v].normalize_or_zero() * offset);
        }
    }
    for (name, values) in &mesh.point_attrs {
        let column = out.point_attrs.get_mut(name).unwrap();
        for v in 0..mesh.positions.len() {
            if used[v] {
                column.push(values.get(v).copied().unwrap_or(0.0));
            }
        }
    }
    let mut edge_uses: HashMap<(u32, u32), u32> = HashMap::new();
    for face in &mesh.faces {
        for i in 0..face.len() {
            let (a, b) = (face[i], face[(i + 1) % face.len()]);
            *edge_uses.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    for (index, face) in mesh.faces.iter().enumerate() {
        let material = mesh.face_material.get(index).copied().unwrap_or(NO_MATERIAL);
        let moved: Vec<u32> = face.iter().map(|&v| top[v as usize]).collect();
        out.add_face(&moved, material);
        for i in 0..face.len() {
            let (a, b) = (face[i], face[(i + 1) % face.len()]);
            if edge_uses[&(a.min(b), a.max(b))] == 1 {
                out.add_face(&[a, b, top[b as usize], top[a as usize]], material);
            }
        }
    }
    out
}

/// How far a sweep's profile reaches from the line it follows (0 with no profile).
pub fn profile_radius(profile: Option<&CurveGeo>) -> f32 {
    profile.and_then(|p| p.positions.iter().map(|q| q.truncate().length()).reduce(f32::max)).unwrap_or(0.0)
}

/// Sweeps `profile` (one curve in the XY plane, or None for a bare line of edges) along every curve. The profile's x runs along each
/// point's normal and its y along the binormal; a curve in the XY plane has the Z axis for its normal.
pub fn curve_to_mesh(curves: &CurveGeo, profile: Option<&CurveGeo>, scale: f32, min_half: f32) -> MeshGeo {
    let mut mesh = MeshGeo::default();
    // A line thinner than a pixel flickers as it moves (it is there in one frame's samples and gone in the next): the sweep is never
    // narrower than `min_half` (half a width, in the curve's own space).
    let radius = profile_radius(profile);
    let scale = if radius > 0.0 && radius * scale < min_half { min_half / radius } else { scale };
    let profile_points: Option<(Vec<Vec3>, bool)> = profile.filter(|p| p.curve_count() > 0 && p.range(0).len() >= 2).map(|p| (p.positions[p.range(0)].to_vec(), p.cyclic[0]));
    for c in 0..curves.curve_count() {
        let range = curves.range(c);
        let points = &curves.positions[range.clone()];
        let cyclic = curves.cyclic[c];
        let n = points.len();
        let base = mesh.positions.len() as u32;
        let Some((shape, shape_cyclic)) = &profile_points else {
            mesh.positions.extend_from_slice(points);
            for (name, values) in &curves.point_attrs {
                mesh.point_attrs.entry(name.clone()).or_default().extend(values[range.clone()].iter().copied());
            }
            for i in 0..n.saturating_sub(1) {
                mesh.edges.push([base + i as u32, base + i as u32 + 1]);
            }
            if cyclic && n > 2 {
                mesh.edges.push([base + n as u32 - 1, base]);
            }
            continue;
        };
        if n < 2 {
            continue;
        }
        // Tangents (the mean of the adjoining segments' directions) and a normal carried along the curve.
        let segment = |i: usize, j: usize| (points[j] - points[i]).normalize_or_zero();
        let mut tangents = Vec::with_capacity(n);
        for i in 0..n {
            let prev = if i > 0 { Some(i - 1) } else if cyclic { Some(n - 1) } else { None };
            let next = if i + 1 < n { Some(i + 1) } else if cyclic { Some(0) } else { None };
            let t = match (prev, next) {
                (Some(p), Some(q)) => segment(p, i) + segment(i, q),
                (None, Some(q)) => segment(i, q),
                (Some(p), None) => segment(p, i),
                _ => Vec3::X,
            };
            tangents.push(if t.length_squared() > 1e-12 { t.normalize() } else { Vec3::X });
        }
        let mut normal = {
            let z = Vec3::Z;
            let t = tangents[0];
            let n0 = z - t * z.dot(t);
            if n0.length_squared() > 1e-8 { n0.normalize() } else { Vec3::X - t * Vec3::X.dot(t) }
        };
        let m = shape.len();
        for i in 0..n {
            let t = tangents[i];
            let adjusted = normal - t * normal.dot(t);
            if adjusted.length_squared() > 1e-10 {
                normal = adjusted.normalize();
            }
            let binormal = t.cross(normal);
            for q in shape {
                mesh.positions.push(points[i] + normal * (q.x * scale) + binormal * (q.y * scale));
            }
            for (name, values) in &curves.point_attrs {
                mesh.point_attrs.entry(name.clone()).or_default().extend(std::iter::repeat_n(values[range.start + i], m));
            }
        }
        let rings = if cyclic { n } else { n - 1 };
        let shape_edges = if *shape_cyclic { m } else { m - 1 };
        for i in 0..rings {
            let i2 = (i + 1) % n;
            for j in 0..shape_edges {
                let j2 = (j + 1) % m;
                let (a, b) = (base + (i * m + j) as u32, base + (i * m + j2) as u32);
                let (c2, d) = (base + (i2 * m + j2) as u32, base + (i2 * m + j) as u32);
                mesh.add_face(&[a, b, c2, d], NO_MATERIAL);
            }
        }
    }
    let total = mesh.positions.len();
    mesh.point_attrs.values_mut().for_each(|c| c.resize(total, 0.0));
    mesh
}

/// The mesh's edges joined into curves: each chain of edges is one curve (a closed loop is cyclic).
pub fn mesh_to_curve(mesh: &MeshGeo) -> CurveGeo {
    let mut out = CurveGeo::default();
    let n = mesh.positions.len();
    let mut adjacent: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n];
    for (e, edge) in mesh.edges.iter().enumerate() {
        adjacent[edge[0] as usize].push((edge[1], e));
        adjacent[edge[1] as usize].push((edge[0], e));
    }
    let mut used = vec![false; mesh.edges.len()];
    let mut order: Vec<usize> = (0..n).filter(|&v| adjacent[v].len() == 1).collect();
    order.extend((0..n).filter(|&v| adjacent[v].len() != 1));
    let mut point_attrs = Attrs::new();
    for start in order {
        loop {
            let Some(&(_, first)) = adjacent[start].iter().find(|(_, e)| !used[*e]) else { break };
            let mut chain = vec![start as u32];
            let mut at = start;
            let mut edge = first;
            let mut cyclic = false;
            loop {
                used[edge] = true;
                let e = mesh.edges[edge];
                let next = if e[0] as usize == at { e[1] } else { e[0] } as usize;
                if next == start {
                    cyclic = true;
                    break;
                }
                chain.push(next as u32);
                at = next;
                match adjacent[at].iter().find(|(_, e)| !used[*e]) {
                    Some(&(_, e)) => edge = e,
                    None => break,
                }
            }
            let points: Vec<Vec3> = chain.iter().map(|&v| mesh.positions[v as usize]).collect();
            out.push_curve(&points, cyclic && chain.len() > 2);
            for (name, values) in &mesh.point_attrs {
                point_attrs.entry(name.clone()).or_default().extend(chain.iter().map(|&v| values.get(v as usize).copied().unwrap_or(0.0)));
            }
        }
    }
    out.point_attrs = point_attrs;
    out
}

/// Removes the selected edges, and any point left with nothing attached.
pub fn delete_edges(mesh: &MeshGeo, selected: &[bool]) -> MeshGeo {
    let kept: Vec<[u32; 2]> = mesh.edges.iter().enumerate().filter(|(i, _)| !selected.get(*i).copied().unwrap_or(false)).map(|(_, e)| *e).collect();
    let mut used = vec![false; mesh.positions.len()];
    kept.iter().flatten().for_each(|&v| used[v as usize] = true);
    mesh.faces.iter().flatten().for_each(|&v| used[v as usize] = true);
    compact(mesh, &used, kept, mesh.faces.clone(), mesh.face_material.clone())
}

/// Removes the selected points, with the edges and faces that use them.
pub fn delete_points(mesh: &MeshGeo, selected: &[bool]) -> MeshGeo {
    let gone = |v: u32| selected.get(v as usize).copied().unwrap_or(false);
    let edges: Vec<[u32; 2]> = mesh.edges.iter().filter(|e| !gone(e[0]) && !gone(e[1])).copied().collect();
    let mut faces = Vec::new();
    let mut materials = Vec::new();
    for (i, f) in mesh.faces.iter().enumerate() {
        if !f.iter().any(|&v| gone(v)) {
            faces.push(f.clone());
            materials.push(mesh.face_material.get(i).copied().unwrap_or(NO_MATERIAL));
        }
    }
    let used: Vec<bool> = (0..mesh.positions.len()).map(|v| !gone(v as u32)).collect();
    compact(mesh, &used, edges, faces, materials)
}

fn compact(mesh: &MeshGeo, used: &[bool], edges: Vec<[u32; 2]>, faces: Vec<Vec<u32>>, materials: Vec<u32>) -> MeshGeo {
    let mut map = vec![u32::MAX; mesh.positions.len()];
    let mut out = MeshGeo::default();
    for v in 0..mesh.positions.len() {
        if used[v] {
            map[v] = out.positions.len() as u32;
            out.positions.push(mesh.positions[v]);
        }
    }
    for (name, values) in &mesh.point_attrs {
        out.point_attrs.insert(name.clone(), (0..mesh.positions.len()).filter(|&v| used[v]).map(|v| values.get(v).copied().unwrap_or(0.0)).collect());
    }
    out.edges = edges.iter().map(|e| [map[e[0] as usize], map[e[1] as usize]]).collect();
    out.faces = faces.iter().map(|f| f.iter().map(|&v| map[v as usize]).collect()).collect();
    out.face_material = materials;
    out
}

/// An icosphere: `subdivisions` 1 is the icosahedron.
pub fn icosphere(radius: f32, subdivisions: usize) -> MeshGeo {
    let t = (1.0 + 5.0f32.sqrt()) / 2.0;
    let mut positions: Vec<Vec3> = [
        (-1.0, t, 0.0), (1.0, t, 0.0), (-1.0, -t, 0.0), (1.0, -t, 0.0),
        (0.0, -1.0, t), (0.0, 1.0, t), (0.0, -1.0, -t), (0.0, 1.0, -t),
        (t, 0.0, -1.0), (t, 0.0, 1.0), (-t, 0.0, -1.0), (-t, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| Vec3::new(x, y, z).normalize())
    .collect();
    let mut faces: Vec<[u32; 3]> = vec![
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for _ in 1..subdivisions.max(1) {
        let mut cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        let mut midpoint = |a: u32, b: u32, positions: &mut Vec<Vec3>| -> u32 {
            let key = (a.min(b), a.max(b));
            *cache.entry(key).or_insert_with(|| {
                positions.push(((positions[a as usize] + positions[b as usize]) * 0.5).normalize());
                positions.len() as u32 - 1
            })
        };
        for f in &faces {
            let (a, b, c) = (midpoint(f[0], f[1], &mut positions), midpoint(f[1], f[2], &mut positions), midpoint(f[2], f[0], &mut positions));
            next.extend([[f[0], a, c], [f[1], b, a], [f[2], c, b], [a, b, c]]);
        }
        faces = next;
    }
    let mut mesh = MeshGeo { positions: positions.iter().map(|p| *p * radius).collect(), ..Default::default() };
    for f in faces {
        mesh.add_face(&f, NO_MATERIAL);
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_circle_has_its_points_on_the_radius() {
        let c = circle(8, 2.0);
        assert_eq!(c.curve_count(), 1);
        assert!(c.cyclic[0]);
        assert!(c.positions.iter().all(|p| (p.length() - 2.0).abs() < 1e-5));
        assert!((c.positions[0] - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn resampling_spaces_the_points_and_keeps_the_end() {
        let mut c = CurveGeo::default();
        c.push_curve(&[Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)], false);
        let r = resample_length(&c, 0.3, &|_| true);
        assert_eq!(r.positions.len(), 5); // 0, 0.3, 0.6, 0.9, 1.0
        assert!((r.positions[4].x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn trimming_keeps_a_fraction_of_the_length() {
        let mut c = CurveGeo::default();
        c.push_curve(&[Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0), Vec3::new(2.0, 2.0, 0.0)], false);
        let t = trim_factor(&c, &|_| 0.0, &|_| 0.75, &|_| true);
        assert_eq!(t.curve_count(), 1);
        let end = *t.positions.last().unwrap();
        assert!((end - Vec3::new(2.0, 1.0, 0.0)).length() < 1e-5, "{end:?}");
        assert_eq!(trim_factor(&c, &|_| 0.0, &|_| 0.0, &|_| true).curve_count(), 0);
    }

    #[test]
    fn a_swept_square_makes_a_tube_of_quads() {
        let mut path = CurveGeo::default();
        path.push_curve(&[Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)], false);
        let mesh = curve_to_mesh(&path, Some(&circle(4, 0.1)), 1.0, 0.0);
        // Thinner than the minimum: widened to it.
        let thin = curve_to_mesh(&path, Some(&circle(4, 0.001)), 1.0, 0.05);
        assert!(thin.positions.iter().all(|p| p.y.abs() <= 0.0501 && p.z.abs() <= 0.0501) && thin.positions.iter().any(|p| p.y.abs() > 0.04 || p.z.abs() > 0.04));
        assert_eq!(mesh.positions.len(), 12);
        assert_eq!(mesh.faces.len(), 8); // 2 segments x 4 sides
    }

    #[test]
    fn deleting_alternate_edges_leaves_dashes() {
        let c = circle(8, 1.0);
        let line = curve_to_mesh(&c, None, 1.0, 0.0);
        assert_eq!(line.edges.len(), 8);
        let selected: Vec<bool> = (0..8).map(|i| i % 2 == 1).collect();
        let kept = delete_edges(&line, &selected);
        assert_eq!(kept.edges.len(), 4);
        let dashes = mesh_to_curve(&kept);
        assert_eq!(dashes.curve_count(), 4);
        assert!((0..4).all(|i| dashes.range(i).len() == 2));
    }

    #[test]
    fn a_filled_ring_has_a_hole_and_extrudes_with_walls() {
        let mut c = CurveGeo::default();
        let square = |s: f32| [Vec3::new(-s, -s, 0.0), Vec3::new(s, -s, 0.0), Vec3::new(s, s, 0.0), Vec3::new(-s, s, 0.0)];
        c.push_curve(&square(2.0), true);
        c.push_curve(&square(1.0), true);
        let filled = fill_curves(&c);
        let area: f32 = filled.faces.iter().map(|f| 0.5 * face_normal(&filled.positions, f).length()).sum();
        assert!((area - 12.0).abs() < 1e-3, "{area}");
        let solid = extrude_faces(&filled, 0.5);
        // Tops face +Z, and walls stand on the outer and inner boundaries.
        assert_eq!(solid.faces.len(), filled.faces.len() + 8); // the tops, and 4 walls on each of the two boundaries
        let top_z = solid.positions.iter().map(|p| p.z).fold(f32::MIN, f32::max);
        assert!((top_z - 0.5).abs() < 1e-5);
    }

    #[test]
    fn the_icosphere_has_twelve_points_and_twenty_faces() {
        let s = icosphere(0.5, 1);
        assert_eq!((s.positions.len(), s.faces.len()), (12, 20));
        assert!(s.positions.iter().all(|p| (p.length() - 0.5).abs() < 1e-5));
        assert_eq!(icosphere(1.0, 2).faces.len(), 80);
    }
}
