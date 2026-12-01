//! Models with holes, built in code, for testing how light shafts pass through openings (see volume_test.rs).
//!
//! A wall is a grid of cells in the XY plane (x across, y up), thickness along z, centred on z = 0. Each cell is solid
//! or has one round (elliptical) hole. A cell with a hole is triangulated as a ring: the hole's outline in 32 steps,
//! each joined to a point on the cell's border (eight to a side, the corners at the hole's 45, 135, 225 and 315
//! degrees), so the walls have clean round holes at any size and any offset within their cell. The wall is closed:
//! front, back, the inside of every hole, and the outer edge, so it casts and stops light properly.

use std::rc::Rc;

use refugee_engine::glam::{Quat, Vec3};
use refugee_engine::scene::textures::{MaterialFactors, PbrMaps};
use refugee_engine::scene::{Mesh, NodeId, RenderType, SceneGraph, StaticMeshComponent, Submesh, Transform, Vertex};

/// The steps of a hole's outline: a multiple of 4, as the corners of the cell are joined at quarter points.
const OUTLINE: usize = 32;
const PER_SIDE: usize = OUTLINE / 4;

/// A round hole in a wall cell: where its centre is from the cell's centre, and its radii across and up (equal for a
/// circle). It must lie inside the cell.
#[derive(Debug, Clone, Copy)]
pub struct Hole {
    pub offset: (f32, f32),
    pub rx: f32,
    pub ry: f32,
}

impl Hole {
    pub fn circle(radius: f32) -> Self {
        Self { offset: (0.0, 0.0), rx: radius, ry: radius }
    }
}

/// One cell of a wall: its extent across (`x0` to `x1`) and up (`y0` to `y1`), in the wall's plane, and its hole.
#[derive(Debug, Clone, Copy)]
pub struct Cell {
    pub x0: f32,
    pub x1: f32,
    pub y0: f32,
    pub y1: f32,
    pub hole: Option<Hole>,
}

/// A grid of cells: the wall spans `x` from -total width / 2 to +, and `y` from 0 up. `hole` gives each cell's hole
/// from its column and row (None for a solid cell).
pub fn grid(widths: &[f32], heights: &[f32], mut hole: impl FnMut(usize, usize, f32, f32) -> Option<Hole>) -> Vec<Cell> {
    let total: f32 = widths.iter().sum();
    let mut cells = Vec::new();
    let mut y = 0.0;
    for (row, &h) in heights.iter().enumerate() {
        let mut x = -total / 2.0;
        for (col, &w) in widths.iter().enumerate() {
            cells.push(Cell { x0: x, x1: x + w, y0: y, y1: y + h, hole: hole(col, row, w, h) });
            x += w;
        }
        y += h;
    }
    cells
}

/// A deterministic random sequence (a small LCG), so a "random" wall is the same every run.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next()
    }
}

struct Builder {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    /// Texture repeats per unit length.
    uv_scale: f32,
}

impl Builder {
    fn vertex(&mut self, p: Vec3, n: Vec3) -> u32 {
        self.vertices.push(Vertex { position: p.into(), normal: n.into(), uv: [(p.x + p.z) * self.uv_scale, p.y * self.uv_scale] });
        (self.vertices.len() - 1) as u32
    }

    /// A triangle facing `outward`, wound as the box meshes are (clockwise seen from outside).
    fn triangle(&mut self, a: u32, b: u32, c: u32, outward: Vec3) {
        let p = |i: u32| Vec3::from(self.vertices[i as usize].position);
        let g = (p(b) - p(a)).cross(p(c) - p(a));
        if g.dot(outward) > 0.0 {
            self.indices.extend_from_slice(&[a, c, b]);
        } else {
            self.indices.extend_from_slice(&[a, b, c]);
        }
    }

    /// A quad of four corners in order, facing `outward`, with one normal per corner.
    fn quad(&mut self, p: [Vec3; 4], n: [Vec3; 4], outward: Vec3) {
        let v: Vec<u32> = (0..4).map(|i| self.vertex(p[i], n[i])).collect();
        self.triangle(v[0], v[1], v[2], outward);
        self.triangle(v[0], v[2], v[3], outward);
    }
}

/// The wall of `cells`, `thickness` thick (z from -thickness / 2 to +), with `factors` and `maps`. `uv_scale` is how
/// often the texture repeats per unit length.
pub fn wall_mesh(name: &str, cells: &[Cell], thickness: f32, uv_scale: f32, factors: MaterialFactors, maps: Option<PbrMaps>) -> Mesh {
    let mut b = Builder { vertices: Vec::new(), indices: Vec::new(), uv_scale };
    let (front, back) = (thickness / 2.0, -thickness / 2.0);
    let (mut min_x, mut max_x, mut min_y, mut max_y) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);

    for cell in cells {
        min_x = min_x.min(cell.x0);
        max_x = max_x.max(cell.x1);
        min_y = min_y.min(cell.y0);
        max_y = max_y.max(cell.y1);
        let at = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        let Some(hole) = cell.hole else {
            for (z, n) in [(front, Vec3::Z), (back, Vec3::NEG_Z)] {
                b.quad([at(cell.x0, cell.y0, z), at(cell.x1, cell.y0, z), at(cell.x1, cell.y1, z), at(cell.x0, cell.y1, z)], [n; 4], n);
            }
            continue;
        };
        let centre = ((cell.x0 + cell.x1) / 2.0 + hole.offset.0, (cell.y0 + cell.y1) / 2.0 + hole.offset.1);
        // The cell's corners, counterclockwise from the lower right: the hole's -45, 45, 135 and 225 degrees.
        let corners = [(cell.x1, cell.y0), (cell.x1, cell.y1), (cell.x0, cell.y1), (cell.x0, cell.y0)];
        // The outline's points: on the hole, and on the cell's border.
        let mut ring = Vec::with_capacity(OUTLINE);
        for i in 0..OUTLINE {
            let (side, j) = (i / PER_SIDE, i % PER_SIDE);
            let u = j as f32 / PER_SIDE as f32;
            let angle = (side as f32 * 90.0 - 45.0 + 90.0 * u).to_radians();
            let on_hole = (centre.0 + hole.rx * angle.cos(), centre.1 + hole.ry * angle.sin());
            let (c0, c1) = (corners[side], corners[(side + 1) % 4]);
            let on_border = (c0.0 + (c1.0 - c0.0) * u, c0.1 + (c1.1 - c0.1) * u);
            // Towards the hole's centre: the inside surface's normal.
            let inward = Vec3::new(-angle.cos() / hole.rx.max(1e-4), -angle.sin() / hole.ry.max(1e-4), 0.0).normalize_or_zero();
            ring.push((on_hole, on_border, inward));
        }
        for i in 0..OUTLINE {
            let (h0, b0, n0) = ring[i];
            let (h1, b1, n1) = ring[(i + 1) % OUTLINE];
            for (z, n) in [(front, Vec3::Z), (back, Vec3::NEG_Z)] {
                b.quad([at(h0.0, h0.1, z), at(b0.0, b0.1, z), at(b1.0, b1.1, z), at(h1.0, h1.1, z)], [n; 4], n);
            }
            // The inside of the hole: faces the hole's centre.
            b.quad([at(h0.0, h0.1, front), at(h1.0, h1.1, front), at(h1.0, h1.1, back), at(h0.0, h0.1, back)], [n0, n1, n1, n0], (n0 + n1).normalize_or_zero());
        }
    }

    // The wall's outer edge.
    let edge = |b: &mut Builder, p: [Vec3; 4], n: Vec3| b.quad(p, [n; 4], n);
    edge(&mut b, [Vec3::new(min_x, min_y, back), Vec3::new(min_x, max_y, back), Vec3::new(min_x, max_y, front), Vec3::new(min_x, min_y, front)], Vec3::NEG_X);
    edge(&mut b, [Vec3::new(max_x, min_y, back), Vec3::new(max_x, max_y, back), Vec3::new(max_x, max_y, front), Vec3::new(max_x, min_y, front)], Vec3::X);
    edge(&mut b, [Vec3::new(min_x, min_y, back), Vec3::new(max_x, min_y, back), Vec3::new(max_x, min_y, front), Vec3::new(min_x, min_y, front)], Vec3::NEG_Y);
    edge(&mut b, [Vec3::new(min_x, max_y, back), Vec3::new(max_x, max_y, back), Vec3::new(max_x, max_y, front), Vec3::new(min_x, max_y, front)], Vec3::Y);

    let texture = maps.as_ref().and_then(|m| m.base_color.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let submesh = Submesh { texture, first_index: 0, index_count: b.indices.len() as u32, maps, alpha_mask: None, factors: Some(factors) };
    Mesh { name: name.into(), vertices: b.vertices, indices: b.indices, submeshes: vec![submesh] }
}

/// Adds a wall (see [`wall_mesh`]) to the scene at `position`, turned about the vertical axis by `yaw` radians.
pub fn add_wall(scene: &mut SceneGraph, root: NodeId, name: &str, mesh: Mesh, position: Vec3, yaw: f32) -> Option<NodeId> {
    let id = scene.add(name, Some(root))?;
    if let Some(node) = scene.get_mut(id) {
        node.transform = Transform { translation: position, rotation: Quat::from_rotation_y(yaw), scale: Vec3::ONE };
        node.add_component(StaticMeshComponent::new(Rc::new(mesh)));
    }
    scene.set_render_type(id, RenderType::Rasterizer);
    Some(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat() -> MaterialFactors {
        MaterialFactors { base_color: [1.0; 4], emissive: [0.0; 3], emissive_strength: 1.0, metallic: 0.0, roughness: 1.0, transmission: 0.0 }
    }

    #[test]
    fn a_wall_with_holes_is_a_valid_mesh_and_the_holes_are_empty() {
        let cells = grid(&[2.0, 2.0], &[2.0], |_, _, _, _| Some(Hole::circle(0.6)));
        let mesh = wall_mesh("test", &cells, 0.3, 1.0, flat(), None);
        mesh.validate().expect("a valid mesh");
        // Every front-face triangle (normal +z) lies outside both holes: nothing covers a hole's centre.
        let at = |i: u32| Vec3::from(mesh.vertices[i as usize].position);
        for tri in mesh.indices.chunks(3) {
            let (a, b, c) = (at(tri[0]), at(tri[1]), at(tri[2]));
            if (a.z - 0.15).abs() < 1e-4 && (b.z - 0.15).abs() < 1e-4 && (c.z - 0.15).abs() < 1e-4 {
                for hole_centre in [Vec3::new(-1.0, 1.0, 0.15), Vec3::new(1.0, 1.0, 0.15)] {
                    let inside = |p: Vec3, q: Vec3, r: Vec3, x: Vec3| {
                        let s = |a: Vec3, b: Vec3| (b.x - a.x) * (x.y - a.y) - (b.y - a.y) * (x.x - a.x);
                        let (d1, d2, d3) = (s(p, q), s(q, r), s(r, p));
                        (d1 >= 0.0 && d2 >= 0.0 && d3 >= 0.0) || (d1 <= 0.0 && d2 <= 0.0 && d3 <= 0.0)
                    };
                    assert!(!inside(a, b, c, hole_centre), "a front triangle covers a hole");
                }
            }
        }
    }

    #[test]
    fn the_cells_triangles_cover_the_cell_around_the_hole() {
        // The area of a cell's front face is the cell minus the hole's polygon.
        let cells = grid(&[2.0], &[2.0], |_, _, _, _| Some(Hole { offset: (0.2, -0.1), rx: 0.5, ry: 0.7 }));
        let mesh = wall_mesh("test", &cells, 0.2, 1.0, flat(), None);
        let at = |i: u32| Vec3::from(mesh.vertices[i as usize].position);
        let mut area = 0.0;
        for tri in mesh.indices.chunks(3) {
            let (a, b, c) = (at(tri[0]), at(tri[1]), at(tri[2]));
            if [a, b, c].iter().all(|p| (p.z - 0.1).abs() < 1e-4) {
                area += 0.5 * ((b - a).cross(c - a)).length();
            }
        }
        // The area of the hole's outline: a polygon of OUTLINE points on an ellipse.
        let hole = 0.5 * (OUTLINE as f32) * 0.5 * 0.7 * (2.0 * std::f32::consts::PI / OUTLINE as f32).sin();
        assert!((area - (4.0 - hole)).abs() < 0.02, "front area {area}, expected {}", 4.0 - hole);
    }
}
