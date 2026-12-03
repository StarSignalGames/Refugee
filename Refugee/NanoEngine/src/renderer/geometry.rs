//! Vertex type, bounds, and the polygon clipper behind SmartDraw's per-control clipping.
//!
//! Vertices carry homogeneous screen coordinates `pos = [X, Y, W]` (screen pixels are
//! `X / W`, `Y / W`). Clipping happens in that homogeneous space and interpolates *all*
//! attributes linearly with the same parameter as the position. This is exactly what a GPU's
//! frustum clipper does, so texture coordinates stay perspective-correct after clipping.

/// Smallest `W` we keep. Anything nearer to (or behind) the camera is clipped away.
pub(super) const NEAR_W: f32 = 0.01;
/// Clip edges are pushed outwards by this many pixels so that geometry lying exactly on a
/// clip edge (a control clipping its own content) is not shaved by rounding errors.
const EDGE_SLACK_PX: f32 = 1e-3;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Vertex {
    /// Homogeneous screen position `[X, Y, W]`; pixels are `(X / W, Y / W)`.
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

impl Vertex {
    fn lerp(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
        let mix = |x: f32, y: f32| x + (y - x) * t;
        Vertex {
            pos: [mix(a.pos[0], b.pos[0]), mix(a.pos[1], b.pos[1]), mix(a.pos[2], b.pos[2])],
            uv: [mix(a.uv[0], b.uv[0]), mix(a.uv[1], b.uv[1])],
            color: [
                mix(a.color[0], b.color[0]),
                mix(a.color[1], b.color[1]),
                mix(a.color[2], b.color[2]),
                mix(a.color[3], b.color[3]),
            ],
        }
    }

    /// Position in screen pixels. Only meaningful when `W > 0`.
    pub fn screen(&self) -> [f32; 2] {
        [self.pos[0] / self.pos[2], self.pos[1] / self.pos[2]]
    }
}

/// Axis-aligned bounds in screen pixels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Aabb {
    pub min: [f32; 2],
    pub max: [f32; 2],
}

impl Aabb {
    /// Bounds of a (non-empty) polygon.
    pub fn of(poly: &[Vertex]) -> Self {
        let first = poly[0].screen();
        let mut b = Aabb { min: first, max: first };
        for v in &poly[1..] {
            let p = v.screen();
            b.min = [b.min[0].min(p[0]), b.min[1].min(p[1])];
            b.max = [b.max[0].max(p[0]), b.max[1].max(p[1])];
        }
        b
    }

    /// Strict overlap: rectangles that only share an edge do not overlap.
    pub fn overlaps(&self, o: &Aabb) -> bool {
        self.min[0] < o.max[0]
            && o.min[0] < self.max[0]
            && self.min[1] < o.max[1]
            && o.min[1] < self.max[1]
    }

    pub fn union(&mut self, o: &Aabb) {
        self.min = [self.min[0].min(o.min[0]), self.min[1].min(o.min[1])];
        self.max = [self.max[0].max(o.max[0]), self.max[1].max(o.max[1])];
    }
}

/// A stack of convex screen-space clip regions. Everything drawn is clipped to the
/// intersection of all regions on the stack.
///
/// A region is the projection of a rectangle (possibly rotated in 3D, with perspective) onto
/// the screen, i.e. a convex polygon. Its edges are stored as half-planes `a*x + b*y + c >= 0`
/// with `(a, b)` normalized, so the value is the signed distance in pixels inside the region.
#[derive(Default)]
pub(super) struct ClipStack {
    /// Edges of all active regions, concatenated.
    edges: Vec<[f32; 3]>,
    /// Per pushed region: how many edges it added, and whether it is empty.
    stack: Vec<(usize, bool)>,
    /// Number of active regions that are empty (they hide everything).
    empty: usize,
    scratch: Vec<Vertex>,
}

impl ClipStack {
    pub fn clear(&mut self) {
        self.edges.clear();
        self.stack.clear();
        self.empty = 0;
    }

    /// Everything is hidden while any active region is empty.
    pub fn hides_everything(&self) -> bool {
        self.empty > 0
    }

    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    /// Pushes the region covered by the quad with homogeneous corners `corners` (in order
    /// around the quad).
    pub fn push(&mut self, corners: [[f32; 3]; 4]) {
        let mut poly: Vec<Vertex> = corners
            .iter()
            .map(|&pos| Vertex { pos, uv: [0.0; 2], color: [0.0; 4] })
            .collect();
        let mut scratch = std::mem::take(&mut self.scratch);
        clip_plane(&mut poly, &mut scratch, |v| v.pos[2] - NEAR_W);
        self.scratch = scratch;

        let before = self.edges.len();
        let pts: Vec<[f32; 2]> = poly.iter().map(Vertex::screen).collect();
        let mut area2 = 0.0;
        for i in 0..pts.len() {
            let (p, q) = (pts[i], pts[(i + 1) % pts.len()]);
            area2 += p[0] * q[1] - q[0] * p[1];
        }
        // Degenerate (edge-on, fully behind the camera, or zero-size): nothing is visible.
        let is_empty = pts.len() < 3 || area2.abs() < 1e-6;
        if !is_empty {
            let sign = if area2 > 0.0 { 1.0 } else { -1.0 };
            for i in 0..pts.len() {
                let (p, q) = (pts[i], pts[(i + 1) % pts.len()]);
                let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                let len = (dx * dx + dy * dy).sqrt();
                if len < 1e-6 {
                    continue;
                }
                // Inward normal: to the left of the edge for positive area.
                let (a, b) = (-dy / len * sign, dx / len * sign);
                self.edges.push([a, b, -(a * p[0] + b * p[1])]);
            }
        }
        self.stack.push((self.edges.len() - before, is_empty));
        if is_empty {
            self.empty += 1;
        }
    }

    pub fn pop(&mut self) {
        if let Some((count, was_empty)) = self.stack.pop() {
            self.edges.truncate(self.edges.len() - count);
            if was_empty {
                self.empty -= 1;
            }
        }
    }

    /// Clips a convex polygon to the near plane and to every active region. Returns `false`
    /// if nothing is left.
    pub fn clip(&mut self, poly: &mut Vec<Vertex>) -> bool {
        if self.empty > 0 {
            return false;
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut visible = clip_plane(poly, &mut scratch, |v| v.pos[2] - NEAR_W);
        if visible {
            for &[a, b, c] in &self.edges {
                visible = clip_plane(poly, &mut scratch, |v| {
                    a * v.pos[0] + b * v.pos[1] + (c + EDGE_SLACK_PX) * v.pos[2]
                });
                if !visible {
                    break;
                }
            }
        }
        self.scratch = scratch;
        visible
    }
}

/// Clips the convex polygon `poly` to the half-space where `dist(v) >= 0` (Sutherland–Hodgman).
/// `dist` must be linear in the vertex's homogeneous position so interpolating along an edge
/// is exact. Returns `false` if the polygon is entirely outside (and leaves `poly` empty).
fn clip_plane(
    poly: &mut Vec<Vertex>,
    scratch: &mut Vec<Vertex>,
    dist: impl Fn(&Vertex) -> f32,
) -> bool {
    let (mut any_in, mut any_out) = (false, false);
    for v in poly.iter() {
        if dist(v) >= 0.0 {
            any_in = true;
        } else {
            any_out = true;
        }
    }
    if !any_out {
        return any_in; // fully inside: untouched (the common case)
    }
    if !any_in {
        poly.clear();
        return false;
    }

    scratch.clear();
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (da, db) = (dist(&a), dist(&b));
        if da >= 0.0 {
            scratch.push(a);
        }
        if (da >= 0.0) != (db >= 0.0) {
            scratch.push(Vertex::lerp(&a, &b, da / (da - db)));
        }
    }
    std::mem::swap(poly, scratch);
    poly.len() >= 3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f32, y: f32, w: f32, u: f32, vv: f32) -> Vertex {
        // Homogeneous position for screen pixel (x, y) with weight w.
        Vertex { pos: [x * w, y * w, w], uv: [u, vv], color: [1.0; 4] }
    }

    fn flat_quad(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<Vertex> {
        vec![v(x0, y0, 1.0, 0.0, 0.0), v(x1, y0, 1.0, 1.0, 0.0), v(x1, y1, 1.0, 1.0, 1.0), v(x0, y1, 1.0, 0.0, 1.0)]
    }

    fn rect_region(x0: f32, y0: f32, x1: f32, y1: f32) -> ClipStack {
        let mut c = ClipStack::default();
        c.push([[x0, y0, 1.0], [x1, y0, 1.0], [x1, y1, 1.0], [x0, y1, 1.0]]);
        c
    }

    fn bounds(poly: &[Vertex]) -> ([f32; 2], [f32; 2]) {
        let b = Aabb::of(poly);
        (b.min, b.max)
    }

    #[test]
    fn quad_inside_the_region_is_untouched() {
        let mut clip = rect_region(0.0, 0.0, 100.0, 100.0);
        let mut poly = flat_quad(10.0, 10.0, 50.0, 50.0);
        let original = poly.clone();
        assert!(clip.clip(&mut poly));
        assert_eq!(poly, original);
    }

    #[test]
    fn quad_overlapping_the_edge_is_cut_and_uvs_follow() {
        let mut clip = rect_region(0.0, 0.0, 100.0, 100.0);
        let mut poly = flat_quad(50.0, 50.0, 150.0, 150.0);
        assert!(clip.clip(&mut poly));
        let (min, max) = bounds(&poly);
        assert!((min[0] - 50.0).abs() < 1e-2 && (min[1] - 50.0).abs() < 1e-2);
        assert!((max[0] - 100.0).abs() < 1e-2 && (max[1] - 100.0).abs() < 1e-2);
        // Quad spans 50..150, so screen x = 100 is halfway: u must be 0.5 there.
        let cut = poly.iter().find(|p| (p.screen()[0] - 100.0).abs() < 1e-2).unwrap();
        assert!((cut.uv[0] - 0.5).abs() < 1e-3, "{cut:?}");
    }

    #[test]
    fn quad_outside_the_region_is_removed() {
        let mut clip = rect_region(0.0, 0.0, 100.0, 100.0);
        let mut poly = flat_quad(200.0, 200.0, 300.0, 300.0);
        assert!(!clip.clip(&mut poly));
    }

    #[test]
    fn nested_regions_intersect() {
        let mut clip = rect_region(0.0, 0.0, 100.0, 100.0);
        clip.push([[50.0, 50.0, 1.0], [200.0, 50.0, 1.0], [200.0, 200.0, 1.0], [50.0, 200.0, 1.0]]);
        let mut poly = flat_quad(0.0, 0.0, 300.0, 300.0);
        assert!(clip.clip(&mut poly));
        let (min, max) = bounds(&poly);
        assert!((min[0] - 50.0).abs() < 1e-2 && (max[0] - 100.0).abs() < 1e-2);
        // Popping restores the outer region only.
        clip.pop();
        let mut poly = flat_quad(0.0, 0.0, 300.0, 300.0);
        assert!(clip.clip(&mut poly));
        let (min, max) = bounds(&poly);
        assert!(min[0].abs() < 1e-2 && (max[0] - 100.0).abs() < 1e-2);
    }

    #[test]
    fn rotated_clip_region_cuts_diagonally() {
        // A diamond with corners at (100,0) (200,100) (100,200) (0,100).
        let mut clip = ClipStack::default();
        clip.push([[100.0, 0.0, 1.0], [200.0, 100.0, 1.0], [100.0, 200.0, 1.0], [0.0, 100.0, 1.0]]);
        let mut poly = flat_quad(0.0, 0.0, 200.0, 200.0);
        assert!(clip.clip(&mut poly));
        // Result is the diamond: area 20000 (half of 200x200).
        let area = polygon_area(&poly);
        assert!((area - 20000.0).abs() < 5.0, "area {area}");
        // A corner of the quad is outside the diamond and must be gone.
        assert!(poly.iter().all(|p| {
            let [x, y] = p.screen();
            (x - 100.0).abs() + (y - 100.0).abs() <= 100.0 + 0.01
        }));
    }

    #[test]
    fn clip_region_orientation_does_not_matter() {
        // Same rectangle given clockwise and counter-clockwise clips identically.
        let mut cw = ClipStack::default();
        cw.push([[0.0, 0.0, 1.0], [100.0, 0.0, 1.0], [100.0, 100.0, 1.0], [0.0, 100.0, 1.0]]);
        let mut ccw = ClipStack::default();
        ccw.push([[0.0, 0.0, 1.0], [0.0, 100.0, 1.0], [100.0, 100.0, 1.0], [100.0, 0.0, 1.0]]);
        let (mut a, mut b) = (flat_quad(-50.0, -50.0, 50.0, 50.0), flat_quad(-50.0, -50.0, 50.0, 50.0));
        assert!(cw.clip(&mut a) && ccw.clip(&mut b));
        assert!((polygon_area(&a) - 2500.0).abs() < 1.0);
        assert!((polygon_area(&b) - 2500.0).abs() < 1.0);
    }

    #[test]
    fn perspective_clipping_keeps_uvs_perspective_correct() {
        // A quad with varying W (receding to the right). u is linear in the quad's own
        // parameter s, but NOT linear in screen x. After clipping at screen x = 120, the cut
        // vertex must carry the u of the point that actually projects to x = 120.
        let (w0, w1) = (1.0f32, 2.0f32);
        let quad = vec![
            Vertex { pos: [0.0 * w0, 0.0, w0], uv: [0.0, 0.0], color: [1.0; 4] },
            Vertex { pos: [200.0 * w1, 0.0, w1], uv: [1.0, 0.0], color: [1.0; 4] },
            Vertex { pos: [200.0 * w1, 100.0 * w1, w1], uv: [1.0, 1.0], color: [1.0; 4] },
            Vertex { pos: [0.0 * w0, 100.0 * w0, w0], uv: [0.0, 1.0], color: [1.0; 4] },
        ];
        let mut clip = rect_region(0.0, 0.0, 120.0, 100.0);
        let mut poly = quad;
        assert!(clip.clip(&mut poly));
        let cut: Vec<&Vertex> = poly.iter().filter(|p| (p.screen()[0] - 120.0).abs() < 1e-2).collect();
        assert!(!cut.is_empty());
        // Along the top edge: X(s) = 400 s (since X = x*w = 200*2 at s=1, 0 at s=0),
        // W(s) = 1 + s, screen x = X/W = 400 s / (1 + s) = 120  ->  s = 120 / 280.
        let expected_u = 120.0 / 280.0;
        for p in cut {
            assert!((p.uv[0] - expected_u).abs() < 1e-3, "u {} vs {expected_u}", p.uv[0]);
        }
    }

    #[test]
    fn geometry_behind_the_camera_is_clipped() {
        let mut clip = ClipStack::default();
        // Half of the quad has W < 0 (behind the camera).
        let mut poly = vec![
            Vertex { pos: [0.0, 0.0, 1.0], uv: [0.0; 2], color: [1.0; 4] },
            Vertex { pos: [100.0, 0.0, 1.0], uv: [1.0, 0.0], color: [1.0; 4] },
            Vertex { pos: [-100.0, 100.0, -1.0], uv: [1.0, 1.0], color: [1.0; 4] },
            Vertex { pos: [0.0, 100.0, -1.0], uv: [0.0, 1.0], color: [1.0; 4] },
        ];
        assert!(clip.clip(&mut poly));
        assert!(poly.iter().all(|p| p.pos[2] >= NEAR_W - 1e-6));
    }

    #[test]
    fn empty_region_hides_everything_and_pop_restores() {
        let mut clip = ClipStack::default();
        // Edge-on: all corners on one line -> zero area.
        clip.push([[0.0, 0.0, 1.0], [50.0, 0.0, 1.0], [100.0, 0.0, 1.0], [150.0, 0.0, 1.0]]);
        assert!(clip.hides_everything());
        let mut poly = flat_quad(0.0, 0.0, 10.0, 10.0);
        assert!(!clip.clip(&mut poly));
        clip.pop();
        assert!(!clip.hides_everything());
        assert_eq!(clip.depth(), 0);
    }

    fn polygon_area(poly: &[Vertex]) -> f32 {
        let pts: Vec<[f32; 2]> = poly.iter().map(Vertex::screen).collect();
        let mut s = 0.0;
        for i in 0..pts.len() {
            let (p, q) = (pts[i], pts[(i + 1) % pts.len()]);
            s += p[0] * q[1] - q[0] * p[1];
        }
        s.abs() * 0.5
    }
}
