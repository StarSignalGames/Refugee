//! Clustered shadow resolution: how large each point light's cube map must be, judged from the
//! view's cluster grid. After Olsson and Sintorn, "Efficient Virtual Shadow Maps for Many Lights".
//!
//! The view frustum is cut into clusters: a grid of screen tiles, each split into depth slices that
//! grow exponentially, so the slices are about the same size on screen. Each cluster asks every
//! light that reaches it for a cube face of
//!
//! ```text
//!     R = sqrt(S / (alpha / 4 pi)) / 6
//! ```
//!
//! where S is the cluster's screen coverage in pixels and alpha the solid angle its bounding sphere
//! subtends from the light. A small or near light sees a cluster large, so it needs more texels; a
//! distant light needs fewer. A light's resolution is the largest any cluster asks for.
//!
//! The paper counts only clusters that hold visible samples (read back from the G-buffer). This
//! grid counts every cluster in the view, which is conservative: a light is never given too few
//! texels, only sometimes too many.

use glam::Vec3;

/// Screen tiles across and down the grid.
pub const TILES: (u32, u32) = (16, 9);
/// Depth slices of the grid, from near to far.
pub const SLICES: u32 = 8;
/// The farthest the grid reaches, in scene units: shadows past it are not clustered.
pub const MAX_DISTANCE: f32 = 200.0;
/// The smallest cube face a light is given. The soft-shadow filter and the surface offset are a texel wide, so a coarse face makes
/// the shadow's edge wider and its tip shorter: as the camera moved the face size changed and the shadow with it. 256 keeps the
/// shadow's look the same across the sizes the view asks for.
pub const MIN_FACE: u32 = 256;

/// A cluster's bounding sphere.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cluster {
    pub center: Vec3,
    pub radius: f32,
}

/// What the grid needs of the view: where it looks, and its lens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridView {
    pub position: Vec3,
    /// Unit view direction.
    pub forward: Vec3,
    /// Vertical field of view, in radians.
    pub fov_y: f32,
    /// Width / height.
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

/// The clusters of one view, the screen coverage each one has, and which hold geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterGrid {
    pub clusters: Vec<Cluster>,
    /// Per cluster: whether scene geometry reaches it (only these ask for shadow texels).
    pub occupied: Vec<bool>,
    /// S: the screen pixels one cluster covers (its screen tile).
    pub pixels: f32,
}

impl ClusterGrid {
    /// The grid of `view`, shown in a `screen` of this many pixels. `casters` are the bounding
    /// spheres (xyz centre, w radius) of the scene's geometry, which marks the clusters it reaches.
    /// `all_occupied`: treat every cluster as occupied (geometry that cannot be bounded is present).
    pub fn new(view: &GridView, screen: (f32, f32), casters: &[[f32; 4]], all_occupied: bool) -> Self {
        let forward = view.forward.normalize_or_zero();
        let mut right = forward.cross(Vec3::Y);
        if right.length_squared() < 1e-8 {
            right = Vec3::X;
        }
        let right = right.normalize();
        let up = right.cross(forward);
        let tan_half = (view.fov_y * 0.5).tan();
        let near = view.near.max(1e-3);
        let far = view.far.min(MAX_DISTANCE).max(near * 1.01);
        let (tiles_x, tiles_y) = TILES;

        // The point at tile corner (u, v) in [0, 1]^2 (v down the screen) at depth `z`.
        let corner = |u: f32, v: f32, z: f32| {
            let x = (2.0 * u - 1.0) * z * tan_half * view.aspect;
            let y = (1.0 - 2.0 * v) * z * tan_half;
            view.position + forward * z + right * x + up * y
        };

        let mut clusters = Vec::with_capacity((tiles_x * tiles_y * SLICES) as usize);
        for slice in 0..SLICES {
            let z0 = near * (far / near).powf(slice as f32 / SLICES as f32);
            let z1 = near * (far / near).powf((slice + 1) as f32 / SLICES as f32);
            for j in 0..tiles_y {
                for i in 0..tiles_x {
                    let (u0, u1) = (i as f32 / tiles_x as f32, (i + 1) as f32 / tiles_x as f32);
                    let (v0, v1) = (j as f32 / tiles_y as f32, (j + 1) as f32 / tiles_y as f32);
                    let corners = [
                        corner(u0, v0, z0),
                        corner(u1, v0, z0),
                        corner(u0, v1, z0),
                        corner(u1, v1, z0),
                        corner(u0, v0, z1),
                        corner(u1, v0, z1),
                        corner(u0, v1, z1),
                        corner(u1, v1, z1),
                    ];
                    let center = corners.iter().copied().sum::<Vec3>() / corners.len() as f32;
                    let radius = corners.iter().map(|c| c.distance(center)).fold(0.0, f32::max);
                    clusters.push(Cluster { center, radius });
                }
            }
        }
        let pixels = (screen.0 * screen.1) / (tiles_x * tiles_y) as f32;
        // A cluster is occupied when a bounding sphere of the scene touches its own sphere.
        let occupied = clusters
            .iter()
            .map(|c| {
                all_occupied
                    || casters.iter().any(|s| {
                        let (dx, dy, dz) = (c.center.x - s[0], c.center.y - s[1], c.center.z - s[2]);
                        let reach = c.radius + s[3];
                        dx * dx + dy * dy + dz * dz <= reach * reach
                    })
            })
            .collect();
        Self { clusters, occupied, pixels }
    }
}

/// The cube-face resolution a light asks of the grid (Equation 1, the largest over the clusters
/// within its reach), before rounding. Zero when no cluster is within its reach.
pub fn light_resolution(grid: &ClusterGrid, position: Vec3, range: f32) -> f32 {
    let mut largest = 0.0f32;
    for (cluster, _) in grid.clusters.iter().zip(&grid.occupied).filter(|(_, occupied)| **occupied) {
        let distance = cluster.center.distance(position);
        if distance - cluster.radius > range {
            continue;
        }
        // The solid angle of the cluster's bounding sphere, seen from the light.
        let alpha = if distance <= cluster.radius {
            4.0 * std::f32::consts::PI
        } else {
            let sin_half = cluster.radius / distance;
            2.0 * std::f32::consts::PI * (1.0 - (1.0 - sin_half * sin_half).sqrt())
        };
        let resolution = (grid.pixels * 4.0 * std::f32::consts::PI / alpha).sqrt() / 6.0;
        largest = largest.max(resolution);
    }
    largest
}

/// How many times the cluster rule's face size a light is given. The rule matches one texel to one screen pixel on a surface facing
/// the light; a floor seen at a grazing angle, far from the occluder, stretches each texel over several pixels. As a light moves its
/// occluder's edge snaps a texel at a time in the map, so the far edge of a long shadow jumped several pixels every few frames
/// (and shadow acne banded). The jumps shrink with the face size: a light lighting the view needs the shadow quality's full size
/// (Mid 1024, High 2048, Ultra 4096), which sixty-four times the rule's size (six powers of two, never past the cap) gives it, so the
/// quality setting is what decides. Lights far from the view, or whose reach covers little of it, still get small maps.
pub const FACE_OVERSAMPLE: f32 = 64.0;

/// A cube-face size: the raw resolution rounded up to a power of two, at least [`MIN_FACE`] and at
/// most `cap`.
pub fn face_resolution(raw: f32, cap: u32) -> u32 {
    let wanted = (raw.ceil().max(0.0) as u32).max(MIN_FACE).next_power_of_two();
    wanted.min(cap.max(MIN_FACE))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view() -> GridView {
        GridView { position: Vec3::ZERO, forward: Vec3::NEG_Z, fov_y: 60f32.to_radians(), aspect: 16.0 / 9.0, near: 0.1, far: 100.0 }
    }

    #[test]
    fn the_grid_has_one_cluster_per_tile_and_slice() {
        let grid = ClusterGrid::new(&view(), (1920.0, 1080.0), &[], false);
        assert_eq!(grid.clusters.len(), (TILES.0 * TILES.1 * SLICES) as usize);
        assert!((grid.pixels - 1920.0 * 1080.0 / 144.0).abs() < 1e-3);
    }

    #[test]
    fn a_light_far_from_the_geometry_asks_for_more_texels() {
        // A wall in front of the camera. Close to it, a light covers the wall with a large solid
        // angle, so few texels per screen sample suffice; far away the wall covers a small angle,
        // and its shadow needs more texels (Equation 1).
        let wall = [[0.0, 0.0, -20.0, 3.0]];
        let grid = ClusterGrid::new(&view(), (1920.0, 1080.0), &wall, false);
        let close = light_resolution(&grid, Vec3::new(0.0, 0.0, -17.0), 80.0);
        let far = light_resolution(&grid, Vec3::new(0.0, 0.0, -60.0), 80.0);
        assert!(far > close && close > 0.0, "close {close} far {far}");
    }

    #[test]
    fn empty_clusters_ask_for_nothing() {
        let grid = ClusterGrid::new(&view(), (1920.0, 1080.0), &[], false);
        assert_eq!(light_resolution(&grid, Vec3::new(0.0, 0.0, -5.0), 50.0), 0.0);
    }

    #[test]
    fn a_light_out_of_reach_asks_for_nothing() {
        let grid = ClusterGrid::new(&view(), (1920.0, 1080.0), &[], true);
        assert_eq!(light_resolution(&grid, Vec3::new(0.0, 0.0, 500.0), 5.0), 0.0);
    }

    #[test]
    fn faces_are_powers_of_two_within_the_bounds() {
        assert_eq!(face_resolution(0.0, 4096), MIN_FACE);
        assert_eq!(face_resolution(100.0, 4096), MIN_FACE);
        assert_eq!(face_resolution(300.0, 4096), 512);
        assert_eq!(face_resolution(512.0, 4096), 512);
        assert_eq!(face_resolution(9000.0, 4096), 4096);
        assert_eq!(face_resolution(900.0, 512), 512);
    }
}
