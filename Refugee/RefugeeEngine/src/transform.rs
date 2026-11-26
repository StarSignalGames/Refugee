//! 3D transform math shared by rendering and mouse picking.
//!
//! # Coordinate system
//! UI space is in pixels: `x` to the right, `y` down, and `z` toward the viewer. The screen is
//! the plane `z = 0`, so a flat, unrotated UI is pixel-exact.
//!
//! # Camera
//! A [`Camera`] sits on the viewer axis at `(center.x, center.y, distance)` looking along
//! `-z`. A point at depth `z` projects to
//! `screen = center + (p - center) / w` with `w = 1 - z / distance`.
//! Points on the screen plane (`z = 0`) have `w = 1` and are unchanged; points closer to the
//! viewer appear larger. `distance = INFINITY` gives an orthographic camera (`w = 1`).

use glam::{Mat3, Mat4, Vec3, Vec4};

/// Pinhole camera used to project UI space onto the screen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Vanishing point in screen pixels (normally the window center).
    pub center: (f32, f32),
    /// Distance from the camera to the screen plane, in pixels. `f32::INFINITY` = orthographic.
    pub distance: f32,
}

impl Camera {
    /// No perspective: depth has no effect on size.
    pub const ORTHOGRAPHIC: Camera = Camera { center: (0.0, 0.0), distance: f32::INFINITY };

    pub const fn new(center: (f32, f32), distance: f32) -> Self {
        Self { center, distance }
    }

    fn is_orthographic(&self) -> bool {
        !self.distance.is_finite()
    }

    /// Camera position in UI space.
    fn eye(&self) -> Vec3 {
        Vec3::new(self.center.0, self.center.1, self.distance)
    }

    /// Projects a UI-space point to homogeneous screen coordinates `[X, Y, W]`, where the
    /// screen position in pixels is `(X / W, Y / W)`. `W <= 0` means the point is at or
    /// behind the camera. Keeping `W` lets the GPU interpolate textures perspective-correctly.
    pub fn project(&self, p: Vec3) -> [f32; 3] {
        if self.is_orthographic() || p.z == 0.0 {
            return [p.x, p.y, 1.0];
        }
        let w = 1.0 - p.z / self.distance;
        [(p.x - self.center.0) + self.center.0 * w, (p.y - self.center.1) + self.center.1 * w, w]
    }

    /// Whether the plane of a control with transform `world` faces the camera (its front is
    /// visible rather than its back).
    pub fn is_front_facing(&self, world: &Mat4) -> bool {
        let u = world.x_axis.truncate();
        let v = world.y_axis.truncate();
        let normal = u.cross(v);
        let to_camera = if self.is_orthographic() {
            Vec3::Z
        } else {
            self.eye() - world.w_axis.truncate()
        };
        normal.dot(to_camera) > 0.0
    }

    /// Where the screen point `screen` lands on a control's own plane: casts a ray from the
    /// camera through the point and intersects it with the plane of the control (`world`
    /// maps control-local `(x, y, 0)` to UI space). Returns control-local `(x, y)`, or `None`
    /// if the plane is edge-on or lies behind the camera.
    pub fn screen_to_local(&self, world: &Mat4, screen: (f32, f32)) -> Option<(f32, f32)> {
        // Fast and exact path for the common case: only translated, never rotated.
        if world.x_axis == Vec4::X
            && world.y_axis == Vec4::Y
            && world.z_axis == Vec4::Z
            && world.w_axis.z == 0.0
        {
            return Some((screen.0 - world.w_axis.x, screen.1 - world.w_axis.y));
        }

        let origin = world.w_axis.truncate();
        let u = world.x_axis.truncate();
        let v = world.y_axis.truncate();
        let point = Vec3::new(screen.0, screen.1, 0.0);
        let (ray_origin, dir) = if self.is_orthographic() {
            (point, Vec3::NEG_Z)
        } else {
            let eye = self.eye();
            (eye, point - eye)
        };

        // Solve  ray_origin + t*dir = origin + x*u + y*v  for (t, x, y).
        let a = Mat3::from_cols(dir, -u, -v);
        let scale = dir.length() * u.length() * v.length();
        if scale == 0.0 || a.determinant().abs() < 1e-6 * scale {
            return None; // edge-on (or degenerate)
        }
        let s = a.inverse() * (origin - ray_origin);
        if !self.is_orthographic() && s.x <= 0.0 {
            return None; // plane is behind the camera
        }
        Some((s.y, s.z))
    }
}

/// Rotation about the x axis. Positive `angle` tilts the top edge away from the viewer.
pub(crate) fn rotation_x(angle: f32) -> Mat4 {
    let (s, c) = angle.sin_cos();
    Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, c, s, 0.0),
        Vec4::new(0.0, -s, c, 0.0),
        Vec4::W,
    )
}

/// Rotation about the y axis. Positive `angle` turns the right edge away from the viewer.
pub(crate) fn rotation_y(angle: f32) -> Mat4 {
    let (s, c) = angle.sin_cos();
    Mat4::from_cols(
        Vec4::new(c, 0.0, -s, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(s, 0.0, c, 0.0),
        Vec4::W,
    )
}

/// Rotation about the z axis (in the screen plane). Positive `angle` is clockwise on screen.
pub(crate) fn rotation_z(angle: f32) -> Mat4 {
    let (s, c) = angle.sin_cos();
    Mat4::from_cols(
        Vec4::new(c, s, 0.0, 0.0),
        Vec4::new(-s, c, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::W,
    )
}

/// Combined rotation: roll first, then pitch, then yaw (`yaw * pitch * roll`), the usual
/// order for an object that turns, tilts and spins about its own axes.
pub(crate) fn rotation(pitch: f32, yaw: f32, roll: f32) -> Mat4 {
    rotation_y(yaw) * rotation_x(pitch) * rotation_z(roll)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_3};

    fn near(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    fn cam() -> Camera {
        Camera::new((640.0, 360.0), 1000.0)
    }

    #[test]
    fn rotation_direction_conventions() {
        // yaw: right edge moves away from the viewer (negative z)
        let p = rotation_y(FRAC_PI_2).transform_point3(Vec3::new(1.0, 0.0, 0.0));
        assert!(near(p.x, 0.0, 1e-6) && near(p.z, -1.0, 1e-6), "{p:?}");
        // pitch: top edge (negative y) moves away
        let p = rotation_x(FRAC_PI_2).transform_point3(Vec3::new(0.0, -1.0, 0.0));
        assert!(near(p.y, 0.0, 1e-6) && near(p.z, -1.0, 1e-6), "{p:?}");
        // roll: right edge swings down (clockwise on screen, y is down)
        let p = rotation_z(FRAC_PI_2).transform_point3(Vec3::new(1.0, 0.0, 0.0));
        assert!(near(p.x, 0.0, 1e-6) && near(p.y, 1.0, 1e-6), "{p:?}");
    }

    #[test]
    fn flat_points_project_unchanged() {
        let [x, y, w] = cam().project(Vec3::new(123.5, 45.25, 0.0));
        assert_eq!((x, y, w), (123.5, 45.25, 1.0));
    }

    #[test]
    fn closer_points_appear_larger_and_farther_smaller() {
        let c = cam();
        let screen = |p: Vec3| {
            let [x, y, w] = c.project(p);
            (x / w, y / w)
        };
        // 100 px right of the vanishing point, at different depths.
        let near_pt = screen(Vec3::new(740.0, 360.0, 500.0)); // halfway to the camera: 2x
        let far_pt = screen(Vec3::new(740.0, 360.0, -1000.0)); // twice as far: 0.5x
        assert!(near(near_pt.0, 640.0 + 200.0, 1e-3), "{near_pt:?}");
        assert!(near(far_pt.0, 640.0 + 50.0, 1e-3), "{far_pt:?}");
        // The vanishing point itself never moves.
        assert!(near(screen(Vec3::new(640.0, 360.0, 300.0)).0, 640.0, 1e-3));
    }

    #[test]
    fn orthographic_ignores_depth() {
        let [x, y, w] = Camera::ORTHOGRAPHIC.project(Vec3::new(10.0, 20.0, 999.0));
        assert_eq!((x, y, w), (10.0, 20.0, 1.0));
    }

    #[test]
    fn screen_to_local_inverts_projection_for_rotated_planes() {
        // For many rotations/translations: project a local point to the screen, then cast a
        // ray back onto the plane; we must recover the same local point.
        let c = cam();
        let size = (300.0, 200.0);
        let pivot = Vec3::new(size.0 * 0.5, size.1 * 0.5, 0.0);
        let angles = [-1.2f32, -0.7, -0.2, 0.0, 0.35, 0.9, 1.3];
        for &pitch in &angles {
            for &yaw in &angles {
                for &roll in &[-0.8f32, 0.0, 0.6] {
                    let world = Mat4::from_translation(Vec3::new(500.0, 250.0, 0.0))
                        * Mat4::from_translation(pivot)
                        * rotation(pitch, yaw, roll)
                        * Mat4::from_translation(-pivot);
                    for &(lx, ly) in &[(0.0, 0.0), (300.0, 0.0), (150.0, 100.0), (37.0, 181.0)] {
                        let p = world.transform_point3(Vec3::new(lx, ly, 0.0));
                        let [x, y, w] = c.project(p);
                        if w <= 0.05 {
                            continue;
                        }
                        let got = c.screen_to_local(&world, (x / w, y / w));
                        let (gx, gy) = got.expect("hit");
                        assert!(
                            near(gx, lx, 0.05) && near(gy, ly, 0.05),
                            "pitch {pitch} yaw {yaw} roll {roll}: wanted ({lx},{ly}) got ({gx},{gy})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn translation_only_is_exact() {
        let world = Mat4::from_translation(Vec3::new(100.0, 100.0, 0.0));
        assert_eq!(cam().screen_to_local(&world, (110.0, 120.0)), Some((10.0, 20.0)));
    }

    #[test]
    fn edge_on_plane_has_no_hit() {
        let world = rotation_y(FRAC_PI_2) * Mat4::from_translation(Vec3::ZERO);
        assert_eq!(cam().screen_to_local(&world, (640.0, 360.0)), None);
    }

    #[test]
    fn facing() {
        let c = cam();
        assert!(c.is_front_facing(&Mat4::IDENTITY));
        assert!(c.is_front_facing(&rotation_y(FRAC_PI_3)));
        assert!(!c.is_front_facing(&rotation_y(std::f32::consts::PI)));
        assert!(!c.is_front_facing(&rotation_x(2.5)));
    }
}
