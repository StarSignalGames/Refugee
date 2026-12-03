//! [`TDRotation`]: the 3D transform of a control.

use glam::{Mat4, Vec3};

use crate::transform;

/// Rotation (and the rest of the 3D transform) of a control. The transform applies to the
/// control **and all of its children**, which inherit it and add their own on top.
///
/// Axes: `x` right, `y` down, `z` toward the viewer; the screen is `z = 0`. Angles are in
/// radians (see [`TDRotation::from_degrees`]):
///
/// * **pitch** tilts about the horizontal axis; positive moves the top edge away from you.
/// * **yaw** turns about the vertical axis; positive moves the right edge away from you.
/// * **roll** spins in the screen plane; positive is clockwise.
///
/// They combine as roll, then pitch, then yaw (`yaw * pitch * roll`), all about the
/// [`pivot`](Self::pivot). Perspective comes from the camera of the [`GameUI`](crate::GameUI).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TDRotation {
    pub pitch: f32,
    pub yaw: f32,
    pub roll: f32,
    /// Point everything rotates and scales about, as a fraction of the control's size:
    /// `(0.5, 0.5)` is the center (default), `(0.0, 0.0)` the top-left corner.
    pub pivot: (f32, f32),
    /// Scale about the pivot (applied before the rotation).
    pub scale: (f32, f32),
    /// Offset toward the viewer in pixels (negative = away), applied after the rotation.
    /// Only visible with perspective.
    pub depth: f32,
    /// When set, the control and all of its children are hidden (and cannot be hovered or
    /// clicked) while the back of the control faces the viewer.
    pub cull_back_face: bool,
}

impl TDRotation {
    /// No rotation, scale 1, pivot at the center.
    pub const IDENTITY: TDRotation = TDRotation {
        pitch: 0.0,
        yaw: 0.0,
        roll: 0.0,
        pivot: (0.5, 0.5),
        scale: (1.0, 1.0),
        depth: 0.0,
        cull_back_face: false,
    };

    /// Rotation in radians.
    pub fn new(pitch: f32, yaw: f32, roll: f32) -> Self {
        Self { pitch, yaw, roll, ..Self::IDENTITY }
    }

    /// Rotation in degrees.
    pub fn from_degrees(pitch: f32, yaw: f32, roll: f32) -> Self {
        Self::new(pitch.to_radians(), yaw.to_radians(), roll.to_radians())
    }

    pub fn with_pivot(mut self, x: f32, y: f32) -> Self {
        self.pivot = (x, y);
        self
    }

    pub fn with_scale(mut self, x: f32, y: f32) -> Self {
        self.scale = (x, y);
        self
    }

    pub fn with_depth(mut self, depth: f32) -> Self {
        self.depth = depth;
        self
    }

    pub fn with_cull_back_face(mut self, cull: bool) -> Self {
        self.cull_back_face = cull;
        self
    }

    /// Whether this leaves the control untransformed.
    pub fn is_identity(&self) -> bool {
        self.pitch == 0.0
            && self.yaw == 0.0
            && self.roll == 0.0
            && self.scale == (1.0, 1.0)
            && self.depth == 0.0
    }

    /// The transform in the control's own space (origin at its top-left corner) for a
    /// control of the given `size`: `pivot * depth * rotation * scale * pivot⁻¹`.
    pub fn matrix(&self, size: (f32, f32)) -> Mat4 {
        if self.is_identity() {
            return Mat4::IDENTITY;
        }
        let pivot = Vec3::new(size.0 * self.pivot.0, size.1 * self.pivot.1, 0.0);
        Mat4::from_translation(pivot + Vec3::new(0.0, 0.0, self.depth))
            * transform::rotation(self.pitch, self.yaw, self.roll)
            * Mat4::from_scale(Vec3::new(self.scale.0, self.scale.1, 1.0))
            * Mat4::from_translation(-pivot)
    }
}

impl Default for TDRotation {
    fn default() -> Self {
        Self::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_exactly_identity() {
        assert_eq!(TDRotation::IDENTITY.matrix((100.0, 50.0)), Mat4::IDENTITY);
    }

    #[test]
    fn pivot_stays_fixed() {
        let r = TDRotation::from_degrees(30.0, 50.0, 20.0).with_scale(1.5, 0.7);
        let size = (200.0, 100.0);
        let pivot = Vec3::new(100.0, 50.0, 0.0);
        let p = r.matrix(size).transform_point3(pivot);
        assert!((p - pivot).length() < 1e-3, "{p:?}");

        let corner_pivot = r.with_pivot(0.0, 0.0);
        let p = corner_pivot.matrix(size).transform_point3(Vec3::ZERO);
        assert!(p.length() < 1e-4, "{p:?}");
    }

    #[test]
    fn scale_and_depth_apply() {
        let r = TDRotation::IDENTITY.with_scale(2.0, 3.0).with_depth(40.0);
        // Pivot at (100, 50); a point 10 right / 10 down of it ends up 20 / 30 away, 40 closer.
        let p = r.matrix((200.0, 100.0)).transform_point3(Vec3::new(110.0, 60.0, 0.0));
        assert!((p - Vec3::new(120.0, 80.0, 40.0)).length() < 1e-4, "{p:?}");
    }
}
