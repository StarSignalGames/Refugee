//! The side-on camera: a horizontal dead zone with look-ahead, vertical platformer snapping, and camera zones.

use nano_engine::glam::{Vec2, Vec3};

use super::level::CameraZone;
use super::player::{Player, State};

const DISTANCE: f32 = 16.0;
const OFFSET_Y: f32 = 1.5;
const FOV: f32 = 35.0;
/// Half the horizontal dead zone (1.5 m wide).
const DEAD_X: f32 = 0.75;
/// Half the vertical dead zone (2 m).
const DEAD_Y: f32 = 1.0;
const LOOK_AHEAD: f32 = 2.5;
/// The look-ahead eases over this long.
const LOOK_EASE: f32 = 0.6;
/// Falling further than this, the camera tracks him directly.
const LONG_FALL: f32 = 3.0;

#[derive(Debug, Clone, Copy)]
pub struct CameraRig {
    /// The point followed (before look-ahead and offset).
    anchor: Vec2,
    look: f32,
    /// The height the vertical position is easing towards.
    target_y: f32,
    /// The highest point of the fall under way.
    fall_from: f32,
    pub distance: f32,
    pub offset_y: f32,
    /// Vertical field of view, degrees.
    pub fov: f32,
    /// Degrees, positive turning the view to the right.
    pub yaw: f32,
    blend: f32,
}

/// Where the camera is and what it looks along (engine coordinates).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    pub eye: Vec3,
    pub forward: Vec3,
    pub fov_y: f32,
}

fn ease(value: f32, target: f32, time: f32, dt: f32) -> f32 {
    if time <= 0.0 {
        return target;
    }
    // About 95% of the way after `time` seconds.
    value + (target - value) * (1.0 - (-3.0 * dt / time).exp())
}

impl CameraRig {
    pub fn new(player: &Player) -> Self {
        Self {
            anchor: player.position,
            look: player.facing * LOOK_AHEAD,
            target_y: player.position.y,
            fall_from: player.position.y,
            distance: DISTANCE,
            offset_y: OFFSET_Y,
            fov: FOV,
            yaw: 0.0,
            blend: 1.0,
        }
    }

    pub fn update(&mut self, player: &Player, zones: &[CameraZone], dt: f32) {
        let p = player.position;
        self.anchor.x = self.anchor.x.clamp(p.x - DEAD_X, p.x + DEAD_X);
        if !matches!(player.state, State::Skid | State::Dead) {
            self.look = ease(self.look, player.facing * LOOK_AHEAD, LOOK_EASE, dt);
        }

        let airborne = matches!(player.state, State::Jump(_) | State::Fall);
        if airborne {
            self.fall_from = self.fall_from.max(p.y);
        } else {
            self.fall_from = p.y;
        }
        let long_fall = airborne && self.fall_from - p.y > LONG_FALL;
        if long_fall {
            self.target_y = p.y;
            self.anchor.y = p.y;
        } else {
            // Snap on the ground (a landing, a step); in the air only once he leaves the dead zone.
            if matches!(player.state, State::Ground | State::Crawl | State::Stumble | State::Trip) {
                self.target_y = p.y;
            } else if (p.y - self.target_y).abs() > DEAD_Y {
                self.target_y = p.y - DEAD_Y * (p.y - self.target_y).signum();
            }
            self.anchor.y = ease(self.anchor.y, self.target_y, 0.45, dt);
        }

        let middle = p + Vec2::new(0.0, 0.5);
        let zone = zones.iter().find(|z| {
            middle.x >= z.rect.min.x && middle.x <= z.rect.max.x && middle.y >= z.rect.min.y && middle.y <= z.rect.max.y
        });
        let (distance, offset, fov, yaw) = match zone {
            Some(z) => {
                self.blend = z.blend;
                (z.distance, z.offset_y, z.fov, z.yaw)
            }
            None => (DISTANCE, OFFSET_Y, FOV, 0.0),
        };
        self.distance = ease(self.distance, distance, self.blend, dt);
        self.offset_y = ease(self.offset_y, offset, self.blend, dt);
        self.fov = ease(self.fov, fov, self.blend, dt);
        self.yaw = ease(self.yaw, yaw, self.blend, dt);
    }

    /// The point the camera is centred on.
    pub fn focus(&self) -> Vec2 {
        Vec2::new(self.anchor.x + self.look, self.anchor.y + self.offset_y)
    }

    pub fn view(&self) -> View {
        let focus = self.focus();
        let yaw = self.yaw.to_radians();
        // The gameplay plane is z = 0; the camera looks into -z.
        let forward = Vec3::new(yaw.sin(), 0.0, -yaw.cos());
        let eye = Vec3::new(focus.x, focus.y, 0.0) - forward * self.distance;
        View { eye, forward, fov_y: self.fov.to_radians() }
    }
}
