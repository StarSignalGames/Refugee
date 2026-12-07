//! The player's limbs reacting to the scenery: feet that stand on the ground that is really under them (a step, an edge) with
//! the pelvis settling over the lower one, and hands that reach out to a wall he is up against.
//!
//! The animation is authored for flat ground and an open room; this solves the legs and arms over it (the two-bone solver is
//! the engine's, `SkeletalMeshComponent::add_ik_chain`). It only ever nudges: a foot in the air, or a hand swinging, is left
//! to the animation.

use nano_engine::glam::{Mat4, Vec3};
use nano_engine::scene::skeletal::IkGoal;
use nano_engine::scene::{NodeId, SceneGraph};

use super::collision::HALF_WIDTH;
use super::level::Solid;
use super::player::{Player, State};

/// Half the width of a foot, for finding the ground under it.
const FOOT_HALF: f32 = 0.07;
/// A foot this high above the floor in the animation (its ankle, metres) is planted; it lets go over the next 0.25 m.
const PLANTED: f32 = 0.12;
const LIFTED: f32 = 0.25;
/// The most a foot is moved, and how much of the lower foot's drop the pelvis takes.
const MAX_REACH: f32 = 0.45;
const PELVIS_SHARE: f32 = 0.5;
/// A wall within this of his front gets a hand; fully at this.
const WALL_FAR: f32 = 0.45;
const WALL_NEAR: f32 = 0.15;

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Eases `value` toward `target`: `rate` per second, whatever the frame time.
fn ease(value: f32, target: f32, rate: f32, dt: f32) -> f32 {
    value + (target - value) * (1.0 - (-rate * dt).exp())
}

pub struct LimbIk {
    legs: [usize; 2],
    arms: [usize; 2],
    foot: [f32; 2],
    hand: [f32; 2],
    drop: f32,
}

impl LimbIk {
    /// The four limbs of the player's skeleton, or `None` if it has not got them.
    pub fn new(scene: &mut SceneGraph, skeleton: NodeId) -> Option<Self> {
        let skel = scene.get_mut(skeleton)?.skeletal_mut()?;
        Some(Self {
            legs: [skel.add_ik_chain("thigh.L", "shin.L", "foot.L")?, skel.add_ik_chain("thigh.R", "shin.R", "foot.R")?],
            arms: [skel.add_ik_chain("upperarm.L", "forearm.L", "hand.L")?, skel.add_ik_chain("upperarm.R", "forearm.R", "hand.R")?],
            foot: [0.0; 2],
            hand: [0.0; 2],
            drop: 0.0,
        })
    }

    /// The top of the ground under a foot at `x`, between 1 m below `feet_y` and a step above it.
    fn ground(solids: &[Solid], x: f32, feet_y: f32) -> Option<f32> {
        solids
            .iter()
            .filter(|s| s.rect.min.x < x + FOOT_HALF && s.rect.max.x > x - FOOT_HALF)
            .map(|s| s.rect.max.y)
            .filter(|&top| top <= feet_y + 0.6 && top >= feet_y - 1.0)
            .reduce(f32::max)
    }

    /// The face of the nearest wall in front of him that reaches his chest: how far from his front, and its x.
    fn wall(solids: &[Solid], player: &Player, feet_y: f32) -> Option<(f32, f32)> {
        let dir = player.facing;
        let front = player.position.x + dir * HALF_WIDTH;
        solids
            .iter()
            .filter(|s| s.rect.min.y < feet_y + 0.9 && s.rect.max.y > feet_y + 1.3)
            .map(|s| if dir > 0.0 { s.rect.min.x } else { s.rect.max.x })
            .map(|face| ((face - front) * dir, face))
            .filter(|(gap, _)| *gap >= -0.05 && *gap <= WALL_FAR)
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// Aims the limbs for this frame. `feet_y` is the height he is drawn at (the floor of the animation).
    pub fn update(&mut self, scene: &mut SceneGraph, skeleton: NodeId, to_world: Mat4, solids: &[Solid], player: &Player, feet_y: f32, dt: f32) {
        let to_skeleton = to_world.inverse();
        let Some(skel) = scene.get_mut(skeleton).and_then(|n| n.skeletal_mut()) else { return };

        let on_feet = matches!(player.state, State::Ground | State::Skid | State::Stumble | State::Trip);
        let still_standing = matches!(player.state, State::Ground | State::Skid);

        // Feet: onto the ground that is there.
        for (side, name) in ["foot.L", "foot.R"].into_iter().enumerate() {
            let mut wanted = 0.0;
            if on_feet && let Some(anim) = skel.animated_position(name) {
                let at = to_world.transform_point3(anim);
                let height = at.y - feet_y;
                let hold = 1.0 - smooth((height - PLANTED) / (LIFTED - PLANTED));
                if let Some(ground) = Self::ground(solids, at.x, player.position.y) {
                    wanted = (ground - feet_y).clamp(-MAX_REACH, MAX_REACH) * hold;
                }
            }
            self.foot[side] = ease(self.foot[side], wanted, 22.0, dt);
        }
        let lower = self.foot[0].min(self.foot[1]).min(0.0);
        self.drop = ease(self.drop, lower * PELVIS_SHARE, 14.0, dt);
        skel.set_body_offset(to_skeleton.transform_vector3(Vec3::Y * self.drop));
        for side in 0..2 {
            let goal = (self.foot[side].abs() > 1e-3).then(|| IkGoal::Offset(to_skeleton.transform_vector3(Vec3::Y * self.foot[side])));
            skel.set_ik_goal(self.legs[side], goal);
        }

        // Hands: onto a wall he is against.
        let wall = if still_standing { Self::wall(solids, player, feet_y) } else { None };
        for (side, name) in ["hand.L", "hand.R"].into_iter().enumerate() {
            let wanted = wall.map_or(0.0, |(gap, _)| smooth((WALL_FAR - gap) / (WALL_FAR - WALL_NEAR)));
            self.hand[side] = ease(self.hand[side], wanted, if wanted > self.hand[side] { 9.0 } else { 6.0 }, dt);
            let goal = match (wall, skel.animated_position(name)) {
                (Some((_, face)), Some(anim)) if self.hand[side] > 0.01 => {
                    let at = to_world.transform_point3(anim);
                    let target = Vec3::new(face - player.facing * 0.04, at.y.clamp(feet_y + 0.85, feet_y + 1.45), at.z);
                    Some(IkGoal::Position(to_skeleton.transform_point3(target), self.hand[side]))
                }
                _ => None,
            };
            skel.set_ik_goal(self.arms[side], goal);
        }
    }
}
