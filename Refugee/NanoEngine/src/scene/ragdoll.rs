//! Ragdoll physics for a skinned character: when a character goes limp, [`Ragdoll`] takes over its body.
//!
//! The simulation is Rapier's (`rapier3d`): the body is a set of capsule rigid bodies (trunk, head, upper and lower arms
//! and legs, feet) held in the side-scroller's plane (they move in x and y and turn about z), joined by hinge joints with
//! the limits a body has (a knee bends only one way, an elbow the other), falling onto the level's boxes. Each frame
//! [`Ragdoll::apply`] turns the bodies back into bone rotations: every driven bone is swung (the shortest way) to point at
//! its next joint, and the rest of the skeleton (the fingers, the spine's bend, the face) follows from the playing
//! animation. So a rig only needs bones named as a humanoid ([`Ragdoll::humanoid`]), and any character that has them can go
//! limp: start it from the pose he is in and with the speed he has, step it, apply it, and blend it back into an animation
//! (see `SkeletalMeshComponent::set_pose_override`).
//!
//! Rapier uses its own `glam` version, so the numbers cross over as arrays.

use glam::{Mat4, Quat, Vec2, Vec3};
use rapier3d::prelude::{
    ColliderBuilder, Group, InteractionGroups, InteractionTestMode, PhysicsWorld, RevoluteJointBuilder, RigidBodyBuilder, RigidBodyHandle, Vector,
};

use super::skeletal::{BonePose, Skeleton, global_matrices};

/// Rapier steps per frame (smaller steps keep the joints tight).
const SUBSTEPS: usize = 3;
const FRICTION: f32 = 0.8;
const BOUNCE: f32 = 0.05;
/// Half the depth of a level box, metres (the boxes are given in x and y only).
const BOX_DEPTH: f32 = 3.0;
/// Mass per cubic metre of a limb.
const DENSITY: f32 = 600.0;

fn rv(v: Vec3) -> Vector {
    Vector::new(v.x, v.y, v.z)
}

fn gv(v: Vector) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// A box the ragdoll cannot go into (the level's solids): `one_way` ones only hold things up from above, so only their top
/// (a thin slab) is solid here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collider {
    pub min: Vec2,
    pub max: Vec2,
    pub one_way: bool,
}

/// Where a point sits on the skeleton: a bone's head, or a place in a bone's own space (+Y along the bone).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Source {
    Head(usize),
    Tail(usize, Vec3),
}

impl Source {
    fn bone(self) -> usize {
        match self {
            Source::Head(b) | Source::Tail(b, _) => b,
        }
    }
}

/// A place on the body that the skeleton is posed to: it rides on one of the rigid bodies.
#[derive(Debug, Clone)]
struct Point {
    source: Source,
    body: usize,
    /// Its place in the body's own space.
    local: Vec3,
}

type TwistPair = (usize, usize, Vec<usize>, Vec<usize>);

/// A bone turned to point at a point, and (for the trunk) turned about that line to match a pair of points.
#[derive(Debug, Clone)]
struct Drive {
    bone: usize,
    to: usize,
    /// The bones from `bone` (exclusive) down to the bone `to` sits on (inclusive).
    path: Vec<usize>,
    twist: Option<TwistPair>,
}

struct Body {
    handle: RigidBodyHandle,
}

pub struct Ragdoll {
    world: PhysicsWorld,
    bodies: Vec<Body>,
    points: Vec<Point>,
    /// Where every point is now, in the world.
    pos: Vec<Vec3>,
    drives: Vec<Drive>,
    /// The points that give the body's frame: pelvis, chest, the left and right shoulder.
    frame: [usize; 4],
    /// Which way round the trunk's frame points forward (+1 or -1).
    front: f32,
    root: usize,
    pelvis_bone: usize,
    pelvis: usize,
    to_world: Mat4,
    time: f32,
}

fn ancestors_to(skeleton: &Skeleton, from: usize, to: usize) -> Option<Vec<usize>> {
    let mut path = Vec::new();
    let mut at = to;
    while at != from {
        path.push(at);
        at = skeleton.bones[at].parent?;
    }
    path.reverse();
    Some(path)
}

/// The place `source` has when a bone at global `rot`, `t` is posed and its descendants are as in `poses`.
fn place(poses: &[BonePose], source: Source, path: &[usize], mut rot: Quat, mut t: Vec3) -> Vec3 {
    for &b in path {
        t += rot * poses[b].translation;
        rot *= poses[b].rotation;
    }
    match source {
        Source::Head(_) => t,
        Source::Tail(_, offset) => t + rot * offset,
    }
}

fn arc(from: Vec3, to: Vec3) -> Quat {
    match (from.try_normalize(), to.try_normalize()) {
        (Some(a), Some(b)) => Quat::from_rotation_arc(a, b),
        _ => Quat::IDENTITY,
    }
}

fn wrap(angle: f32, around: f32) -> f32 {
    let two_pi = std::f32::consts::TAU;
    around + (angle - around + std::f32::consts::PI).rem_euclid(two_pi) - std::f32::consts::PI
}

/// How far a joint may turn, as the angle of the child's axis from the parent's reference axis (counterclockwise in the
/// plane, radians); the facing direction decides which way is forward.
#[derive(Clone, Copy)]
enum Range {
    /// From `lo` to `hi` degrees, forward being positive.
    Forward(f32, f32),
    /// Within this many degrees either side of where it starts.
    Around(f32),
}

struct JointSpec {
    parent: usize,
    child: usize,
    /// The joint's place (a point, by index).
    at: usize,
    /// The parent's axis the child is measured from, turned about when `reverse` (a trunk's "down" for a leg).
    reverse: bool,
    range: Range,
}

impl Ragdoll {
    /// A humanoid ragdoll (bones named as the player's: `pelvis`, `chest`, `neck`, `head`, `upperarm.L`, `forearm.L`,
    /// `hand.L`, `thigh.L`, `shin.L`, `foot.L`, `toe.L` and the right-hand `.R`), started in `pose` (the skeleton posed now).
    ///
    /// - `to_world`: from the skeleton's space to the world's.
    /// - `forward`: which way he faces in the skeleton's space (the knees bend that way).
    /// - `upper`, `lower`: the speed (world, metres per second) of the trunk, head and arms, and of the legs. A foot that
    ///   caught on something has a lower speed than the body going on over it.
    /// - `spin`: how fast the body pitches forward as it goes, radians per second (a tripped body tips over its feet).
    /// - `colliders`: the level's boxes he can land on (those near him).
    pub fn humanoid(skeleton: &Skeleton, pose: &[BonePose], to_world: Mat4, forward: Vec3, upper: Vec3, lower: Vec3, spin: f32, colliders: &[Collider]) -> Option<Self> {
        let find = |name: &str| skeleton.bones.iter().position(|b| b.name == name);
        let mut globals = Vec::new();
        global_matrices(skeleton, pose, &mut globals);

        // the points, with where each starts in the world
        let mut sources: Vec<Source> = Vec::new();
        let mut start: Vec<Vec3> = Vec::new();
        let mut add = |source: Source| -> usize {
            let local = match source {
                Source::Head(b) => globals[b].w_axis.truncate(),
                Source::Tail(b, o) => globals[b].transform_point3(o),
            };
            sources.push(source);
            start.push(to_world.transform_point3(local));
            sources.len() - 1
        };
        let pelvis_bone = find("pelvis")?;
        let pelvis = add(Source::Head(pelvis_bone));
        let chest = add(Source::Head(find("chest")?));
        let neck = add(Source::Head(find("neck")?));
        let head = add(Source::Head(find("head")?));
        let top = add(Source::Tail(find("head")?, Vec3::new(0.0, 0.2, 0.0)));
        let mut side = |s: &str| -> Option<[usize; 8]> {
            Some([
                add(Source::Head(find(&format!("upperarm.{s}"))?)),
                add(Source::Head(find(&format!("forearm.{s}"))?)),
                add(Source::Head(find(&format!("hand.{s}"))?)),
                add(Source::Tail(find(&format!("hand.{s}"))?, Vec3::new(0.0, 0.1, 0.0))),
                add(Source::Head(find(&format!("thigh.{s}"))?)),
                add(Source::Head(find(&format!("shin.{s}"))?)),
                add(Source::Head(find(&format!("foot.{s}"))?)),
                add(Source::Head(find(&format!("toe.{s}"))?)),
            ])
        };
        let l = side("L")?;
        let r = side("R")?;
        let [sh_l, el_l, wr_l, tip_l, hip_l, kn_l, an_l, ball_l] = l;
        let [sh_r, el_r, wr_r, tip_r, hip_r, kn_r, an_r, ball_r] = r;

        // the rigid bodies: (origin point, capsule from point to point, radius, speed), and the points each carries
        let facing = to_world.transform_vector3(forward).x;
        let s = if facing < 0.0 { -1.0 } else { 1.0 };
        let mut world = PhysicsWorld::default();
        world.gravity = Vector::new(0.0, -9.81, 0.0);
        let plane = start[pelvis].z;
        let mut bodies: Vec<Body> = Vec::new();
        let mut origin: Vec<Vec3> = Vec::new();
        let mut axis: Vec<(Vec3, Vec3)> = Vec::new();
        let ragdoll_groups = InteractionGroups::new(Group::GROUP_1, Group::GROUP_2, InteractionTestMode::And);
        let mut make = |world: &mut PhysicsWorld, from: usize, to: usize, radius: f32, speed: Vec3| -> usize {
            let (a, b) = (start[from], start[to]);
            let handle = world.insert_body(
                RigidBodyBuilder::dynamic()
                    .translation(rv(a))
                    // held in the plane (locking turns about x and y as well makes the joints blow up)
                    .enabled_translations(true, true, false)
                    .linvel(rv(speed))
                    .angvel(Vector::new(0.0, 0.0, -s * spin))
                    .linear_damping(0.12)
                    .angular_damping(1.5)
                    .can_sleep(false),
            );
            let collider = ColliderBuilder::capsule_from_endpoints(Vector::ZERO, rv(b - a), radius)
                .density(DENSITY)
                .friction(FRICTION)
                .restitution(BOUNCE)
                .collision_groups(ragdoll_groups);
            world.insert_collider(collider, Some(handle));
            bodies.push(Body { handle });
            origin.push(a);
            axis.push((a, b));
            bodies.len() - 1
        };
        let trunk = make(&mut world, pelvis, chest, 0.14, upper);
        let head_body = make(&mut world, head, top, 0.1, upper);
        let mut limb_bodies = |world: &mut PhysicsWorld, sh, el, wr, tip, hip, kn, an, ball| -> [usize; 6] {
            [
                make(world, sh, el, 0.055, upper),
                make(world, el, tip, 0.045, upper),
                make(world, hip, kn, 0.08, lower),
                make(world, kn, an, 0.06, lower),
                make(world, an, ball, 0.05, lower),
                {
                    let _ = wr;
                    usize::MAX
                },
            ]
        };
        let [ua_l, fa_l, th_l, sn_l, ft_l, _] = limb_bodies(&mut world, sh_l, el_l, wr_l, tip_l, hip_l, kn_l, an_l, ball_l);
        let [ua_r, fa_r, th_r, sn_r, ft_r, _] = limb_bodies(&mut world, sh_r, el_r, wr_r, tip_r, hip_r, kn_r, an_r, ball_r);

        // which body carries each point
        let carrier = |index: usize| -> usize {
            match index {
                i if i == pelvis || i == chest || i == neck || i == sh_l || i == sh_r || i == hip_l || i == hip_r => trunk,
                i if i == head || i == top => head_body,
                i if i == el_l => ua_l,
                i if i == wr_l || i == tip_l => fa_l,
                i if i == kn_l => th_l,
                i if i == an_l => sn_l,
                i if i == ball_l => ft_l,
                i if i == el_r => ua_r,
                i if i == wr_r || i == tip_r => fa_r,
                i if i == kn_r => th_r,
                i if i == an_r => sn_r,
                _ => ft_r,
            }
        };
        let points: Vec<Point> = sources.iter().enumerate().map(|(i, &source)| Point { source, body: carrier(i), local: start[i] - origin[carrier(i)] }).collect();

        // the joints: hinges about z, limited to what a body does
        let direction = |body: usize| {
            let (a, b) = axis[body];
            (b.y - a.y).atan2(b.x - a.x)
        };
        let joints = [
            JointSpec { parent: trunk, child: th_l, at: hip_l, reverse: true, range: Range::Forward(-35.0, 125.0) },
            JointSpec { parent: trunk, child: th_r, at: hip_r, reverse: true, range: Range::Forward(-35.0, 125.0) },
            JointSpec { parent: th_l, child: sn_l, at: kn_l, reverse: false, range: Range::Forward(-150.0, 3.0) },
            JointSpec { parent: th_r, child: sn_r, at: kn_r, reverse: false, range: Range::Forward(-150.0, 3.0) },
            JointSpec { parent: sn_l, child: ft_l, at: an_l, reverse: false, range: Range::Around(40.0) },
            JointSpec { parent: sn_r, child: ft_r, at: an_r, reverse: false, range: Range::Around(40.0) },
            JointSpec { parent: trunk, child: ua_l, at: sh_l, reverse: true, range: Range::Forward(-70.0, 190.0) },
            JointSpec { parent: trunk, child: ua_r, at: sh_r, reverse: true, range: Range::Forward(-70.0, 190.0) },
            JointSpec { parent: ua_l, child: fa_l, at: el_l, reverse: false, range: Range::Forward(-3.0, 150.0) },
            JointSpec { parent: ua_r, child: fa_r, at: el_r, reverse: false, range: Range::Forward(-3.0, 150.0) },
            JointSpec { parent: trunk, child: head_body, at: neck, reverse: false, range: Range::Around(55.0) },
        ];
        for j in joints {
            let anchor = start[j.at];
            let reference = direction(j.parent) + if j.reverse { std::f32::consts::PI } else { 0.0 };
            let rel0 = direction(j.child) - reference;
            let (lo, hi) = match j.range {
                Range::Forward(lo, hi) => {
                    let (lo, hi) = (lo.to_radians(), hi.to_radians());
                    if s > 0.0 { (lo, hi) } else { (-hi, -lo) }
                }
                Range::Around(w) => {
                    let rel = wrap(rel0, 0.0);
                    (rel - w.to_radians(), rel + w.to_radians())
                }
            };
            // where the turn starts, taken the way round that sits inside the range
            let rel0 = wrap(rel0, 0.5 * (lo + hi));
            let joint = RevoluteJointBuilder::new(Vector::Z)
                .local_anchor1(rv(anchor - origin[j.parent]))
                .local_anchor2(rv(anchor - origin[j.child]))
                .limits([(lo - rel0).max(-3.0), (hi - rel0).min(3.0)])
                .contacts_enabled(false);
            world.insert_impulse_joint(bodies[j.parent].handle, bodies[j.child].handle, joint);
        }

        // the level
        let level = InteractionGroups::new(Group::GROUP_2, Group::GROUP_1, InteractionTestMode::And);
        for c in colliders {
            let (min, max) = if c.one_way { (Vec2::new(c.min.x, c.max.y - 0.1), c.max) } else { (c.min, c.max) };
            let (centre, half) = ((min + max) * 0.5, (max - min) * 0.5);
            let handle = world.insert_body(RigidBodyBuilder::fixed().translation(Vector::new(centre.x, centre.y, plane)));
            world.insert_collider(
                ColliderBuilder::cuboid(half.x.max(0.01), half.y.max(0.01), BOX_DEPTH).friction(FRICTION).restitution(BOUNCE).collision_groups(level),
                Some(handle),
            );
        }

        let drive = |bone_name: &str, to: usize, twist: Option<(usize, usize)>| -> Option<Drive> {
            let bone = find(bone_name)?;
            let path = ancestors_to(skeleton, bone, sources[to].bone())?;
            let twist = match twist {
                Some((a, b)) => Some((a, b, ancestors_to(skeleton, bone, sources[a].bone())?, ancestors_to(skeleton, bone, sources[b].bone())?)),
                None => None,
            };
            Some(Drive { bone, to, path, twist })
        };
        let mut drives = vec![
            drive("pelvis", chest, Some((hip_l, hip_r)))?,
            drive("chest", neck, Some((sh_l, sh_r)))?,
            drive("neck", head, None)?,
            drive("head", top, None)?,
        ];
        for (side_name, [_, el, wr, tip, _, kn, an, ball]) in [("L", l), ("R", r)] {
            drives.push(drive(&format!("upperarm.{side_name}"), el, None)?);
            drives.push(drive(&format!("forearm.{side_name}"), wr, None)?);
            drives.push(drive(&format!("hand.{side_name}"), tip, None)?);
            drives.push(drive(&format!("thigh.{side_name}"), kn, None)?);
            drives.push(drive(&format!("shin.{side_name}"), an, None)?);
            drives.push(drive(&format!("foot.{side_name}"), ball, None)?);
        }
        let root = skeleton.bones.iter().position(|b| b.parent.is_none())?;

        let mut doll = Ragdoll { world, bodies, points, pos: start.clone(), drives, frame: [pelvis, chest, sh_l, sh_r], front: 1.0, root, pelvis_bone, pelvis, to_world, time: 0.0 };
        let forward_world = to_world.transform_vector3(forward).normalize_or_zero();
        doll.front = if doll.frame_forward().dot(forward_world) < 0.0 { -1.0 } else { 1.0 };
        Some(doll)
    }

    /// Which way the trunk faces, from its points (up, and the shoulders' line across it), before the sign is fixed.
    fn frame_forward(&self) -> Vec3 {
        let [pelvis, chest, left, right] = self.frame;
        let up = (self.pos[chest] - self.pos[pelvis]).normalize_or_zero();
        let across = (self.pos[left] - self.pos[right]).normalize_or_zero();
        up.cross(across).normalize_or_zero()
    }

    /// Where his pelvis is, in the world.
    pub fn pelvis(&self) -> Vec3 {
        self.pos[self.pelvis]
    }

    /// The fastest any body is moving, metres per second.
    pub fn speed(&self) -> f32 {
        self.bodies.iter().map(|b| gv(self.world.bodies[b.handle].linvel()).length()).fold(0.0, f32::max)
    }

    /// Seconds it has been simulated.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Whether his chest faces the ground: +1 face down, -1 face up, about 0 on his side.
    pub fn face_down(&self) -> f32 {
        -(self.frame_forward() * self.front).y
    }

    /// Moves the skeleton's space (the character's root has moved, say): the bodies stay where they are in the world.
    pub fn set_to_world(&mut self, to_world: Mat4) {
        self.to_world = to_world;
    }

    pub fn step(&mut self, dt: f32) {
        self.world.integration_parameters.dt = dt / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            self.world.step();
        }
        for (i, p) in self.points.iter().enumerate() {
            let pose = self.world.bodies[self.bodies[p.body].handle].position();
            self.pos[i] = gv(pose.transform_point(rv(p.local)));
        }
        self.time += dt;
    }

    /// The pose of the whole skeleton with the ragdoll's body: the driven bones turned to the points, the rest as in `base`
    /// (the animation now playing). Written into `out` (as many poses as bones).
    pub fn apply(&self, skeleton: &Skeleton, base: &[BonePose], out: &mut Vec<BonePose>) {
        out.clear();
        out.extend(skeleton.bones.iter().enumerate().map(|(i, b)| base.get(i).copied().unwrap_or(b.rest)));
        let to_skeleton = self.to_world.inverse();
        let at = |index: usize| to_skeleton.transform_point3(self.pos[index]);
        let n = skeleton.bones.len();

        // the body goes where the pelvis is: shift the root bone so that the pelvis lands on its point
        let mut globals = Vec::new();
        global_matrices(skeleton, out, &mut globals);
        let shift = at(self.pelvis) - globals[self.pelvis_bone].w_axis.truncate();
        out[self.root].translation += shift;

        let mut grot = vec![Quat::IDENTITY; n];
        let mut gpos = vec![Vec3::ZERO; n];
        let mut drive_of: Vec<Option<&Drive>> = vec![None; n];
        for d in &self.drives {
            drive_of[d.bone] = Some(d);
        }
        for i in 0..n {
            let (prot, ppos) = skeleton.bones[i].parent.map_or((Quat::IDENTITY, Vec3::ZERO), |p| (grot[p], gpos[p]));
            let t = ppos + prot * out[i].translation;
            let mut rot = prot * out[i].rotation;
            if let Some(d) = drive_of[i] {
                let current = place(out, self.points[d.to].source, &d.path, rot, t) - t;
                rot = arc(current, at(d.to) - t) * rot;
                if let Some((a, b, path_a, path_b)) = &d.twist {
                    let axis = (at(d.to) - t).normalize_or_zero();
                    let pa = place(out, self.points[*a].source, path_a, rot, t);
                    let pb = place(out, self.points[*b].source, path_b, rot, t);
                    let flat = |v: Vec3| (v - axis * axis.dot(v)).normalize_or_zero();
                    let (from, to) = (flat(pa - pb), flat(at(*a) - at(*b)));
                    if axis != Vec3::ZERO && from != Vec3::ZERO && to != Vec3::ZERO {
                        let angle = axis.dot(from.cross(to)).atan2(from.dot(to));
                        rot = Quat::from_axis_angle(axis, angle) * rot;
                    }
                }
            }
            grot[i] = rot;
            gpos[i] = t;
            out[i].rotation = (prot.inverse() * rot).normalize();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::skeletal::Bone;

    /// A little humanoid (z up, facing -y), the bones aligned with the world so a head is an offset from its parent's.
    fn skeleton() -> (Skeleton, Vec<BonePose>) {
        let spec: [(&str, Option<usize>, Vec3); 27] = [
            ("root", None, Vec3::ZERO),
            ("pelvis", Some(0), Vec3::new(0.0, 0.0, 0.97)),
            ("spine1", Some(1), Vec3::new(0.0, 0.0, 1.08)),
            ("spine2", Some(2), Vec3::new(0.0, 0.0, 1.2)),
            ("chest", Some(3), Vec3::new(0.0, 0.0, 1.33)),
            ("neck", Some(4), Vec3::new(0.0, 0.0, 1.475)),
            ("head", Some(5), Vec3::new(0.0, 0.0, 1.575)),
            ("clavicle.L", Some(4), Vec3::new(0.02, 0.0, 1.45)),
            ("upperarm.L", Some(7), Vec3::new(0.17, 0.0, 1.44)),
            ("forearm.L", Some(8), Vec3::new(0.38, 0.0, 1.23)),
            ("hand.L", Some(9), Vec3::new(0.56, 0.0, 1.05)),
            ("clavicle.R", Some(4), Vec3::new(-0.02, 0.0, 1.45)),
            ("upperarm.R", Some(11), Vec3::new(-0.17, 0.0, 1.44)),
            ("forearm.R", Some(12), Vec3::new(-0.38, 0.0, 1.23)),
            ("hand.R", Some(13), Vec3::new(-0.56, 0.0, 1.05)),
            ("thigh.L", Some(1), Vec3::new(0.095, 0.0, 0.94)),
            ("shin.L", Some(15), Vec3::new(0.105, 0.0, 0.5)),
            ("foot.L", Some(16), Vec3::new(0.115, 0.0, 0.085)),
            ("toe.L", Some(17), Vec3::new(0.12, -0.12, 0.025)),
            ("thigh.R", Some(1), Vec3::new(-0.095, 0.0, 0.94)),
            ("shin.R", Some(19), Vec3::new(-0.105, 0.0, 0.5)),
            ("foot.R", Some(20), Vec3::new(-0.115, 0.0, 0.085)),
            ("toe.R", Some(21), Vec3::new(-0.12, -0.12, 0.025)),
            ("eye.L", Some(6), Vec3::new(0.03, -0.07, 1.66)),
            ("eye.R", Some(6), Vec3::new(-0.03, -0.07, 1.66)),
            ("finger.L", Some(10), Vec3::new(0.62, 0.0, 0.99)),
            ("finger.R", Some(14), Vec3::new(-0.62, 0.0, 0.99)),
        ];
        let mut bones = Vec::new();
        let mut rests = Vec::new();
        for (name, parent, head) in spec {
            let parent_head = parent.map_or(Vec3::ZERO, |p| spec[p].2);
            let rest = BonePose { translation: head - parent_head, rotation: Quat::IDENTITY, scale: Vec3::ONE };
            bones.push(Bone { name: name.into(), parent, inverse_bind: Mat4::from_translation(-head), rest });
            rests.push(rest);
        }
        (Skeleton { bones }, rests)
    }

    #[test]
    fn a_limp_body_falls_and_lies_on_the_ground() {
        let (skeleton, pose) = skeleton();
        // the skeleton's z is up; the world's y is up (and +z is towards us)
        let to_world = Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2);
        let ground = [Collider { min: Vec2::new(-50.0, -5.0), max: Vec2::new(50.0, 0.0), one_way: false }];
        let mut doll = Ragdoll::humanoid(&skeleton, &pose, to_world, Vec3::NEG_Y, Vec3::new(3.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0), 2.0, &ground).expect("a humanoid");
        for _ in 0..240 {
            doll.step(1.0 / 60.0);
        }
        for p in &doll.pos {
            assert!(p.is_finite());
            assert!(p.y >= -0.1, "a point went into the ground: {p:?}");
        }
        assert!(doll.speed() < 0.5, "it comes to rest: {}", doll.speed());
        assert!(doll.pelvis().y < 0.4, "the pelvis is low: {:?}", doll.pelvis());
        let mut out = Vec::new();
        doll.apply(&skeleton, &pose, &mut out);
        assert_eq!(out.len(), skeleton.bones.len());
        assert!(out.iter().all(|p| p.rotation.is_finite() && p.translation.is_finite()));
    }
}
