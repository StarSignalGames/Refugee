//! Swingable vines: a chain of rigid bodies hinged end to end, simulated by Rapier (`rapier3d`), hanging from a fixed anchor.
//!
//! The vine lives in a physics world of its own, held in the gameplay plane (its bodies move in x and y and turn about z).
//! When the player grabs it, a rider body with his weight is hinged to the segment his hands closed on and given his
//! velocity: so the grab is an impulse the vine really feels, his weight drags the vine down and bends it, and from then on
//! the vine's motion is his (his position comes from the rider body). Leaving the vine hands the rider's velocity back to
//! him. Nothing about the swing is scripted: it is a pendulum because the joints make it one.
//!
//! The vines do not touch the level (the game checks the player against the level's boxes itself), and each other not at all.

use nano_engine::glam::Vec2;
use rapier3d::prelude::{
    ColliderBuilder, Group, MassProperties, ImpulseJointHandle, InteractionGroups, InteractionTestMode, PhysicsWorld, RevoluteJointBuilder, RigidBodyBuilder,
    RigidBodyHandle, Vector,
};

/// Gravity in the vine's world, m/s² (the jumps' own is stronger: this keeps a swing from feeling floaty next to them).
pub const GRAVITY: f32 = 14.0;
/// Rapier steps per game step (small steps keep the joints tight under a heavy rider).
const SUBSTEPS: usize = 8;
const SOLVER_ITERATIONS: usize = 12;
/// The mass of a segment, kg, and its thickness (the radius is for the picture and the grab only).
const SEGMENT_MASS: f32 = 6.0;
pub const RADIUS: f32 = 0.05;
/// The rider is the player's weight, kg, hinged at his hands; his centre is this far above his feet.
const RIDER_MASS: f32 = 70.0;
pub const RIDER_COM: f32 = 1.0;
/// How far the vine bends at each joint between segments (radians): a thick stem, so the swing is the vine's, not a whip.
const BEND: f32 = 0.06;
/// How far his body can turn on his grip from the vine's line (radians).
const GRIP_SWAY: f32 = 0.25;
/// The push of a held direction while swinging in that direction (pumping), newtons. It only works through the bottom of
/// the swing (below this share of the vine's length under the anchor), as a real pump does, so it builds a swing slowly
/// and cannot carry him over the top.
const PUMP_FORCE: f32 = 150.0;
const PUMP_BELOW: f32 = 0.8;

/// A vine as the level places it: where it hangs from and how long it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VineSpec {
    pub anchor: Vec2,
    pub length: f32,
    pub segments: usize,
}

/// The mass of a rod `length` long with its centre `centre` down its local y, turning as a rod does about every axis. (A
/// thin capsule's own inertia about its long axis is next to nothing, and that makes the joint solver gain energy.)
fn stick(mass: f32, length: f32, centre: f32) -> MassProperties {
    let inertia = mass * length * length / 12.0;
    MassProperties::new(Vector::new(0.0, centre, 0.0), mass, Vector::splat(inertia))
}

fn rv(v: Vec2) -> Vector {
    Vector::new(v.x, v.y, 0.0)
}

fn angle_of(rotation: &rapier3d::prelude::Rotation) -> f32 {
    2.0 * rotation.z.atan2(rotation.w)
}

fn rotate(angle: f32, v: Vec2) -> Vec2 {
    let (s, c) = angle.sin_cos();
    Vec2::new(c * v.x - s * v.y, s * v.x + c * v.y)
}

/// Where on the vine a point of a hand lands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Closest {
    pub segment: usize,
    /// How far down the segment (0..1).
    pub along: f32,
    pub point: Vec2,
    pub distance: f32,
}

struct Rider {
    body: RigidBodyHandle,
    joint: ImpulseJointHandle,
}

pub struct Rope {
    world: PhysicsWorld,
    pub anchor: Vec2,
    segment_length: f32,
    segments: Vec<RigidBodyHandle>,
    rider: Option<Rider>,
    /// The way the player is pushing, -1, 0 or 1 (set by the game each step while he swings).
    pub pump: f32,
}

impl Rope {
    pub fn new(spec: &VineSpec) -> Self {
        let mut world = PhysicsWorld::default();
        world.gravity = Vector::new(0.0, -GRAVITY, 0.0);
        world.integration_parameters.num_solver_iterations = SOLVER_ITERATIONS;
        // no collisions: nothing in this world is meant to touch anything (the groups never match)
        let none = InteractionGroups::new(Group::GROUP_1, Group::GROUP_2, InteractionTestMode::And);
        let count = spec.segments.max(2);
        let segment_length = spec.length / count as f32;
        let fixed = world.insert_body(RigidBodyBuilder::fixed().translation(rv(spec.anchor)));
        let mut segments = Vec::new();
        let mut above = fixed;
        for i in 0..count {
            let top = spec.anchor - Vec2::new(0.0, i as f32 * segment_length);
            let body = world.insert_body(
                RigidBodyBuilder::dynamic()
                    .translation(rv(top))
                    // No axis is locked: the hinges (about z, back to a fixed anchor) keep the whole chain in the plane,
                    // and with locked axes this Rapier's joint solver stops conserving energy (the vine flails).
                    .linear_damping(0.08)
                    .angular_damping(0.5)
                    .can_sleep(false),
            );
            world.insert_collider(
                ColliderBuilder::capsule_from_endpoints(Vector::ZERO, Vector::new(0.0, -segment_length, 0.0), RADIUS)
                    .mass_properties(stick(SEGMENT_MASS, segment_length, -0.5 * segment_length))
                    .collision_groups(none),
                Some(body),
            );
            let hinge_at = if i == 0 { Vector::ZERO } else { Vector::new(0.0, -segment_length, 0.0) };
            let mut hinge = RevoluteJointBuilder::new(Vector::Z).local_anchor1(hinge_at).local_anchor2(Vector::ZERO).contacts_enabled(false);
            // a vine is a woody stem, not a rope: each joint bends only so far (the anchor turns freely)
            if i > 0 {
                hinge = hinge.limits([-BEND, BEND]);
            }
            world.insert_impulse_joint(above, body, hinge);
            segments.push(body);
            above = body;
        }
        Self { world, anchor: spec.anchor, segment_length, segments, rider: None, pump: 0.0 }
    }

    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    pub fn segment_length(&self) -> f32 {
        self.segment_length
    }

    pub fn has_rider(&self) -> bool {
        self.rider.is_some()
    }

    /// Every segment's top and its turn about z (0 hangs straight down; a positive angle swings it toward -x).
    pub fn segment_poses(&self) -> Vec<(Vec2, f32)> {
        self.segments
            .iter()
            .map(|&h| {
                let body = &self.world.bodies[h];
                let t = body.translation();
                (Vec2::new(t.x, t.y), angle_of(body.rotation()))
            })
            .collect()
    }

    /// The joints between segments, anchor first, tip last.
    pub fn points(&self) -> Vec<Vec2> {
        let mut points = vec![self.anchor];
        for (top, angle) in self.segment_poses() {
            points.push(top + rotate(angle, Vec2::new(0.0, -self.segment_length)));
        }
        // the first top is the anchor itself
        points[0] = self.segment_poses()[0].0;
        points
    }

    /// The point on the vine nearest `p`, and which segment it is on.
    pub fn closest(&self, p: Vec2) -> Closest {
        let poses = self.segment_poses();
        let mut best = Closest { segment: 0, along: 0.0, point: poses[0].0, distance: f32::MAX };
        for (i, (top, angle)) in poses.iter().enumerate() {
            let bottom = *top + rotate(*angle, Vec2::new(0.0, -self.segment_length));
            let line = bottom - *top;
            let along = ((p - *top).dot(line) / line.length_squared()).clamp(0.0, 1.0);
            let point = *top + line * along;
            let distance = point.distance(p);
            if distance < best.distance {
                best = Closest { segment: i, along, point, distance };
            }
        }
        best
    }

    /// Hangs a rider on the vine: his centre at `com`, his hands closing on `hold`, moving at `velocity`.
    pub fn attach(&mut self, hold: &Closest, com: Vec2, velocity: Vec2) {
        self.detach();
        let body = self.world.insert_body(
            RigidBodyBuilder::dynamic()
                .translation(rv(com))
                .linvel(rv(velocity))
                .angular_damping(2.0)
                .can_sleep(false),
        );
        let none = InteractionGroups::new(Group::GROUP_1, Group::GROUP_2, InteractionTestMode::And);
        // his body, feet to raised hands (centred on his centre): a body's turning inertia keeps him from spinning on his grip
        let shape = ColliderBuilder::capsule_from_endpoints(Vector::new(0.0, -0.8, 0.0), Vector::new(0.0, 0.8, 0.0), 0.2);
        self.world.insert_collider(shape.mass_properties(stick(RIDER_MASS, 1.9, 0.0)).collision_groups(none), Some(body));
        let joint = self.world.insert_impulse_joint(
            self.segments[hold.segment],
            body,
            RevoluteJointBuilder::new(Vector::Z)
                .local_anchor1(Vector::new(0.0, -hold.along * self.segment_length, 0.0))
                .local_anchor2(rv(hold.point - com))
                // his grip and arms hold him roughly along the vine: he swings with it, not around his hands
                .limits([-GRIP_SWAY, GRIP_SWAY])
                .contacts_enabled(false),
        );
        self.rider = Some(Rider { body, joint });
    }

    /// Takes the rider off, returning his centre's velocity.
    pub fn detach(&mut self) -> Option<Vec2> {
        let rider = self.rider.take()?;
        let velocity = self.world.bodies[rider.body].linvel();
        self.world.remove_impulse_joint(rider.joint);
        self.world.remove_body_with_colliders(rider.body, true);
        Some(Vec2::new(velocity.x, velocity.y))
    }

    /// The rider's centre, his velocity and the turn of his body about z.
    pub fn rider(&self) -> Option<(Vec2, Vec2, f32)> {
        let rider = self.rider.as_ref()?;
        let body = &self.world.bodies[rider.body];
        let (t, v) = (body.translation(), body.linvel());
        Some((Vec2::new(t.x, t.y), Vec2::new(v.x, v.y), angle_of(body.rotation())))
    }

    /// How far the vine's tip is from straight below the anchor (m, + toward +x).
    pub fn tip_offset(&self) -> f32 {
        self.points().last().map_or(0.0, |tip| tip.x - self.anchor.x)
    }

    pub fn step(&mut self, dt: f32) {
        if let Some(rider) = &self.rider {
            let body = &mut self.world.bodies[rider.body];
            let moving = body.linvel().x;
            let low = body.translation().y < self.anchor.y - PUMP_BELOW * self.segment_length * self.segments.len() as f32;
            // pumping: pushing the way he is already swinging adds to the swing (Rapier keeps a force until it is reset)
            body.reset_forces(true);
            if self.pump != 0.0 && low && moving * self.pump > 0.2 {
                body.add_force(Vector::new(self.pump * PUMP_FORCE, 0.0, 0.0), true);
            }
        }
        self.world.integration_parameters.dt = dt / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            self.world.step();
        }
    }
}

