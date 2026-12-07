//! The player's picture. His model is `assets/gameplay/characters/player/player.rfskel` (a folder of its own, with its
//! textures). Until that is exported a plain stand-in figure is shown in his place.
//!
//! The clips the model is asked for, by state (a clip it lacks leaves the one playing):
//! `Wake`, `Idle`, `Walk` (in place, authored for 2.5 m/s), `Run` (6 m/s), `Skid`, `ProneDown`, `Crawl` (1.2 m/s),
//! `CrawlIdle`, `StandUp`, `Bump`, `JumpStand`, `JumpWalk`, `JumpLong` (and `JumpLong2`/`JumpLong3`, other legs), `Fall`, `ClimbUp` (from standing), `PullUp` (from
//! a catch), `HardLand`, `Hit`.

use std::path::Path;
use std::rc::Rc;

use nano_engine::glam::{Quat, Vec3};
use nano_engine::scene::rfscene::blender_to_engine;
use nano_engine::scene::textures::MaterialFactors;
use nano_engine::scene::{Mesh, NodeId, SceneGraph, StaticMeshComponent, Submesh, Transform, Vertex, rfskel};

use super::limb_ik::LimbIk;
use nano_engine::glam::Vec2;
use nano_engine::scene::ragdoll::{Collider, Ragdoll};
use super::player::{SKID_TIME, CLIMB_TIME, RAGDOLL_TIME, CRAWL_SPEED, JumpKind, Player, RUN_SPEED, State, WALK_SPEED};
use super::world::{WAKE_TIME, World};

pub const MODEL: &str = "gameplay/characters/player/player.rfskel";
/// Turning to face the other way.
const TURN_TIME: f32 = 0.12;
/// Blending from one clip to the next (the old clip keeps playing through it).
const BLEND: f32 = 0.22;
/// Between the walk and the run, which stay in step.
const GAIT_BLEND: f32 = 0.3;
/// The idles: when one ends, the next is picked at random.
/// The running-jump clips; each leap picks one at random (never the same twice running), so they do not look identical.
const LONG_JUMPS: [&str; 3] = ["JumpLong", "JumpLong2", "JumpLong3"];
const IDLES: [&str; 3] = ["Idle", "IdleLook", "IdleHands"];
/// The walk gives way to the run halfway between their speeds.
const RUN_FROM: f32 = 0.5 * (WALK_SPEED + RUN_SPEED);
/// How long the touch-down clip plays after a jump or a fall, when he lands slowly enough.
const LAND_TIME: f32 = 0.3;

enum Body {
    /// The skinned model: the node holding its skeleton, and the clip asked for.
    Model { skeleton: NodeId, clip: &'static str },
    StandIn { pose: NodeId },
}

pub struct Character {
    /// At his feet; turned to face left or right.
    root: NodeId,
    body: Body,
    /// +90 degrees faces right, -90 left.
    yaw: f32,
    /// Whether he was in the air last frame, and how long the landing clip has left to play.
    airborne: bool,
    landing: f32,
    /// The idle playing (or to play next) and the random state that picks them.
    idle: &'static str,
    seed: u32,
    /// Which of the `LONG_JUMPS` the current (or last) running jump uses.
    long_jump: usize,
    /// His limbs reacting to the ground and walls (once the model has them).
    ik: Option<LimbIk>,
    /// The height he is drawn at: the player's own, eased over steps.
    shown_y: f32,
    /// The ragdoll that has his body while he tumbles from a trip.
    rag: Option<Ragdoll>,
    rag_time: f32,
}

/// Where in the `Trip` clip the get-up starts (the clip's first part, the fall, is the ragdoll's), and how long the ragdoll
/// takes to give his body back to the animation.
const TRIP_GET_UP_AT: f32 = 1.1;
const RAGDOLL_BLEND: f32 = 0.45;
/// The tumble: the body's share of his running speed, the legs' share, and the forward spin (radians per second).
const TRIP_UPPER: f32 = 0.9;
const TRIP_LOWER: f32 = 0.1;
const TRIP_SPIN: f32 = 3.0;

/// A box with flat faces, for the stand-in.
fn box_mesh(name: &str, size: Vec3, centre: Vec3, colour: [f32; 3]) -> Mesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (normal, u, v) in [
        (Vec3::X, Vec3::NEG_Z, Vec3::Y),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y),
    ] {
        let first = vertices.len() as u32;
        for (a, b) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            let position = centre + (normal * 0.5 + u * a + v * b) * size;
            vertices.push(Vertex { position: position.to_array(), normal: normal.to_array(), uv: [a + 0.5, 0.5 - b] });
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }
    let mut factors = MaterialFactors::for_maps(None);
    factors.base_color = [colour[0], colour[1], colour[2], 1.0];
    factors.roughness = 0.8;
    factors.metallic = 0.0;
    let submesh = Submesh {
        texture: String::new(),
        first_index: 0,
        index_count: indices.len() as u32,
        maps: None,
        alpha_mask: None,
        factors: Some(factors),
    };
    Mesh { name: name.into(), vertices, indices, submeshes: vec![submesh] }
}

fn stand_in(scene: &mut SceneGraph, root: NodeId) -> Option<NodeId> {
    let pose = scene.add("stand-in", Some(root))?;
    // Built facing +z, 1.8 m tall: trousers, a brown jacket, a head and a nose to show which way he faces.
    let parts = [
        (Vec3::new(0.34, 0.85, 0.22), Vec3::new(0.0, 0.43, 0.0), [0.05, 0.06, 0.08]),
        (Vec3::new(0.5, 0.65, 0.3), Vec3::new(0.0, 1.18, 0.0), [0.16, 0.07, 0.03]),
        (Vec3::new(0.24, 0.28, 0.24), Vec3::new(0.0, 1.66, 0.0), [0.55, 0.3, 0.2]),
        (Vec3::new(0.06, 0.06, 0.08), Vec3::new(0.0, 1.66, 0.15), [0.55, 0.3, 0.2]),
    ];
    for (i, (size, centre, colour)) in parts.into_iter().enumerate() {
        let node = scene.add(format!("stand-in part {i}"), Some(pose))?;
        let mesh = Rc::new(box_mesh("stand-in", size, centre, colour));
        scene.get_mut(node)?.add_component(StaticMeshComponent::new(mesh));
    }
    Some(pose)
}

impl Character {
    pub fn new(scene: &mut SceneGraph, assets: &Path) -> Result<Self, String> {
        let root = scene.add("player", None).ok_or("cannot add the player")?;
        let path = assets.join(MODEL);
        let model = path.exists().then(|| rfskel::load(&path)).and_then(|loaded| match loaded {
            Ok(file) => Some(file),
            Err(e) => {
                eprintln!("[gameplay] {}: {e}", path.display());
                None
            }
        });
        let mut ik = None;
        let body = match model {
            Some(file) => {
                // The file is in Blender's coordinates (z up, facing -y): turned upright it faces +z.
                let axis = scene.add("player axes", Some(root)).ok_or("cannot add the player")?;
                if let Some(node) = scene.get_mut(axis) {
                    node.transform = Transform::from_matrix(blender_to_engine());
                }
                let skeleton = rfskel::instantiate(scene, file, Some(axis)).ok_or("cannot add the player's model")?;
                ik = LimbIk::new(scene, skeleton);
                Body::Model { skeleton, clip: "" }
            }
            None => {
                println!("[gameplay] no {MODEL} yet: showing a stand-in figure");
                Body::StandIn { pose: stand_in(scene, root).ok_or("cannot add the stand-in")? }
            }
        };
        Ok(Self { root, body, yaw: 90f32.to_radians(), airborne: false, landing: 0.0, idle: IDLES[0], seed: 0x9E37_79B9, long_jump: 0, ik, shown_y: f32::NAN, rag: None, rag_time: 0.0 })
    }

    /// The pull-up authored for the ledge height nearest `rise` (metres).
    fn climb_clip(rise: f32) -> &'static str {
        const CLIPS: [(f32, &str); 6] = [
            (0.6, "ClimbUp_60"),
            (0.9, "ClimbUp_90"),
            (1.2, "ClimbUp_120"),
            (1.5, "ClimbUp_150"),
            (1.8, "ClimbUp_180"),
            (2.0, "ClimbUp_200"),
        ];
        CLIPS.iter().min_by(|a, b| (a.0 - rise).abs().total_cmp(&(b.0 - rise).abs())).map_or("ClimbUp_120", |c| c.1)
    }

    /// The caught-ledge pull authored for the rise nearest `rise` (metres).
    fn pull_up_clip(rise: f32) -> &'static str {
        const CLIPS: [(f32, &str); 4] = [(1.5, "PullUp_150"), (2.0, "PullUp_200"), (2.5, "PullUp_250"), (3.0, "PullUp_300")];
        CLIPS.iter().min_by(|a, b| (a.0 - rise).abs().total_cmp(&(b.0 - rise).abs())).map_or("PullUp_200", |c| c.1)
    }

    /// The clip for what he is doing: its name, whether it loops, and its playback speed.
    /// A random idle (an xorshift step of `seed`), not the same variant as `last` twice running.
    fn pick(seed: &mut u32, last: &str) -> &'static str {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        // the plain idle half the time, a variant otherwise
        let pick = if *seed % 2 == 0 { IDLES[0] } else { IDLES[1 + (*seed / 2 % 2) as usize] };
        if pick == last && pick != IDLES[0] { IDLES[0] } else { pick }
    }

    fn clip(world: &World, landing: bool, idle: &'static str, long_jump: usize) -> (&'static str, bool, f32) {
        let player: &Player = &world.player;
        let speed = player.velocity.x.abs();
        if world.waking() {
            return ("Wake", false, 1.0);
        }
        if landing && player.state == State::Ground && speed < 1.0 {
            return ("Land", false, 1.0);
        }
        match player.state {
            State::Ground if speed < 0.15 => (idle, false, 1.0),
            State::Ground if speed < RUN_FROM => ("Walk", true, speed / WALK_SPEED),
            State::Ground => ("Run", true, speed / RUN_SPEED),
            State::Skid => ("Skid", false, 0.3 / SKID_TIME),
            State::GoingProne => ("ProneDown", false, 1.0),
            State::Crawl if speed < 0.1 => ("CrawlIdle", true, 1.0),
            State::Crawl => ("Crawl", true, speed / CRAWL_SPEED),
            State::StandingUp => ("StandUp", false, 1.0),
            State::Bump => ("Bump", false, 1.0),
            State::Jump(JumpKind::Standing) => ("JumpStand", false, 1.0),
            State::Jump(JumpKind::Walk) => ("JumpWalk", false, 1.0),
            State::Jump(JumpKind::Long) => (LONG_JUMPS[long_jump % LONG_JUMPS.len()], false, 1.0),
            // leaping off a vine: the running jump's flight (from its middle, he is already in the air)
            State::Jump(JumpKind::Vine) => ("JumpLong", false, 1.0),
            State::Fall => ("Fall", true, 1.0),
            State::Climb { from, to, caught: true } => (Self::pull_up_clip(to.y - from.y), false, 1.0 / CLIMB_TIME),
            State::Climb { from, to, .. } => (Self::climb_clip(to.y - from.y), false, 1.0 / CLIMB_TIME),
            State::Stumble => ("HardLand", false, 1.0),
            State::Trip => ("Trip", false, 1.0),
            // hanging by his raised hands: the caught-ledge pull's first frame, held (a clip of its own is still to come)
            State::Swing { .. } => ("PullUp_200", false, 0.0),
            State::Dead => ("Hit", false, 1.0),
        }
    }

    pub fn update(&mut self, scene: &mut SceneGraph, world: &World, dt: f32) {
        let player = &world.player;
        let in_air = matches!(player.state, State::Jump(_) | State::Fall);
        if !self.airborne && player.state == State::Jump(JumpKind::Long) {
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 17;
            self.seed ^= self.seed << 5;
            self.long_jump = (self.long_jump + 1 + (self.seed / 4 % 2) as usize) % LONG_JUMPS.len();
        }
        self.landing = if self.airborne && player.state == State::Ground { LAND_TIME } else { (self.landing - dt).max(0.0) };
        self.airborne = in_air;
        let target = (player.facing * 90.0).to_radians();
        let turn = std::f32::consts::PI / TURN_TIME * dt;
        self.yaw += (target - self.yaw).clamp(-turn, turn);
        // Over a step he rises (or sinks) in a moment rather than at once; in the air he is where the physics put him.
        let on_ground = matches!(player.state, State::Ground | State::Skid | State::Stumble | State::Trip | State::Crawl | State::GoingProne | State::StandingUp | State::Bump);
        let rise = player.position.y - self.shown_y;
        self.shown_y = if !on_ground || !self.shown_y.is_finite() || rise.abs() > 0.9 { player.position.y } else { self.shown_y + rise * (1.0 - (-18.0 * dt).exp()) };
        let old_root_world = scene.get(self.root).map(|n| n.world());
        if let Some(node) = scene.get_mut(self.root) {
            node.transform = Transform {
                translation: Vec3::new(player.position.x, self.shown_y, 0.0),
                // on a vine his body hangs at the vine's angle, turned about his feet
                rotation: Quat::from_rotation_z(player.swing_tilt) * Quat::from_rotation_y(self.yaw),
                scale: Vec3::ONE,
            };
        }
        // coming to a stop always starts with the plain idle
        if let Body::Model { clip, .. } = &self.body
            && !IDLES.contains(clip)
        {
            self.idle = IDLES[0];
        }
        match &mut self.body {
            Body::Model { skeleton, clip } => {
                let (mut wanted, looping, speed) = Self::clip(world, self.landing > 0.0, self.idle, self.long_jump);
                if let Some(skel) = scene.get_mut(*skeleton).and_then(|n| n.skeletal_mut()) {
                    // an idle that has played to its end hands over to another (or itself again, from the start)
                    if IDLES.contains(clip) && *clip == wanted {
                        let ended = skel.current_clip().and_then(|i| skel.skinned().clips.get(i)).is_some_and(|c| skel.time() >= c.duration() - 1e-3);
                        if ended {
                            let last = *clip;
                            let next = Character::pick(&mut self.seed, last);
                            self.idle = next;
                            wanted = next;
                            if skel.crossfade(next, BLEND) {
                                *clip = next;
                                if std::env::var_os("REFUGEE_LEVEL_FILM").is_some() {
                                    println!("[character] {next}");
                                }
                            }
                        }
                    }
                    if *clip != wanted {
                        let gait = matches!((*clip, wanted), ("Walk", "Run") | ("Run", "Walk"));
                        let changed = if gait {
                            skel.crossfade_in_step(wanted, GAIT_BLEND)
                        } else {
                            skel.crossfade(wanted, if clip.is_empty() { 0.0 } else { BLEND })
                        };
                        if changed {
                            if std::env::var_os("REFUGEE_LEVEL_FILM").is_some() {
                                println!("[character] {wanted}");
                            }
                            *clip = wanted;
                        } else if std::env::var_os("REFUGEE_LEVEL_FILM").is_some() {
                            println!("[character] no clip {wanted}");
                        }
                    }
                    skel.looping = looping;
                    skel.speed = speed;
                }
                // (no reaching for the ground while he hangs from a vine)
                if !matches!(player.state, State::Swing { .. })
                    && let (Some(ik), Some(old_root), Some(new_root), Some(old_skeleton)) = (
                    self.ik.as_mut(),
                    old_root_world,
                    scene.get(self.root).map(|n| n.transform.to_matrix()),
                    scene.get(*skeleton).map(|n| n.world()),
                ) {
                    // where the skeleton is now (the scene has not moved it yet)
                    let to_world = new_root * old_root.inverse() * old_skeleton;
                    ik.update(scene, *skeleton, to_world, &world.level.solids, player, self.shown_y, dt);
                }
                // Tripping hands his body to a ragdoll until the get-up
                if player.state != State::Trip {
                    if self.rag.take().is_some()
                        && let Some(skel) = scene.get_mut(*skeleton).and_then(|n| n.skeletal_mut())
                    {
                        skel.set_pose_override(None);
                    }
                } else if let (Some(old_root), Some(new_root), Some(old_skeleton)) =
                    (old_root_world, scene.get(self.root).map(|n| n.transform.to_matrix()), scene.get(*skeleton).map(|n| n.world()))
                {
                    let to_world = new_root * old_root.inverse() * old_skeleton;
                    let near = player.position.x;
                    let solids: Vec<Collider> = world
                        .level
                        .solids
                        .iter()
                        .filter(|s| s.rect.max.x > near - 8.0 && s.rect.min.x < near + 8.0)
                        .map(|s| Collider { min: Vec2::new(s.rect.min.x, s.rect.min.y), max: Vec2::new(s.rect.max.x, s.rect.max.y), one_way: s.one_way })
                        .collect();
                    if self.rag.is_none() && player.time < 0.2 {
                        self.rag_time = 0.0;
                        if let Some(skel) = scene.get_mut(*skeleton).and_then(|n| n.skeletal_mut()) {
                            let vx = player.velocity.x;
                            // the feet catch on the step (slow, and flung up over it), the body goes on over them
                            let upper = Vec3::new(vx * TRIP_UPPER, 1.0, 0.0);
                            let lower = Vec3::new(vx * TRIP_LOWER, 1.4, 0.0);
                            self.rag = Ragdoll::humanoid(&skel.skinned().skeleton, skel.current_pose(), to_world, Vec3::NEG_Y, upper, lower, TRIP_SPIN, &solids);
                        }
                    }
                    if let Some(doll) = &mut self.rag {
                        doll.set_to_world(to_world);
                        if self.rag_time < RAGDOLL_TIME {
                            doll.step(dt);
                        }
                        self.rag_time += dt;
                        let weight = 1.0 - ((self.rag_time - RAGDOLL_TIME) / RAGDOLL_BLEND).clamp(0.0, 1.0);
                        let weight = weight * weight * (3.0 - 2.0 * weight);
                        if let Some(skel) = scene.get_mut(*skeleton).and_then(|n| n.skeletal_mut()) {
                            if self.rag_time < RAGDOLL_TIME {
                                // the clip waits at its get-up until the ragdoll is done
                                skel.speed = 0.0;
                                skel.seek(TRIP_GET_UP_AT);
                            }
                            let skeleton_ref = skel.skinned().clone();
                            let mut out = Vec::new();
                            doll.apply(&skeleton_ref.skeleton, skel.current_pose(), &mut out);
                            skel.set_pose_override(Some((out, weight)));
                        }
                        if weight <= 0.0 {
                            self.rag = None;
                            if let Some(skel) = scene.get_mut(*skeleton).and_then(|n| n.skeletal_mut()) {
                                skel.set_pose_override(None);
                            }
                        }
                    }
                }
            }
            Body::StandIn { pose } => {
                // Lying flat as he wakes and while prone, upright otherwise. (+z is ahead of him.)
                let (tilt, lift) = if world.waking() {
                    let up = ((WAKE_TIME - world.wake - 1.5) / 2.2).clamp(0.0, 1.0);
                    (1.0 - up * up * (3.0 - 2.0 * up), 0.15)
                } else {
                    let prone = match player.state {
                        State::GoingProne => (player.time / 0.4).min(1.0),
                        State::StandingUp => 1.0 - (player.time / 0.4).min(1.0),
                        _ if player.is_prone() => 1.0,
                        _ => 0.0,
                    };
                    (prone, 0.2)
                };
                if let Some(node) = scene.get_mut(*pose) {
                    node.transform = Transform {
                        translation: Vec3::new(0.0, tilt * lift, -tilt * 0.85),
                        rotation: Quat::from_rotation_x(tilt * std::f32::consts::FRAC_PI_2),
                        scale: Vec3::ONE,
                    };
                }
            }
        }
    }
}
