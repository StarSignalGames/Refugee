//! The movement numbers of the design spec, checked on small made-up levels, and a bot that plays the exported level.

use std::path::Path;

use nano_engine::glam::Vec2;

use super::controls::{Controls, Held};
use super::level::{Level, Rect2, Solid};
use super::player::{Event, JumpKind, Player, State};
use super::world::{STEP, World, WorldEvent};

fn floor(x0: f32, x1: f32, top: f32) -> Solid {
    Solid::new(Rect2::new(x0, -20.0, x1, top))
}

fn ledge(x0: f32, x1: f32, top: f32) -> Solid {
    Solid { ledge_left: true, ..floor(x0, x1, top) }
}

/// Runs a player with `held` for `seconds`, Up being newly pressed in the first step when it is held.
fn run(player: &mut Player, solids: &[Solid], held: Held, seconds: f32) -> Vec<Event> {
    let mut events = Vec::new();
    let mut before = Held { up: false, down: false, ..held };
    for _ in 0..(seconds / STEP).round() as u32 {
        player.step(solids, &Controls::from_held(before, held), STEP, &mut events);
        before = held;
    }
    events
}

const RIGHT: Held = Held { x: 1, run: false, up: false, down: false, pause: false, confirm: false };
const IDLE: Held = Held { x: 0, ..RIGHT };
const UP: Held = Held { up: true, ..IDLE };

/// How far a jump from flat ground carries and how high it goes.
fn measure(held: Held, lead: f32) -> (f32, f32) {
    let solids = [floor(-100.0, 100.0, 0.0)];
    let mut player = Player::new(Vec2::ZERO, 1.0);
    run(&mut player, &solids, held, lead);
    let start = player.position;
    run(&mut player, &solids, Held { up: true, ..held }, STEP);
    let mut apex: f32 = 0.0;
    while matches!(player.state, State::Jump(_)) {
        run(&mut player, &solids, held, STEP);
        apex = apex.max(player.position.y);
    }
    (player.position.x - start.x, apex)
}

#[test]
fn the_jumps_are_the_specs_arcs() {
    let near = |a: f32, b: f32| (a - b).abs() < 0.12;
    let (distance, height) = measure(IDLE, 0.1);
    assert!(near(distance, 0.0) && near(height, 1.2), "standing: {distance} {height}");
    let (distance, height) = measure(RIGHT, 1.0);
    assert!(near(distance, 2.0) && near(height, 1.2), "walk: {distance} {height}");
    let (distance, height) = measure(Held { run: true, ..RIGHT }, 1.0);
    assert!(near(distance, 4.5) && near(height, 1.0), "long: {distance} {height}");
}

#[test]
fn up_climbs_only_ledges_in_reach() {
    for (top, climbs) in [(0.6, true), (1.5, true), (2.0, true), (2.3, false)] {
        let solids = [floor(-10.0, 1.0, 0.0), ledge(1.0, 5.0, top)];
        let mut player = Player::new(Vec2::new(0.4, 0.0), 1.0);
        let events = run(&mut player, &solids, UP, STEP);
        assert_eq!(events.contains(&Event::StartedClimb { caught: false }), climbs, "a ledge {top} m up");
    }
}

#[test]
fn a_standing_jump_catches_up_to_three_metres() {
    for (top, caught) in [(2.6, true), (3.0, true), (3.4, false)] {
        let solids = [floor(-10.0, 1.0, 0.0), ledge(1.0, 5.0, top)];
        let mut player = Player::new(Vec2::new(0.4, 0.0), 1.0);
        run(&mut player, &solids, UP, 2.5);
        assert_eq!(player.position.y > top - 0.01, caught, "a ledge {top} m up: {:?}", player.position);
    }
}

#[test]
fn steps_are_walked_over_and_taller_things_are_not() {
    let solids = [floor(-10.0, 20.0, 0.0), floor(2.0, 3.0, 0.4), floor(6.0, 7.0, 0.7)];
    let mut player = Player::new(Vec2::ZERO, 1.0);
    run(&mut player, &solids, RIGHT, 6.0);
    assert!((player.position.x - 5.65).abs() < 0.01 && player.position.y == 0.0, "{:?}", player.position);
}

#[test]
fn crawling_fits_under_what_standing_does_not_and_cannot_stand_there() {
    let solids = [floor(-10.0, 20.0, 0.0), Solid::new(Rect2::new(2.0, 1.0, 5.0, 4.0))];
    let mut player = Player::new(Vec2::ZERO, 1.0);
    run(&mut player, &solids, RIGHT, 2.0);
    assert!(player.position.x < 1.66, "standing is stopped");
    run(&mut player, &solids, Held { down: true, ..IDLE }, 0.6);
    run(&mut player, &solids, RIGHT, 1.5);
    assert!(player.position.x > 3.0, "crawled under: {:?}", player.position);
    let events = run(&mut player, &solids, UP, 0.1);
    assert!(events.contains(&Event::Bumped));
    run(&mut player, &solids, IDLE, 0.6);
    run(&mut player, &solids, RIGHT, 3.0);
    run(&mut player, &solids, UP, 0.6);
    assert_eq!(player.state, State::Ground, "stood up on the far side");
}

#[test]
fn falls_stumble_or_kill_by_their_height() {
    for (height, expected) in [(6.0, Event::Landed), (10.0, Event::HardLanded), (18.0, Event::Died)] {
        let solids = [floor(-10.0, 50.0, 0.0)];
        let mut player = Player::new(Vec2::new(0.0, height), 1.0);
        let events = run(&mut player, &solids, RIGHT, 3.0);
        assert!(events.contains(&expected), "{height} m: {events:?}");
    }
}

#[test]
fn a_running_turn_skids_first() {
    let solids = [floor(-100.0, 100.0, 0.0)];
    let mut player = Player::new(Vec2::ZERO, 1.0);
    run(&mut player, &solids, Held { run: true, ..RIGHT }, 1.0);
    run(&mut player, &solids, Held { x: -1, run: true, ..RIGHT }, 0.1);
    assert_eq!(player.state, State::Skid);
    run(&mut player, &solids, Held { x: -1, run: true, ..RIGHT }, 0.6);
    assert!(player.velocity.x < -3.0);
}

#[test]
fn a_skid_with_the_new_way_held_runs_straight_on() {
    let solids = [floor(-100.0, 100.0, 0.0)];
    let mut player = Player::new(Vec2::ZERO, 1.0);
    run(&mut player, &solids, Held { run: true, ..RIGHT }, 1.0);
    let back = Held { x: -1, run: true, ..RIGHT };
    run(&mut player, &solids, back, super::player::SKID_TIME + 0.03);
    assert_eq!(player.state, State::Ground);
    assert!(player.velocity.x < -2.0 && player.facing < 0.0, "off at once: {:?} {}", player.velocity, player.facing);
}

// ------------------------------------------------------------------ the exported level

fn level_folder() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/levels/level1_verdant")
}

/// Plays the world frame by frame at 60 Hz.
struct Bot {
    world: World,
    before: Held,
    events: Vec<WorldEvent>,
}

impl Bot {
    fn new() -> Self {
        let (_, level) = Level::load(&level_folder()).expect("the level export loads");
        Self { world: World::new(level), before: IDLE, events: Vec::new() }
    }

    fn frame(&mut self, held: Held) {
        let controls = Controls::from_held(self.before, held);
        self.before = held;
        let events = self.world.update(&controls, 1.0 / 60.0);
        self.events.extend(events);
    }

    fn wait(&mut self, seconds: f32) {
        for _ in 0..(seconds * 60.0) as u32 {
            self.frame(IDLE);
        }
    }

    /// Holds `held` until `done`, or fails after `limit` seconds.
    fn until(&mut self, what: &str, held: Held, limit: f32, done: impl Fn(&Player) -> bool) {
        for _ in 0..(limit * 60.0) as u32 {
            if done(&self.world.player) {
                return;
            }
            self.frame(held);
        }
        let p = &self.world.player;
        panic!("{what}: not reached; at {:?} in {:?}", p.position, p.state);
    }

    /// Walks to `x` and stops.
    fn walk_to(&mut self, x: f32) {
        self.until("walk", RIGHT, 20.0, |p| p.position.x >= x);
        self.wait(0.3);
    }

    /// Presses Up (with `held`) and waits until he is on his feet again.
    fn up(&mut self, held: Held) {
        self.frame(Held { up: false, ..held });
        self.frame(Held { up: true, ..held });
        self.until("land", Held { up: false, ..held }, 4.0, |p| matches!(p.state, State::Ground | State::Crawl));
    }
}

#[test]
fn the_exported_level_reads() {
    let (_, level) = Level::load(&level_folder()).expect("the level export loads");
    assert_eq!(level.zone, "Awakening Hollow");
    assert_eq!(level.rest_blooms.len(), 1);
    assert_eq!(level.shards.len(), 1);
    assert_eq!(level.prompts.len(), 8);
    assert_eq!(level.camera_zones.len(), 2);
    assert!((level.spawn - Vec2::new(6.0, -0.3)).length() < 1e-3, "{:?}", level.spawn);
}

/// The whole of A1, move by move, as the spec teaches it.
#[test]
fn a1_can_be_played_from_the_pool_to_the_rest_bloom() {
    let mut bot = Bot::new();
    bot.frame(RIGHT);
    assert!(bot.world.waking(), "no control during the wake-up");
    bot.wait(4.1);
    assert_eq!(bot.world.player.position.x, 6.0);

    // The shard by the pod, the run, the root step.
    bot.walk_to(9.0);
    bot.until("run", Held { run: true, ..RIGHT }, 5.0, |p| p.position.x >= 20.0);
    bot.wait(0.5);
    assert!(bot.events.contains(&WorldEvent::ShardCollected(1)));
    bot.walk_to(26.0);

    // The log: climbed from standing still against it.
    bot.until("reach the log", RIGHT, 5.0, |p| p.position.x >= 27.6);
    bot.up(IDLE);
    assert!((bot.world.player.position.y - 1.5).abs() < 0.01, "on the log: {:?}", bot.world.player.position);
    bot.walk_to(32.0);
    bot.until("off the log", IDLE, 1.0, |p| p.position.y == 0.0);

    // The root arch: only crawling gets through.
    bot.walk_to(33.2);
    bot.until("stopped by the arch", RIGHT, 2.0, |p| p.velocity.x == 0.0 && p.position.x > 33.6);
    for _ in 0..30 {
        bot.frame(Held { down: true, ..IDLE });
    }
    bot.until("crawl through", RIGHT, 10.0, |p| p.position.x >= 40.5);
    bot.frame(IDLE);
    bot.frame(UP);
    bot.wait(0.6);
    assert_eq!(bot.world.player.state, State::Ground);

    // The narrow gap: a walk jump.
    bot.until("narrow take-off", RIGHT, 5.0, |p| p.position.x >= 44.0);
    bot.up(RIGHT);
    assert!(bot.world.player.position.x > 45.4 && bot.world.player.position.y == 0.0, "{:?}", bot.world.player.position);

    // The wide gap: a long jump.
    bot.until("long take-off", Held { run: true, ..RIGHT }, 5.0, |p| p.position.x >= 51.8);
    bot.up(Held { run: true, ..RIGHT });
    assert!(bot.world.player.position.x > 55.6 && bot.world.player.position.y == 0.0, "{:?}", bot.world.player.position);
    assert!(bot.events.contains(&WorldEvent::Player(Event::Jumped(JumpKind::Long))));

    // The shelf: a standing jump.
    bot.wait(0.4);
    bot.until("the shelf's foot", RIGHT, 5.0, |p| p.velocity.x == 0.0 && p.position.x > 58.0);
    bot.up(IDLE);
    assert!((bot.world.player.position.y - 2.6).abs() < 0.01, "on the shelf: {:?}", bot.world.player.position);

    bot.walk_to(67.0);
    assert!(bot.events.contains(&WorldEvent::BloomActivated(1)));
    assert!((bot.world.checkpoint.x - 66.0).abs() < 0.01);
    assert!(bot.world.camera.distance > 20.0, "the vista pulls back: {}", bot.world.camera.distance);
    assert!(!bot.events.contains(&WorldEvent::Player(Event::Died)));
}

/// Falling in either stream is harmless, the far side cannot be climbed from the bed, and the near side wades out.
#[test]
fn the_streams_let_him_back_out_only_on_the_near_side() {
    for (start, bed_x, near, far) in [(43.0, 45.3, 44.0, 45.8), (50.0, 54.0, 52.0, 56.0)] {
        let mut bot = Bot::new();
        bot.wait(4.1);
        bot.world.player = Player::new(Vec2::new(start, 0.0), 1.0);
        bot.until("into the stream", RIGHT, 8.0, |p| p.position.x >= bed_x && p.position.y < -1.3);
        bot.until("against the far bank", RIGHT, 4.0, |p| p.velocity.x == 0.0);
        bot.up(IDLE);
        assert!(bot.world.player.position.y < -0.9 && bot.world.player.position.x < far, "no way up the far side");
        bot.until("wade back", Held { x: -1, ..IDLE }, 8.0, |p| p.position.x < near - 0.4);
        assert_eq!(bot.world.player.position.y, 0.0);
    }
}

/// A walk jump is not enough for the wide stream.
#[test]
fn the_wide_gap_needs_the_run() {
    for take_off in [51.4, 52.0, 52.3] {
        let mut bot = Bot::new();
        bot.wait(4.1);
        bot.world.player = Player::new(Vec2::new(48.0, 0.0), 1.0);
        bot.until("take-off", RIGHT, 5.0, |p| p.position.x >= take_off);
        bot.up(RIGHT);
        assert!(bot.world.player.position.y < -0.4, "from {take_off}: {:?}", bot.world.player.position);
    }
}

#[test]
fn death_fades_and_returns_to_the_checkpoint() {
    let mut bot = Bot::new();
    bot.wait(4.1);
    bot.world.player = Player::new(Vec2::new(66.0, 2.6), 1.0);
    bot.wait(0.2);
    bot.world.player = Player::new(Vec2::new(10.0, -80.0), 1.0);
    bot.wait(0.5);
    assert!(bot.world.fade() > 0.3);
    bot.wait(1.0);
    assert!(bot.events.contains(&WorldEvent::Respawned));
    assert!((bot.world.player.position - bot.world.checkpoint).length() < 0.05);
    assert_eq!(bot.world.fade(), 0.0);
}

/// Running into a knee-high step trips him; walking up it, running over an ankle-high one, or jumping it does not.
#[test]
fn running_into_a_low_ledge_trips_him() {
    let run_right = Held { run: true, ..RIGHT };
    let level = |rise: f32| [floor(-100.0, 100.0, 0.0), floor(5.0, 100.0, rise)];

    let mut player = Player::new(Vec2::ZERO, 1.0);
    let events = run(&mut player, &level(0.4), run_right, 2.0);
    assert!(events.contains(&Event::Tripped), "{:?}", player.state);
    assert!(player.position.y == 0.4, "he goes over onto the step: {:?}", player.position);
    let events = run(&mut player, &level(0.4), IDLE, super::player::TRIP_TIME + 0.1);
    assert!(!events.contains(&Event::Tripped));
    assert_eq!(player.state, State::Ground, "and gets up");

    let mut player = Player::new(Vec2::ZERO, 1.0);
    assert!(!run(&mut player, &level(0.4), RIGHT, 6.0).contains(&Event::Tripped), "walking steps up");
    let mut player = Player::new(Vec2::ZERO, 1.0);
    assert!(!run(&mut player, &level(0.1), run_right, 2.0).contains(&Event::Tripped), "an ankle-high step is run over");
}

/// The player's limbs hinge about their middle bone's X axis, as the IK solver assumes (a probe of the exported skeleton).
#[test]
fn the_players_limbs_hinge_about_their_local_x() {
    use nano_engine::glam::{Mat4, Vec3};
    use nano_engine::scene::rfskel;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(super::character::MODEL);
    let file = rfskel::load(&path).expect("the player's model");
    let skinned = &file.skinned;
    let names: Vec<&str> = skinned.skeleton.bones.iter().map(|b| b.name.as_str()).collect();
    println!("bones: {names:?}");
    for clip_name in ["Walk", "Run", "Idle"] {
        let clip = &skinned.clips[skinned.clip_index(clip_name).unwrap()];
        let mut poses = Vec::new();
        clip.sample(clip.duration() * 0.3, skinned.skeleton.bones.len(), &mut poses);
        let mut globals: Vec<Mat4> = Vec::new();
        for (i, bone) in skinned.skeleton.bones.iter().enumerate() {
            let local = poses[i].to_matrix();
            globals.push(bone.parent.map_or(local, |p| globals[p] * local));
        }
        let find = |n: &str| names.iter().position(|b| *b == n).unwrap_or_else(|| panic!("no bone {n}"));
        for (r, m, e) in [("thigh.L", "shin.L", "foot.L"), ("thigh.R", "shin.R", "foot.R"), ("upperarm.L", "forearm.L", "hand.L"), ("upperarm.R", "forearm.R", "hand.R")] {
            let (r, m, e) = (find(r), find(m), find(e));
            let p = |i: usize| globals[i].w_axis.truncate();
            let hinge = globals[m].x_axis.truncate().normalize();
            let (upper, lower) = (p(m) - p(r), p(e) - p(m));
            let normal = upper.cross(lower);
            let bent = normal.length() / (upper.length() * lower.length());
            println!("{clip_name} {}: |upper| {:.3} |lower| {:.3} hinge.upper {:+.3} hinge.lower {:+.3} bend sin {:.3} hinge.normal {:+.3}", names[m], upper.length(), lower.length(),
                hinge.dot(upper.normalize()), hinge.dot(lower.normalize()), bent, if bent > 0.05 { hinge.dot(normal.normalize()) } else { f32::NAN });
        }
        let _ = Vec3::ZERO;
    }
}

/// (probe) the rest-pose layout of the player's skeleton, for the ragdoll's rig.
#[test]
fn probe_rest_layout() {
    use nano_engine::glam::Mat4;
    use nano_engine::scene::rfskel;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(super::character::MODEL);
    let file = rfskel::load(&path).expect("the player's model");
    let sk = &file.skinned.skeleton;
    let mut globals: Vec<Mat4> = Vec::new();
    for b in &sk.bones {
        let local = b.rest.to_matrix();
        globals.push(b.parent.map_or(local, |p| globals[p] * local));
    }
    for (i, b) in sk.bones.iter().enumerate() {
        if b.name.contains("index_") || b.name.contains("middle_") || b.name.contains("ring_") || b.name.contains("pinky_") || b.name.contains("thumb_") {
            continue;
        }
        let g = globals[i];
        let parent = b.parent.map_or("-".to_string(), |p| sk.bones[p].name.clone());
        println!("BONE {:12} parent {:10} head {:+.3} {:+.3} {:+.3}  y-axis {:+.2} {:+.2} {:+.2}", b.name, parent, g.w_axis.x, g.w_axis.y, g.w_axis.z, g.y_axis.x, g.y_axis.y, g.y_axis.z);
    }
    let mid = sk.bones.iter().position(|b| b.name == "middle_01.L").unwrap();
    println!("middle_01.L head {:?}", globals[mid].w_axis);
}

/// (tuning) a trip's ragdoll from a running pose against a 0.4 m step: where it ends, which way up.
#[test]
fn probe_trip_ragdoll() {
    use nano_engine::glam::{Mat4, Quat, Vec3};
    use nano_engine::scene::ragdoll::{Collider, Ragdoll};
    use nano_engine::scene::rfscene::blender_to_engine;
    use nano_engine::scene::rfskel;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join(super::character::MODEL);
    let file = rfskel::load(&path).expect("the player's model");
    let skinned = &file.skinned;
    for phase in [0.05, 0.3, 0.55, 0.8] {
        let clip = &skinned.clips[skinned.clip_index("Run").unwrap()];
        let mut pose = Vec::new();
        clip.sample(clip.duration() * phase, skinned.skeleton.bones.len(), &mut pose);
        let to_world = Mat4::from_translation(Vec3::new(23.65, 0.0, 0.0)) * Mat4::from_quat(Quat::from_rotation_y(90f32.to_radians())) * blender_to_engine();
        let vx = 5.0;
        let ground = [
            Collider { min: Vec2::new(-50.0, -20.0), max: Vec2::new(100.0, 0.0), one_way: false },
            Collider { min: Vec2::new(24.0, -20.0), max: Vec2::new(100.0, 0.4), one_way: false },
        ];
        let mut doll = Ragdoll::humanoid(&skinned.skeleton, &pose, to_world, Vec3::NEG_Y, Vec3::new(vx * 0.9, 1.0, 0.0), Vec3::new(vx * 0.1, 1.4, 0.0), 3.0, &ground).unwrap();
        let mut line = String::new();
        for i in 0..96 {
            doll.step(1.0 / 60.0);
            if i % 12 == 11 {
                line += &format!(" [t{:.1} pelvis ({:.2},{:.2}) down {:+.2} v {:.1}]", doll.time(), doll.pelvis().x, doll.pelvis().y, doll.face_down(), doll.speed());
            }
        }
        println!("PHASE {phase}:{line}");
    }
}

// ---------------------------------------------------------------------- vines

/// A made-up level like the opening level's vine gap: a shelf ending at x 12, a 10 m gap (no long jump crosses it), a perch
/// from x 22, both 2.6 m up, and a vine hanging over the gap.
fn vine_level() -> Level {
    Level {
        title: String::new(),
        zone: String::new(),
        kill_plane: -10.0,
        fog: 0.0,
        shadow_distance: 0.0,
        spawn: Vec2::new(2.0, 2.6),
        facing: 1.0,
        solids: vec![floor(-10.0, 12.0, 2.6), ledge(22.0, 40.0, 2.6)],
        kills: Vec::new(),
        camera_zones: Vec::new(),
        prompts: Vec::new(),
        rest_blooms: Vec::new(),
        shards: Vec::new(),
        vines: vec![super::vine::VineSpec { anchor: Vec2::new(VINE_X, VINE_TOP), length: VINE_LENGTH, segments: 12 }],
    }
}

const VINE_X: f32 = 16.5;
const VINE_TOP: f32 = 10.4;
const VINE_LENGTH: f32 = 6.6;

struct VineBot {
    world: World,
    before: Held,
    events: Vec<WorldEvent>,
}

impl VineBot {
    fn new() -> Self {
        let mut world = World::new(vine_level());
        world.wake = 0.0;
        Self { world, before: IDLE, events: Vec::new() }
    }

    fn frame(&mut self, held: Held) {
        let controls = Controls::from_held(self.before, held);
        self.before = held;
        self.events.extend(self.world.update(&controls, 1.0 / 60.0));
    }

    fn until(&mut self, what: &str, held: Held, limit: f32, done: impl Fn(&World) -> bool) {
        for _ in 0..(limit * 60.0) as u32 {
            if done(&self.world) {
                return;
            }
            self.frame(held);
        }
        let p = &self.world.player;
        panic!("{what}: not reached; at {:?} in {:?}", p.position, p.state);
    }

    /// Runs off the shelf's edge with a long jump and catches the vine.
    fn run_and_grab(&mut self) {
        let run = Held { run: true, ..RIGHT };
        self.until("run-up", run, 6.0, |w| w.player.position.x >= 11.8);
        self.frame(Held { up: true, ..run });
        self.until("grab", run, 2.0, |w| matches!(w.player.state, State::Swing { .. } | State::Ground | State::Dead) || w.player.position.y < 0.0);
        assert!(matches!(self.world.player.state, State::Swing { .. }), "caught the vine: {:?} at {:?}", self.world.player.state, self.world.player.position);
    }

    fn tip(&self) -> Vec2 {
        *self.world.vines[0].points().last().unwrap()
    }
}

#[test]
fn a_long_jump_alone_does_not_cross_the_vine_gap() {
    let mut world = World::new(Level { vines: Vec::new(), ..vine_level() });
    world.wake = 0.0;
    let mut bot = VineBot { world, before: IDLE, events: Vec::new() };
    let run = Held { run: true, ..RIGHT };
    bot.until("run-up", run, 6.0, |w| w.player.position.x >= 11.8);
    bot.frame(Held { up: true, ..run });
    bot.until("fall", run, 4.0, |w| w.player.position.y < 0.0 || w.player.state == State::Ground);
    assert!(bot.world.player.position.y < 0.0, "fell into the gap: {:?}", bot.world.player.position);
}

#[test]
fn the_vine_hangs_still_until_caught() {
    let mut bot = VineBot::new();
    for _ in 0..120 {
        bot.frame(IDLE);
    }
    let tip = bot.tip();
    assert!((tip.x - VINE_X).abs() < 0.01 && (tip.y - (VINE_TOP - VINE_LENGTH)).abs() < 0.05, "hangs straight: {tip:?}");
}

/// The grab is physical: his speed goes into the vine, which swings away from the anchor's vertical and stretches under him.
#[test]
fn catching_the_vine_swings_it() {
    let mut bot = VineBot::new();
    bot.run_and_grab();
    let grabbed_at = bot.world.player.position;
    let mut furthest: f32 = 0.0;
    let mut lowest = f32::MAX;
    for _ in 0..60 {
        bot.frame(IDLE);
        furthest = furthest.max(bot.tip().x - VINE_X);
        lowest = lowest.min(bot.world.player.position.y);
        assert!(matches!(bot.world.player.state, State::Swing { .. }), "still holding: {:?}", bot.world.player.state);
    }
    println!("grabbed at {grabbed_at:?}, tip swung {furthest:.2} m, lowest feet {lowest:.2}");
    assert!(furthest > 1.0, "the vine swings forward with him: {furthest}");
    assert!(bot.events.contains(&WorldEvent::Player(Event::GrabbedVine)));
}

/// Run, jump, catch, swing, leap at the top of the forward swing: he lands on the perch the long jump cannot reach.
#[test]
fn the_vine_carries_him_across_the_gap() {
    let mut bot = VineBot::new();
    bot.run_and_grab();
    // hold on through the swing until it turns upward and forward, then leap near the top
    // pumping (Right held) through the swing, letting go as it nears the top on the far side
    bot.until("the top of the forward swing", RIGHT, 6.0, |w| w.player.velocity.x > 0.0 && w.player.position.x > VINE_X + 4.2);
    assert!(bot.world.vines[0].tip_offset() > 2.5, "the vine itself has swung out with him");
    let at = bot.world.player.position;
    let v = bot.world.player.velocity;
    bot.frame(UP);
    assert_eq!(bot.world.player.state, State::Jump(JumpKind::Vine), "leapt");
    println!("leapt from {at:?} at {v:?}");
    bot.until("land", IDLE, 4.0, |w| matches!(w.player.state, State::Ground | State::Climb { .. } | State::Dead) || w.player.position.y < -5.0);
    bot.until("on his feet", IDLE, 2.0, |w| !matches!(w.player.state, State::Climb { .. }));
    let p = bot.world.player.position;
    assert!(p.x > 22.3 && (p.y - 2.6).abs() < 0.01, "on the perch: {p:?} {:?}", bot.world.player.state);
    // and the vine, let go, swings back on its own
    assert!(!bot.world.vines[0].has_rider());
}

#[test]
fn a_vine_is_not_caught_again_at_once() {
    let mut bot = VineBot::new();
    bot.run_and_grab();
    for _ in 0..20 {
        bot.frame(IDLE);
    }
    bot.frame(Held { down: true, ..IDLE });
    assert_eq!(bot.world.player.state, State::Fall, "dropped");
    for _ in 0..10 {
        bot.frame(IDLE);
        assert!(!matches!(bot.world.player.state, State::Swing { .. }), "not caught again straight away");
    }
}

/// Prints a swing (`VINE_PUMP=1` to pump it): `cargo test -p refugee_game --lib vine_trace -- --ignored --nocapture`.
#[test]
#[ignore]
fn vine_trace() {
    let mut bot = VineBot::new();
    bot.run_and_grab();
    let held = if std::env::var_os("VINE_PUMP").is_some() { RIGHT } else { IDLE };
    for i in 0..240 {
        bot.frame(held);
        if i % 6 == 0 {
            let p = &bot.world.player;
            let pts = bot.world.vines[0].points();
            let stretch: f32 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
            println!("{:.2} feet {:?} v {:?} tilt {:.2} tip {:?} len {:.2}", i as f32 / 60.0, p.position, p.velocity, p.swing_tilt, pts.last().unwrap(), stretch);
        }
    }
}

/// The opening level's vine gap, played: run off the shelf's end, catch the vine, swing, leap to the perch. (It prints when
/// each key went down, for a film of it: `REFUGEE_LEVEL_FILM`.)
#[test]
fn the_opening_levels_vine_gap_can_be_crossed() {
    let mut bot = Bot::new();
    assert_eq!(bot.world.vines.len(), 1, "the level has its vine");
    let anchor = bot.world.vines[0].anchor;
    bot.wait(4.1);
    bot.world.player = Player::new(Vec2::new(64.0, 2.6), 1.0);
    let start = bot.world.time;
    let run = Held { run: true, ..RIGHT };
    bot.until("the shelf's end", run, 4.0, |p| p.position.x >= 70.8);
    let jump_at = bot.world.time - start;
    bot.frame(Held { up: true, ..run });
    bot.until("catch the vine", run, 2.0, |p| matches!(p.state, State::Swing { .. } | State::Ground | State::Dead));
    assert!(matches!(bot.world.player.state, State::Swing { .. }), "caught: {:?}", bot.world.player.state);
    bot.until("swing out", RIGHT, 6.0, |p| p.velocity.x > 0.0 && p.position.x > anchor.x + 4.2);
    let leap_at = bot.world.time - start;
    bot.frame(Held { up: true, ..RIGHT });
    bot.until("land", IDLE, 4.0, |p| matches!(p.state, State::Ground | State::Dead));
    let p = bot.world.player.position;
    println!("vine gap: Up at {jump_at:.2} s, leap at {leap_at:.2} s, landed at {p:?}");
    assert!(p.x > 81.3 && (p.y - 2.6).abs() < 0.01, "on the perch: {p:?}");
    assert!(!bot.events.contains(&WorldEvent::Player(Event::Died)));
}

/// Falling into the vine gap kills (the chasm has a kill box), and he comes back at the bloom.
#[test]
fn the_vine_gap_is_deadly() {
    let mut bot = Bot::new();
    bot.wait(4.1);
    bot.world.player = Player::new(Vec2::new(69.0, 2.6), 1.0);
    bot.until("off the edge", RIGHT, 3.0, |p| p.position.y < 0.0);
    bot.until("dead", RIGHT, 3.0, |p| p.state == State::Dead);
}
