//! The player controller: walking, running, crawling, climbing and the fixed jump arcs of the design spec.
//!
//! Step it with a fixed time step. Jumps are not steered in the air; what Up does depends on what he is doing.

use nano_engine::glam::Vec2;

use super::collision::{self, CRAWL_HEIGHT, HALF_WIDTH, Ledge, STAND_HEIGHT, STEP_HEIGHT};
use super::controls::Controls;
use super::level::Solid;

// The spec's movement numbers.
/// (The walk and the run are animated for these speeds: change them with BlenderXPort/scenes/make_player_gameplay.py's
/// WALK_V and RUN_V. A walk of about 0.7 m steps at 120 a minute; a run at 176 steps a minute.)
pub const WALK_SPEED: f32 = 1.4;
pub const RUN_SPEED: f32 = 5.0;
pub const CRAWL_SPEED: f32 = 1.2;
/// Run speed is reached in 0.3 s.
const RUN_ACCEL: f32 = RUN_SPEED / 0.3;
const WALK_ACCEL: f32 = 18.0;
const BRAKE: f32 = 22.0;
/// A running turn-around skids this long.
pub const SKID_TIME: f32 = 0.22;
/// Coming out of a skid with the new direction (and run) still held, he sets off at this speed.
const SKID_EXIT: f32 = 2.6;
/// From this speed a run counts as running (for the long jump and the skid).
const RUNNING: f32 = 4.4;
const COYOTE: f32 = 0.10;
const UP_BUFFER: f32 = 0.15;
pub const PRONE_TIME: f32 = 0.4;
pub const BUMP_TIME: f32 = 0.4;
pub const CLIMB_TIME: f32 = 0.9;
pub const STUMBLE_TIME: f32 = 0.6;
/// Running into a step this high (ankle to knee) without jumping trips him; lower is run over, and a walk steps up any.
const TRIP_RISE: f32 = 0.2;
/// A trip is a ragdoll for this long (the picture's, character.rs), then the get-up: the rest of the `Trip` clip (2.5 s).
pub const RAGDOLL_TIME: f32 = 1.4;
pub const TRIP_TIME: f32 = RAGDOLL_TIME + 2.5;
/// He slides on after tripping, slowing at this rate (about a metre from a run).
const TRIP_DRAG: f32 = 10.0;
/// A fall from this high stumbles; from [`DEADLY_FALL`] it kills.
pub const HARD_FALL: f32 = 8.0;
pub const DEADLY_FALL: f32 = 16.0;
const FALL_GRAVITY: f32 = 18.0;
const MAX_FALL_SPEED: f32 = 22.0;
/// Standing still means slower than this.
const STILL: f32 = 0.3;

/// A climb up from standing: the ledge's top between these above the feet, within this reach.
const CLIMB_MIN: f32 = 0.6;
const CLIMB_MAX: f32 = 2.0;
const CLIMB_REACH: f32 = 0.6;
/// A standing jump rises this much and catches ledges up to this high.
const STAND_JUMP_RISE: f32 = 1.2;
const STAND_JUMP_CATCH: f32 = 3.0;
/// How far above the feet his hands reach in the air, and how near a ledge they must pass.
const HAND_REACH: f32 = 2.1;
const HAND_SLACK: f32 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JumpKind {
    Standing,
    Walk,
    Long,
    /// Leaving a vine: his speed is the vine's, not a fixed arc's.
    Vine,
}

impl JumpKind {
    /// (horizontal speed, take-off vertical speed, gravity, highest ledge it catches above take-off).
    /// Walk: 2.0 m forward, 1.2 up. Long: 4.5 forward, 1.0 up. A parabola of length T and height H leaves the ground at
    /// 4H/T under a gravity of 8H/T².
    fn arc(self) -> (f32, f32, f32, f32) {
        match self {
            JumpKind::Standing => (0.0, (2.0 * 15.0 * STAND_JUMP_RISE).sqrt(), 15.0, STAND_JUMP_CATCH),
            JumpKind::Walk => (2.0 / 0.8, 4.0 * 1.2 / 0.8, 8.0 * 1.2 / (0.8 * 0.8), 2.6),
            JumpKind::Long => (4.5 / 0.75, 4.0 * 1.0 / 0.75, 8.0 * 1.0 / (0.75 * 0.75), 1.5),
            // (the speeds are the vine's; the gravity is the vine world's, so the flight carries on the swing's arc)
            JumpKind::Vine => (0.0, 0.0, super::vine::GRAVITY, 3.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum State {
    /// On his feet: standing, walking or running (see the velocity).
    Ground,
    /// Turning round at a run.
    Skid,
    GoingProne,
    Crawl,
    StandingUp,
    /// Tried to stand under something low.
    Bump,
    Jump(JumpKind),
    Fall,
    /// Pulling up onto a ledge: from where, to where, and whether he caught it in the air.
    Climb { from: Vec2, to: Vec2, caught: bool },
    /// The stumble after a hard landing.
    Stumble,
    /// Tripped over a low ledge at a run: down, a slide, up again.
    Trip,
    /// Hanging from vine `vine` (an index into the world's vines): the vine's physics moves him, see world.rs.
    Swing { vine: usize },
    Dead,
}

/// Things that happened in a step, for sounds, prompts and effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Jumped(JumpKind),
    StartedClimb { caught: bool },
    WentProne,
    StoodUp,
    Bumped,
    Landed,
    HardLanded,
    Tripped,
    GrabbedVine,
    LeftVine,
    Died,
}

#[derive(Debug, Clone)]
pub struct Player {
    /// His feet.
    pub position: Vec2,
    pub velocity: Vec2,
    /// 1 faces right, -1 left.
    pub facing: f32,
    pub state: State,
    /// Seconds in the current state.
    pub time: f32,
    /// Whether he is prone while falling (crawled off an edge).
    prone_air: bool,
    /// The height he left the ground at, and the highest he has been since.
    takeoff_y: f32,
    apex_y: f32,
    coyote: f32,
    up_buffer: f32,
    /// While swinging, how far his body is turned from upright about the plane's normal (radians, positive leans his head
    /// toward -x); 0 otherwise.
    pub swing_tilt: f32,
}

/// The pull-up's path: how far up (0..1) and how far forward (0..1) at `u` (0..1) of the way.
pub fn climb_curve(u: f32) -> (f32, f32) {
    let smooth = |t: f32| {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    (smooth(u / 0.7), smooth((u - 0.55) / 0.45))
}

fn approach(value: f32, target: f32, step: f32) -> f32 {
    if value < target { (value + step).min(target) } else { (value - step).max(target) }
}

impl Player {
    pub fn new(position: Vec2, facing: f32) -> Self {
        Self {
            position,
            velocity: Vec2::ZERO,
            facing,
            state: State::Ground,
            time: 0.0,
            prone_air: false,
            takeoff_y: position.y,
            apex_y: position.y,
            coyote: 0.0,
            up_buffer: 0.0,
            swing_tilt: 0.0,
        }
    }

    /// The height of his box as he is now.
    pub fn height(&self) -> f32 {
        match self.state {
            State::Crawl | State::GoingProne | State::Bump => CRAWL_HEIGHT,
            State::Fall if self.prone_air => CRAWL_HEIGHT,
            _ => STAND_HEIGHT,
        }
    }

    pub fn is_prone(&self) -> bool {
        self.height() == CRAWL_HEIGHT || self.state == State::StandingUp
    }

    fn enter(&mut self, state: State) {
        self.state = state;
        self.time = 0.0;
    }

    pub fn kill(&mut self, events: &mut Vec<Event>) {
        if self.state != State::Dead {
            self.velocity = Vec2::ZERO;
            self.enter(State::Dead);
            events.push(Event::Died);
        }
    }

    pub fn step(&mut self, solids: &[Solid], input: &Controls, dt: f32, events: &mut Vec<Event>) {
        self.time += dt;
        self.coyote = (self.coyote - dt).max(0.0);
        self.up_buffer = (self.up_buffer - dt).max(0.0);
        if input.up_pressed {
            self.up_buffer = UP_BUFFER;
        }
        match self.state {
            State::Ground => self.ground(solids, input, dt, events),
            State::Skid => self.skid(solids, input, dt),
            State::GoingProne => {
                if self.time >= PRONE_TIME {
                    self.enter(State::Crawl);
                }
            }
            State::Crawl => self.crawl(solids, input, dt, events),
            State::StandingUp => {
                if self.time >= PRONE_TIME {
                    self.enter(State::Ground);
                }
            }
            State::Bump => {
                if self.time >= BUMP_TIME {
                    self.enter(State::Crawl);
                }
            }
            State::Stumble => {
                self.velocity = Vec2::ZERO;
                if self.time >= STUMBLE_TIME {
                    self.enter(State::Ground);
                }
            }
            State::Trip => {
                self.velocity.x = approach(self.velocity.x, 0.0, TRIP_DRAG * dt);
                self.walk(solids, dt);
                if self.state == State::Trip && self.time >= TRIP_TIME {
                    self.velocity = Vec2::ZERO;
                    self.enter(State::Ground);
                }
            }
            State::Jump(kind) => {
                // Coyote time: just off an edge, Up still jumps.
                self.airborne(solids, kind.arc().2, Some(kind), dt, events);
            }
            State::Fall => {
                if self.up_buffer > 0.0 && self.coyote > 0.0 && !self.prone_air {
                    let kind = if self.velocity.x.abs() >= RUNNING { JumpKind::Long } else { JumpKind::Walk };
                    self.jump(kind, events);
                } else {
                    self.airborne(solids, FALL_GRAVITY, None, dt, events);
                }
            }
            State::Climb { from, to, .. } => {
                let u = (self.time / CLIMB_TIME).min(1.0);
                let (up, forward) = climb_curve(u);
                self.position = Vec2::new(from.x + (to.x - from.x) * forward, from.y + (to.y - from.y) * up);
                if u >= 1.0 {
                    self.position = to;
                    self.velocity = Vec2::ZERO;
                    self.enter(State::Ground);
                }
            }
            // the vine moves him (World::swing)
            State::Swing { .. } => {}
            State::Dead => {}
        }
    }

    // ------------------------------------------------------------------ on a vine

    /// Whether his hands are free to take a vine (he is in the air of his own accord).
    pub fn can_grab(&self) -> bool {
        matches!(self.state, State::Jump(_) | State::Fall) && !self.prone_air
    }

    /// Takes hold of vine `vine`; from now on the world sets his position from the vine.
    pub fn grab_vine(&mut self, vine: usize, events: &mut Vec<Event>) {
        self.up_buffer = 0.0;
        self.coyote = 0.0;
        self.swing_tilt = 0.0;
        self.enter(State::Swing { vine });
        events.push(Event::GrabbedVine);
    }

    /// Places him where the vine has carried him: his feet, their velocity and his body's turn.
    pub fn ride(&mut self, feet: Vec2, velocity: Vec2, tilt: f32) {
        self.position = feet;
        self.velocity = velocity;
        self.swing_tilt = tilt;
    }

    /// Lets go of the vine moving at `velocity`: with a jump (`leap`) into a flight that can catch ledges, or a drop.
    pub fn leave_vine(&mut self, velocity: Vec2, leap: bool, events: &mut Vec<Event>) {
        self.velocity = velocity;
        if velocity.x.abs() > 0.5 {
            self.facing = velocity.x.signum();
        }
        self.swing_tilt = 0.0;
        self.takeoff_y = self.position.y;
        self.apex_y = self.position.y;
        self.up_buffer = 0.0;
        self.coyote = 0.0;
        self.prone_air = false;
        self.enter(if leap { State::Jump(JumpKind::Vine) } else { State::Fall });
        events.push(Event::LeftVine);
        if leap {
            events.push(Event::Jumped(JumpKind::Vine));
        }
    }

    // ------------------------------------------------------------------ on the ground

    fn ground(&mut self, solids: &[Solid], input: &Controls, dt: f32, events: &mut Vec<Event>) {
        let wanted = input.held.x as f32;
        if self.up_buffer > 0.0 && self.press_up(solids, input, events) {
            return;
        }
        if input.held.down {
            self.velocity = Vec2::ZERO;
            self.enter(State::GoingProne);
            events.push(Event::WentProne);
            return;
        }
        if wanted != 0.0 && wanted != self.facing {
            if self.velocity.x.abs() >= RUNNING {
                self.enter(State::Skid);
                return;
            }
            self.facing = wanted;
        }
        let top = if input.held.run { RUN_SPEED } else { WALK_SPEED };
        let target = wanted * top;
        let rate = if wanted == 0.0 || target.abs() < self.velocity.x.abs() {
            BRAKE
        } else if input.held.run {
            RUN_ACCEL
        } else {
            WALK_ACCEL
        };
        self.velocity.x = approach(self.velocity.x, target, rate * dt);
        // At a run, a low step is not walked up but tripped over
        if self.velocity.x.abs() >= RUNNING {
            let step = collision::move_x(solids, self.position, self.velocity.x * dt, self.height(), true);
            if step.feet.y - self.position.y >= TRIP_RISE {
                // his toe catches the step: he pitches over it and the ragdoll takes him (the same slide as the physics gives it)
                self.position = step.feet;
                self.facing = self.velocity.x.signum();
                self.enter(State::Trip);
                events.push(Event::Tripped);
                return;
            }
        }
        self.walk(solids, dt);
    }

    fn skid(&mut self, solids: &[Solid], input: &Controls, dt: f32) {
        self.velocity.x = approach(self.velocity.x, 0.0, RUN_SPEED / SKID_TIME * dt);
        if self.time >= SKID_TIME {
            self.facing = -self.facing;
            // still holding the new way (running): he is off again, not standing
            let held = input.held.x as f32;
            self.velocity.x = if held == self.facing && input.held.run { held * SKID_EXIT } else { 0.0 };
            self.enter(State::Ground);
        }
        self.walk(solids, dt);
    }

    /// Moves along the ground: up and down small steps, off edges into a fall.
    fn walk(&mut self, solids: &[Solid], dt: f32) {
        let height = self.height();
        let slide = collision::move_x(solids, self.position, self.velocity.x * dt, height, true);
        self.position = slide.feet;
        if slide.blocked {
            self.velocity.x = 0.0;
        }
        match collision::ground_below(solids, self.position, self.position.y - STEP_HEIGHT) {
            Some(top) => self.position.y = top,
            None => {
                self.prone_air = self.is_prone();
                self.takeoff_y = self.position.y;
                self.apex_y = self.position.y;
                self.velocity.y = 0.0;
                self.coyote = COYOTE;
                self.enter(State::Fall);
            }
        }
    }

    /// What Up does on the ground, in the spec's order. Returns whether he did anything.
    fn press_up(&mut self, solids: &[Solid], input: &Controls, events: &mut Vec<Event>) -> bool {
        let speed = self.velocity.x.abs();
        if speed < STILL {
            // A direction held with Up turns him before he looks for a ledge.
            if input.held.x != 0 {
                self.facing = input.held.x as f32;
            }
            if let Some(ledge) = collision::find_ledge(solids, self.position, self.facing, -0.05, CLIMB_REACH, CLIMB_MIN, CLIMB_MAX)
                && self.climb(solids, ledge, false, events)
            {
                return true;
            }
            self.jump(JumpKind::Standing, events);
        } else {
            let kind = if speed >= RUNNING { JumpKind::Long } else { JumpKind::Walk };
            self.facing = self.velocity.x.signum();
            self.jump(kind, events);
        }
        true
    }

    fn jump(&mut self, kind: JumpKind, events: &mut Vec<Event>) {
        let (speed, rise, _, _) = kind.arc();
        // From a coyote jump the arc still starts at the height he left.
        if self.state != State::Fall {
            self.takeoff_y = self.position.y;
        }
        self.apex_y = self.position.y;
        self.velocity = Vec2::new(self.facing * speed, rise);
        self.up_buffer = 0.0;
        self.coyote = 0.0;
        self.prone_air = false;
        self.enter(State::Jump(kind));
        events.push(Event::Jumped(kind));
    }

    /// Starts pulling up onto `ledge`, if there is room to stand on top of it.
    fn climb(&mut self, solids: &[Solid], ledge: Ledge, caught: bool, events: &mut Vec<Event>) -> bool {
        let to = Vec2::new(ledge.corner.x + self.facing * (HALF_WIDTH + 0.05), ledge.corner.y);
        if !collision::is_free(solids, to, STAND_HEIGHT) {
            return false;
        }
        let from = self.position;
        self.velocity = Vec2::ZERO;
        self.up_buffer = 0.0;
        self.enter(State::Climb { from, to, caught });
        events.push(Event::StartedClimb { caught });
        true
    }

    // ------------------------------------------------------------------ crawling

    fn crawl(&mut self, solids: &[Solid], input: &Controls, dt: f32, events: &mut Vec<Event>) {
        if input.up_pressed {
            self.up_buffer = 0.0;
            self.velocity = Vec2::ZERO;
            if collision::is_free(solids, self.position, STAND_HEIGHT) {
                self.enter(State::StandingUp);
                events.push(Event::StoodUp);
            } else {
                self.enter(State::Bump);
                events.push(Event::Bumped);
            }
            return;
        }
        let wanted = input.held.x as f32;
        if wanted != 0.0 {
            self.facing = wanted;
        }
        self.velocity.x = wanted * CRAWL_SPEED;
        self.walk(solids, dt);
    }

    // ------------------------------------------------------------------ in the air

    fn airborne(&mut self, solids: &[Solid], gravity: f32, jump: Option<JumpKind>, dt: f32, events: &mut Vec<Event>) {
        let height = self.height();
        // The arc is exact for a constant gravity, whatever the time step.
        let dy = self.velocity.y * dt - 0.5 * gravity * dt * dt;
        self.velocity.y = (self.velocity.y - gravity * dt).max(-MAX_FALL_SPEED);

        let slide = collision::move_x(solids, self.position, self.velocity.x * dt, height, false);
        self.position.x = slide.feet.x;

        let from_y = self.position.y;
        let mut y = from_y + dy;
        if dy > 0.0
            && let Some(under) = collision::ceiling_hit(solids, Vec2::new(self.position.x, y), from_y, height)
        {
            y = under - height;
            self.velocity.y = 0.0;
        }

        if let Some(kind) = jump
            && self.try_catch(solids, kind, slide.blocked, events)
        {
            return;
        }
        if slide.blocked {
            self.velocity.x = 0.0;
        }

        if y <= from_y
            && let Some(top) = collision::ground_below(solids, Vec2::new(self.position.x, from_y), y)
        {
            self.position.y = top;
            self.land(events);
            return;
        }
        self.position.y = y;
        self.apex_y = self.apex_y.max(y);
    }

    /// Catches a ledge his hands pass. A caught ledge is always climbed straight onto.
    fn try_catch(&mut self, solids: &[Solid], kind: JumpKind, hit_wall: bool, events: &mut Vec<Event>) -> bool {
        let limit = kind.arc().3;
        // A standing jump reaches as far ahead as a climb; a moving one only what its hands pass.
        let reach = if kind == JumpKind::Standing { CLIMB_REACH } else { HAND_SLACK };
        // Rising, he only grabs what he would otherwise run into (or, standing, what is above him).
        if self.velocity.y > 0.0 && !hit_wall && kind != JumpKind::Standing {
            return false;
        }
        // Below the ledge top (else he lands on it), with it within his hands' reach.
        let Some(ledge) = collision::find_ledge(solids, self.position, self.facing, -0.15, reach, 0.05, HAND_REACH + HAND_SLACK)
        else {
            return false;
        };
        let above_takeoff = ledge.corner.y - self.takeoff_y;
        if above_takeoff > limit + 1e-3 {
            return false;
        }
        // Only the long jump (and a leap from a vine) catches ledges below where it started.
        if above_takeoff < -1e-3 && !matches!(kind, JumpKind::Long | JumpKind::Vine) {
            return false;
        }
        self.climb(solids, ledge, true, events)
    }

    fn land(&mut self, events: &mut Vec<Event>) {
        let drop = self.apex_y - self.position.y;
        self.velocity.y = 0.0;
        let prone = std::mem::take(&mut self.prone_air);
        if drop > DEADLY_FALL {
            self.kill(events);
        } else if drop >= HARD_FALL {
            self.velocity = Vec2::ZERO;
            self.enter(State::Stumble);
            events.push(Event::HardLanded);
        } else {
            self.enter(if prone { State::Crawl } else { State::Ground });
            events.push(Event::Landed);
        }
    }
}
