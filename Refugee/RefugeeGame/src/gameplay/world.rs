//! A level being played: the player, the camera and the level's rules (wake-up, checkpoints, death, shards, prompts).

use nano_engine::glam::Vec2;

use super::camera::CameraRig;
use super::collision;
use super::controls::Controls;
use super::level::{Level, PromptKind, PromptWhen};
use super::player::{Event, JumpKind, Player, State};
use super::vine::{self, Closest, Rope};

/// The fixed simulation step.
pub const STEP: f32 = 1.0 / 120.0;
/// The most simulated in one frame, so a hitch does not leap.
const MAX_FRAME: f32 = 0.1;
/// The wake-up before the player has control.
pub const WAKE_TIME: f32 = 4.0;
// Death: a hit reaction, a fade to black, the respawn, a fade back in.
const HIT_TIME: f32 = 0.25;
const FADE_TIME: f32 = 0.4;
/// A Memory Shard's flight to his hand, and the white flash as it plays.
pub const SHARD_FLIGHT: f32 = 1.2;
pub const SHARD_FLASH: f32 = 1.5;
/// A vine is caught when it passes this near his hands (or his arms, reaching up from the chest).
const GRAB_REACH: f32 = 0.45;
/// Where on him a vine can be caught: heights above his feet, from the chest up to his raised hands.
const GRAB_HEIGHTS: [f32; 4] = [1.2, 1.5, 1.8, 2.1];
/// After letting go, no vine is caught again for this long.
const REGRAB_TIME: f32 = 0.45;
/// Up is not taken as letting go this soon after the grab (the press that made the jump may still be held in the buffer).
const HOLD_MIN: f32 = 0.15;
/// The leap off a vine: added up, and along the way he is swinging.
const LEAP_UP: f32 = 3.0;
const LEAP_ON: f32 = 1.2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ShardState {
    Waiting,
    /// Seconds into its flight.
    Flying(f32),
    /// Seconds since he took it.
    Collected(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WorldEvent {
    Player(Event),
    ShardCollected(u32),
    BloomActivated(u32),
    Respawned,
}

pub struct World {
    pub level: Level,
    pub player: Player,
    pub camera: CameraRig,
    /// Seconds of play.
    pub time: f32,
    /// Seconds left of the wake-up; the player has no control until it is 0.
    pub wake: f32,
    /// Seconds since the death, while dead (and for the fade back in).
    death: Option<f32>,
    pub checkpoint: Vec2,
    /// When each rest bloom was activated, by index in the level.
    pub blooms: Vec<Option<f32>>,
    pub shards: Vec<ShardState>,
    /// The vines, simulated (in the level's order).
    pub vines: Vec<Rope>,
    /// Seconds until a vine can be caught again.
    regrab: f32,
    /// Which prompts have been acted on.
    done: Vec<PromptKind>,
    /// The prompt to show.
    pub prompt: Option<PromptKind>,
    idle: f32,
    leftover: f32,
    pending: Controls,
}

impl World {
    pub fn new(level: Level) -> Self {
        let player = Player::new(level.spawn, level.facing);
        Self {
            camera: CameraRig::new(&player),
            checkpoint: level.spawn,
            blooms: vec![None; level.rest_blooms.len()],
            shards: vec![ShardState::Waiting; level.shards.len()],
            vines: level.vines.iter().map(Rope::new).collect(),
            regrab: 0.0,
            player,
            level,
            time: 0.0,
            wake: WAKE_TIME,
            death: None,
            done: Vec::new(),
            prompt: None,
            idle: 0.0,
            leftover: 0.0,
            pending: Controls::default(),
        }
    }

    pub fn waking(&self) -> bool {
        self.wake > 0.0
    }

    pub fn shards_collected(&self) -> usize {
        self.shards.iter().filter(|s| matches!(s, ShardState::Collected(_))).count()
    }

    /// How black the screen is (0 clear, 1 black), from a death or the respawn after it.
    pub fn fade(&self) -> f32 {
        match self.death {
            Some(t) if t < HIT_TIME => 0.0,
            Some(t) if t < HIT_TIME + FADE_TIME => (t - HIT_TIME) / FADE_TIME,
            Some(t) => (1.0 - (t - HIT_TIME - FADE_TIME) / FADE_TIME).max(0.0),
            None => 0.0,
        }
    }

    /// The white of a Memory Shard playing (0 none).
    pub fn flash(&self) -> f32 {
        self.shards
            .iter()
            .filter_map(|s| match s {
                ShardState::Collected(t) if *t < SHARD_FLASH => Some(1.0 - t / SHARD_FLASH),
                _ => None,
            })
            .fold(0.0, f32::max)
    }

    /// Advances by a frame of `dt` seconds.
    pub fn update(&mut self, input: &Controls, dt: f32) -> Vec<WorldEvent> {
        let mut events = Vec::new();
        // A press is kept until a step has seen it (a frame may be shorter than a step).
        let pressed = (self.pending.up_pressed, self.pending.down_pressed);
        self.pending = *input;
        self.pending.up_pressed |= pressed.0;
        self.pending.down_pressed |= pressed.1;

        self.leftover = (self.leftover + dt.min(MAX_FRAME)).min(MAX_FRAME);
        while self.leftover >= STEP {
            self.leftover -= STEP;
            let controls = self.pending;
            self.step(&controls, &mut events);
            self.pending.up_pressed = false;
            self.pending.down_pressed = false;
        }
        events
    }

    fn step(&mut self, input: &Controls, events: &mut Vec<WorldEvent>) {
        self.time += STEP;
        self.idle = if input.any() { 0.0 } else { self.idle + STEP };
        let mut player_events = Vec::new();
        self.regrab = (self.regrab - STEP).max(0.0);
        for rope in &mut self.vines {
            rope.step(STEP);
        }

        if self.wake > 0.0 {
            self.wake = (self.wake - STEP).max(0.0);
            self.idle = 0.0;
        } else if let Some(t) = self.death {
            let t = t + STEP;
            let respawn = HIT_TIME + FADE_TIME;
            if self.player.state == State::Dead && t >= respawn {
                self.player = Player::new(self.checkpoint, self.player.facing);
                self.camera = CameraRig::new(&self.player);
                events.push(WorldEvent::Respawned);
            }
            self.death = (t < respawn + FADE_TIME).then_some(t);
            if self.player.state != State::Dead {
                self.player.step(&self.level.solids, input, STEP, &mut player_events);
            }
        } else {
            self.player.step(&self.level.solids, input, STEP, &mut player_events);
            self.swing(input, &mut player_events);
            let body = collision::body(self.player.position, self.player.height());
            if self.player.position.y < self.level.kill_plane || self.level.kills.iter().any(|k| k.overlaps(&body)) {
                self.player.kill(&mut player_events);
            }
        }
        // a vine whose rider is gone (dead, respawned) lets him go
        let riding = match self.player.state {
            State::Swing { vine } => Some(vine),
            _ => None,
        };
        for (index, rope) in self.vines.iter_mut().enumerate() {
            if rope.has_rider() && riding != Some(index) {
                rope.detach();
            }
        }
        if self.death.is_none() && self.player.state == State::Dead {
            self.death = Some(0.0);
        }

        self.triggers(events);
        self.note_actions(&player_events);
        events.extend(player_events.into_iter().map(WorldEvent::Player));
        self.prompt = self.current_prompt();
        self.camera.update(&self.player, &self.level.camera_zones, STEP);
    }

    /// The vines and him: catching one in the air, being carried by it, letting go.
    fn swing(&mut self, input: &Controls, events: &mut Vec<Event>) {
        let player = &mut self.player;
        if let State::Swing { vine: index } = player.state {
            let rope = &mut self.vines[index];
            let held = input.held.x as f32;
            rope.pump = held;
            let Some((com, velocity, tilt)) = rope.rider() else {
                player.leave_vine(player.velocity, false, events);
                return;
            };
            // his feet hang from his centre along his body
            let up = Vec2::new(-tilt.sin(), tilt.cos());
            let feet = com - up * vine::RIDER_COM;
            let last = player.position;
            if !collision::is_free(&self.level.solids, feet, player.height()) {
                // swung into the level: he lets go where he was, his speed lost to the knock
                rope.detach();
                player.ride(last, Vec2::ZERO, 0.0);
                player.leave_vine(Vec2::new(0.0, velocity.y.min(0.0)), false, events);
                self.regrab = REGRAB_TIME;
                return;
            }
            player.ride(feet, velocity, tilt);
            if player.time >= HOLD_MIN && (input.up_pressed || input.down_pressed) {
                let leap = input.up_pressed;
                let mut velocity = rope.detach().unwrap_or(velocity);
                rope.pump = 0.0;
                if leap {
                    let on = if held != 0.0 { held } else if velocity.x.abs() > 0.5 { velocity.x.signum() } else { player.facing };
                    velocity += Vec2::new(on * LEAP_ON, LEAP_UP);
                }
                player.ride(feet, velocity, 0.0);
                player.leave_vine(velocity, leap, events);
                self.regrab = REGRAB_TIME;
            }
            return;
        }
        if !player.can_grab() || self.regrab > 0.0 {
            return;
        }
        // the nearest vine passing his chest, arms or hands
        let mut best: Option<(usize, Closest)> = None;
        for (index, rope) in self.vines.iter().enumerate() {
            for h in GRAB_HEIGHTS {
                let at = player.position + Vec2::new(player.facing * 0.1, h);
                let hit = rope.closest(at);
                if hit.distance <= GRAB_REACH && best.as_ref().is_none_or(|(_, b)| hit.distance < b.distance) {
                    best = Some((index, hit));
                }
            }
        }
        let Some((index, hold)) = best else { return };
        // his hands close on the vine above his centre (never below it: he does not hang upside down)
        let com = player.position + Vec2::new(0.0, vine::RIDER_COM);
        if hold.point.y < com.y + 0.1 {
            return;
        }
        self.vines[index].attach(&hold, com, player.velocity);
        player.grab_vine(index, events);
    }

    fn triggers(&mut self, events: &mut Vec<WorldEvent>) {
        let body = collision::body(self.player.position, self.player.height());
        let alive = self.player.state != State::Dead && self.wake <= 0.0;
        for (index, shard) in self.level.shards.iter().enumerate() {
            self.shards[index] = match self.shards[index] {
                ShardState::Waiting if alive && shard.trigger.overlaps(&body) => ShardState::Flying(0.0),
                ShardState::Waiting => ShardState::Waiting,
                ShardState::Flying(t) if t + STEP >= SHARD_FLIGHT => {
                    events.push(WorldEvent::ShardCollected(shard.id));
                    ShardState::Collected(0.0)
                }
                ShardState::Flying(t) => ShardState::Flying(t + STEP),
                ShardState::Collected(t) => ShardState::Collected(t + STEP),
            };
        }
        for (index, bloom) in self.level.rest_blooms.iter().enumerate() {
            if alive && self.blooms[index].is_none() && bloom.rect.overlaps(&body) {
                self.blooms[index] = Some(self.time);
                self.checkpoint = bloom.position;
                events.push(WorldEvent::BloomActivated(bloom.id));
            }
        }
    }

    /// Remembers which moves he has made, so their prompts are not shown again.
    fn note_actions(&mut self, events: &[Event]) {
        let mut note = |kind| {
            if !self.done.contains(&kind) {
                self.done.push(kind);
            }
        };
        for event in events {
            match event {
                Event::Jumped(JumpKind::Standing) => note(PromptKind::Jump),
                Event::Jumped(JumpKind::Walk) => note(PromptKind::WalkJump),
                Event::Jumped(JumpKind::Long) => note(PromptKind::LongJump),
                Event::StartedClimb { caught: false } => note(PromptKind::Climb),
                Event::WentProne => note(PromptKind::Crawl),
                Event::StoodUp => note(PromptKind::Stand),
                _ => {}
            }
        }
        if self.wake <= 0.0 && self.player.velocity.x.abs() > 1.0 {
            note(PromptKind::Walk);
        }
        if self.player.velocity.x.abs() > 4.5 && matches!(self.player.state, State::Ground) {
            note(PromptKind::Run);
        }
    }

    fn current_prompt(&self) -> Option<PromptKind> {
        if self.wake > 0.0 || self.death.is_some() {
            return None;
        }
        let body = collision::body(self.player.position, self.player.height());
        let crawling = self.player.is_prone();
        self.level
            .prompts
            .iter()
            .find(|p| {
                let fits = match p.when {
                    PromptWhen::Any => true,
                    PromptWhen::Standing => !crawling,
                    PromptWhen::Crawling => crawling,
                };
                fits && !self.done.contains(&p.kind) && self.idle >= p.idle && p.rect.overlaps(&body)
            })
            .map(|p| p.kind)
    }
}
