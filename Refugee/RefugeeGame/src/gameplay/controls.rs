//! The player's actions, from keyboard or gamepad. Gameplay reads only [`Controls`].

use nano_engine::{Input, KeyCode};

/// How far a stick must be pushed to count.
const STICK_MOVE: f32 = 0.25;
const STICK_UP_DOWN: f32 = 0.6;
const TRIGGER: f32 = 0.35;

/// What is held this frame.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Held {
    /// -1 left, 0, 1 right.
    pub x: i8,
    pub run: bool,
    pub up: bool,
    pub down: bool,
    pub pause: bool,
    pub confirm: bool,
}

/// This frame's actions: what is held, and what went down just now.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Controls {
    pub held: Held,
    pub up_pressed: bool,
    pub down_pressed: bool,
    pub pause_pressed: bool,
    pub confirm_pressed: bool,
}

impl Controls {
    /// Held `now`, having held `before` last frame.
    pub fn from_held(before: Held, now: Held) -> Self {
        Self {
            held: now,
            up_pressed: now.up && !before.up,
            down_pressed: now.down && !before.down,
            pause_pressed: now.pause && !before.pause,
            confirm_pressed: now.confirm && !before.confirm,
        }
    }

    pub fn any(&self) -> bool {
        self.held.x != 0 || self.held.up || self.held.down
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Keyboard,
    Gamepad,
}

/// Turns engine input into [`Controls`], remembering what was held and which device was used last (for the prompts).
#[derive(Debug)]
pub struct ControlReader {
    before: Option<Held>,
    pub device: Device,
}

impl Default for ControlReader {
    fn default() -> Self {
        Self { before: None, device: Device::Keyboard }
    }
}

impl ControlReader {
    pub fn read(&mut self, input: &Input) -> Controls {
        let key = |keys: &[KeyCode]| keys.iter().any(|&k| input.key_down(k));
        let left = key(&[KeyCode::KeyA, KeyCode::ArrowLeft]);
        let right = key(&[KeyCode::KeyD, KeyCode::ArrowRight]);
        let keys = Held {
            x: right as i8 - left as i8,
            run: key(&[KeyCode::ShiftLeft, KeyCode::ShiftRight]),
            up: key(&[KeyCode::KeyW, KeyCode::ArrowUp]),
            down: key(&[KeyCode::KeyS, KeyCode::ArrowDown]),
            pause: key(&[KeyCode::Escape]),
            confirm: key(&[KeyCode::Enter, KeyCode::Space]),
        };
        let pad = input.gamepad();
        let (sx, sy) = pad.left_stick;
        let stick_x = if sx.abs() > STICK_MOVE { sx.signum() } else { 0.0 };
        let pad_x = if pad.dpad.0 != 0.0 { pad.dpad.0 } else { stick_x };
        let pad = Held {
            x: pad_x as i8,
            run: pad.right_trigger > TRIGGER,
            up: pad.dpad.1 > 0.5 || sy > STICK_UP_DOWN,
            down: pad.dpad.1 < -0.5 || sy < -STICK_UP_DOWN,
            pause: pad.start,
            confirm: pad.south,
        };
        if keys != Held::default() {
            self.device = Device::Keyboard;
        } else if pad != Held::default() {
            self.device = Device::Gamepad;
        }
        let now = Held {
            x: if keys.x != 0 { keys.x } else { pad.x },
            run: keys.run || pad.run,
            up: keys.up || pad.up,
            down: keys.down || pad.down,
            pause: keys.pause || pad.pause,
            confirm: keys.confirm || pad.confirm,
        };
        // On the first frame nothing counts as newly pressed: a key held from the screen before (a skip) does nothing.
        let controls = Controls::from_held(self.before.unwrap_or(now), now);
        self.before = Some(now);
        controls
    }
}
