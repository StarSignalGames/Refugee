//! Input state, refreshed by the engine and handed to [`App::update`](crate::App::update).

use std::collections::HashSet;

use crate::gamepad::Gamepad;

pub use winit::keyboard::KeyCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

impl MouseButton {
    pub(crate) const COUNT: usize = 3;

    pub(crate) fn index(self) -> usize {
        self as usize
    }

    pub(crate) const ALL: [MouseButton; Self::COUNT] =
        [MouseButton::Left, MouseButton::Right, MouseButton::Middle];
}

/// A snapshot of input for the current frame. "Pressed"/"released"/"scroll" values are
/// only set for the one frame in which the event happened; "down" lasts while held.
#[derive(Debug, Clone, Default)]
pub struct Input {
    mouse: (f32, f32),
    /// Mouse position at the previous frame, for the per-frame delta.
    last_mouse: (f32, f32),
    mouse_delta: (f32, f32),
    keys: HashSet<KeyCode>,
    mouse_inside: bool,
    down: [bool; MouseButton::COUNT],
    pressed: [bool; MouseButton::COUNT],
    released: [bool; MouseButton::COUNT],
    scroll: f32,
    delta_time: f32,
    window_size: (f32, f32),
    gamepad: Gamepad,
}

impl Input {
    /// Mouse position in window pixels, origin top-left.
    pub fn mouse_position(&self) -> (f32, f32) {
        self.mouse
    }

    /// Whether the mouse cursor is over the window.
    pub fn mouse_in_window(&self) -> bool {
        self.mouse_inside
    }

    /// How far the mouse moved since the previous frame, in pixels.
    pub fn mouse_delta(&self) -> (f32, f32) {
        self.mouse_delta
    }

    /// Keyboard key is currently held (by its physical position, so WASD works on any layout).
    pub fn key_down(&self, key: KeyCode) -> bool {
        self.keys.contains(&key)
    }

    /// Button is currently held.
    pub fn mouse_down(&self, button: MouseButton) -> bool {
        self.down[button.index()]
    }

    /// Button went down this frame.
    pub fn mouse_pressed(&self, button: MouseButton) -> bool {
        self.pressed[button.index()]
    }

    /// Button was released this frame.
    pub fn mouse_released(&self, button: MouseButton) -> bool {
        self.released[button.index()]
    }

    /// Scroll wheel movement this frame (positive = away from the user / up).
    pub fn scroll_delta(&self) -> f32 {
        self.scroll
    }

    /// Seconds since the previous frame.
    pub fn delta_time(&self) -> f32 {
        self.delta_time
    }

    /// Window (render target) size in pixels.
    pub fn window_size(&self) -> (f32, f32) {
        self.window_size
    }

    /// The first connected gamepad's state (all zero when there is none).
    pub fn gamepad(&self) -> &Gamepad {
        &self.gamepad
    }

    // ---- updates --------------------------------------------------------------------------
    //
    // The engine calls these as window events arrive. They are public so tests can build an
    // `Input` by hand ("the mouse moved here, the button went down") and feed it to
    // `GameUI::update` without a real mouse. Call `end_frame` after each simulated frame.

    pub fn set_mouse_position(&mut self, x: f32, y: f32) {
        self.mouse = (x, y);
        self.mouse_inside = true;
    }

    pub fn set_mouse_inside(&mut self, inside: bool) {
        self.mouse_inside = inside;
    }

    pub fn set_button(&mut self, button: MouseButton, is_down: bool) {
        let i = button.index();
        if is_down && !self.down[i] {
            self.pressed[i] = true;
        } else if !is_down && self.down[i] {
            self.released[i] = true;
        }
        self.down[i] = is_down;
    }

    pub fn add_scroll(&mut self, delta: f32) {
        self.scroll += delta;
    }

    pub fn set_key(&mut self, key: KeyCode, is_down: bool) {
        if is_down {
            self.keys.insert(key);
        } else {
            self.keys.remove(&key);
        }
    }

    pub fn set_gamepad(&mut self, gamepad: Gamepad) {
        self.gamepad = gamepad;
    }

    pub fn set_window_size(&mut self, width: u32, height: u32) {
        self.window_size = (width as f32, height as f32);
    }

    pub fn begin_frame(&mut self, delta_time: f32) {
        self.delta_time = delta_time;
        self.mouse_delta = (self.mouse.0 - self.last_mouse.0, self.mouse.1 - self.last_mouse.1);
        self.last_mouse = self.mouse;
    }

    /// Clears the one-frame events once the app has seen them.
    pub fn end_frame(&mut self) {
        self.pressed = Default::default();
        self.released = Default::default();
        self.scroll = 0.0;
    }
}
