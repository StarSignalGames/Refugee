//! Input state, refreshed by the engine and handed to [`App::update`](crate::App::update).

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
    mouse_inside: bool,
    down: [bool; MouseButton::COUNT],
    pressed: [bool; MouseButton::COUNT],
    released: [bool; MouseButton::COUNT],
    scroll: f32,
    delta_time: f32,
    window_size: (f32, f32),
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

    // ---- engine-side updates ----------------------------------------------------------

    pub(crate) fn set_mouse_position(&mut self, x: f32, y: f32) {
        self.mouse = (x, y);
        self.mouse_inside = true;
    }

    pub(crate) fn set_mouse_inside(&mut self, inside: bool) {
        self.mouse_inside = inside;
    }

    pub(crate) fn set_button(&mut self, button: MouseButton, is_down: bool) {
        let i = button.index();
        if is_down && !self.down[i] {
            self.pressed[i] = true;
        } else if !is_down && self.down[i] {
            self.released[i] = true;
        }
        self.down[i] = is_down;
    }

    pub(crate) fn add_scroll(&mut self, delta: f32) {
        self.scroll += delta;
    }

    pub(crate) fn set_window_size(&mut self, width: u32, height: u32) {
        self.window_size = (width as f32, height as f32);
    }

    pub(crate) fn begin_frame(&mut self, delta_time: f32) {
        self.delta_time = delta_time;
    }

    /// Clears the one-frame events once the app has seen them.
    pub(crate) fn end_frame(&mut self) {
        self.pressed = Default::default();
        self.released = Default::default();
        self.scroll = 0.0;
    }
}
