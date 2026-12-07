//! The transport of a cinematic being previewed (the Cine Viewer): Space pauses and resumes, A held goes back and D held
//! goes forward, at three times the speed while playing and twice while paused. Z zooms in 4x and out again, the mouse
//! choosing where. The game itself plays its cinematics straight through and never makes one of these.

use nano_engine::glam::Quat;
use nano_engine::scene::{NodeId, SceneGraph};
use nano_engine::{Color, Font, Graphics, Input, KeyCode, Music, Rect, SmartDraw};

/// How fast A and D move through a cinematic, as multiples of its own speed.
pub const SPEED_PLAYING: f32 = 3.0;
pub const SPEED_PAUSED: f32 = 2.0;
/// The most one frame counts for, so a hitch does not leap through the cinematic.
const MAX_STEP: f32 = 0.1;
/// How far Z zooms in.
pub const ZOOM: f32 = 4.0;

/// The transport's keys, as held this frame, and where the mouse is.
#[derive(Debug, Clone, Copy, Default)]
pub struct Keys {
    pub pause: bool,
    pub back: bool,
    pub forward: bool,
    pub zoom: bool,
    /// The mouse over the picture, -1..1 right and up from its middle; `None` outside the window.
    pub mouse: Option<(f32, f32)>,
}

impl Keys {
    pub fn of(input: &Input) -> Self {
        Self {
            pause: input.key_down(KeyCode::Space),
            back: input.key_down(KeyCode::KeyA),
            forward: input.key_down(KeyCode::KeyD),
            zoom: input.key_down(KeyCode::KeyZ),
            mouse: input.mouse_in_window().then(|| {
                let ((x, y), (w, h)) = (input.mouse_position(), input.window_size());
                let along = |v: f32, size: f32| (v / size.max(1.0) * 2.0 - 1.0).clamp(-1.0, 1.0);
                (along(x, w), -along(y, h))
            }),
        }
    }
}

/// What the cinematic's clock does this frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Move {
    /// Plays on as usual.
    Play,
    /// Stands still.
    Hold,
    /// Goes to this time (seconds).
    Jump(f32),
}

/// The 4x zoom. It turns the scene's own camera toward the part asked for and narrows its lens, so the zoomed picture
/// is rendered in full detail (not the finished picture blown up) and every effect sees the same camera.
#[derive(Default)]
pub struct Zoom {
    on: bool,
    held: bool,
    /// The mouse's place, -1..1 right and up: at an edge the zoomed picture reaches that edge of the whole one.
    pan: (f32, f32),
    switched: bool,
    moved: bool,
    /// The camera as the scene had it, while it is changed: rotation and field of view.
    saved: Option<(Quat, f32)>,
}

impl Zoom {
    fn step(&mut self, key: bool, mouse: Option<(f32, f32)>) {
        self.switched = key && !self.held;
        self.held = key;
        if self.switched {
            self.on = !self.on;
        }
        let before = self.pan;
        if self.on {
            self.pan = mouse.unwrap_or(self.pan);
        }
        self.moved = self.switched || (self.on && self.pan != before);
    }

    /// Z was pressed this frame: the picture jumps, so nothing from the frame before carries over.
    pub fn switched(&self) -> bool {
        self.switched
    }

    /// The zoomed view changed this frame.
    pub fn moved(&self) -> bool {
        self.moved
    }

    /// Puts the camera back as the scene had it. Call before the scene is posed.
    pub fn restore(&mut self, graph: &mut SceneGraph, camera: NodeId) {
        let Some((rotation, fov_y)) = self.saved.take() else { return };
        let Some(node) = graph.get_mut(camera) else { return };
        node.transform.rotation = rotation;
        if let Some(lens) = node.camera_mut() {
            lens.fov_y = fov_y;
        }
    }

    /// Zooms the posed camera. Call before the graph is updated; `aspect` is the picture's width over its height.
    pub fn apply(&mut self, graph: &mut SceneGraph, camera: NodeId, aspect: f32) {
        if !self.on {
            return;
        }
        let Some(node) = graph.get_mut(camera) else { return };
        let rotation = node.transform.rotation;
        let Some(lens) = node.camera_mut() else { return };
        let fov_y = lens.fov_y;
        let (turn, narrow) = zoomed(fov_y, aspect, self.pan);
        lens.fov_y = narrow;
        node.transform.rotation = rotation * turn;
        self.saved = Some((rotation, fov_y));
    }
}

/// The turn (in the camera's own space, keeping it level) and the field of view that fill the picture with a [`ZOOM`]th
/// of its width and height, placed by `pan`.
fn zoomed(fov_y: f32, aspect: f32, pan: (f32, f32)) -> (Quat, f32) {
    let tall = (fov_y * 0.5).tan();
    let reach = 1.0 - 1.0 / ZOOM;
    let (x, y) = (pan.0 * reach * tall * aspect, pan.1 * reach * tall);
    let turn = Quat::from_rotation_y(-x.atan()) * Quat::from_rotation_x((y / (1.0 + x * x).sqrt()).atan());
    (turn, 2.0 * (tall / ZOOM).atan())
}

#[derive(Default)]
pub struct Transport {
    pub zoom: Zoom,
    paused: bool,
    pause_held: bool,
    /// The speed A or D is moving at (negative: back); 0 when neither is held.
    rate: f32,
    /// The sound was stopped by the transport, and must be brought back to the clock.
    silent: bool,
    font: Option<Font>,
}

impl Transport {
    pub fn load_font(&mut self, gfx: &Graphics) {
        self.font = crate::theme::load_font(gfx, 20.0);
    }

    /// Reads the keys and says what the clock does. `time` and `end` are in seconds.
    pub fn step(&mut self, keys: Keys, time: f32, end: f32, delta: f32) -> Move {
        self.zoom.step(keys.zoom, keys.mouse);
        let pressed = keys.pause && !self.pause_held;
        self.pause_held = keys.pause;
        let mut restart = false;
        if pressed {
            // Space on the last frame plays it again from the start.
            restart = self.paused && time >= end;
            self.paused = !self.paused;
        }
        let direction = f32::from(i8::from(keys.forward) - i8::from(keys.back));
        self.rate = direction * if self.paused { SPEED_PAUSED } else { SPEED_PLAYING };
        if self.rate != 0.0 {
            return Move::Jump((time + self.rate * delta.min(MAX_STEP)).clamp(0.0, end));
        }
        if restart {
            return Move::Jump(0.0);
        }
        if !self.paused && time >= end {
            self.paused = true; // the last frame stays up
        }
        if self.paused { Move::Hold } else { Move::Play }
    }

    /// [`Self::step`], with the sound kept in step: silent unless playing, and picked up from the clock when it plays on.
    pub fn update(&mut self, keys: Keys, time: f32, end: f32, delta: f32, music: Option<&Music>) -> Move {
        let movement = self.step(keys, time, end, delta);
        if let Some(music) = music {
            if movement == Move::Play {
                if self.silent {
                    self.silent = false;
                    music.seek(f64::from(time));
                    music.play();
                }
            } else if !self.silent {
                self.silent = true;
                music.pause();
            }
        }
        movement
    }

    /// The state in words.
    pub fn status(&self) -> String {
        if self.rate != 0.0 {
            format!("{} {}x", if self.rate < 0.0 { "<< Back" } else { ">> Forward" }, self.rate.abs())
        } else if self.paused {
            "Paused".into()
        } else {
            "Playing".into()
        }
    }

    /// A strip along the top: the name, the state, the time, a progress bar and the keys.
    pub fn draw(&self, sd: &mut SmartDraw, title: &str, time: f32, end: f32) {
        let width = sd.width();
        sd.draw_rect(Rect::new(0.0, 0.0, width, 64.0), Color::new(0.0, 0.0, 0.0, 0.55));
        let done = if end > 0.0 { (time / end).clamp(0.0, 1.0) } else { 0.0 };
        sd.draw_rect(Rect::new(0.0, 64.0, width, 4.0), Color::new(0.0, 0.0, 0.0, 0.55));
        sd.draw_rect(Rect::new(0.0, 64.0, width * done, 4.0), Color::from_hex(0x19D3F3));
        let Some(font) = &self.font else { return };
        let clock = |t: f32| format!("{}:{:04.1}", (t / 60.0) as u32, t % 60.0);
        let zoom = if self.zoom.on { "   Zoom 4x" } else { "" };
        let left = format!("{title}   {}   {} / {}{zoom}", self.status(), clock(time), clock(end));
        sd.draw_text(font, &left, 18.0, 8.0, Color::from_hex(0xE6F6FF));
        let help = "Space: pause / play     hold A: back     hold D: forward     Z: zoom (mouse moves)     Esc: list";
        sd.draw_text(font, help, 18.0, 34.0, Color::from_hex(0x8FB4C8));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACE: Keys = Keys { pause: true, back: false, forward: false, zoom: false, mouse: None };
    const BACK: Keys = Keys { pause: false, back: true, forward: false, zoom: false, mouse: None };
    const FORWARD: Keys = Keys { pause: false, back: false, forward: true, zoom: false, mouse: None };
    const NONE: Keys = Keys { pause: false, back: false, forward: false, zoom: false, mouse: None };

    #[test]
    fn space_toggles_once_per_press() {
        let mut t = Transport::default();
        assert_eq!(t.step(NONE, 1.0, 10.0, 0.05), Move::Play);
        assert_eq!(t.step(SPACE, 1.0, 10.0, 0.05), Move::Hold);
        assert_eq!(t.step(SPACE, 1.0, 10.0, 0.05), Move::Hold, "still held: no second toggle");
        assert_eq!(t.step(NONE, 1.0, 10.0, 0.05), Move::Hold);
        assert_eq!(t.step(SPACE, 1.0, 10.0, 0.05), Move::Play);
    }

    #[test]
    fn a_and_d_move_three_times_as_fast_playing_and_twice_paused() {
        let mut t = Transport::default();
        assert_eq!(t.step(FORWARD, 5.0, 10.0, 0.1), Move::Jump(5.0 + 0.3));
        assert_eq!(t.step(BACK, 5.0, 10.0, 0.1), Move::Jump(5.0 - 0.3));
        t.step(SPACE, 5.0, 10.0, 0.1);
        assert_eq!(t.step(FORWARD, 5.0, 10.0, 0.1), Move::Jump(5.0 + 0.2));
        assert_eq!(t.step(BACK, 5.0, 10.0, 0.1), Move::Jump(5.0 - 0.2));
        assert_eq!(t.step(NONE, 5.0, 10.0, 0.1), Move::Hold, "still paused after letting go");
    }

    #[test]
    fn it_stays_inside_the_cinematic_and_stops_at_the_end() {
        let mut t = Transport::default();
        assert_eq!(t.step(BACK, 0.1, 10.0, 0.1), Move::Jump(0.0));
        assert_eq!(t.step(FORWARD, 9.9, 10.0, 0.1), Move::Jump(10.0));
        assert_eq!(t.step(NONE, 10.0, 10.0, 0.1), Move::Hold);
        assert_eq!(t.step(SPACE, 10.0, 10.0, 0.1), Move::Jump(0.0), "space at the end starts again");
        assert_eq!(t.step(NONE, 0.0, 10.0, 0.1), Move::Play);
    }

    #[test]
    fn z_toggles_the_zoom_and_the_mouse_moves_it() {
        let mut zoom = Zoom::default();
        zoom.step(false, Some((0.5, 0.5)));
        assert!(!zoom.on && !zoom.moved());
        zoom.step(true, Some((0.5, -0.5)));
        assert!(zoom.on && zoom.switched() && zoom.pan == (0.5, -0.5));
        zoom.step(true, Some((0.25, 0.0)));
        assert!(zoom.on && !zoom.switched() && zoom.moved(), "held: no second toggle");
        zoom.step(false, None);
        assert_eq!(zoom.pan, (0.25, 0.0), "outside the window: stays put");
        zoom.step(true, None);
        assert!(!zoom.on);
    }

    #[test]
    fn the_zoomed_camera_looks_at_the_part_the_mouse_is_over() {
        let (fov, aspect) = (0.8f32, 1.5f32);
        for pan in [(0.0, 0.0), (1.0, 1.0), (-1.0, 0.4), (0.3, -1.0)] {
            let (turn, narrow) = zoomed(fov, aspect, pan);
            assert!(((narrow * 0.5).tan() * ZOOM - (fov * 0.5).tan()).abs() < 1e-5);
            // the zoomed camera's middle, seen by the unzoomed one
            let ray = turn * nano_engine::glam::Vec3::NEG_Z;
            let tall = (fov * 0.5).tan();
            let (x, y) = (ray.x / -ray.z / (tall * aspect), ray.y / -ray.z / tall);
            let reach = 1.0 - 1.0 / ZOOM;
            assert!((x - pan.0 * reach).abs() < 1e-5 && (y - pan.1 * reach).abs() < 1e-5, "{pan:?}: {x} {y}");
        }
    }
}
