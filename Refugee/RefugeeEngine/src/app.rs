//! The engine's application base. A game implements [`App`] and passes it to [`crate::run`].

use std::rc::Rc;

use crate::{AppTheme, DefaultTheme, GameAudio, Graphics, Input, SmartDraw};

/// How the main window is presented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowMode {
    /// A normal window with the configured resolution.
    Windowed,
    /// Borderless fullscreen on the current monitor at its desktop resolution.
    Fullscreen,
}

/// Startup settings an [`App`] gives the engine.
#[derive(Debug, Clone)]
pub struct AppConfig {
    /// Window title.
    pub title: String,
    /// Window resolution in pixels (used in windowed mode).
    pub width: u32,
    pub height: u32,
    pub window_mode: WindowMode,
    /// Sync presentation to the display refresh rate. When off, the engine uses
    /// IMMEDIATE (tearing allowed) or, if unsupported, MAILBOX presentation.
    pub vsync: bool,
    /// Background clear color, linear RGBA.
    pub clear_color: [f32; 4],
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            title: "RefugeeEngine".into(),
            width: 1280,
            height: 720,
            window_mode: WindowMode::Windowed,
            vsync: true,
            clear_color: [0.01, 0.02, 0.05, 1.0],
        }
    }
}

/// Implemented by the game. The engine owns the window, renderer and main loop,
/// and calls into the app at the right points.
pub trait App {
    /// Startup settings: title, resolution, fullscreen, vsync. Called once before
    /// the window is created.
    fn config(&self) -> AppConfig {
        AppConfig::default()
    }

    /// The look of the UI: colors, sizes, fonts and how widgets are drawn. Called once, after
    /// the renderer exists (so fonts can be loaded with `gfx`) and before `start`. The
    /// engine keeps the theme and gives it to every [`GameUI`](crate::GameUI) made with
    /// `ctx.theme()`. The default is a plain grey theme without text.
    fn create_theme(&mut self, _gfx: &Graphics) -> Rc<dyn AppTheme> {
        Rc::new(DefaultTheme)
    }

    /// Called once, after the window, renderer, audio and theme have been created. Load GPU
    /// resources (e.g. [`Tex2D`](crate::Tex2D)) here using `gfx`, and sounds with `audio`.
    /// `audio` and `theme` are cheap handles you may keep; drop them (and any sounds) in
    /// `shutdown`.
    fn start(&mut self, _gfx: &Graphics, _audio: &GameAudio, _theme: &Rc<dyn AppTheme>) {}

    /// Called every frame, before rendering, with this frame's input.
    fn update(&mut self, _input: &Input) {}

    /// Polled every frame before rendering; return `true` to get a [`Screenshot`] of that
    /// frame, delivered to [`on_screenshot`](Self::on_screenshot) right after it is drawn.
    fn wants_screenshot(&mut self) -> bool {
        false
    }

    /// The screenshot asked for with `wants_screenshot`.
    fn on_screenshot(&mut self, _shot: &crate::Screenshot) {}

    /// Polled every frame after `update`; return `true` to close the game.
    fn wants_exit(&self) -> bool {
        false
    }

    /// Called every frame before the frame's render pass starts, with the frame's command
    /// buffer open. Use it for work that renders to other targets, such as shadow maps.
    fn pre_draw(&mut self, _frame: &crate::PreFrame) {}

    /// Called every frame after `update`. Draw the frame with `sd`:
    /// `sd.begin()`, any number of draw calls, then `sd.flush()`.
    fn draw(&mut self, _sd: &mut SmartDraw) {}

    /// Called every frame before the frame is drawn, with the post-process chain: switch its
    /// effects on or off here (see [`PostStack::get_mut`]).
    fn post_process(&mut self, _post: &mut crate::post::PostStack) {}

    /// Called every frame after the scene and its post processes, on top of them: draw the UI
    /// with `sd` (begin, draw, flush). The post processes do not touch what is drawn here.
    fn draw_overlay(&mut self, _sd: &mut SmartDraw) {}

    /// Called once when the app is closing, before the renderer is destroyed.
    /// Drop every GPU resource you hold (textures, ...) here.
    fn shutdown(&mut self) {}
}
