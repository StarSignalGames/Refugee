// Console subsystem: the game always runs with a console window for log output
// alongside the Vulkan window.
#![windows_subsystem = "console"]

use std::path::Path;
use std::rc::Rc;

use nano_engine::{
    App, AppConfig, AppState, AppTheme, GameAudio, Graphics, Input, PostStack, PreFrame,
    SmartDraw, StateStack, Version, WindowMode,
};

use refugee_game::states::{StateGameplay, StateIntroCine, StateLogo, StateMainMenu};
use refugee_game::theme::ThemeRefugee;

/// Game version, baked in at build time from `version.json`.
const VERSION_JSON: &str = include_str!("../version.json");

/// The main game class. It runs a stack of states; only the top one is active.
struct Refugee {
    version: Version,
    states: Option<StateStack>,
    audio: Option<GameAudio>,
}

impl Refugee {
    fn new() -> Self {
        let version = Version::from_json(VERSION_JSON).expect("version.json is invalid");
        Self { version, states: None, audio: None }
    }

    /// Starts `path` (wav or mp3) as the looping background music, replacing the current
    /// track. Starting the track that is already playing changes nothing.
    #[allow(dead_code)] // states start music through their StateContext
    fn start_music(&self, path: impl AsRef<Path>) {
        if let Some(audio) = &self.audio {
            if let Err(e) = audio.start_music(path.as_ref()) {
                eprintln!("[audio] cannot play '{}': {e}", path.as_ref().display());
            }
        }
    }

    /// Stops the background music.
    #[allow(dead_code)] // states stop music through their StateContext
    fn stop_music(&self) {
        if let Some(audio) = &self.audio {
            audio.stop_music();
        }
    }

    /// Makes `state` the active state; the current one stays underneath.
    fn push_state(&mut self, state: impl AppState + 'static) {
        if let Some(states) = &mut self.states {
            states.push(state);
        }
    }

    /// Removes the active state and returns to the previous one. Popping the last state
    /// closes the game.
    #[allow(dead_code)] // states pop themselves through their StateContext
    fn pop_state(&mut self) {
        if let Some(states) = &mut self.states {
            states.pop();
        }
    }
}

impl App for Refugee {
    fn config(&self) -> AppConfig {
        AppConfig {
            title: format!("Refugee {}", self.version),
            // A 1640x960 window for now (the title bar shows the frame rate); WindowMode::Fullscreen is borderless at the
            // desktop resolution.
            width: 1640,
            height: 960,
            window_mode: WindowMode::Windowed,
            vsync: false,
            // The logos are on black.
            clear_color: [0.0, 0.0, 0.0, 1.0],
            ..Default::default()
        }
    }

    fn create_theme(&mut self, gfx: &Graphics) -> Rc<dyn AppTheme> {
        Rc::new(ThemeRefugee::new(gfx))
    }

    fn start(&mut self, gfx: &Graphics, audio: &GameAudio, theme: &Rc<dyn AppTheme>) {
        println!("Hello Refugee");
        self.audio = Some(audio.clone());
        self.states = Some(StateStack::new(gfx, audio, theme));
        // REFUGEE_LEVEL=<folder of assets/levels> goes straight into a level (see states/gameplay.rs), and
        // REFUGEE_CINE=1 straight to the opening cinematic (see states/intro_cine.rs).
        if let Ok(level) = std::env::var("REFUGEE_LEVEL") {
            self.push_state(StateMainMenu::new());
            self.push_state(StateGameplay::new(level));
        } else if std::env::var_os("REFUGEE_MENU").is_some() || std::env::var_os("REFUGEE_MENU_SHOTS").is_some() {
            self.push_state(StateMainMenu::new()); // straight to the main menu (REFUGEE_MENU_SHOTS: see states/main_menu.rs)
        } else if std::env::var_os("REFUGEE_CINE").is_some() {
            self.push_state(StateMainMenu::new());
            self.push_state(StateIntroCine::new());
        } else {
            self.push_state(StateLogo::new());
        }
    }

    fn update(&mut self, input: &Input) {
        if let Some(states) = &mut self.states {
            states.update(input);
        }
    }

    fn wants_screenshot(&mut self) -> bool {
        self.states.as_mut().is_some_and(StateStack::take_screenshot_request)
    }

    fn on_screenshot(&mut self, shot: &nano_engine::Screenshot) {
        if let Some(states) = &mut self.states {
            states.deliver_screenshot(shot);
        }
    }

    fn wants_exit(&self) -> bool {
        self.states.as_ref().is_some_and(StateStack::is_empty)
    }

    fn post_process(&mut self, post: &mut PostStack) {
        if let Some(states) = &mut self.states {
            states.post_process(post);
        }
    }

    fn pre_draw(&mut self, frame: &PreFrame) {
        if let Some(states) = &mut self.states {
            states.pre_render(frame);
        }
    }

    fn draw(&mut self, sd: &mut SmartDraw) {
        sd.begin();
        if let Some(states) = &mut self.states {
            states.render(sd);
        }
        sd.flush();
    }

    fn draw_overlay(&mut self, sd: &mut SmartDraw) {
        // Over the scene and its post processes, untouched by them: the UI and the narration text.
        sd.begin();
        if let Some(states) = &mut self.states {
            states.render_overlay(sd);
        }
        sd.flush();
    }

    fn shutdown(&mut self) {
        // States hold GPU resources: end them before the engine tears down Vulkan.
        if let Some(mut states) = self.states.take() {
            states.shutdown();
        }
        self.stop_music();
        self.audio = None;
    }
}

fn main() {
    nano_engine::run(Refugee::new());
}
