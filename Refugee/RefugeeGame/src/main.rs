// Console subsystem: the game always runs with a console window for log output
// alongside the Vulkan window.
#![windows_subsystem = "console"]

mod states;
mod theme;

use std::path::Path;
use std::rc::Rc;

use refugee_engine::{
    App, AppConfig, AppState, AppTheme, GameAudio, Graphics, Input, SmartDraw, StateStack,
    Version, WindowMode,
};

use states::StateIntroVideo;
use theme::ThemeRefugee;

/// Game version, baked in at build time from `version.json`.
const VERSION_JSON: &str = include_str!("../version.json");

/// Asset folder, resolved from the project directory (fine for development builds).
const ASSETS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets");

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
            width: 1280,
            height: 720,
            window_mode: WindowMode::Fullscreen, // borderless, at the desktop resolution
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
        self.push_state(StateIntroVideo::new());
    }

    fn update(&mut self, input: &Input) {
        if let Some(states) = &mut self.states {
            states.update(input);
        }
    }

    fn wants_exit(&self) -> bool {
        self.states.as_ref().is_some_and(StateStack::is_empty)
    }

    fn draw(&mut self, sd: &mut SmartDraw) {
        sd.begin();
        if let Some(states) = &mut self.states {
            states.render(sd);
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
    refugee_engine::run(Refugee::new());
}
