// Console subsystem: the lab always runs with a console window for its log output.
#![windows_subsystem = "console"]

mod common;
mod drawing_test;
mod gui_test;
mod menu;
mod render_test;
mod simple3d_test;
mod skeletal_test;
mod theme;

use std::rc::Rc;

use refugee_engine::{App, AppConfig, AppTheme, GameAudio, Graphics, Input, SmartDraw, StateStack};

use menu::StateLabMenu;
use theme::ThemeLab;

/// The lab app: a stack of states, the first of which is the menu of tests.
struct Lab {
    states: Option<StateStack>,
    f: u32,
    done: bool,
}

impl App for Lab {
    fn config(&self) -> AppConfig {
        AppConfig {
            title: "Refugee Lab".into(),
            width: 1280,
            height: 720,
            clear_color: [0.07, 0.09, 0.11, 1.0],
            vsync: false,
            ..Default::default()
        }
    }

    fn create_theme(&mut self, gfx: &Graphics) -> Rc<dyn AppTheme> {
        Rc::new(ThemeLab::new(gfx))
    }

    fn start(&mut self, gfx: &Graphics, audio: &GameAudio, theme: &Rc<dyn AppTheme>) {
        let mut states = StateStack::new(gfx, audio, theme);
        states.push(skeletal_test::StateSkeletal::new());
        self.states = Some(states);
    }
    fn wants_screenshot(&mut self) -> bool { self.f += 1; self.f == std::env::var("AT").ok().and_then(|v| v.parse().ok()).unwrap_or(120) }
    fn on_screenshot(&mut self, shot: &refugee_engine::Screenshot) {
        let _ = shot.save_png(std::env::var("SHOT").unwrap());
        self.done = true;
    }

    fn pre_draw(&mut self, frame: &refugee_engine::PreFrame) {
        if let Some(states) = &mut self.states {
            states.pre_render(frame);
        }
    }

    fn update(&mut self, input: &Input) {
        if let Some(states) = &mut self.states {
            states.update(input);
        }
    }

    fn wants_exit(&self) -> bool {
        self.done || self.states.as_ref().is_some_and(StateStack::is_empty)
    }

    fn draw(&mut self, sd: &mut SmartDraw) {
        sd.begin();
        if let Some(states) = &mut self.states {
            states.render(sd);
        }
        sd.flush();
    }

    fn shutdown(&mut self) {
        if let Some(mut states) = self.states.take() {
            states.shutdown();
        }
    }
}

fn main() {
    refugee_engine::run(Lab { states: None, f: 0, done: false });
}
