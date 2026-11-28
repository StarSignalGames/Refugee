// Console subsystem: the lab always runs with a console window for its log output.
#![windows_subsystem = "console"]

mod advanced_shadow_test;
mod bench_test;
mod common;
mod drawing_test;
mod gui_test;
mod menu;
mod motion_blur_test;
mod render_test;
mod ruby_test;
mod ruby_integration_test;
mod post_test;
mod profile_test;
mod ruby_pong_test;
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
        states.push(StateLabMenu::new());
        self.states = Some(states);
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
        self.states.as_ref().is_some_and(StateStack::is_empty)
    }

    fn post_process(&mut self, post: &mut refugee_engine::PostStack) {
        if let Some(states) = &mut self.states {
            states.post_process(post);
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
        sd.begin();
        if let Some(states) = &mut self.states {
            states.render_overlay(sd);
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
    refugee_engine::run(Lab { states: None });
}
