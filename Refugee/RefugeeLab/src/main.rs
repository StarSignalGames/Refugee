// Console subsystem: the lab always runs with a console window for its log output.
#![windows_subsystem = "console"]

mod advanced_shadow_test;
mod bench_test;
mod common;
mod dof_test;
mod raytrace_test;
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
    /// Frames drawn so far, and the screenshot state (see `wants_screenshot`).
    frames: u32,
    shot_taken: bool,
    close_after_shot: bool,
}

impl App for Lab {
    /// SHOT=path saves one frame to that PNG after a few seconds, then the lab closes (for checking a
    /// scene from the command line).
    fn wants_screenshot(&mut self) -> bool {
        std::env::var("SHOT").is_ok() && self.frames > shot_frame() && !self.shot_taken
    }

    fn on_screenshot(&mut self, shot: &refugee_engine::Screenshot) {
        if let Ok(path) = std::env::var("SHOT") {
            match shot.save_png(&path) {
                Ok(()) => println!("[shot] saved {path}"),
                Err(e) => println!("[shot] could not save: {e}"),
            }
        }
        self.shot_taken = true;
        self.close_after_shot = true;
    }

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
        // LAB_START=dof, full or gi opens that test straight away (for timing a scene from the command line).
        match std::env::var("LAB_START").as_deref() {
            Ok("dof") => states.push(dof_test::StateDofTest::new()),
            Ok("full") => states.push(dof_test::StateDofTest::new_full()),
            Ok("gi") => states.push(dof_test::StateDofTest::new_gi()),
            Ok("rt") => states.push(raytrace_test::StateRaytrace::new()),
            Ok("rtskel") => states.push(raytrace_test::StateRaytrace::with_character()),
            Ok("rtcheck") => states.push(raytrace_test::StateRaytrace::with_checks()),
            Ok("rtreal") => states.push(raytrace_test::StateRaytrace::with_realworld()),
            Ok("rtscale") => states.push(raytrace_test::StateRaytrace::with_scale()),
            _ => {}
        }
        self.states = Some(states);
    }

    fn pre_draw(&mut self, frame: &refugee_engine::PreFrame) {
        self.frames += 1;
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
        self.close_after_shot || self.states.as_ref().is_some_and(StateStack::is_empty)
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
    refugee_engine::run(Lab { states: None, frames: 0, shot_taken: false, close_after_shot: false });
}

/// The frame a SHOT is saved at: 400 by default, SHOT_FRAME=N to choose (for comparing consecutive frames).
fn shot_frame() -> u32 {
    std::env::var("SHOT_FRAME").ok().and_then(|v| v.parse().ok()).unwrap_or(400)
}
