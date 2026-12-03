// Console subsystem: the lab always runs with a console window for its log output.
#![windows_subsystem = "console"]

mod advanced_shadow_test;
mod bench_test;
mod common;
mod dof_test;
mod raytrace_test;
mod volume_test;
mod hole_models;
mod sky_test;
mod drawing_test;
mod gui_test;
mod menu;
mod motion_blur_test;
mod render_test;
mod ruby_test;
mod ruby_integration_test;
mod post_test;
mod post_test2;
mod ssr_test;
mod profile_test;
mod ruby_pong_test;
mod simple3d_test;
mod skeletal_test;
mod theme;

use std::rc::Rc;

use nano_engine::{App, AppConfig, AppTheme, GameAudio, Graphics, Input, SmartDraw, StateStack};

use menu::StateLabMenu;
use theme::ThemeLab;

/// The lab app: a stack of states, the first of which is the menu of tests.
struct Lab {
    states: Option<StateStack>,
    /// Frames drawn so far, and the screenshot state (see `wants_screenshot`).
    frames: u32,
    shot_taken: bool,
    /// Shots saved so far (SHOT_COUNT takes several consecutive frames).
    shots: u32,
    close_after_shot: bool,
}

impl App for Lab {
    /// SHOT=path saves one frame to that PNG after a few seconds, then the lab closes (for checking a
    /// scene from the command line).
    fn wants_screenshot(&mut self) -> bool {
        std::env::var("SHOT").is_ok() && self.frames > shot_frame() && !self.shot_taken
    }

    fn on_screenshot(&mut self, shot: &nano_engine::Screenshot) {
        if let Ok(path) = std::env::var("SHOT") {
            // SHOT_COUNT=N saves N consecutive frames: path_0.png, path_1.png, ... (for checking motion frame to frame).
            let count = shot_count();
            let path = if count > 1 { format!("{}_{}.png", path.trim_end_matches(".png"), self.shots) } else { path };
            self.shots += 1;
            if self.shots < count {
                match shot.save_png(&path) {
                    Ok(()) => println!("[shot] saved {path}"),
                    Err(e) => println!("[shot] could not save: {e}"),
                }
                return;
            }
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
            Ok("volume") => states.push(volume_test::StateVolume::new()),
            Ok("volume2") => states.push(volume_test::StateVolume::holes()),
            Ok("sky") => states.push(sky_test::StateSky::new()),
            Ok("shadows") => states.push(render_test::StateRender3d::new(render_test::Mode::Shadows)),
            Ok("ssr") => states.push(ssr_test::StateSsrTest::new()),
            Ok("post2") => states.push(post_test2::StatePostProcess2::new()),
            Ok("mirror") => states.push(render_test::StateRender3d::new(render_test::Mode::Mirror)),
            Ok("rtscale") => states.push(raytrace_test::StateRaytrace::with_scale()),
            _ => {}
        }
        self.states = Some(states);
    }

    fn pre_draw(&mut self, frame: &nano_engine::PreFrame) {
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

    fn post_process(&mut self, post: &mut nano_engine::PostStack) {
        if let Some(states) = &mut self.states {
            // Only the menu is left: no test is there to switch its effects off, and an effect keeps the state of the last frame
            // it was prepared in (ray tracing, volumetrics, clouds, ...), so it would go on drawing over the menu. The tests set
            // theirs again every frame, so they start from here.
            if states.len() <= 1 {
                use nano_engine::{Bloom, Clouds, DepthOfField, GlobalIllumination, MotionBlur, PostProcess, RayTracing, Volumetrics};
                // The global switches of the volumetric light and the clouds stay on (a test then only prepares them); the effects are off.
                if let Some(effect) = post.get_mut::<Volumetrics>() {
                    effect.set_enabled(false);
                    effect.set_enabled(true);
                }
                if let Some(effect) = post.get_mut::<Clouds>() {
                    effect.set_enabled(false);
                    effect.set_enabled(true);
                }
                if let Some(effect) = post.get_mut::<RayTracing>() {
                    effect.set_enabled(false);
                }
                if let Some(effect) = post.get_mut::<GlobalIllumination>() {
                    effect.set_enabled(false);
                }
                if let Some(effect) = post.get_mut::<DepthOfField>() {
                    effect.set_enabled(false);
                }
                if let Some(effect) = post.get_mut::<MotionBlur>() {
                    effect.set_enabled(false);
                }
                if let Some(effect) = post.get_mut::<Bloom>() {
                    effect.set_enabled(false);
                }
                post.set_exposure(1.0);
            }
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
    nano_engine::run(Lab { states: None, frames: 0, shot_taken: false, shots: 0, close_after_shot: false });
}

/// The frame a SHOT is saved at: 400 by default, SHOT_FRAME=N to choose (for comparing consecutive frames).
/// How many consecutive frames a SHOT saves (SHOT_COUNT, 1 by default).
fn shot_count() -> u32 {
    std::env::var("SHOT_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1)
}

fn shot_frame() -> u32 {
    std::env::var("SHOT_FRAME").ok().and_then(|v| v.parse().ok()).unwrap_or(400)
}
