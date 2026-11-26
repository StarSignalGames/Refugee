//! The intro: plays the Presents video, then goes to the main menu. A left click skips it.

use refugee_engine::{
    AppState, Color, GameVideo, Input, MouseButton, Rect, SmartDraw, StateContext,
};

use super::StateMainMenu;
use crate::ASSETS;

/// The intro video, relative to the assets folder.
const VIDEO: &str = "Video/Menu/Presents.mp4";

pub struct StateIntroVideo {
    video: Option<GameVideo>,
    pushed_menu: bool,
}

impl StateIntroVideo {
    pub fn new() -> Self {
        Self { video: None, pushed_menu: false }
    }
}

impl AppState for StateIntroVideo {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        self.pushed_menu = false;
        if self.video.is_none() {
            match GameVideo::open(ctx.graphics(), ctx.audio(), format!("{ASSETS}/{VIDEO}")) {
                Ok(mut video) => {
                    video.play();
                    self.video = Some(video);
                }
                // No video: carry on to the menu (an update later, when the state is active).
                Err(e) => eprintln!("[intro] {e}"),
            }
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let Some(video) = &mut self.video {
            if input.mouse_pressed(MouseButton::Left) {
                println!("[intro] skipped");
                video.stop(); // silences the sound and ends the decoder
            } else {
                video.update(input.delta_time());
            }
        }

        let done = self.video.as_ref().is_none_or(GameVideo::is_finished);
        if done && !self.pushed_menu {
            self.pushed_menu = true;
            self.video = None; // free the picture textures and the decoder
            ctx.push(StateMainMenu::new());
        }
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        if let Some(video) = &self.video {
            // Keep the video's aspect ratio; the rest of the screen stays black.
            let screen = Rect::new(0.0, 0.0, sd.width(), sd.height());
            sd.draw_video(video, video.contain(screen), Color::WHITE);
        }
    }
}
