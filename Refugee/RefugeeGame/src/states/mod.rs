//! The game's states. Each is an [`AppState`](refugee_engine::AppState) run by the
//! `StateStack` of the main game class.

mod intro_video;
mod main_menu;
// Kept for reference, not part of the normal flow.
#[allow(dead_code)]
mod ui_demo;

pub use intro_video::StateIntroVideo;
pub use main_menu::StateMainMenu;
#[allow(unused_imports)]
pub use ui_demo::StateUiDemo;
