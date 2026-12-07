//! The game's states. Each is an [`AppState`](nano_engine::AppState) run by the
//! `StateStack` of the main game class.

// Kept for reference, not part of the normal flow.
#[allow(dead_code)]
mod intro_video;
mod gameplay;
mod intro_cine;
mod logo;
mod main_menu;
// Kept for reference, not part of the normal flow.
#[allow(dead_code)]
mod ui_demo;

#[allow(unused_imports)]
pub use intro_video::StateIntroVideo;
pub use gameplay::StateGameplay;
pub use intro_cine::StateIntroCine;
pub use logo::StateLogo;
pub use main_menu::StateMainMenu;
#[allow(unused_imports)]
pub use ui_demo::StateUiDemo;
