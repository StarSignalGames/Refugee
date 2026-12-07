//! The game's code, shared by the game itself (`main.rs`) and the tools that show parts of it (the Cine Viewer).

pub mod gameplay;
pub mod narration;
pub mod playback;
pub mod states;
pub mod theme;

/// Asset folder, resolved from the project directory (fine for development builds).
pub const ASSETS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets");
