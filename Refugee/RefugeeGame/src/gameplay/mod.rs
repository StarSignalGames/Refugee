//! Gameplay: everything a level needs to be played. The rules ([`level`], [`collision`], [`player`], [`camera`], [`world`])
//! are plain data and logic with no GPU, so they can be tested by playing a level headlessly; [`view`], [`character`] and
//! [`hud`] put them on screen. `states::StateGameplay` runs it all.
//!
//! Coordinates are the design spec's, on the gameplay plane: x to the right (progress), y up, metres.

pub mod camera;
pub mod character;
pub mod collision;
pub mod controls;
pub mod hud;
pub mod level;
pub mod limb_ik;
pub mod player;
pub mod view;
pub mod vine;
pub mod world;

#[cfg(test)]
mod tests;
