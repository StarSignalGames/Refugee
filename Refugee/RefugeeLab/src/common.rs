//! Helpers shared by the lab's tests.

use std::cell::Cell;
use std::rc::Rc;

use refugee_engine::{AppTheme, ControlId, GameUI, IButton, StateContext};

/// The lab window's size; every test lays out in these units.
pub const DESIGN: (f32, f32) = (1280.0, 720.0);

/// A UI in the app's theme, laid out for the lab's design size.
pub fn new_ui(ctx: &StateContext) -> GameUI {
    let mut ui = GameUI::with_theme(ctx.theme());
    ui.set_design_size(DESIGN.0, DESIGN.1);
    ui
}

/// Adds a "Back" button. Its flag is set when it is clicked; the test then pops itself.
pub fn back_button(ui: &mut GameUI, theme: &dyn AppTheme, pressed: &Rc<Cell<bool>>) -> ControlId {
    let flag = pressed.clone();
    ui.add(
        IButton::new("Back")
            .sized(160.0, theme.metrics().button_height)
            .on_click(move || flag.set(true)),
    )
}

/// Keeps the Back button in the bottom-right corner of the visible screen.
pub fn place_back(ui: &mut GameUI, id: ControlId) {
    let screen = ui.bounds();
    ui.with_control(id, |b| {
        let (w, h) = b.size();
        b.set_position(screen.right() - w - 24.0, screen.bottom() - h - 24.0);
    });
}
