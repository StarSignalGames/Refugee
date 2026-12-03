//! Shared bits of the form controls ([`IStepper`](super::IStepper), [`IDropdown`](super::IDropdown), [`IToggle`](super::IToggle),
//! [`IChoice`](super::IChoice)): the row height, the arrow glyph, and the value box's look.

use crate::{Color, Rect, SmartDraw};

/// Height of one row of a form control (its label and its box), in pixels.
pub(super) const ROW_H: f32 = 32.0;
/// Rows of the arrow glyph: each one a little wider than the one above it.
const ARROW_ROWS: usize = 5;

/// Draws a small solid triangle centred on (`cx`, `cy`): pointing up, or down. Drawn from thin rows (the engine has no triangle).
pub(super) fn draw_arrow(sd: &mut SmartDraw, cx: f32, cy: f32, up: bool, color: Color) {
    for row in 0..ARROW_ROWS {
        let t = row as f32;
        let half = 1.2 + t * 1.3;
        // The apex is the first row: at the top for an up arrow, the bottom for a down one.
        let y = if up { cy - 3.0 + t * 1.4 } else { cy + 3.0 - t * 1.4 };
        sd.draw_rect(Rect::new(cx - half, y - 0.5, half * 2.0, 1.4), color);
    }
}

/// A box with a thin edge, filled with `fill` (the value boxes of the controls).
pub(super) fn draw_box(sd: &mut SmartDraw, rect: Rect, fill: Color, edge: Color) {
    sd.draw_rect(rect, edge);
    sd.draw_rect(rect.inset(1.0), fill);
}
