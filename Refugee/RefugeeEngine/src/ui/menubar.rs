//! [`IMenuBar`]: the top line of an application's menu, with its category names side by side.
//!
//! The bar only draws the categories and reports what the mouse did (which category was clicked
//! and which one is under the mouse). Opening the dropdown for a category is up to the owner, which
//! shows a [`IVerticalMenu`](super::IVerticalMenu) under it. The owner shares a [`MenuBarState`]
//! with the bar to do so.

use std::cell::Cell;
use std::rc::Rc;

use crate::{MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, IControl, MouseEvent};
use super::theme::{AppTheme, FontRole, ThemeColor};

/// Height of the bar, in UI units.
pub const MENU_BAR_HEIGHT: f32 = 28.0;
/// Width of each category's slot on the bar, in UI units. Category `i` spans
/// `[i * MENU_CATEGORY_WIDTH, (i + 1) * MENU_CATEGORY_WIDTH)` from the bar's left edge.
pub const MENU_CATEGORY_WIDTH: f32 = 96.0;

/// What a bar and its owner share.
#[derive(Clone, Default)]
pub struct MenuBarState {
    /// The category clicked since the owner last looked (the owner takes it).
    pub clicked: Rc<Cell<Option<usize>>>,
    /// The category under the mouse, if any.
    pub hovered: Rc<Cell<Option<usize>>>,
    /// The category whose dropdown is open. The owner sets it; the bar draws it pressed.
    pub open: Rc<Cell<Option<usize>>>,
}

/// A horizontal bar of category names.
pub struct IMenuBar {
    base: ControlBase,
    labels: Vec<String>,
    state: MenuBarState,
}

impl IMenuBar {
    /// A bar with one category per label, in order.
    pub fn new(labels: &[&str], state: MenuBarState) -> Self {
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 400.0, MENU_BAR_HEIGHT));
        base.name = "menu bar".into();
        Self { base, labels: labels.iter().map(|s| s.to_string()).collect(), state }
    }

    fn category_at(&self, x: f32) -> Option<usize> {
        if x < 0.0 {
            return None;
        }
        let index = (x / MENU_CATEGORY_WIDTH) as usize;
        (index < self.labels.len()).then_some(index)
    }

    fn slot(&self, index: usize) -> Rect {
        Rect::new(index as f32 * MENU_CATEGORY_WIDTH, 0.0, MENU_CATEGORY_WIDTH, self.base.rect.h)
    }
}

impl IControl for IMenuBar {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        sd.draw_rect(rect, theme.color(ThemeColor::Surface));
        sd.draw_rect(Rect::new(rect.x, rect.bottom() - 1.0, rect.w, 1.0), theme.color(ThemeColor::Border));
        let accent = theme.color(ThemeColor::Accent);
        let open = self.state.open.get();
        let hovered = self.state.hovered.get();
        for (index, label) in self.labels.iter().enumerate() {
            let slot = self.slot(index);
            if open == Some(index) {
                sd.draw_rect(slot.inset(2.0), accent.with_alpha(0.7));
            } else if hovered == Some(index) {
                sd.draw_rect(slot.inset(2.0), accent.with_alpha(0.3));
            }
            if let Some(font) = theme.font(FontRole::Body) {
                let color = if open == Some(index) { theme.color(ThemeColor::TextOnAccent) } else { theme.color(ThemeColor::Text) };
                sd.draw_text_centered(font, label, slot, color);
            }
        }
    }

    fn on_leave(&mut self) {
        self.state.hovered.set(None);
    }

    fn on_mouse_move(&mut self, x: f32, _y: f32) {
        self.state.hovered.set(self.category_at(x));
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if e.button == MouseButton::Left {
            self.state.clicked.set(self.category_at(e.x));
        }
    }
}
