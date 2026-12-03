//! [`IVerticalMenu`]: a dropdown menu, the kind an application shows from its menu bar.
//!
//! It is a panel with a shadow, holding rows of text. The row under the mouse is highlighted
//! across its full width. Items can show a check mark, and separators divide groups. Items run
//! their callback when clicked; the menu does not hide itself, so its owner decides when it shows.

use crate::{MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, IControl, MouseEvent};
use super::theme::{AppTheme, FontRole, ThemeColor};

/// Height of one item's row, in UI units.
pub const ITEM_HEIGHT: f32 = 24.0;
/// Height of a separator's row.
const SEPARATOR_HEIGHT: f32 = 9.0;
/// Space between the panel's edge and its rows.
const PADDING: f32 = 4.0;
/// Where a check mark sits, from the row's left edge, and where the label starts.
const CHECK_INSET: f32 = 10.0;
const LABEL_INSET: f32 = 26.0;
/// How far the shadow falls behind the panel.
const SHADOW: f32 = 4.0;

enum Entry {
    Item {
        label: Box<dyn Fn() -> String>,
        checked: Option<Box<dyn Fn() -> bool>>,
        on_click: Box<dyn FnMut()>,
    },
    Separator,
}

impl Entry {
    fn height(&self) -> f32 {
        match self {
            Entry::Item { .. } => ITEM_HEIGHT,
            Entry::Separator => SEPARATOR_HEIGHT,
        }
    }
}

/// A dropdown menu of items and separators.
///
/// ```ignore
/// let menu = IVerticalMenu::new()
///     .at(20.0, 20.0)
///     .with_width(200.0)
///     .checked_item(|| "Inspector".to_string(), || inspector_open, || toggle_inspector())
///     .separator()
///     .item(|| "Close".to_string(), || close());
/// ```
pub struct IVerticalMenu {
    base: ControlBase,
    entries: Vec<Entry>,
    width: f32,
    /// The index (into `entries`) of the item under the mouse.
    hover: Option<usize>,
}

impl IVerticalMenu {
    pub fn new() -> Self {
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 200.0, 0.0));
        base.name = "menu".into();
        Self { base, entries: Vec::new(), width: 200.0, hover: None }
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    /// The width of the menu, in UI units.
    pub fn with_width(mut self, width: f32) -> Self {
        self.width = width;
        self
    }

    /// Adds an item. `label` is read every frame; `on_click` runs when the item is clicked.
    pub fn item(mut self, label: impl Fn() -> String + 'static, on_click: impl FnMut() + 'static) -> Self {
        self.entries.push(Entry::Item { label: Box::new(label), checked: None, on_click: Box::new(on_click) });
        self
    }

    /// Adds an item with a check mark, shown while `checked` returns true.
    pub fn checked_item(
        mut self,
        label: impl Fn() -> String + 'static,
        checked: impl Fn() -> bool + 'static,
        on_click: impl FnMut() + 'static,
    ) -> Self {
        self.entries.push(Entry::Item { label: Box::new(label), checked: Some(Box::new(checked)), on_click: Box::new(on_click) });
        self
    }

    /// Adds a thin line between groups of items.
    pub fn separator(mut self) -> Self {
        self.entries.push(Entry::Separator);
        self
    }

    pub fn item_count(&self) -> usize {
        self.entries.iter().filter(|e| matches!(e, Entry::Item { .. })).count()
    }

    /// The row of every entry, in the menu's own space, in order.
    fn rows(&self) -> Vec<Rect> {
        let mut y = PADDING;
        self.entries
            .iter()
            .map(|entry| {
                let row = Rect::new(PADDING, y, self.width - 2.0 * PADDING, entry.height());
                y += entry.height();
                row
            })
            .collect()
    }

    /// The item under a point in the menu's space (separators do not count).
    fn item_at(&self, x: f32, y: f32) -> Option<usize> {
        self.rows()
            .iter()
            .enumerate()
            .find(|(i, row)| matches!(self.entries[*i], Entry::Item { .. }) && row.contains(x, y))
            .map(|(i, _)| i)
    }
}

impl Default for IVerticalMenu {
    fn default() -> Self {
        Self::new()
    }
}

impl IControl for IVerticalMenu {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_update(&mut self, _dt: f32, _theme: &dyn AppTheme) {
        let rows: f32 = self.entries.iter().map(Entry::height).sum();
        self.base.rect.w = self.width;
        self.base.rect.h = 2.0 * PADDING + rows;
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        // The shadow first, then the panel: the menu reads as floating above what is behind it.
        let shadow = theme.color(ThemeColor::Background).with_alpha(0.7);
        sd.draw_rect(Rect::new(rect.x + SHADOW, rect.y + SHADOW, rect.w, rect.h), shadow);
        theme.draw_panel(sd, rect);

        let font = theme.font(FontRole::Body);
        for (index, (entry, row)) in self.entries.iter().zip(self.rows()).enumerate() {
            match entry {
                Entry::Item { label, checked, .. } => {
                    let hot = self.hover == Some(index);
                    let text = if hot {
                        sd.draw_rect(row, theme.color(ThemeColor::Accent));
                        theme.color(ThemeColor::TextOnAccent)
                    } else {
                        theme.color(ThemeColor::Text)
                    };
                    if checked.as_ref().is_some_and(|is_checked| is_checked()) {
                        let mark = Rect::new(row.x + CHECK_INSET - 3.0, row.y + (row.h - 6.0) * 0.5, 6.0, 6.0);
                        sd.draw_rect(mark, text);
                    }
                    if let Some(font) = font {
                        let y = row.y + (row.h - font.line_height()) * 0.5;
                        sd.draw_text(font, &label(), row.x + LABEL_INSET, y, text);
                    }
                }
                Entry::Separator => {
                    sd.draw_rect(Rect::new(row.x + 8.0, row.y + (row.h - 1.0) * 0.5, row.w - 16.0, 1.0), theme.color(ThemeColor::Border));
                }
            }
        }
    }

    fn on_leave(&mut self) {
        self.hover = None;
    }

    fn on_mouse_move(&mut self, x: f32, y: f32) {
        self.hover = self.item_at(x, y);
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if e.button != MouseButton::Left {
            return;
        }
        if let Some(index) = self.item_at(e.x, e.y) {
            if let Entry::Item { on_click, .. } = &mut self.entries[index] {
                on_click();
            }
        }
    }
}
