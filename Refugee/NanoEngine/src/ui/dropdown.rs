//! [`IDropdown`]: a labelled list of choices. Click it to open the list below it (the controls under it move down); click an option to
//! choose it. A dropdown shows its choice in a box on the right, and closes when the mouse leaves it.

use std::cell::Cell;
use std::rc::Rc;

use crate::{MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, IControl, MouseEvent};
use super::field::{ROW_H, draw_arrow, draw_box};
use super::theme::{AppTheme, FontRole, ThemeColor};

/// Width of the choice box (and of the list), and the height of one option in the open list.
const BOX_W: f32 = 230.0;
const OPTION_H: f32 = 26.0;

/// A dropdown: the label on the left, the chosen option in a box on the right, the options listed under it when open.
///
/// ```ignore
/// let speed = IDropdown::new("Clock", &["Stopped", "A day in 240 s", "A day in 60 s"]).bound(cell.clone());
/// ```
pub struct IDropdown {
    base: ControlBase,
    pub label: String,
    options: Vec<String>,
    selected: usize,
    open: bool,
    on_change: Option<Box<dyn FnMut(usize)>>,
    /// An index shared with the app: the dropdown shows it, and writes it when an option is chosen.
    binding: Option<Rc<Cell<usize>>>,
}

impl IDropdown {
    pub fn new(label: impl Into<String>, options: &[&str]) -> Self {
        let label = label.into();
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 300.0, ROW_H));
        base.name = label.clone();
        Self { base, label, options: options.iter().map(|s| s.to_string()).collect(), selected: 0, open: false, on_change: None, binding: None }
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    pub fn sized(mut self, w: f32, h: f32) -> Self {
        self.set_size(w, h);
        self
    }

    /// Runs `callback` with the index of each option chosen.
    pub fn on_change(mut self, callback: impl FnMut(usize) + 'static) -> Self {
        self.on_change = Some(Box::new(callback));
        self
    }

    /// Binds the dropdown to `index`: it shows whatever `index` holds, and writes it when an option is chosen.
    pub fn bound(mut self, index: Rc<Cell<usize>>) -> Self {
        self.selected = index.get().min(self.options.len().saturating_sub(1));
        self.binding = Some(index);
        self
    }

    /// The chosen option's index.
    pub fn selected(&self) -> usize {
        self.current()
    }

    /// Chooses an option without running the callback.
    pub fn set_selected(&mut self, index: usize) {
        self.selected = index.min(self.options.len().saturating_sub(1));
        if let Some(binding) = &self.binding {
            binding.set(self.selected);
        }
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    fn current(&self) -> usize {
        let last = self.options.len().saturating_sub(1);
        match &self.binding {
            Some(binding) => binding.get().min(last),
            None => self.selected.min(last),
        }
    }

    fn choose(&mut self, index: usize) {
        self.selected = index;
        if let Some(binding) = &self.binding {
            binding.set(index);
        }
        if let Some(callback) = &mut self.on_change {
            callback(index);
        }
    }

    /// The choice box, on the right of the header row.
    fn choice_box(&self) -> Rect {
        let w = self.base.rect.w;
        Rect::new(w - BOX_W, 3.0, BOX_W, ROW_H - 6.0)
    }
}

impl IControl for IDropdown {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_update(&mut self, _dt: f32, _theme: &dyn AppTheme) {
        // Open, the control is as tall as its list: the controls under it (in a box) move down to make room.
        let height = if self.open { ROW_H + OPTION_H * self.options.len() as f32 } else { ROW_H };
        self.base_mut().rect.h = height;
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        let current = self.current();
        let chosen = self.options.get(current).cloned().unwrap_or_default();
        if let Some(font) = theme.font(FontRole::Body) {
            let (_, h) = font.measure(&self.label);
            sd.draw_text(font, &self.label, 0.0, (ROW_H - h) * 0.5, theme.color(ThemeColor::Text));
        }
        let header = self.choice_box();
        draw_box(sd, header, theme.color(ThemeColor::SurfaceRaised), theme.color(ThemeColor::Border));
        if let Some(font) = theme.font(FontRole::Body) {
            let (_, h) = font.measure(&chosen);
            sd.draw_text(font, &chosen, header.x + 8.0, header.y + (header.h - h) * 0.5, theme.color(ThemeColor::Text));
        }
        draw_arrow(sd, header.right() - 12.0, header.y + header.h * 0.5, false, theme.color(ThemeColor::Accent));

        if self.open {
            let w = rect.w;
            for (i, option) in self.options.iter().enumerate() {
                let row = Rect::new(w - BOX_W, ROW_H + i as f32 * OPTION_H, BOX_W, OPTION_H);
                let (fill, text) = if i == current {
                    (theme.color(ThemeColor::Accent), ThemeColor::TextOnAccent)
                } else {
                    (theme.color(ThemeColor::Surface), ThemeColor::Text)
                };
                draw_box(sd, row, fill, theme.color(ThemeColor::Border));
                if let Some(font) = theme.font(FontRole::Body) {
                    let (_, h) = font.measure(option);
                    sd.draw_text(font, option, row.x + 8.0, row.y + (row.h - h) * 0.5, theme.color(text));
                }
            }
        }
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if e.button != MouseButton::Left {
            return;
        }
        if e.y < ROW_H {
            self.open = !self.open;
        } else if self.open {
            let index = ((e.y - ROW_H) / OPTION_H).floor().max(0.0) as usize;
            self.open = false;
            if index < self.options.len() {
                self.choose(index);
            }
        }
    }

    fn on_leave(&mut self) {
        self.open = false;
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::{IDropdown, OPTION_H, ROW_H};
    use crate::MouseButton;
    use crate::ui::control::{IControl, MouseEvent};
    use crate::ui::theme::DefaultTheme;

    #[test]
    fn opens_and_chooses_an_option() {
        let cell = Rc::new(Cell::new(0usize));
        let mut dropdown = IDropdown::new("Clock", &["Stopped", "Fast", "Faster"]).bound(cell.clone());
        let click = |y: f32| MouseEvent { x: 10.0, y, button: MouseButton::Left };
        dropdown.on_click(&click(5.0)); // the header opens the list
        assert!(dropdown.is_open());
        dropdown.on_update(0.0, &DefaultTheme);
        assert_eq!(dropdown.base().rect.h, ROW_H + 3.0 * OPTION_H, "open, the control is as tall as its list");
        dropdown.on_click(&click(ROW_H + 2.0 * OPTION_H + 5.0)); // the third option
        assert_eq!(cell.get(), 2);
        assert_eq!(dropdown.selected(), 2);
        assert!(!dropdown.is_open());
    }
}
