//! [`IToggle`] (an on/off switch) and [`IChoice`] (an enum selector: a row of segments, one chosen): the form controls for flags and
//! for short lists of named values.

use std::cell::Cell;
use std::rc::Rc;

use crate::{MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, IControl, MouseEvent};
use super::field::{ROW_H, draw_box};
use super::theme::{AppTheme, FontRole, ThemeColor};

/// Width of a toggle's box, and of an enum selector's row of segments.
const TOGGLE_W: f32 = 80.0;
const CHOICE_W: f32 = 210.0;

/// An on/off switch: the label on the left, ON or OFF in a box on the right. A click anywhere on it flips it.
///
/// ```ignore
/// let shafts = IToggle::new("Sun shafts", true).bound(cell.clone());
/// ```
pub struct IToggle {
    base: ControlBase,
    pub label: String,
    on: bool,
    on_change: Option<Box<dyn FnMut(bool)>>,
    binding: Option<Rc<Cell<bool>>>,
}

impl IToggle {
    pub fn new(label: impl Into<String>, on: bool) -> Self {
        let label = label.into();
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 300.0, ROW_H));
        base.name = label.clone();
        Self { base, label, on, on_change: None, binding: None }
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    pub fn sized(mut self, w: f32, h: f32) -> Self {
        self.set_size(w, h);
        self
    }

    /// Runs `callback` with the new state each time it flips.
    pub fn on_change(mut self, callback: impl FnMut(bool) + 'static) -> Self {
        self.on_change = Some(Box::new(callback));
        self
    }

    /// Binds the toggle to `on`: it shows whatever `on` holds, and writes it when flipped.
    pub fn bound(mut self, on: Rc<Cell<bool>>) -> Self {
        self.on = on.get();
        self.binding = Some(on);
        self
    }

    pub fn value(&self) -> bool {
        self.current()
    }

    /// Sets the state without running the callback.
    pub fn set_value(&mut self, on: bool) {
        self.on = on;
        if let Some(binding) = &self.binding {
            binding.set(on);
        }
    }

    fn current(&self) -> bool {
        self.binding.as_ref().map_or(self.on, |b| b.get())
    }

    fn flip(&mut self) {
        let next = !self.current();
        self.on = next;
        if let Some(binding) = &self.binding {
            binding.set(next);
        }
        if let Some(callback) = &mut self.on_change {
            callback(next);
        }
    }
}

impl IControl for IToggle {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        let on = self.current();
        if let Some(font) = theme.font(FontRole::Body) {
            let (_, h) = font.measure(&self.label);
            sd.draw_text(font, &self.label, 0.0, (rect.h - h) * 0.5, theme.color(ThemeColor::Text));
        }
        let switch = Rect::new(rect.w - TOGGLE_W, 3.0, TOGGLE_W, rect.h - 6.0);
        let (fill, text) = if on {
            (theme.color(ThemeColor::Accent), ThemeColor::TextOnAccent)
        } else {
            (theme.color(ThemeColor::Surface), ThemeColor::TextDim)
        };
        draw_box(sd, switch, fill, theme.color(ThemeColor::Border));
        if let Some(font) = theme.font(FontRole::Body) {
            sd.draw_text_centered(font, if on { "ON" } else { "OFF" }, switch, theme.color(text));
        }
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if e.button == MouseButton::Left {
            self.flip();
        }
    }
}

/// An enum selector: the label on the left, one segment per named value in a row on the right, the chosen one lit.
///
/// ```ignore
/// let kind = IChoice::new("Cloud type", &["Mixed", "Flat", "Tall"]).bound(cell.clone());
/// ```
pub struct IChoice {
    base: ControlBase,
    pub label: String,
    options: Vec<String>,
    selected: usize,
    on_change: Option<Box<dyn FnMut(usize)>>,
    binding: Option<Rc<Cell<usize>>>,
}

impl IChoice {
    pub fn new(label: impl Into<String>, options: &[&str]) -> Self {
        let label = label.into();
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 300.0, ROW_H));
        base.name = label.clone();
        Self { base, label, options: options.iter().map(|s| s.to_string()).collect(), selected: 0, on_change: None, binding: None }
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    pub fn sized(mut self, w: f32, h: f32) -> Self {
        self.set_size(w, h);
        self
    }

    /// Runs `callback` with the index of each value chosen.
    pub fn on_change(mut self, callback: impl FnMut(usize) + 'static) -> Self {
        self.on_change = Some(Box::new(callback));
        self
    }

    /// Binds the selector to `index`: it shows whatever `index` holds, and writes it when a value is chosen.
    pub fn bound(mut self, index: Rc<Cell<usize>>) -> Self {
        self.selected = index.get().min(self.options.len().saturating_sub(1));
        self.binding = Some(index);
        self
    }

    pub fn selected(&self) -> usize {
        self.current()
    }

    /// Chooses a value without running the callback.
    pub fn set_selected(&mut self, index: usize) {
        self.selected = index.min(self.options.len().saturating_sub(1));
        if let Some(binding) = &self.binding {
            binding.set(self.selected);
        }
    }

    fn current(&self) -> usize {
        let last = self.options.len().saturating_sub(1);
        self.binding.as_ref().map_or(self.selected, |b| b.get()).min(last)
    }

    /// The row of segments, on the right of the label.
    fn segments_box(&self) -> Rect {
        Rect::new(self.base.rect.w - CHOICE_W, 3.0, CHOICE_W, ROW_H - 6.0)
    }
}

impl IControl for IChoice {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        let current = self.current();
        if let Some(font) = theme.font(FontRole::Body) {
            let (_, h) = font.measure(&self.label);
            sd.draw_text(font, &self.label, 0.0, (rect.h - h) * 0.5, theme.color(ThemeColor::Text));
        }
        let row = self.segments_box();
        let count = self.options.len().max(1) as f32;
        let width = row.w / count;
        for (i, option) in self.options.iter().enumerate() {
            let segment = Rect::new(row.x + i as f32 * width, row.y, width, row.h);
            let (fill, text) = if i == current {
                (theme.color(ThemeColor::Accent), ThemeColor::TextOnAccent)
            } else {
                (theme.color(ThemeColor::SurfaceRaised), ThemeColor::Text)
            };
            draw_box(sd, segment, fill, theme.color(ThemeColor::Border));
            if let Some(font) = theme.font(FontRole::Body) {
                sd.draw_text_centered(font, option, segment, theme.color(text));
            }
        }
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if e.button != MouseButton::Left || self.options.is_empty() {
            return;
        }
        let row = self.segments_box();
        if e.x < row.x {
            return;
        }
        let width = row.w / self.options.len() as f32;
        let index = (((e.x - row.x) / width).floor().max(0.0) as usize).min(self.options.len() - 1);
        self.selected = index;
        if let Some(binding) = &self.binding {
            binding.set(index);
        }
        if let Some(callback) = &mut self.on_change {
            callback(index);
        }
    }
}
