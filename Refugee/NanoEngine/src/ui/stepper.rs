//! [`IStepper`]: a labelled number, whole or decimal, with up and down arrows. Click an arrow (or turn the mouse wheel over the
//! control) to step it by `step`, kept between the minimum and the maximum.

use std::cell::Cell;
use std::rc::Rc;

use crate::{MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, IControl, MouseEvent};
use super::field::{ROW_H, draw_arrow, draw_box};
use super::theme::{AppTheme, FontRole, ThemeColor};

/// Width of the arrows' column, and of the value box beside it.
const ARROW_COLUMN: f32 = 22.0;
const VALUE_W: f32 = 96.0;

/// A stepper: the label on the left, the value (with its suffix) and the arrows on the right.
///
/// ```ignore
/// let wind = IStepper::new("Wind", 0.0, 100.0, 8.0).step(1.0).integer().suffix(" m/s").bound(cell.clone());
/// ```
pub struct IStepper {
    base: ControlBase,
    pub label: String,
    min: f32,
    max: f32,
    step: f32,
    value: f32,
    decimals: usize,
    suffix: String,
    on_change: Option<Box<dyn FnMut(f32)>>,
    /// A value shared with the app: the stepper shows it, and writes it when stepped.
    binding: Option<Rc<Cell<f32>>>,
}

impl IStepper {
    pub fn new(label: impl Into<String>, min: f32, max: f32, value: f32) -> Self {
        let label = label.into();
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 300.0, ROW_H));
        base.name = label.clone();
        let (min, max) = if min <= max { (min, max) } else { (max, min) };
        Self { base, label, min, max, step: 1.0, value: value.clamp(min, max), decimals: 0, suffix: String::new(), on_change: None, binding: None }
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    pub fn sized(mut self, w: f32, h: f32) -> Self {
        self.set_size(w, h);
        self
    }

    /// How far one arrow click moves the value.
    pub fn step(mut self, step: f32) -> Self {
        self.step = step.abs().max(1e-6);
        self
    }

    /// How many decimals the value is shown with (and kept to).
    pub fn decimals(mut self, decimals: usize) -> Self {
        self.decimals = decimals;
        self
    }

    /// A whole number: no decimals.
    pub fn integer(mut self) -> Self {
        self.decimals = 0;
        self
    }

    /// Text shown after the value (a unit, such as " m/s").
    pub fn suffix(mut self, suffix: impl Into<String>) -> Self {
        self.suffix = suffix.into();
        self
    }

    /// Runs `callback` with the new value each time the arrows (or the wheel) change it.
    pub fn on_change(mut self, callback: impl FnMut(f32) + 'static) -> Self {
        self.on_change = Some(Box::new(callback));
        self
    }

    /// Binds the stepper to `value`: it shows whatever `value` holds, and writes it when stepped.
    pub fn bound(mut self, value: Rc<Cell<f32>>) -> Self {
        self.value = value.get().clamp(self.min, self.max);
        self.binding = Some(value);
        self
    }

    pub fn value(&self) -> f32 {
        self.current()
    }

    /// Sets the value (clamped to the range) without running the callback.
    pub fn set_value(&mut self, value: f32) {
        self.value = value.clamp(self.min, self.max);
        if let Some(binding) = &self.binding {
            binding.set(self.value);
        }
    }

    fn current(&self) -> f32 {
        match &self.binding {
            Some(binding) => binding.get().clamp(self.min, self.max),
            None => self.value,
        }
    }

    /// Steps the value up (`direction` 1) or down (-1), to a whole step, and runs the callback if it changed.
    fn nudge(&mut self, direction: f32) {
        let now = self.current();
        let places = 10f32.powi(self.decimals as i32);
        let stepped = ((now / self.step).round() + direction) * self.step;
        let next = (stepped.clamp(self.min, self.max) * places).round() / places;
        if next != now {
            self.value = next;
            if let Some(binding) = &self.binding {
                binding.set(next);
            }
            if let Some(callback) = &mut self.on_change {
                callback(next);
            }
        }
    }

    /// The arrows' column, at the control's right edge.
    fn arrows(&self) -> Rect {
        let r = self.base.rect;
        Rect::new(r.w - ARROW_COLUMN, 2.0, ARROW_COLUMN, (r.h - 4.0).max(1.0))
    }

    /// The value box, to the left of the arrows.
    fn value_box(&self) -> Rect {
        let arrows = self.arrows();
        Rect::new(arrows.x - 6.0 - VALUE_W, 2.0, VALUE_W, arrows.h)
    }
}

impl IControl for IStepper {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        let value = self.current();
        let text = format!("{:.*}{}", self.decimals, value, self.suffix);
        let hovered = self.is_hovered();
        if let Some(font) = theme.font(FontRole::Body) {
            let (_, h) = font.measure(&self.label);
            sd.draw_text(font, &self.label, 0.0, (rect.h - h) * 0.5, theme.color(ThemeColor::Text));
            let value_box = self.value_box();
            draw_box(sd, value_box, theme.color(ThemeColor::Background), theme.color(ThemeColor::Border));
            sd.draw_text_centered(font, &text, value_box, theme.color(ThemeColor::Text));
        }
        // The arrows: up on the top half, down on the bottom half.
        let arrows = self.arrows();
        draw_box(sd, arrows, theme.color(ThemeColor::SurfaceRaised), theme.color(ThemeColor::Border));
        let glyph = if hovered { theme.color(ThemeColor::AccentHover) } else { theme.color(ThemeColor::Text) };
        let cx = arrows.x + arrows.w * 0.5;
        draw_arrow(sd, cx, arrows.y + arrows.h * 0.25, true, glyph);
        draw_arrow(sd, cx, arrows.y + arrows.h * 0.75, false, glyph);
    }

    fn on_mouse_down(&mut self, e: &MouseEvent) {
        if e.button != MouseButton::Left {
            return;
        }
        let arrows = self.arrows();
        if e.x >= arrows.x {
            self.nudge(if e.y < arrows.y + arrows.h * 0.5 { 1.0 } else { -1.0 });
        }
    }

    fn on_mouse_wheel(&mut self, delta: f32) -> bool {
        self.nudge(delta.signum());
        true
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::IStepper;
    use crate::MouseButton;
    use crate::ui::control::{IControl, MouseEvent};

    fn press(stepper: &mut IStepper, x: f32, y: f32) {
        stepper.on_mouse_down(&MouseEvent { x, y, button: MouseButton::Left });
    }

    #[test]
    fn arrows_step_within_the_range() {
        let cell = Rc::new(Cell::new(9.0f32));
        let mut stepper = IStepper::new("Time", 0.0, 10.0, 9.0).step(0.5).decimals(2).bound(cell.clone()).sized(300.0, 32.0);
        let arrows = 300.0 - 11.0; // in the arrows' column
        press(&mut stepper, arrows, 4.0); // the top half: up
        assert_eq!(cell.get(), 9.5);
        press(&mut stepper, arrows, 28.0); // the bottom half: down
        assert_eq!(cell.get(), 9.0);
        for _ in 0..10 {
            press(&mut stepper, arrows, 4.0);
        }
        assert_eq!(cell.get(), 10.0, "held at the maximum");
    }

    #[test]
    fn whole_numbers_stay_whole() {
        let cell = Rc::new(Cell::new(3.0f32));
        let mut stepper = IStepper::new("Day", 0.0, 9999.0, 3.0).integer().bound(cell.clone()).sized(300.0, 32.0);
        press(&mut stepper, 289.0, 4.0);
        assert_eq!(cell.get(), 4.0);
        assert_eq!(stepper.value(), 4.0);
    }
}
