//! [`ISlider`]: a labelled slider that sets a number by dragging its knob.

use std::cell::Cell;
use std::rc::Rc;

use crate::{MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, IControl, MouseEvent};
use super::theme::{AppTheme, FontRole, ThemeColor};

/// Height of the track and size of the knob, in pixels.
const TRACK_HEIGHT: f32 = 6.0;
const KNOB_WIDTH: f32 = 14.0;
const KNOB_HEIGHT: f32 = 22.0;

/// A slider: a label and the current value on one line, a track with a knob below. Press anywhere
/// on the track to jump there, then drag. The value runs from `min` to `max`, evenly or (with
/// [`logarithmic`](Self::logarithmic)) by ratio, which suits values such as distances and
/// f-stops whose useful range spans several orders. Mouse wheel over it nudges the value.
///
/// ```ignore
/// let slider = ISlider::new("Focus", 0.5, 150.0, 10.0)
///     .logarithmic()
///     .decimals(1)
///     .at(20.0, 20.0)
///     .sized(320.0, 48.0)
///     .on_change(|v| println!("focus {v}"));
/// ```
pub struct ISlider {
    base: ControlBase,
    pub label: String,
    min: f32,
    max: f32,
    value: f32,
    logarithmic: bool,
    decimals: usize,
    suffix: String,
    dragging: bool,
    on_change: Option<Box<dyn FnMut(f32)>>,
    /// A value shared with the app: the slider shows it, and writes it when dragged.
    binding: Option<Rc<Cell<f32>>>,
}

impl ISlider {
    pub fn new(label: impl Into<String>, min: f32, max: f32, value: f32) -> Self {
        let label = label.into();
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 240.0, 48.0));
        base.name = label.clone();
        let (min, max) = if min <= max { (min, max) } else { (max, min) };
        Self {
            base,
            label,
            min,
            max,
            value: value.clamp(min, max),
            logarithmic: false,
            decimals: 2,
            suffix: String::new(),
            dragging: false,
            on_change: None,
            binding: None,
        }
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    pub fn sized(mut self, w: f32, h: f32) -> Self {
        self.set_size(w, h);
        self
    }

    /// Spaces the values by ratio rather than evenly (both ends must be positive).
    pub fn logarithmic(mut self) -> Self {
        self.logarithmic = self.min > 0.0;
        self
    }

    /// How many decimals the value is shown with.
    pub fn decimals(mut self, decimals: usize) -> Self {
        self.decimals = decimals;
        self
    }

    /// Text shown after the value (a unit, such as " mm").
    pub fn suffix(mut self, suffix: impl Into<String>) -> Self {
        self.suffix = suffix.into();
        self
    }

    /// Runs `callback` with the new value each time it changes.
    pub fn on_change(mut self, callback: impl FnMut(f32) + 'static) -> Self {
        self.on_change = Some(Box::new(callback));
        self
    }

    /// Binds the slider to `value`: it shows whatever `value` holds (so the app can change it, for
    /// a preset say) and writes it when dragged.
    pub fn bound(mut self, value: Rc<Cell<f32>>) -> Self {
        self.value = value.get().clamp(self.min, self.max);
        self.binding = Some(value);
        self
    }

    pub fn value(&self) -> f32 {
        self.value
    }

    /// Sets the value (clamped to the range) without running the callback.
    pub fn set_value(&mut self, value: f32) {
        self.value = value.clamp(self.min, self.max);
    }

    /// Where `value` sits along the track, 0 to 1.
    fn fraction(&self, value: f32) -> f32 {
        if self.max <= self.min {
            return 0.0;
        }
        if self.logarithmic {
            (value.ln() - self.min.ln()) / (self.max.ln() - self.min.ln())
        } else {
            (value - self.min) / (self.max - self.min)
        }
    }

    /// The value at `fraction` (0 to 1) along the track.
    fn value_at(&self, fraction: f32) -> f32 {
        let t = fraction.clamp(0.0, 1.0);
        if self.logarithmic {
            (self.min.ln() + t * (self.max.ln() - self.min.ln())).exp()
        } else {
            self.min + t * (self.max - self.min)
        }
    }

    /// The track, in the control's own space: across the whole width, below the label line.
    fn track(&self) -> Rect {
        let r = self.base.rect;
        let y = (r.h - KNOB_HEIGHT * 0.5 - TRACK_HEIGHT * 0.5).max(0.0);
        Rect::new(KNOB_WIDTH * 0.5, y, (r.w - KNOB_WIDTH).max(1.0), TRACK_HEIGHT)
    }

    fn set_from_x(&mut self, x: f32) {
        let track = self.track();
        let value = self.value_at((x - track.x) / track.w);
        if value != self.value {
            self.value = value;
            if let Some(binding) = &self.binding {
                binding.set(value);
            }
            if let Some(callback) = &mut self.on_change {
                callback(value);
            }
        }
    }
}

impl IControl for ISlider {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        // A bound slider shows the shared value, whoever last set it.
        if let Some(binding) = &self.binding {
            self.value = binding.get().clamp(self.min, self.max);
        }
        // The label on the left, the value on the right, on the top line.
        if let Some(font) = theme.font(FontRole::Body) {
            sd.draw_text(font, &self.label, 0.0, 0.0, theme.color(ThemeColor::Text));
            let text = format!("{:.*}{}", self.decimals, self.value, self.suffix);
            let (w, _) = font.measure(&text);
            sd.draw_text(font, &text, rect.w - w, 0.0, theme.color(ThemeColor::TextDim));
        }
        // The track, filled up to the knob, and the knob.
        let track = self.track();
        let t = self.fraction(self.value);
        sd.draw_rect(track, theme.color(ThemeColor::SurfaceRaised));
        sd.draw_rect(Rect::new(track.x, track.y, track.w * t, track.h), theme.color(ThemeColor::Accent));
        let knob_x = track.x + track.w * t - KNOB_WIDTH * 0.5;
        let knob_y = track.y + track.h * 0.5 - KNOB_HEIGHT * 0.5;
        let knob = if self.dragging || self.is_hovered() { ThemeColor::AccentHover } else { ThemeColor::Text };
        sd.draw_rect(Rect::new(knob_x, knob_y, KNOB_WIDTH, KNOB_HEIGHT), theme.color(ThemeColor::Border));
        sd.draw_rect(Rect::new(knob_x + 1.0, knob_y + 1.0, KNOB_WIDTH - 2.0, KNOB_HEIGHT - 2.0), theme.color(knob));
    }

    fn on_mouse_down(&mut self, e: &MouseEvent) {
        if e.button == MouseButton::Left {
            self.dragging = true;
            self.set_from_x(e.x);
        }
    }

    fn on_mouse_move(&mut self, x: f32, _y: f32) {
        if self.dragging {
            self.set_from_x(x);
        }
    }

    fn on_mouse_up(&mut self, e: &MouseEvent) {
        if e.button == MouseButton::Left {
            self.dragging = false;
        }
    }

    fn on_mouse_wheel(&mut self, delta: f32) -> bool {
        // One notch moves the knob a fiftieth of the track.
        let t = self.fraction(self.value) + delta * 0.02;
        let track = self.track();
        self.set_from_x(track.x + track.w * t.clamp(0.0, 1.0));
        true
    }
}
