//! [`IButton`]: a push button with a text label.

use crate::{MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, IControl, MouseEvent};
use super::theme::{AppTheme, WidgetState};

/// A labelled push button. Its look comes from the theme; it reacts to the mouse (hover,
/// pressed) and runs its callback when clicked with the left mouse button.
///
/// ```ignore
/// let button = IButton::new("New Game").at(20.0, 20.0).sized(240.0, 48.0).on_click(|| {
///     println!("clicked");
/// });
/// ```
pub struct IButton {
    base: ControlBase,
    pub label: String,
    enabled: bool,
    on_click: Option<Box<dyn FnMut()>>,
}

impl IButton {
    pub fn new(label: impl Into<String>) -> Self {
        let label = label.into();
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 160.0, 40.0));
        base.name = label.clone();
        Self { base, label, enabled: true, on_click: None }
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    pub fn sized(mut self, w: f32, h: f32) -> Self {
        self.set_size(w, h);
        self
    }

    /// Runs `callback` when the button is clicked (pressed and released over it).
    pub fn on_click(mut self, callback: impl FnMut() + 'static) -> Self {
        self.on_click = Some(Box::new(callback));
        self
    }

    pub fn set_on_click(&mut self, callback: impl FnMut() + 'static) {
        self.on_click = Some(Box::new(callback));
    }

    /// A disabled button is drawn dimmed and ignores clicks.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    fn state(&self) -> WidgetState {
        if !self.enabled {
            WidgetState::Disabled
        } else if self.is_pressed() && self.is_hovered() {
            WidgetState::Pressed
        } else if self.is_hovered() {
            WidgetState::Hovered
        } else {
            WidgetState::Normal
        }
    }
}

impl IControl for IButton {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        theme.draw_button(sd, rect, &self.label, self.state());
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if self.enabled && e.button == MouseButton::Left {
            if let Some(callback) = &mut self.on_click {
                callback();
            }
        }
    }
}
