//! [`IPanel`]: a plain container control, optionally with a solid background.

use crate::{Color, Rect, SmartDraw};

use super::control::{ControlBase, IControl};
use super::theme::AppTheme;

/// Groups child controls. Children are positioned relative to the panel.
pub struct IPanel {
    base: ControlBase,
    /// Solid fill drawn behind the children; `None` draws nothing.
    pub background: Option<Color>,
    /// Draw the theme's panel look behind the children (instead of a fixed color).
    pub themed: bool,
}

impl IPanel {
    pub fn new() -> Self {
        Self { base: ControlBase::new(), background: None, themed: false }
    }

    /// Use the theme's panel look.
    pub fn themed(mut self) -> Self {
        self.themed = true;
        self
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    pub fn sized(mut self, w: f32, h: f32) -> Self {
        self.set_size(w, h);
        self
    }

    pub fn with_background(mut self, color: Color) -> Self {
        self.background = Some(color);
        self
    }
}

impl Default for IPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl IControl for IPanel {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        if self.themed {
            theme.draw_panel(sd, rect);
        } else if let Some(color) = self.background {
            sd.draw_rect(rect, color);
        }
    }
}
