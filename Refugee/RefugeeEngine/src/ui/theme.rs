//! [`AppTheme`]: the look of the UI.
//!
//! A theme supplies a palette ([`ThemeColor`]), sizes ([`ThemeMetrics`]), fonts
//! ([`FontRole`]), and the drawing of each widget part (button, window frame, scrollbar...).
//! Controls never hard-code colors: they ask the theme, so changing the theme restyles the
//! whole UI.
//!
//! Only [`color`](AppTheme::color), [`metrics`](AppTheme::metrics) and
//! [`font`](AppTheme::font) are required. The `draw_*` methods have plain default
//! implementations built from them; override any of them for a distinctive look.

use crate::{Color, Font, Rect, SmartDraw};

/// How a widget is currently being interacted with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WidgetState {
    Normal,
    /// The mouse is over it.
    Hovered,
    /// A mouse button pressed on it is still held.
    Pressed,
    Disabled,
}

/// The named colors of a theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThemeColor {
    /// Page / screen background.
    Background,
    /// Panels and window bodies.
    Surface,
    /// Things sitting on a surface: buttons, scroll tracks.
    SurfaceRaised,
    /// Window title bars.
    TitleBar,
    /// Outlines and dividers.
    Border,
    /// The main highlight color.
    Accent,
    AccentHover,
    AccentPressed,
    Text,
    TextDim,
    /// Text drawn on top of `Accent`.
    TextOnAccent,
}

/// The fonts a theme provides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FontRole {
    /// Normal text.
    Body,
    /// Window titles and headings.
    Title,
    /// Button labels.
    Button,
}

/// Sizes used by controls to lay themselves out, in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThemeMetrics {
    /// Space between a container's edge and its content.
    pub padding: f32,
    pub border_width: f32,
    pub title_bar_height: f32,
    /// Side of the square close button in a title bar.
    pub close_button_size: f32,
    pub scrollbar_width: f32,
    /// Smallest length of a scrollbar thumb.
    pub min_scroll_thumb: f32,
    /// Default height of a button.
    pub button_height: f32,
}

/// Four border rectangles of `thickness` just inside `rect`.
pub fn draw_outline(sd: &mut SmartDraw, rect: Rect, thickness: f32, color: Color) {
    let t = thickness.min(rect.w * 0.5).min(rect.h * 0.5);
    sd.draw_rect(Rect::new(rect.x, rect.y, rect.w, t), color);
    sd.draw_rect(Rect::new(rect.x, rect.bottom() - t, rect.w, t), color);
    sd.draw_rect(Rect::new(rect.x, rect.y + t, t, rect.h - 2.0 * t), color);
    sd.draw_rect(Rect::new(rect.right() - t, rect.y + t, t, rect.h - 2.0 * t), color);
}

/// The look of the UI. See the [module documentation](self).
pub trait AppTheme {
    fn name(&self) -> &str {
        "theme"
    }

    fn color(&self, role: ThemeColor) -> Color;

    fn metrics(&self) -> ThemeMetrics;

    /// The font for `role`, if the theme has one. Without a font, text is simply not drawn.
    fn font(&self, role: FontRole) -> Option<&Font>;

    // ---- drawing (all coordinates are in the control's own space) -----------------------------

    /// A plain filled panel.
    fn draw_panel(&self, sd: &mut SmartDraw, rect: Rect) {
        sd.draw_rect(rect, self.color(ThemeColor::Surface));
        draw_outline(sd, rect, self.metrics().border_width, self.color(ThemeColor::Border));
    }

    /// The body and outline of a window, behind its title bar and content.
    fn draw_window_frame(&self, sd: &mut SmartDraw, rect: Rect) {
        self.draw_panel(sd, rect);
    }

    /// A window's title bar. `rect` is the bar itself; `title` may be empty.
    fn draw_title_bar(&self, sd: &mut SmartDraw, rect: Rect, title: &str) {
        sd.draw_rect(rect, self.color(ThemeColor::TitleBar));
        if let Some(font) = self.font(FontRole::Title) {
            let pad = self.metrics().padding;
            let y = rect.y + (rect.h - font.line_height()) * 0.5;
            sd.draw_text(font, title, rect.x + pad, y, self.color(ThemeColor::Text));
        }
    }

    /// The close button of a title bar.
    fn draw_close_button(&self, sd: &mut SmartDraw, rect: Rect, state: WidgetState) {
        let fill = match state {
            WidgetState::Hovered => self.color(ThemeColor::AccentHover),
            WidgetState::Pressed => self.color(ThemeColor::AccentPressed),
            _ => self.color(ThemeColor::SurfaceRaised),
        };
        sd.draw_rect(rect, fill);
        if let Some(font) = self.font(FontRole::Button) {
            sd.draw_text_centered(font, "×", rect, self.color(ThemeColor::Text));
        }
    }

    /// A push button with its label.
    fn draw_button(&self, sd: &mut SmartDraw, rect: Rect, label: &str, state: WidgetState) {
        let border = self.metrics().border_width;
        let (fill, text) = match state {
            WidgetState::Normal => (self.color(ThemeColor::SurfaceRaised), ThemeColor::Text),
            WidgetState::Hovered => (self.color(ThemeColor::AccentHover), ThemeColor::TextOnAccent),
            WidgetState::Pressed => (self.color(ThemeColor::AccentPressed), ThemeColor::TextOnAccent),
            WidgetState::Disabled => (self.color(ThemeColor::Surface), ThemeColor::TextDim),
        };
        sd.draw_rect(rect, self.color(ThemeColor::Border));
        sd.draw_rect(rect.inset(border), fill);
        if let Some(font) = self.font(FontRole::Button) {
            sd.draw_text_centered(font, label, rect, self.color(text));
        }
    }

    /// A vertical scrollbar: its `track` and the `thumb` on it.
    fn draw_scrollbar(&self, sd: &mut SmartDraw, track: Rect, thumb: Rect, thumb_state: WidgetState) {
        sd.draw_rect(track, self.color(ThemeColor::Surface));
        let fill = match thumb_state {
            WidgetState::Hovered => self.color(ThemeColor::AccentHover),
            WidgetState::Pressed => self.color(ThemeColor::AccentPressed),
            _ => self.color(ThemeColor::Border),
        };
        sd.draw_rect(thumb.inset(1.0), fill);
    }
}

/// A plain grey theme with no fonts, used when the app does not provide one.
pub struct DefaultTheme;

impl AppTheme for DefaultTheme {
    fn name(&self) -> &str {
        "default"
    }

    fn color(&self, role: ThemeColor) -> Color {
        let grey = |v: u32| Color::from_hex(v * 0x010101);
        match role {
            ThemeColor::Background => grey(0x18),
            ThemeColor::Surface => grey(0x26),
            ThemeColor::SurfaceRaised => grey(0x3A),
            ThemeColor::TitleBar => grey(0x30),
            ThemeColor::Border => grey(0x60),
            ThemeColor::Accent => grey(0xA0),
            ThemeColor::AccentHover => grey(0xC0),
            ThemeColor::AccentPressed => grey(0x80),
            ThemeColor::Text => grey(0xE8),
            ThemeColor::TextDim => grey(0x9A),
            ThemeColor::TextOnAccent => grey(0x10),
        }
    }

    fn metrics(&self) -> ThemeMetrics {
        ThemeMetrics {
            padding: 8.0,
            border_width: 1.0,
            title_bar_height: 28.0,
            close_button_size: 20.0,
            scrollbar_width: 14.0,
            min_scroll_thumb: 24.0,
            button_height: 32.0,
        }
    }

    fn font(&self, _role: FontRole) -> Option<&Font> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_colors_are_converted_from_srgb_to_linear() {
        let black = Color::from_hex(0x000000);
        let white = Color::from_hex(0xFFFFFF);
        assert_eq!((black.r, black.a), (0.0, 1.0));
        assert!((white.r - 1.0).abs() < 1e-6 && (white.g - 1.0).abs() < 1e-6);
        // sRGB mid grey (0x80) is about 0.216 in linear light.
        let mid = Color::from_hex(0x808080);
        assert!((mid.r - 0.2158).abs() < 1e-3, "{}", mid.r);
        // Channels are independent.
        let c = Color::from_hex(0xFF0000);
        assert!((c.r, c.g, c.b) == (1.0, 0.0, 0.0));
    }

    #[test]
    fn color_helpers() {
        let c = Color::new(1.0, 0.5, 0.0, 1.0);
        assert_eq!(c.with_alpha(0.25).a, 0.25);
        let mid = Color::BLACK.lerp(Color::WHITE, 0.5);
        assert_eq!((mid.r, mid.g, mid.b), (0.5, 0.5, 0.5));
        assert_eq!(Color::BLACK.lerp(Color::WHITE, 0.0), Color::BLACK);
    }

    #[test]
    fn rect_helpers() {
        let r = Rect::new(10.0, 20.0, 100.0, 50.0);
        assert_eq!((r.right(), r.bottom()), (110.0, 70.0));
        assert!(r.contains(10.0, 20.0) && r.contains(109.9, 69.9));
        assert!(!r.contains(110.0, 30.0) && !r.contains(50.0, 70.0) && !r.contains(9.9, 30.0));
        assert_eq!(r.inset(5.0), Rect::new(15.0, 25.0, 90.0, 40.0));
        assert_eq!(r.inset(100.0).w, 0.0, "insetting never goes negative");
    }

    #[test]
    fn default_theme_has_every_color_and_no_fonts() {
        let t = DefaultTheme;
        for role in [
            ThemeColor::Background,
            ThemeColor::Surface,
            ThemeColor::SurfaceRaised,
            ThemeColor::TitleBar,
            ThemeColor::Border,
            ThemeColor::Accent,
            ThemeColor::AccentHover,
            ThemeColor::AccentPressed,
            ThemeColor::Text,
            ThemeColor::TextDim,
            ThemeColor::TextOnAccent,
        ] {
            assert_eq!(t.color(role).a, 1.0);
        }
        assert!(t.font(FontRole::Body).is_none());
        assert!(t.metrics().title_bar_height > t.metrics().close_button_size);
    }
}
