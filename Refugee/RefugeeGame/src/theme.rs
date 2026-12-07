//! ThemeRefugee: the game's look. Deep navy surfaces with cyan highlights, sci-fi
//! bracketed corners and a techy font.

use std::path::Path;

use nano_engine::{
    AppTheme, Color, Font, FontRole, Graphics, Rect, SmartDraw, ThemeColor, ThemeMetrics,
    WidgetState, draw_outline,
};

use crate::ASSETS;

/// Fonts to try, best first: a font shipped with the game, then system fonts.
fn font_candidates() -> [String; 7] {
    [
        format!("{ASSETS}/Fonts/Theme.ttf"),
        "C:/Windows/Fonts/bahnschrift.ttf".into(),
        "C:/Windows/Fonts/segoeui.ttf".into(),
        "C:/Windows/Fonts/arial.ttf".into(),
        // Linux (Fedora paths).
        "/usr/share/fonts/google-noto/NotoSans-Regular.ttf".into(),
        "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf".into(),
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf".into(),
    ]
}

/// Loads the first font that works, at `size` pixels.
pub fn load_font(gfx: &Graphics, size: f32) -> Option<Font> {
    for path in font_candidates() {
        if Path::new(&path).exists() {
            match Font::load(gfx, &path, size) {
                Ok(font) => return Some(font),
                Err(e) => eprintln!("[theme] {e}"),
            }
        }
    }
    None
}

pub struct ThemeRefugee {
    body: Option<Font>,
    title: Option<Font>,
    button: Option<Font>,
    // The palette, converted from sRGB hex once.
    background: Color,
    surface: Color,
    raised: Color,
    title_bar: Color,
    border: Color,
    accent: Color,
    accent_hover: Color,
    accent_pressed: Color,
    text: Color,
    text_dim: Color,
    text_on_accent: Color,
}

impl ThemeRefugee {
    pub fn new(gfx: &Graphics) -> Self {
        let body = load_font(gfx, 22.0);
        if body.is_none() {
            eprintln!(
                "[theme] no usable font found; put a .ttf at {ASSETS}/Fonts/Theme.ttf. Text will not be drawn."
            );
        }
        Self {
            title: load_font(gfx, 30.0),
            button: load_font(gfx, 28.0),
            body,
            background: Color::from_hex(0x050B1A),
            surface: Color::from_hex(0x0A1630).with_alpha(0.93),
            raised: Color::from_hex(0x12274A),
            title_bar: Color::from_hex(0x10305C),
            border: Color::from_hex(0x1B86A6),
            accent: Color::from_hex(0x19D3F3),
            accent_hover: Color::from_hex(0x7BEEFF),
            accent_pressed: Color::from_hex(0x0E8FAE),
            text: Color::from_hex(0xE6F6FF),
            text_dim: Color::from_hex(0x8FB4C8),
            text_on_accent: Color::from_hex(0x04121F),
        }
    }

    /// Short bright "L" brackets in the four corners of `rect`: the sci-fi framing.
    fn draw_corner_brackets(&self, sd: &mut SmartDraw, rect: Rect, len: f32, thickness: f32, color: Color) {
        let (x0, y0, x1, y1) = (rect.x, rect.y, rect.right(), rect.bottom());
        for (x, y, dx, dy) in [(x0, y0, 1.0, 1.0), (x1, y0, -1.0, 1.0), (x0, y1, 1.0, -1.0), (x1, y1, -1.0, -1.0)] {
            let horizontal = Rect::new(if dx > 0.0 { x } else { x - len }, if dy > 0.0 { y } else { y - thickness }, len, thickness);
            let vertical = Rect::new(if dx > 0.0 { x } else { x - thickness }, if dy > 0.0 { y } else { y - len }, thickness, len);
            sd.draw_rect(horizontal, color);
            sd.draw_rect(vertical, color);
        }
    }
}

impl AppTheme for ThemeRefugee {
    fn name(&self) -> &str {
        "Refugee"
    }

    fn color(&self, role: ThemeColor) -> Color {
        match role {
            ThemeColor::Background => self.background,
            ThemeColor::Surface => self.surface,
            ThemeColor::SurfaceRaised => self.raised,
            ThemeColor::TitleBar => self.title_bar,
            ThemeColor::Border => self.border,
            ThemeColor::Accent => self.accent,
            ThemeColor::AccentHover => self.accent_hover,
            ThemeColor::AccentPressed => self.accent_pressed,
            ThemeColor::Text => self.text,
            ThemeColor::TextDim => self.text_dim,
            ThemeColor::TextOnAccent => self.text_on_accent,
        }
    }

    fn metrics(&self) -> ThemeMetrics {
        ThemeMetrics {
            // Sized for the 1920x1080 design resolution of the UI.
            padding: 18.0,
            border_width: 2.0,
            title_bar_height: 50.0,
            close_button_size: 34.0,
            scrollbar_width: 20.0,
            min_scroll_thumb: 40.0,
            button_height: 66.0,
        }
    }

    fn font(&self, role: FontRole) -> Option<&Font> {
        match role {
            FontRole::Body => self.body.as_ref(),
            FontRole::Title => self.title.as_ref().or(self.body.as_ref()),
            FontRole::Button => self.button.as_ref().or(self.body.as_ref()),
        }
    }

    fn draw_panel(&self, sd: &mut SmartDraw, rect: Rect) {
        sd.draw_rect(rect, self.surface);
        draw_outline(sd, rect, 2.0, self.border);
    }

    fn draw_window_frame(&self, sd: &mut SmartDraw, rect: Rect) {
        // A navy body fading slightly darker toward the bottom, a cyan outline, and bright
        // brackets in the corners.
        sd.draw_rect_gradient(rect, self.surface, self.surface.lerp(self.background, 0.45));
        draw_outline(sd, rect, 2.0, self.border.with_alpha(0.9));
        self.draw_corner_brackets(sd, rect, 22.0, 3.0, self.accent);
    }

    fn draw_title_bar(&self, sd: &mut SmartDraw, rect: Rect, title: &str) {
        sd.draw_rect_gradient(rect, self.title_bar.lerp(self.accent, 0.12), self.title_bar.lerp(self.background, 0.35));
        // A cyan rule under the bar, with a brighter short segment at the left.
        sd.draw_rect(Rect::new(rect.x, rect.bottom() - 2.0, rect.w, 2.0), self.accent.with_alpha(0.55));
        sd.draw_rect(Rect::new(rect.x, rect.bottom() - 2.0, 70.0, 2.0), self.accent);
        if let Some(font) = self.font(FontRole::Title) {
            let y = rect.y + (rect.h - 2.0 - font.line_height()) * 0.5;
            sd.draw_text(font, title, rect.x + 16.0, y, self.text);
        }
    }

    fn draw_close_button(&self, sd: &mut SmartDraw, rect: Rect, state: WidgetState) {
        let (fill, border, text) = match state {
            WidgetState::Hovered => (self.accent.with_alpha(0.85), self.accent_hover, self.text_on_accent),
            WidgetState::Pressed => (self.accent_pressed, self.accent, self.text_on_accent),
            _ => (self.background.with_alpha(0.6), self.border, self.text),
        };
        sd.draw_rect(rect, border);
        sd.draw_rect(rect.inset(2.0), fill);
        if let Some(font) = self.font(FontRole::Button) {
            sd.draw_text_centered(font, "×", rect, text);
        }
    }

    fn draw_button(&self, sd: &mut SmartDraw, rect: Rect, label: &str, state: WidgetState) {
        let (top, bottom, border, text) = match state {
            WidgetState::Normal => (self.raised.lerp(self.accent, 0.06), self.raised.lerp(self.background, 0.5), self.border, self.text),
            WidgetState::Hovered => (self.raised.lerp(self.accent, 0.35), self.raised.lerp(self.accent, 0.12), self.accent_hover, Color::WHITE),
            WidgetState::Pressed => (self.accent_pressed, self.accent_pressed.lerp(self.background, 0.35), self.accent, self.text_on_accent),
            WidgetState::Disabled => (self.surface, self.surface, self.border.with_alpha(0.4), self.text_dim),
        };
        sd.draw_rect(rect, border);
        sd.draw_rect_gradient(rect.inset(2.0), top, bottom);
        // An accent bar on the left edge: always there, but longer and brighter when active.
        let active = matches!(state, WidgetState::Hovered | WidgetState::Pressed);
        let bar_color = if active { self.accent_hover } else { self.accent.with_alpha(0.7) };
        if state != WidgetState::Disabled {
            let bar_h = if active { rect.h - 4.0 } else { rect.h * 0.4 };
            sd.draw_rect(Rect::new(rect.x + 2.0, rect.y + (rect.h - bar_h) * 0.5, 4.0, bar_h), bar_color);
        }
        if let Some(font) = self.font(FontRole::Button) {
            sd.draw_text_centered(font, label, rect, text);
        }
    }

    fn draw_scrollbar(&self, sd: &mut SmartDraw, track: Rect, thumb: Rect, state: WidgetState) {
        sd.draw_rect(track, self.background.with_alpha(0.7));
        sd.draw_rect(Rect::new(track.x, track.y, 1.0, track.h), self.border.with_alpha(0.6));
        let fill = match state {
            WidgetState::Hovered => self.accent_hover,
            WidgetState::Pressed => self.accent,
            _ => self.border,
        };
        sd.draw_rect(thumb.inset(3.0), fill);
    }
}
