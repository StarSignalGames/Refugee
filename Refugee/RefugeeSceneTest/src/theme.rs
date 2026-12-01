//! The scene app's plain blue-grey theme. Everything not set here comes from the engine's default
//! widget drawing.

use refugee_engine::{AppTheme, Color, Font, FontRole, Graphics, ThemeColor, ThemeMetrics};

/// Unispace by Typodermic Fonts, released under CC0 (public domain). See assets/fonts/README.txt.
const FONT_BYTES: &[u8] = include_bytes!("../assets/fonts/Unispace.otf");

/// Sizes in design pixels. Body text is half of the original 18px.
const BODY_SIZE: f32 = 9.0;
const TITLE_SIZE: f32 = 13.0;
const BUTTON_SIZE: f32 = 10.0;

fn load_font(gfx: &Graphics, size: f32) -> Option<Font> {
    Font::from_bytes(gfx, FONT_BYTES, size).ok()
}

pub struct ThemeScene {
    body: Option<Font>,
    title: Option<Font>,
    button: Option<Font>,
}

impl ThemeScene {
    pub fn new(gfx: &Graphics) -> Self {
        Self {
            body: load_font(gfx, BODY_SIZE),
            title: load_font(gfx, TITLE_SIZE),
            button: load_font(gfx, BUTTON_SIZE),
        }
    }
}

impl AppTheme for ThemeScene {
    fn name(&self) -> &str {
        "Lab"
    }

    fn color(&self, role: ThemeColor) -> Color {
        Color::from_hex(match role {
            ThemeColor::Background => 0x10151C,
            ThemeColor::Surface => 0x1B2430,
            ThemeColor::SurfaceRaised => 0x263445,
            ThemeColor::TitleBar => 0x2F4560,
            ThemeColor::Border => 0x4A6785,
            ThemeColor::Accent => 0x4DA3FF,
            ThemeColor::AccentHover => 0x8CC4FF,
            ThemeColor::AccentPressed => 0x2C6DB5,
            ThemeColor::Text => 0xE8EEF5,
            ThemeColor::TextDim => 0x93A4B8,
            ThemeColor::TextOnAccent => 0x0A1522,
        })
    }

    fn metrics(&self) -> ThemeMetrics {
        ThemeMetrics {
            padding: 12.0,
            border_width: 2.0,
            title_bar_height: 24.0,
            close_button_size: 16.0,
            scrollbar_width: 14.0,
            min_scroll_thumb: 28.0,
            button_height: 44.0,
        }
    }

    fn font(&self, role: FontRole) -> Option<&Font> {
        match role {
            FontRole::Body => self.body.as_ref(),
            FontRole::Title => self.title.as_ref().or(self.body.as_ref()),
            FontRole::Button => self.button.as_ref().or(self.body.as_ref()),
        }
    }
}
