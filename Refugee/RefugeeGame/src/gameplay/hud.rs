//! What is drawn over the level: the move hints, the fades and flashes, the loading screen and the pause menu.

use nano_engine::{Color, Font, Graphics, Rect, SmartDraw};

use super::controls::Device;
use super::level::PromptKind;
use crate::theme::load_font;

const PROMPT_FADE: f32 = 0.25;
/// The pause menu's choices.
pub const PAUSE_ITEMS: [&str; 2] = ["Resume", "Quit to menu"];

/// A prompt's words, for the device in use.
pub fn prompt_text(kind: PromptKind, device: Device) -> &'static str {
    let pad = device == Device::Gamepad;
    match kind {
        PromptKind::Walk if pad => "Left stick  Walk",
        PromptKind::Walk => "A / D  Walk",
        PromptKind::Run if pad => "Hold right trigger  Run",
        PromptKind::Run => "Hold Shift  Run",
        PromptKind::Climb if pad => "Stand still, Up  Climb",
        PromptKind::Climb => "Stand still, W  Climb",
        PromptKind::Crawl if pad => "Down  Crawl",
        PromptKind::Crawl => "S  Crawl",
        PromptKind::Stand if pad => "Up  Stand",
        PromptKind::Stand => "W  Stand",
        PromptKind::WalkJump if pad => "Up while walking  Jump",
        PromptKind::WalkJump => "W while walking  Jump",
        PromptKind::LongJump if pad => "Up while running  Long jump",
        PromptKind::LongJump => "W while running  Long jump",
        PromptKind::Jump if pad => "Stand still, Up  Jump",
        PromptKind::Jump => "Stand still, W  Jump",
    }
}

struct Fonts {
    prompt: Font,
    title: Font,
    height: u32,
}

#[derive(Default)]
pub struct Hud {
    fonts: Option<Fonts>,
    prompt: String,
    alpha: f32,
}

impl Hud {
    /// `prompt` is the hint to show now; `height` the picture's height in pixels (text keeps its size relative to it).
    pub fn update(&mut self, gfx: &Graphics, prompt: Option<&str>, height: f32, dt: f32) {
        let height = height.max(200.0) as u32;
        if self.fonts.as_ref().is_none_or(|f| f.height != height) {
            let size = |share: f32| (height as f32 * share).round();
            self.fonts = load_font(gfx, size(0.030))
                .zip(load_font(gfx, size(0.052)))
                .map(|(prompt, title)| Fonts { prompt, title, height });
        }
        match prompt {
            Some(text) if text == self.prompt => self.alpha = (self.alpha + dt / PROMPT_FADE).min(1.0),
            Some(text) if self.alpha <= 0.0 => self.prompt = text.to_string(),
            _ => self.alpha = (self.alpha - dt / PROMPT_FADE).max(0.0),
        }
    }

    fn screen(sd: &SmartDraw) -> Rect {
        Rect::new(0.0, 0.0, sd.width(), sd.height())
    }

    fn line(sd: &mut SmartDraw, font: &Font, text: &str, centre_y: f32, color: Color) {
        let (w, h) = font.measure(text);
        let (x, y) = ((sd.width() - w) * 0.5, centre_y - h * 0.5);
        sd.draw_text(font, text, x + 2.0, y + 2.0, Color::new(0.0, 0.0, 0.0, color.a * 0.8));
        sd.draw_text(font, text, x, y, color);
    }

    /// The hint, the white of a shard playing and the black of a fade.
    pub fn draw(&self, sd: &mut SmartDraw, flash: f32, black: f32) {
        let screen = Self::screen(sd);
        if flash > 0.0 {
            sd.draw_rect(screen, Color::new(1.0, 1.0, 1.0, flash * flash * 0.9));
        }
        if let Some(fonts) = &self.fonts
            && self.alpha > 0.0
        {
            let y = screen.h * 0.88;
            let (w, h) = fonts.prompt.measure(&self.prompt);
            let panel = Rect::new((screen.w - w) * 0.5 - h, y - h * 0.9, w + 2.0 * h, h * 1.8);
            sd.draw_rect(panel, Color::new(0.0, 0.015, 0.03, 0.6 * self.alpha));
            sd.draw_rect(Rect::new(panel.x, panel.bottom() - 2.0, panel.w, 2.0), Color::new(0.05, 0.75, 0.8, self.alpha));
            Self::line(sd, &fonts.prompt, &self.prompt, y, Color::new(0.9, 0.97, 1.0, self.alpha));
        }
        if black > 0.0 {
            sd.draw_rect(screen, Color::new(0.0, 0.0, 0.0, black));
        }
    }

    pub fn draw_loading(&self, sd: &mut SmartDraw, title: &str) {
        sd.draw_rect(Self::screen(sd), Color::BLACK);
        if let Some(fonts) = &self.fonts {
            let y = sd.height() * 0.5;
            Self::line(sd, &fonts.title, title, y, Color::new(0.9, 0.97, 1.0, 1.0));
        }
    }

    pub fn draw_pause(&self, sd: &mut SmartDraw, zone: &str, shards: usize, selected: usize) {
        sd.draw_rect(Self::screen(sd), Color::new(0.0, 0.01, 0.03, 0.72));
        let Some(fonts) = &self.fonts else { return };
        let h = sd.height();
        Self::line(sd, &fonts.title, "Paused", h * 0.28, Color::WHITE);
        Self::line(sd, &fonts.prompt, &format!("{zone}   ·   Memory Shards {shards} / 6"), h * 0.37, Color::new(0.3, 0.7, 0.8, 1.0));
        for (i, item) in PAUSE_ITEMS.iter().enumerate() {
            let on = i == selected;
            let text = if on { format!("›  {item}  ‹") } else { item.to_string() };
            let color = if on { Color::new(0.1, 0.85, 0.9, 1.0) } else { Color::new(0.75, 0.8, 0.85, 1.0) };
            Self::line(sd, &fonts.prompt, &text, h * (0.50 + 0.06 * i as f32), color);
        }
    }
}
