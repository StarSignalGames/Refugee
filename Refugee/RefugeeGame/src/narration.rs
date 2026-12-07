//! Narration text: a line shown at the bottom of the screen, over everything (draw it from a state's `on_overlay`).
//!
//! Set a line yourself with [`Narration::set_narration`] (it stays until it is replaced or cleared), or load timed lines from a
//! subtitle file (`.srt`, beside the narration's audio) and call [`Narration::update`] every frame with the audio's position: the
//! line due at that moment is shown. Lines fade in and out, a long line wraps onto two, and the text keeps its size relative to
//! the picture's height.

use std::path::Path;

use nano_engine::{Color, Font, Graphics, SmartDraw};

/// The text's height, against the picture's.
const TEXT_HEIGHT: f32 = 0.034;
/// How far up from the bottom the text sits, against the picture's height.
const BOTTOM: f32 = 0.075;
/// The widest a line may be, against the picture's width, before it wraps.
const MAX_WIDTH: f32 = 0.78;
/// Seconds a line takes to fade in or out.
const FADE: f32 = 0.30;

/// One timed line: shown from `start` to `end` (seconds into the audio).
#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// Reads a SubRip (`.srt`) subtitle file's text: numbered blocks of `HH:MM:SS,mmm --> HH:MM:SS,mmm` and the line(s) to show.
pub fn parse_srt(text: &str) -> Result<Vec<Cue>, String> {
    fn time(s: &str) -> Result<f32, String> {
        let s = s.trim().replace(',', ".");
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() != 3 {
            return Err(format!("bad time {s:?}"));
        }
        let num = |p: &str| p.parse::<f32>().map_err(|_| format!("bad time {s:?}"));
        Ok(num(parts[0])? * 3600.0 + num(parts[1])? * 60.0 + num(parts[2])?)
    }
    let mut cues = Vec::new();
    for block in text.replace("\r\n", "\n").split("\n\n") {
        let lines: Vec<&str> = block.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let Some(at) = lines.iter().position(|l| l.contains("-->")) else { continue };
        let (start, end) = lines[at].split_once("-->").ok_or("bad timing line")?;
        let text = lines[at + 1..].join("\n");
        if !text.is_empty() {
            cues.push(Cue { start: time(start)?, end: time(end)?, text });
        }
    }
    cues.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(cues)
}

pub struct Narration {
    cues: Vec<Cue>,
    /// The line on screen (or fading out), and how visible it is (0 to 1).
    text: String,
    alpha: f32,
    /// The line to show next, once the current one has faded out (`None`: keep the current one).
    next: Option<String>,
    font: Option<Font>,
    /// The size the font was made at, in pixels (it is remade when the picture's height changes).
    font_px: u32,
}

impl Narration {
    pub fn new() -> Self {
        Self { cues: Vec::new(), text: String::new(), alpha: 0.0, next: None, font: None, font_px: 0 }
    }

    /// Narration with its lines timed by a subtitle file.
    pub fn from_srt(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut narration = Self::new();
        narration.cues = parse_srt(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(narration)
    }

    /// Shows `text` (after the line on screen fades out), until it is replaced or cleared. An empty text clears.
    pub fn set_narration(&mut self, text: impl Into<String>) {
        let text = text.into();
        if text == self.text && self.next.is_none() {
            return;
        }
        self.next = Some(text);
    }

    /// Fades the line out.
    #[allow(dead_code)] // part of the API: a state clears its line when it wants
    pub fn clear(&mut self) {
        self.set_narration(String::new());
    }

    /// The line the cues have for `seconds` into the audio (empty between lines).
    pub fn line_at(&self, seconds: f32) -> &str {
        self.cues.iter().find(|c| seconds >= c.start && seconds < c.end).map_or("", |c| c.text.as_str())
    }

    /// Call every frame. `seconds`: where the narration's audio is (`None` when there are no cues to follow, or to leave the
    /// line as `set_narration` set it). `height`: the picture's height in pixels, for the text's size.
    pub fn update(&mut self, gfx: &Graphics, seconds: Option<f32>, dt: f32, height: f32) {
        if let Some(s) = seconds.filter(|_| !self.cues.is_empty()) {
            let line = self.line_at(s).to_string();
            if line != self.text || self.next.is_some() {
                self.set_narration(line);
            }
        }
        // Fade the old line out, swap, fade the new one in.
        let step = dt / FADE;
        match &self.next {
            Some(next) if *next != self.text => {
                self.alpha = (self.alpha - step).max(0.0);
                if self.alpha <= 0.0 {
                    self.text = self.next.take().unwrap_or_default();
                }
            }
            Some(_) => self.next = None,
            None => {}
        }
        if self.next.is_none() && !self.text.is_empty() {
            self.alpha = (self.alpha + step).min(1.0);
        }
        let px = (height * TEXT_HEIGHT).round().max(10.0) as u32;
        if self.font.is_none() || px != self.font_px {
            self.font = crate::theme::load_font(gfx, px as f32);
            self.font_px = px;
        }
    }

    /// Draws the line, centred at the bottom of the screen (from a state's `on_overlay`).
    pub fn draw(&self, sd: &mut SmartDraw) {
        let (Some(font), false) = (&self.font, self.text.is_empty() || self.alpha <= 0.0) else { return };
        let (w, h) = (sd.width(), sd.height());
        let lines = wrap(font, &self.text, w * MAX_WIDTH);
        let line_h = font.line_height();
        let mut y = h - h * BOTTOM - line_h * lines.len() as f32;
        let a = self.alpha;
        for line in &lines {
            let (lw, _) = font.measure(line);
            let x = ((w - lw) * 0.5).round();
            // A soft dark edge round the letters keeps them readable over sky and leaves alike.
            let shadow = Color::new(0.0, 0.0, 0.0, 0.7 * a);
            for (dx, dy) in [(-2.0, 0.0), (2.0, 0.0), (0.0, -2.0), (0.0, 2.0), (-1.5, -1.5), (1.5, -1.5), (-1.5, 1.5), (1.5, 1.5), (2.0, 3.0)] {
                sd.draw_text(font, line, x + dx, y + dy, shadow);
            }
            sd.draw_text(font, line, x, y, Color::new(1.0, 0.97, 0.92, a));
            y += line_h;
        }
    }
}

/// Breaks `text` into lines no wider than `max` pixels, at spaces (and at `\n`).
fn wrap(font: &Font, text: &str, max: f32) -> Vec<String> {
    let mut out = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        for word in paragraph.split_whitespace() {
            let candidate = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
            if !line.is_empty() && font.measure(&candidate).0 > max {
                out.push(std::mem::take(&mut line));
                line = word.to_string();
            } else {
                line = candidate;
            }
        }
        if !line.is_empty() {
            out.push(line);
        }
    }
    // Two lines of about equal width read better than a long one and a short one.
    if out.len() == 2 {
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut best = (f32::MAX, out.clone());
        for cut in 1..words.len() {
            let (a, b) = (words[..cut].join(" "), words[cut..].join(" "));
            let (wa, wb) = (font.measure(&a).0, font.measure(&b).0);
            if wa <= max && wb <= max && (wa - wb).abs() < best.0 {
                best = ((wa - wb).abs(), vec![a, b]);
            }
        }
        out = best.1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_srt_blocks() {
        let cues = parse_srt("1\n00:00:03,600 --> 00:00:06,300\nI awoke.\n\n2\r\n00:01:04,100 --> 00:01:09,500\r\nwhere the hell\r\nam I...\r\n").unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0], Cue { start: 3.6, end: 6.3, text: "I awoke.".into() });
        assert!((cues[1].start - 64.1).abs() < 1e-4);
        assert_eq!(cues[1].text, "where the hell\nam I...");
    }

    #[test]
    fn finds_the_line_due() {
        let mut n = Narration::new();
        n.cues = parse_srt("1\n00:00:01,000 --> 00:00:02,000\nOne\n\n2\n00:00:03,000 --> 00:00:04,000\nTwo\n").unwrap();
        assert_eq!(n.line_at(0.5), "");
        assert_eq!(n.line_at(1.5), "One");
        assert_eq!(n.line_at(2.5), "");
        assert_eq!(n.line_at(3.0), "Two");
    }
}
