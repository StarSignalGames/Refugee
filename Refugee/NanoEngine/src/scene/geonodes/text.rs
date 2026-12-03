//! Text as curves: lays a string out with a font and returns each character's outline as closed polylines (the String to Curves node).

use glam::Vec2;

/// One character: its outline contours (in the character's own space, y up, at the requested size) and where it sits on the line.
#[derive(Debug, Clone)]
pub struct GlyphInstance {
    pub contours: Vec<Vec<Vec2>>,
    pub offset: Vec2,
}

/// Steps used to flatten each curved segment of an outline.
const CURVE_STEPS: usize = 10;

struct Outline {
    contours: Vec<Vec<Vec2>>,
    current: Vec<Vec2>,
    scale: f32,
}

impl Outline {
    fn point(&self, x: f32, y: f32) -> Vec2 {
        Vec2::new(x * self.scale, y * self.scale)
    }

    fn finish(&mut self) {
        let mut points = std::mem::take(&mut self.current);
        if points.len() > 1 && (points[0] - points[points.len() - 1]).length_squared() < 1e-12 {
            points.pop();
        }
        if points.len() >= 3 {
            self.contours.push(points);
        }
    }
}

impl ttf_parser::OutlineBuilder for Outline {
    fn move_to(&mut self, x: f32, y: f32) {
        self.finish();
        let p = self.point(x, y);
        self.current.push(p);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.point(x, y);
        self.current.push(p);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let a = *self.current.last().unwrap_or(&Vec2::ZERO);
        let (c, b) = (self.point(x1, y1), self.point(x, y));
        for k in 1..=CURVE_STEPS {
            let t = k as f32 / CURVE_STEPS as f32;
            let u = 1.0 - t;
            self.current.push(a * (u * u) + c * (2.0 * u * t) + b * (t * t));
        }
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let a = *self.current.last().unwrap_or(&Vec2::ZERO);
        let (c1, c2, b) = (self.point(x1, y1), self.point(x2, y2), self.point(x, y));
        for k in 1..=CURVE_STEPS {
            let t = k as f32 / CURVE_STEPS as f32;
            let u = 1.0 - t;
            self.current.push(a * (u * u * u) + c1 * (3.0 * u * u * t) + c2 * (3.0 * u * t * t) + b * (t * t * t));
        }
    }

    fn close(&mut self) {
        self.finish();
    }
}

/// Lays `text` out on one line. Blender sizes a font by its line height (ascender minus descender), so `size` is that height;
/// `char_spacing` scales every advance and `word_spacing` the advance of a space on top of that. The line's width, for centring, leaves
/// out the spacing after the last character. `align_x` is Left, Center or Right; `align_y` is Top, Top Baseline, Middle, Bottom Baseline or Bottom.
pub fn layout(font: &[u8], text: &str, size: f32, char_spacing: f32, word_spacing: f32, align_x: &str, align_y: &str) -> Result<Vec<GlyphInstance>, String> {
    let face = ttf_parser::Face::parse(font, 0).map_err(|e| format!("the font cannot be read: {e}"))?;
    let line_height = (face.ascender() as f32 - face.descender() as f32).max(1.0);
    let scale = size / line_height;
    let mut glyphs = Vec::new();
    let mut pen = 0.0f32;
    let mut last_extra = 0.0f32;
    for ch in text.chars() {
        if ch == '\n' || ch == '\r' {
            continue;
        }
        let id = face.glyph_index(ch).unwrap_or(ttf_parser::GlyphId(0));
        let mut builder = Outline { contours: Vec::new(), current: Vec::new(), scale };
        let _ = face.outline_glyph(id, &mut builder);
        builder.finish();
        glyphs.push(GlyphInstance { contours: builder.contours, offset: Vec2::new(pen, 0.0) });
        let advance = face.glyph_hor_advance(id).unwrap_or(0) as f32 * scale;
        let spaced = advance * char_spacing * if ch == ' ' { word_spacing } else { 1.0 };
        pen += spaced;
        last_extra = spaced - advance;
    }
    let pen = pen - last_extra;
    let x0 = match align_x {
        "Center" => -pen / 2.0,
        "Right" => -pen,
        _ => 0.0,
    };
    let (ascender, descender) = (face.ascender() as f32 * scale, face.descender() as f32 * scale);
    let y0 = match align_y {
        "Top" => -ascender,
        "Middle" => -(ascender + descender) / 2.0,
        "Bottom" => -descender,
        _ => 0.0,
    };
    for g in &mut glyphs {
        g.offset += Vec2::new(x0, y0);
    }
    Ok(glyphs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn font() -> Option<Vec<u8>> {
        std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../RefugeeSceneTest/assets/fonts/Unispace.otf")).ok()
    }

    #[test]
    fn a_string_has_a_glyph_per_character_and_is_centred() {
        let Some(font) = font() else { return };
        let g = layout(&font, "AB A", 1.0, 1.0, 1.0, "Center", "Baseline").expect("laid out");
        assert_eq!(g.len(), 4);
        assert!(!g[0].contours.is_empty());
        assert!(g[3].offset.x > g[0].offset.x);
        let first = g.first().unwrap().offset.x;
        assert!(first < 0.0, "a centred line starts left of the origin: {first}");
        // The letter A is about as tall as the line's cap height.
        let top = g[0].contours.iter().flatten().map(|p| p.y).fold(f32::MIN, f32::max);
        assert!((0.3..1.0).contains(&top), "{top}");
    }

    #[test]
    fn a_hole_glyph_has_two_contours() {
        let Some(font) = font() else { return };
        let g = layout(&font, "O", 1.0, 1.0, 1.0, "Left", "Baseline").expect("laid out");
        assert!(g[0].contours.len() >= 2, "{}", g[0].contours.len());
    }
}
