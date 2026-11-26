//! Text: TrueType fonts rasterized into a glyph atlas texture.
//!
//! A [`Font`] is one typeface at one pixel size. Its glyphs (Latin-1 plus a few common
//! symbols) are rasterized once with `fontdue`, packed into a single atlas texture, and drawn
//! with [`SmartDraw::draw_text`](crate::SmartDraw::draw_text) as one textured quad per glyph.
//! All glyphs of a font share one texture, so text batches into a single draw call.

use std::collections::HashMap;
use std::path::Path;

use crate::{Graphics, Rect, Tex2D};

/// Characters in the atlas: printable ASCII, Latin-1, and some typographic symbols.
fn charset() -> impl Iterator<Item = char> {
    (' '..='~')
        .chain('\u{A0}'..='\u{FF}')
        .chain(['–', '—', '‘', '’', '“', '”', '•', '…', '€', '→', '←', '↑', '↓', '✕'])
}

/// One glyph in the atlas.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Glyph {
    /// Region of the atlas texture, in pixels. Empty (zero size) for blank glyphs like space.
    pub src: Rect,
    /// Where the glyph's top-left lies relative to the pen position on the line's top edge.
    pub offset: (f32, f32),
    /// How far the pen moves after this glyph.
    pub advance: f32,
}

/// Everything about a font except the GPU texture: the atlas pixels and the metrics. Plain
/// CPU data, so it can be built and tested without a GPU.
pub(crate) struct FontData {
    face: fontdue::Font,
    size: f32,
    pub atlas_width: u32,
    pub atlas_height: u32,
    /// RGBA8: white, with the glyph coverage in alpha.
    pub pixels: Vec<u8>,
    glyphs: HashMap<char, Glyph>,
    ascent: f32,
    line_height: f32,
}

impl FontData {
    pub fn build(bytes: &[u8], size: f32) -> Result<Self, String> {
        if !(size > 0.0) {
            return Err("font size must be positive".into());
        }
        let face = fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default())
            .map_err(|e| format!("not a usable font: {e}"))?;
        let lines = face.horizontal_line_metrics(size);
        let ascent = lines.map_or(size * 0.8, |l| l.ascent);
        let line_height = lines.map_or(size * 1.2, |l| l.new_line_size);

        // Rasterize everything the font has.
        let mut rasters = Vec::new();
        for ch in charset() {
            if ch != ' ' && face.lookup_glyph_index(ch) == 0 {
                continue; // the font has no glyph for it
            }
            let (m, coverage) = face.rasterize(ch, size);
            rasters.push((ch, m, coverage));
        }

        // Shelf-pack into the smallest power-of-two square that fits (with a gap so linear
        // filtering never picks up a neighbour).
        const GAP: usize = 2;
        let mut side = 128usize;
        let placements = loop {
            if let Some(p) = shelf_pack(&rasters, side, GAP) {
                break p;
            }
            side *= 2;
            if side > 4096 {
                return Err(format!("font size {size} is too large for the glyph atlas"));
            }
        };

        let mut pixels = vec![255u8; side * side * 4];
        for px in pixels.chunks_exact_mut(4) {
            px[3] = 0;
        }
        let mut glyphs = HashMap::new();
        for ((ch, m, coverage), &(x, y)) in rasters.iter().zip(&placements) {
            for row in 0..m.height {
                for col in 0..m.width {
                    pixels[((y + row) * side + x + col) * 4 + 3] = coverage[row * m.width + col];
                }
            }
            glyphs.insert(
                *ch,
                Glyph {
                    src: Rect::new(x as f32, y as f32, m.width as f32, m.height as f32),
                    offset: (m.xmin as f32, ascent - (m.ymin as f32 + m.height as f32)),
                    advance: m.advance_width,
                },
            );
        }

        Ok(Self {
            face,
            size,
            atlas_width: side as u32,
            atlas_height: side as u32,
            pixels,
            glyphs,
            ascent,
            line_height,
        })
    }

    pub fn size(&self) -> f32 {
        self.size
    }

    pub fn line_height(&self) -> f32 {
        self.line_height
    }

    pub fn ascent(&self) -> f32 {
        self.ascent
    }

    fn glyph(&self, ch: char) -> Option<&Glyph> {
        self.glyphs.get(&ch).or_else(|| self.glyphs.get(&'?'))
    }

    /// Calls `emit(glyph, x, y)` for every visible glyph of `text` with its top-left position,
    /// starting with the top-left of the first line at (`x`, `y`). `\n` starts a new line.
    pub fn layout(&self, text: &str, x: f32, y: f32, mut emit: impl FnMut(&Glyph, f32, f32)) {
        let (mut pen_x, mut line_y) = (x, y);
        let mut previous: Option<char> = None;
        for ch in text.chars() {
            if ch == '\n' {
                pen_x = x;
                line_y += self.line_height;
                previous = None;
                continue;
            }
            let Some(glyph) = self.glyph(ch) else { continue };
            if let Some(prev) = previous {
                pen_x += self.face.horizontal_kern(prev, ch, self.size).unwrap_or(0.0);
            }
            if glyph.src.w > 0.0 && glyph.src.h > 0.0 {
                emit(glyph, pen_x + glyph.offset.0, line_y + glyph.offset.1);
            }
            pen_x += glyph.advance;
            previous = Some(ch);
        }
    }

    /// Width of the widest line and total height of `text`.
    pub fn measure(&self, text: &str) -> (f32, f32) {
        let (mut width, mut pen_x, mut lines) = (0.0f32, 0.0f32, 1usize);
        let mut previous: Option<char> = None;
        for ch in text.chars() {
            if ch == '\n' {
                width = width.max(pen_x);
                pen_x = 0.0;
                lines += 1;
                previous = None;
                continue;
            }
            let Some(glyph) = self.glyph(ch) else { continue };
            if let Some(prev) = previous {
                pen_x += self.face.horizontal_kern(prev, ch, self.size).unwrap_or(0.0);
            }
            pen_x += glyph.advance;
            previous = Some(ch);
        }
        (width.max(pen_x), lines as f32 * self.line_height)
    }
}

/// Places each glyph bitmap on shelves in a `side` x `side` area; `None` if they do not fit.
fn shelf_pack(
    rasters: &[(char, fontdue::Metrics, Vec<u8>)],
    side: usize,
    gap: usize,
) -> Option<Vec<(usize, usize)>> {
    let (mut x, mut y, mut shelf_height) = (gap, gap, 0usize);
    let mut out = Vec::with_capacity(rasters.len());
    for (_, m, _) in rasters {
        if x + m.width + gap > side {
            x = gap;
            y += shelf_height + gap;
            shelf_height = 0;
        }
        if y + m.height + gap > side || m.width + 2 * gap > side {
            return None;
        }
        out.push((x, y));
        x += m.width + gap;
        shelf_height = shelf_height.max(m.height);
    }
    Some(out)
}

/// A typeface at one pixel size, ready to draw with
/// [`SmartDraw::draw_text`](crate::SmartDraw::draw_text).
pub struct Font {
    data: FontData,
    atlas: Tex2D,
}

impl Font {
    /// Loads a TrueType/OpenType font file at `size` pixels (the em height).
    pub fn load(gfx: &Graphics, path: impl AsRef<Path>, size: f32) -> Result<Self, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| format!("cannot read font '{}': {e}", path.display()))?;
        Self::from_bytes(gfx, &bytes, size).map_err(|e| format!("font '{}': {e}", path.display()))
    }

    /// Builds a font from the bytes of a TrueType/OpenType file.
    pub fn from_bytes(gfx: &Graphics, bytes: &[u8], size: f32) -> Result<Self, String> {
        let data = FontData::build(bytes, size)?;
        let atlas = Tex2D::from_rgba8(gfx, data.atlas_width, data.atlas_height, &data.pixels)
            .map_err(|e| e.to_string())?;
        Ok(Self { data, atlas })
    }

    /// The em height in pixels.
    pub fn size(&self) -> f32 {
        self.data.size()
    }

    /// Distance between the baselines of consecutive lines.
    pub fn line_height(&self) -> f32 {
        self.data.line_height()
    }

    /// Distance from the top of a line to its baseline.
    pub fn ascent(&self) -> f32 {
        self.data.ascent()
    }

    /// Size of `text` in pixels: the widest line, and all lines' height.
    pub fn measure(&self, text: &str) -> (f32, f32) {
        self.data.measure(text)
    }

    pub(crate) fn atlas(&self) -> &Tex2D {
        &self.atlas
    }

    pub(crate) fn data(&self) -> &FontData {
        &self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Any common system font, so the tests need no bundled file.
    fn system_font() -> Option<Vec<u8>> {
        ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
            .iter()
            .find_map(|p| std::fs::read(p).ok())
    }

    #[test]
    fn builds_an_atlas_with_the_expected_glyphs() {
        let Some(bytes) = system_font() else { return eprintln!("skipping: no system font") };
        let f = FontData::build(&bytes, 20.0).unwrap();
        for ch in "AaZz09 ?!@é".chars() {
            assert!(f.glyphs.contains_key(&ch), "missing {ch:?}");
        }
        // Visible glyphs have pixels; the space does not.
        assert!(f.glyphs[&'A'].src.w > 0.0);
        assert_eq!(f.glyphs[&' '].src.w, 0.0);
        assert_eq!(f.pixels.len(), (f.atlas_width * f.atlas_height * 4) as usize);
        // The atlas actually contains ink, and its colour channels are white.
        assert!(f.pixels.chunks_exact(4).any(|p| p[3] > 200));
        assert!(f.pixels.chunks_exact(4).all(|p| p[..3] == [255, 255, 255]));
    }

    #[test]
    fn glyph_regions_do_not_overlap() {
        let Some(bytes) = system_font() else { return };
        let f = FontData::build(&bytes, 24.0).unwrap();
        let regions: Vec<Rect> = f.glyphs.values().map(|g| g.src).filter(|r| r.w > 0.0).collect();
        for (i, a) in regions.iter().enumerate() {
            assert!(a.right() <= f.atlas_width as f32 && a.bottom() <= f.atlas_height as f32);
            for b in &regions[i + 1..] {
                let overlap = a.x < b.right() && b.x < a.right() && a.y < b.bottom() && b.y < a.bottom();
                assert!(!overlap, "{a:?} overlaps {b:?}");
            }
        }
    }

    #[test]
    fn measuring_text() {
        let Some(bytes) = system_font() else { return };
        let f = FontData::build(&bytes, 20.0).unwrap();
        let (w1, h1) = f.measure("Hello");
        let (w2, _) = f.measure("Hello Hello");
        assert!(w1 > 20.0 && h1 == f.line_height());
        assert!(w2 > w1 * 1.8 && w2 < w1 * 2.5, "{w1} vs {w2}");
        // Two lines: as wide as the wider one, twice as tall.
        let (w, h) = f.measure("Hello\nHi");
        assert!((w - w1).abs() < 0.01 && (h - 2.0 * f.line_height()).abs() < 0.01);
        assert_eq!(f.measure("").0, 0.0);
    }

    #[test]
    fn layout_places_glyphs_left_to_right_on_the_baseline() {
        let Some(bytes) = system_font() else { return };
        let f = FontData::build(&bytes, 20.0).unwrap();
        let mut placed = Vec::new();
        f.layout("Hi", 100.0, 50.0, |g, x, y| placed.push((g.src, x, y)));
        assert_eq!(placed.len(), 2);
        assert!(placed[1].1 > placed[0].1, "second glyph is to the right");
        // Glyphs sit within the first line box.
        for (src, _, y) in &placed {
            assert!(*y >= 50.0 - 1.0 && *y + src.h <= 50.0 + f.line_height() + 1.0);
        }
        // A newline moves down by one line height.
        let mut lines = Vec::new();
        f.layout("I\nI", 0.0, 0.0, |_, _, y| lines.push(y));
        assert!((lines[1] - lines[0] - f.line_height()).abs() < 0.01);
    }

    #[test]
    fn unknown_characters_fall_back_and_bad_input_is_an_error() {
        let Some(bytes) = system_font() else { return };
        let f = FontData::build(&bytes, 16.0).unwrap();
        // A character outside the atlas draws as '?', not nothing.
        let mut count = 0;
        f.layout("\u{4E2D}", 0.0, 0.0, |_, _, _| count += 1);
        assert_eq!(count, 1);
        assert!(FontData::build(b"definitely not a font", 16.0).is_err());
        assert!(FontData::build(&bytes, 0.0).is_err());
    }
}
