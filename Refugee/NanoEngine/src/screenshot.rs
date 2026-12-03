//! [`Screenshot`]: a copy of a rendered frame, for checking what was actually drawn.

use std::path::Path;

/// A rendered frame read back from the GPU.
///
/// The pixels are the values that were displayed (sRGB-encoded, as in any screenshot), so a
/// color written as `Color::from_hex(0xFF8000)` reads back as `[255, 128, 0, 255]`.
#[derive(Clone)]
pub struct Screenshot {
    pub width: u32,
    pub height: u32,
    /// `width * height * 4` bytes, RGBA, rows from the top.
    rgba: Vec<u8>,
}

impl Screenshot {
    /// Builds a screenshot from BGRA (`swap_red_blue`) or RGBA pixel data.
    pub(crate) fn from_pixels(width: u32, height: u32, mut data: Vec<u8>, swap_red_blue: bool) -> Self {
        if swap_red_blue {
            for px in data.chunks_exact_mut(4) {
                px.swap(0, 2);
            }
        }
        Self { width, height, rgba: data }
    }

    /// A screenshot from RGBA pixel data (`width * height * 4` bytes), e.g. to test code that
    /// inspects screenshots without a GPU.
    pub fn from_rgba(width: u32, height: u32, rgba: Vec<u8>) -> Self {
        assert_eq!(rgba.len(), (width * height * 4) as usize, "pixel data does not match the size");
        Self { width, height, rgba }
    }

    /// The RGBA pixel at (`x`, `y`), origin top-left. Panics if outside the picture.
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        assert!(x < self.width && y < self.height, "pixel ({x}, {y}) outside {}x{}", self.width, self.height);
        let i = ((y * self.width + x) * 4) as usize;
        [self.rgba[i], self.rgba[i + 1], self.rgba[i + 2], self.rgba[i + 3]]
    }

    /// All pixels, RGBA, rows from the top.
    pub fn rgba(&self) -> &[u8] {
        &self.rgba
    }

    /// Writes the picture as a PNG file (handy for looking at what a test saw).
    pub fn save_png(&self, path: impl AsRef<Path>) -> Result<(), String> {
        image::save_buffer(path.as_ref(), &self.rgba, self.width, self.height, image::ColorType::Rgba8)
            .map_err(|e| format!("cannot save '{}': {e}", path.as_ref().display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_is_converted_and_pixels_are_addressable() {
        // 2x1: a blue pixel and a red pixel, stored BGRA.
        let shot = Screenshot::from_pixels(2, 1, vec![255, 0, 0, 255, 0, 0, 255, 255], true);
        assert_eq!(shot.pixel(0, 0), [0, 0, 255, 255], "blue");
        assert_eq!(shot.pixel(1, 0), [255, 0, 0, 255], "red");
        assert_eq!(shot.rgba().len(), 8);
    }

    #[test]
    fn rows_run_from_the_top() {
        let shot = Screenshot::from_pixels(1, 2, vec![1, 2, 3, 4, 5, 6, 7, 8], false);
        assert_eq!(shot.pixel(0, 0), [1, 2, 3, 4]);
        assert_eq!(shot.pixel(0, 1), [5, 6, 7, 8]);
    }

    #[test]
    #[should_panic]
    fn out_of_range_pixels_panic() {
        Screenshot::from_pixels(1, 1, vec![0; 4], false).pixel(1, 0);
    }
}
