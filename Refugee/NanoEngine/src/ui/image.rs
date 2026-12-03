//! [`IImage`]: a control that draws a [`Tex2D`].

use std::rc::Rc;

use crate::{Color, Rect, SmartDraw, Tex2D};

use super::control::{ControlBase, IControl};
use super::theme::AppTheme;

/// How an image is fitted into its control's rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageFit {
    /// Stretch to fill the rectangle exactly (may distort). The default.
    #[default]
    Stretch,
    /// Scale uniformly so the whole image is visible, centered; empty bars where the
    /// aspect ratios differ.
    Contain,
    /// Scale uniformly so the rectangle is completely covered, centered; the overhang is
    /// cropped.
    Cover,
}

/// Draws a texture inside the control's rectangle.
///
/// The control starts out at the texture's native size. The texture is shared (`Rc`), so
/// several images can use one `Tex2D`. Release the UI before the engine shuts down
/// (`GameUI` field set to `None` in `App::shutdown`), since it holds GPU resources.
pub struct IImage {
    base: ControlBase,
    texture: Rc<Tex2D>,
    /// Multiplies the texture color; use alpha for transparency. Default: white (no tint).
    pub tint: Color,
    /// Sub-rectangle of the texture to draw, in texture pixels. `None` = the whole texture.
    pub source: Option<Rect>,
    /// How the image is fitted into the control's rectangle.
    pub fit: ImageFit,
}

impl IImage {
    /// Takes a texture by value or as a shared `Rc<Tex2D>`.
    pub fn new(texture: impl Into<Rc<Tex2D>>) -> Self {
        let texture = texture.into();
        let rect = Rect::new(0.0, 0.0, texture.width() as f32, texture.height() as f32);
        Self {
            base: ControlBase::new().with_rect(rect),
            texture,
            tint: Color::WHITE,
            source: None,
            fit: ImageFit::Stretch,
        }
    }

    pub fn at(mut self, x: f32, y: f32) -> Self {
        self.set_position(x, y);
        self
    }

    pub fn sized(mut self, w: f32, h: f32) -> Self {
        self.set_size(w, h);
        self
    }

    pub fn with_tint(mut self, tint: Color) -> Self {
        self.tint = tint;
        self
    }

    /// Draws only the `source` region (texture pixels) of the texture.
    pub fn with_source(mut self, source: Rect) -> Self {
        self.source = Some(source);
        self
    }

    pub fn with_fit(mut self, fit: ImageFit) -> Self {
        self.fit = fit;
        self
    }

    pub fn texture(&self) -> &Rc<Tex2D> {
        &self.texture
    }

    pub fn set_texture(&mut self, texture: impl Into<Rc<Tex2D>>) {
        self.texture = texture.into();
    }
}

impl IControl for IImage {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, _theme: &dyn AppTheme) {
        let full = Rect::new(0.0, 0.0, self.texture.width() as f32, self.texture.height() as f32);
        let (dst, src) = fit_rects(self.fit, rect, self.source.unwrap_or(full));
        // Only pass an explicit source region when it differs from the whole texture.
        let src = (src != full).then_some(src);
        sd.draw_tex_ex(&self.texture, dst, src, self.tint, 0.0);
    }
}

/// Where to draw (`dst`, in the control's space) and which part of the image to sample
/// (`src`, in texture pixels) so that the image `source` fits into `rect` as `fit` says.
fn fit_rects(fit: ImageFit, rect: Rect, source: Rect) -> (Rect, Rect) {
    if source.w <= 0.0 || source.h <= 0.0 || rect.w <= 0.0 || rect.h <= 0.0 {
        return (rect, source);
    }
    match fit {
        ImageFit::Stretch => (rect, source),
        ImageFit::Contain => {
            let scale = (rect.w / source.w).min(rect.h / source.h);
            let (w, h) = (source.w * scale, source.h * scale);
            let dst = Rect::new(rect.x + (rect.w - w) * 0.5, rect.y + (rect.h - h) * 0.5, w, h);
            (dst, source)
        }
        ImageFit::Cover => {
            let scale = (rect.w / source.w).max(rect.h / source.h);
            // The part of the source that is visible: the rectangle's size in source pixels.
            let (w, h) = (rect.w / scale, rect.h / scale);
            let src = Rect::new(
                source.x + (source.w - w) * 0.5,
                source.y + (source.h - h) * 0.5,
                w,
                h,
            );
            (rect, src)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Rect, b: Rect) -> bool {
        (a.x - b.x).abs() < 1e-3
            && (a.y - b.y).abs() < 1e-3
            && (a.w - b.w).abs() < 1e-3
            && (a.h - b.h).abs() < 1e-3
    }

    #[test]
    fn stretch_fills_the_rect_with_the_whole_source() {
        let rect = Rect::new(0.0, 0.0, 400.0, 100.0);
        let source = Rect::new(0.0, 0.0, 200.0, 200.0);
        assert_eq!(fit_rects(ImageFit::Stretch, rect, source), (rect, source));
    }

    #[test]
    fn contain_letterboxes_a_wide_rect() {
        // Square image into a 400x100 box: 100x100, centered horizontally.
        let (dst, src) = fit_rects(
            ImageFit::Contain,
            Rect::new(10.0, 20.0, 400.0, 100.0),
            Rect::new(0.0, 0.0, 200.0, 200.0),
        );
        assert!(close(dst, Rect::new(160.0, 20.0, 100.0, 100.0)), "{dst:?}");
        assert_eq!(src, Rect::new(0.0, 0.0, 200.0, 200.0));
    }

    #[test]
    fn cover_crops_the_overhang_and_keeps_the_aspect() {
        // Square image into a 400x100 box: scale 2, so only a 200x50 band is visible,
        // centered vertically in the image.
        let (dst, src) = fit_rects(
            ImageFit::Cover,
            Rect::new(0.0, 0.0, 400.0, 100.0),
            Rect::new(0.0, 0.0, 200.0, 200.0),
        );
        assert_eq!(dst, Rect::new(0.0, 0.0, 400.0, 100.0));
        assert!(close(src, Rect::new(0.0, 75.0, 200.0, 50.0)), "{src:?}");
        // Same aspect ratio: nothing is cropped.
        let (_, src) = fit_rects(
            ImageFit::Cover,
            Rect::new(0.0, 0.0, 800.0, 400.0),
            Rect::new(0.0, 0.0, 200.0, 100.0),
        );
        assert!(close(src, Rect::new(0.0, 0.0, 200.0, 100.0)), "{src:?}");
    }

    #[test]
    fn cover_works_on_a_sub_region() {
        let (_, src) = fit_rects(
            ImageFit::Cover,
            Rect::new(0.0, 0.0, 100.0, 100.0),
            Rect::new(50.0, 10.0, 200.0, 100.0),
        );
        // 100x100 box over a 200x100 region: 100x100 visible, centered in x.
        assert!(close(src, Rect::new(100.0, 10.0, 100.0, 100.0)), "{src:?}");
    }

    #[test]
    fn degenerate_sizes_do_not_divide_by_zero() {
        let rect = Rect::new(0.0, 0.0, 0.0, 0.0);
        let source = Rect::new(0.0, 0.0, 10.0, 10.0);
        assert_eq!(fit_rects(ImageFit::Cover, rect, source), (rect, source));
    }
}
