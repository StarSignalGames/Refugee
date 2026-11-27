//! [`IVBox`] and [`IHBox`]: containers that arrange their children automatically, in a column
//! or a row. Add controls in order; the box places them one after another, with a gap between
//! them, every frame. When a child changes size the rest move to match, so nothing needs
//! positioning by hand.

use crate::Rect;

use super::control::{ControlBase, IControl};
use super::theme::AppTheme;

/// The direction a box stacks its children in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Axis {
    /// Top to bottom (an [`IVBox`]).
    Vertical,
    /// Left to right (an [`IHBox`]).
    Horizontal,
}

/// How a box lays its children out.
#[derive(Debug, Clone, Copy, PartialEq)]
struct BoxStyle {
    /// Gap between neighbouring children, in pixels.
    spacing: f32,
    /// Empty margin between the box's edge and its children, in pixels.
    padding: f32,
    /// Stretch each child across the box's width (vertical) or height (horizontal).
    stretch: bool,
}

impl Default for BoxStyle {
    fn default() -> Self {
        Self { spacing: 8.0, padding: 0.0, stretch: false }
    }
}

/// Places the visible children along `axis` and returns the length the content needs along
/// it, padding included. Children that fill their parent and hidden children take no room.
fn arrange(children: &mut [Box<dyn IControl>], axis: Axis, style: BoxStyle, size: (f32, f32)) -> f32 {
    let p = style.padding;
    let cross = match axis {
        Axis::Vertical => size.0,
        Axis::Horizontal => size.1,
    } - 2.0 * p;
    let cross = cross.max(0.0);

    let mut cursor = p;
    let mut placed = false;
    for child in children.iter_mut() {
        let base = child.base_mut();
        if !base.visible || base.fill_parent {
            continue;
        }
        if placed {
            cursor += style.spacing;
        }
        placed = true;
        let r = base.rect;
        base.rect = match axis {
            Axis::Vertical => {
                let w = if style.stretch { cross } else { r.w };
                cursor += r.h;
                Rect::new(p, cursor - r.h, w, r.h)
            }
            Axis::Horizontal => {
                let h = if style.stretch { cross } else { r.h };
                cursor += r.w;
                Rect::new(cursor - r.w, p, r.w, h)
            }
        };
    }
    cursor + p
}

/// Defines a box type: the same builder and layout for each direction.
macro_rules! define_box {
    ($(#[$doc:meta])* $name:ident, $axis:expr) => {
        $(#[$doc])*
        pub struct $name {
            base: ControlBase,
            style: BoxStyle,
            shrink: bool,
        }

        impl $name {
            pub fn new() -> Self {
                Self {
                    base: ControlBase::new().with_rect(Rect::new(0.0, 0.0, 200.0, 200.0)),
                    style: BoxStyle::default(),
                    shrink: false,
                }
            }

            pub fn at(mut self, x: f32, y: f32) -> Self {
                self.base.rect.x = x;
                self.base.rect.y = y;
                self
            }

            pub fn sized(mut self, w: f32, h: f32) -> Self {
                self.base.rect.w = w;
                self.base.rect.h = h;
                self
            }

            /// Gap between neighbouring children, in pixels (default 8).
            pub fn spacing(mut self, px: f32) -> Self {
                self.style.spacing = px;
                self
            }

            /// Margin between the box's edge and its children, in pixels (default 0).
            pub fn padding(mut self, px: f32) -> Self {
                self.style.padding = px;
                self
            }

            /// Stretch every child across the box (its width in a column, its height in a row).
            pub fn stretch(mut self) -> Self {
                self.style.stretch = true;
                self
            }

            /// Size the box along its stacking direction to fit its children, instead of the
            /// size it was given. The other direction keeps the given size.
            pub fn shrink_to_fit(mut self) -> Self {
                self.shrink = true;
                self
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl IControl for $name {
            fn base(&self) -> &ControlBase {
                &self.base
            }

            fn base_mut(&mut self) -> &mut ControlBase {
                &mut self.base
            }

            fn on_update(&mut self, _dt: f32, _theme: &dyn AppTheme) {
                let axis: Axis = $axis;
                let size = (self.base.rect.w, self.base.rect.h);
                let needed = arrange(&mut self.base.children, axis, self.style, size);
                if self.shrink {
                    match axis {
                        Axis::Vertical => self.base.rect.h = needed,
                        Axis::Horizontal => self.base.rect.w = needed,
                    }
                }
            }
        }
    };
}

define_box!(
    /// Stacks its children top to bottom, in the order they were added.
    IVBox,
    Axis::Vertical
);

define_box!(
    /// Stacks its children left to right, in the order they were added.
    IHBox,
    Axis::Horizontal
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::{DefaultTheme, IPanel};

    fn panel(w: f32, h: f32) -> Box<dyn IControl> {
        Box::new(IPanel::new().sized(w, h))
    }

    fn rects(b: &dyn IControl) -> Vec<(f32, f32, f32, f32)> {
        b.children().iter().map(|c| {
            let r = c.base().rect;
            (r.x, r.y, r.w, r.h)
        }).collect()
    }

    fn update(b: &mut dyn IControl) {
        b.on_update(0.0, &DefaultTheme);
    }

    #[test]
    fn vbox_stacks_top_to_bottom_with_spacing_and_padding() {
        let mut b = IVBox::new().sized(300.0, 500.0).spacing(10.0).padding(5.0);
        b.add_child(panel(100.0, 40.0));
        b.add_child(panel(80.0, 60.0));
        b.add_child(panel(50.0, 20.0));
        update(&mut b);
        assert_eq!(
            rects(&b),
            [(5.0, 5.0, 100.0, 40.0), (5.0, 55.0, 80.0, 60.0), (5.0, 125.0, 50.0, 20.0)]
        );
    }

    #[test]
    fn hbox_stacks_left_to_right_with_spacing_and_padding() {
        let mut b = IHBox::new().sized(500.0, 300.0).spacing(4.0).padding(6.0);
        b.add_child(panel(30.0, 40.0));
        b.add_child(panel(50.0, 70.0));
        update(&mut b);
        assert_eq!(rects(&b), [(6.0, 6.0, 30.0, 40.0), (40.0, 6.0, 50.0, 70.0)]);
    }

    #[test]
    fn stretch_fills_the_cross_axis_inside_the_padding() {
        let mut v = IVBox::new().sized(300.0, 500.0).padding(10.0).stretch();
        v.add_child(panel(20.0, 30.0));
        update(&mut v);
        assert_eq!(rects(&v), [(10.0, 10.0, 280.0, 30.0)]);

        let mut h = IHBox::new().sized(500.0, 120.0).padding(10.0).stretch();
        h.add_child(panel(20.0, 30.0));
        update(&mut h);
        assert_eq!(rects(&h), [(10.0, 10.0, 20.0, 100.0)]);
    }

    #[test]
    fn without_stretch_children_keep_their_own_cross_size() {
        let mut v = IVBox::new().sized(300.0, 500.0);
        v.add_child(panel(20.0, 30.0));
        update(&mut v);
        assert_eq!(rects(&v), [(0.0, 0.0, 20.0, 30.0)]);
    }

    #[test]
    fn hidden_and_fill_parent_children_take_no_room() {
        let mut v = IVBox::new().sized(300.0, 500.0).spacing(10.0);
        v.add_child(panel(10.0, 20.0));
        let mut hidden = IPanel::new().sized(10.0, 900.0);
        hidden.set_visible(false);
        v.add_child(Box::new(hidden));
        let mut fill = IPanel::new();
        fill.base_mut().fill_parent = true;
        v.add_child(Box::new(fill));
        v.add_child(panel(10.0, 20.0));
        update(&mut v);
        let shown: Vec<_> = rects(&v);
        // The second visible child sits one gap below the first: hidden and fill are skipped.
        assert_eq!(shown[0], (0.0, 0.0, 10.0, 20.0));
        assert_eq!(shown[3], (0.0, 30.0, 10.0, 20.0));
    }

    #[test]
    fn shrink_to_fit_follows_the_content_in_its_direction() {
        let mut v = IVBox::new().sized(300.0, 500.0).spacing(10.0).padding(5.0).shrink_to_fit();
        v.add_child(panel(10.0, 40.0));
        v.add_child(panel(10.0, 60.0));
        update(&mut v);
        // 5 + 40 + 10 + 60 + 5 = 120 tall; the width is still the given one.
        assert_eq!(v.size(), (300.0, 120.0));

        let mut h = IHBox::new().sized(500.0, 90.0).spacing(10.0).padding(5.0).shrink_to_fit();
        h.add_child(panel(40.0, 10.0));
        update(&mut h);
        assert_eq!(h.size(), (50.0, 90.0));
    }

    #[test]
    fn an_empty_box_is_just_its_padding() {
        let mut v = IVBox::new().sized(300.0, 500.0).padding(7.0).shrink_to_fit();
        update(&mut v);
        assert_eq!(v.size(), (300.0, 14.0));
    }

    #[test]
    fn layout_follows_when_a_child_changes_size() {
        let mut v = IVBox::new().sized(300.0, 500.0).spacing(10.0);
        v.add_child(panel(10.0, 20.0));
        v.add_child(panel(10.0, 20.0));
        update(&mut v);
        assert_eq!(rects(&v)[1].1, 30.0);

        // The first child grows: the second moves down on the next update, no manual move.
        v.base_mut().children[0].set_size(10.0, 50.0);
        update(&mut v);
        assert_eq!(rects(&v)[1].1, 60.0);
    }
}
