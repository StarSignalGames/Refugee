//! [`IWindow`]: a framed container with an optional title bar and close button. When its
//! content is taller than the visible area it grows a vertical scrollbar.

use crate::{MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, IControl, MouseEvent};
use super::theme::{AppTheme, DefaultTheme, ThemeColor, ThemeMetrics, WidgetState};

/// Pixels scrolled per notch of the mouse wheel.
const WHEEL_STEP: f32 = 48.0;
/// The square in the bottom-right corner that resizes a resizable window.
const RESIZE_GRIP: f32 = 16.0;
/// The smallest size a window can be resized to, in pixels.
pub const MIN_WINDOW_SIZE: (f32, f32) = (140.0, 90.0);

/// The size a window has after dragging its resize grip: the size it started at, plus how far
/// the mouse moved since the grab, never smaller than [`MIN_WINDOW_SIZE`].
fn resized(start: (f32, f32), grab: (f32, f32), mouse: (f32, f32)) -> (f32, f32) {
    (
        (start.0 + mouse.0 - grab.0).max(MIN_WINDOW_SIZE.0),
        (start.1 + mouse.1 - grab.1).max(MIN_WINDOW_SIZE.1),
    )
}

/// Where every part of a window is, for a given size, theme metrics and content height.
/// Pure geometry (no drawing, no state), so it can be tested exactly. All rectangles are in
/// the window's own space.
#[derive(Debug, Clone, Copy)]
struct WindowLayout {
    size: (f32, f32),
    has_title_bar: bool,
    metrics: ThemeMetrics,
    /// Height of the content the window holds.
    content_height: f32,
}

impl WindowLayout {
    fn title_bar(&self) -> Rect {
        let h = if self.has_title_bar { self.metrics.title_bar_height } else { 0.0 };
        Rect::new(0.0, 0.0, self.size.0, h)
    }

    /// The area inside the frame below the title bar, scrollbar strip included.
    fn body(&self) -> Rect {
        let b = self.metrics.border_width;
        let top = if self.has_title_bar { self.metrics.title_bar_height } else { b };
        Rect::new(b, top, (self.size.0 - 2.0 * b).max(0.0), (self.size.1 - top - b).max(0.0))
    }

    fn max_scroll(&self) -> f32 {
        (self.content_height - self.body().h).max(0.0)
    }

    fn scrollable(&self) -> bool {
        self.max_scroll() > 0.0
    }

    /// Where content is visible: the body, minus the scrollbar strip when there is one.
    fn client(&self) -> Rect {
        let body = self.body();
        if self.scrollable() {
            Rect::new(body.x, body.y, (body.w - self.metrics.scrollbar_width).max(0.0), body.h)
        } else {
            body
        }
    }

    fn track(&self) -> Rect {
        let body = self.body();
        Rect::new(body.right() - self.metrics.scrollbar_width, body.y, self.metrics.scrollbar_width, body.h)
    }

    fn thumb_length(&self) -> f32 {
        let track = self.track();
        let proportional = track.h * self.body().h / self.content_height.max(1.0);
        proportional.max(self.metrics.min_scroll_thumb.min(track.h)).min(track.h)
    }

    fn thumb(&self, scroll: f32) -> Rect {
        let track = self.track();
        let len = self.thumb_length();
        let max = self.max_scroll();
        let t = if max > 0.0 { (scroll / max).clamp(0.0, 1.0) } else { 0.0 };
        Rect::new(track.x, track.y + (track.h - len) * t, track.w, len)
    }

    /// The scroll offset that puts the top of the thumb at `thumb_top` (a y in window space).
    fn scroll_for_thumb_top(&self, thumb_top: f32) -> f32 {
        let track = self.track();
        let travel = track.h - self.thumb_length();
        if travel <= 0.0 {
            return 0.0;
        }
        ((thumb_top - track.y) / travel).clamp(0.0, 1.0) * self.max_scroll()
    }

    fn close_button(&self) -> Rect {
        let side = self.metrics.close_button_size;
        let margin = (self.metrics.title_bar_height - side) * 0.5;
        Rect::new(self.size.0 - side - margin, margin, side, side)
    }
}

/// Which part of the window the mouse is over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    None,
    Close,
    TitleBar,
    Grip,
    Thumb,
    Track,
}

/// A window: a framed container with an optional title bar and close button.
///
/// Children are positioned relative to the content area (below the title bar) and are
/// clipped to it. When their combined extent is taller than the area, a vertical scrollbar
/// appears: drag its thumb, click the track, or use the mouse wheel anywhere over the window.
/// Like any control a window can be rotated in 3D, and everything inside follows.
pub struct IWindow {
    base: ControlBase,
    title: Option<String>,
    closable: bool,
    on_close: Option<Box<dyn FnMut()>>,
    scroll: f32,
    metrics: ThemeMetrics,
    content_height: f32,
    hover: Part,
    /// Distance from the top of the thumb to where it was grabbed, while dragging.
    drag: Option<f32>,
    /// Where inside the window the title bar was grabbed, while the window is being moved.
    move_grab: Option<(f32, f32)>,
    /// Width added to the window while its scrollbar shows.
    scroll_extra: f32,
    pressed_close: bool,
    /// Whether the window can be resized from its bottom-right corner.
    resizable: bool,
    /// Where the resize grip was grabbed (window space) and the size the window had then.
    resize_grab: Option<((f32, f32), (f32, f32))>,
}

impl IWindow {
    pub fn new() -> Self {
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 300.0, 200.0));
        base.clip_children = true;
        Self {
            base,
            title: None,
            closable: false,
            on_close: None,
            scroll: 0.0,
            metrics: DefaultTheme.metrics(),
            content_height: 0.0,
            hover: Part::None,
            drag: None,
            move_grab: None,
            scroll_extra: 0.0,
            pressed_close: false,
            resizable: false,
            resize_grab: None,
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

    /// Shows a title bar with this title.
    pub fn with_title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Shows a close button in the title bar (adding an untitled bar if there is none).
    /// Clicking it hides the window and runs the [`on_close`](Self::on_close) callback.
    pub fn with_close_button(mut self) -> Self {
        self.closable = true;
        self
    }

    /// Lets the user resize the window by dragging its bottom-right corner (and move it by its
    /// title bar, as always). The window never gets smaller than [`MIN_WINDOW_SIZE`].
    pub fn resizable(mut self) -> Self {
        self.resizable = true;
        self
    }

    pub fn set_resizable(&mut self, resizable: bool) {
        self.resizable = resizable;
    }

    pub fn is_resizable(&self) -> bool {
        self.resizable
    }

    /// Runs `callback` when the close button is clicked.
    pub fn on_close(mut self, callback: impl FnMut() + 'static) -> Self {
        self.on_close = Some(Box::new(callback));
        self
    }

    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    pub fn set_title(&mut self, title: impl Into<String>) {
        self.title = Some(title.into());
    }

    /// Current scroll offset in pixels (0 = top).
    pub fn scroll_offset(&self) -> f32 {
        self.scroll
    }

    /// Scrolls to `offset` pixels, kept within the content.
    pub fn set_scroll_offset(&mut self, offset: f32) {
        self.scroll = offset.clamp(0.0, self.layout().max_scroll());
    }

    /// Whether the content is taller than the visible area (so the scrollbar shows).
    pub fn is_scrollable(&self) -> bool {
        self.layout().scrollable()
    }

    /// Total height of the content, as of the last update.
    pub fn content_height(&self) -> f32 {
        self.content_height
    }

    fn has_title_bar(&self) -> bool {
        self.title.is_some() || self.closable
    }

    fn layout(&self) -> WindowLayout {
        WindowLayout {
            size: self.size(),
            has_title_bar: self.has_title_bar(),
            metrics: self.metrics,
            content_height: self.content_height,
        }
    }

    fn part_at(&self, x: f32, y: f32) -> Part {
        let layout = self.layout();
        if self.has_title_bar() && self.closable && layout.close_button().contains(x, y) {
            Part::Close
        } else if self.has_title_bar() && layout.title_bar().contains(x, y) {
            Part::TitleBar
        } else if self.resizable && grip_rect(layout.size).contains(x, y) {
            Part::Grip
        } else if layout.scrollable() && layout.thumb(self.scroll).contains(x, y) {
            Part::Thumb
        } else if layout.scrollable() && layout.track().contains(x, y) {
            Part::Track
        } else {
            Part::None
        }
    }

    fn close(&mut self) {
        self.base.visible = false;
        if let Some(callback) = &mut self.on_close {
            callback();
        }
    }
}

/// The resize grip: the square in the window's bottom-right corner.
fn grip_rect(size: (f32, f32)) -> Rect {
    Rect::new(size.0 - RESIZE_GRIP, size.1 - RESIZE_GRIP, RESIZE_GRIP, RESIZE_GRIP)
}

impl Default for IWindow {
    fn default() -> Self {
        Self::new()
    }
}

impl IControl for IWindow {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn client_rect(&self) -> Rect {
        self.layout().client()
    }

    fn child_origin(&self) -> (f32, f32) {
        let client = self.layout().client();
        (client.x, client.y - self.scroll)
    }

    fn on_update(&mut self, _dt: f32, theme: &dyn AppTheme) {
        self.metrics = theme.metrics();
        // The content is as tall as the lowest child reaches (children that fill the window
        // do not count: they follow its size).
        let bottom = self
            .base
            .children
            .iter()
            .filter(|c| c.base().visible && !c.base().fill_parent)
            .map(|c| c.base().rect.bottom())
            .fold(None, |max: Option<f32>, b| Some(max.map_or(b, |m| m.max(b))));
        self.content_height = bottom.map_or(0.0, |b| b + self.metrics.padding);
        // A visible scrollbar takes its strip out of the window's width. Widen the window by
        // that strip, so the content keeps the width it had without the scrollbar.
        let extra = if self.layout().scrollable() { self.metrics.scrollbar_width } else { 0.0 };
        if extra != self.scroll_extra {
            self.base.rect.w += extra - self.scroll_extra;
            self.scroll_extra = extra;
        }
        self.scroll = self.scroll.clamp(0.0, self.layout().max_scroll());
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        let layout = self.layout();
        theme.draw_window_frame(sd, rect);
        if self.has_title_bar() {
            theme.draw_title_bar(sd, layout.title_bar(), self.title.as_deref().unwrap_or(""));
            if self.closable {
                let state = match (self.hover, self.pressed_close) {
                    (Part::Close, true) => WidgetState::Pressed,
                    (Part::Close, false) => WidgetState::Hovered,
                    _ => WidgetState::Normal,
                };
                theme.draw_close_button(sd, layout.close_button(), state);
            }
        }
        if self.resizable {
            // Three dots on the diagonal, the usual resize cue.
            let accent = theme.color(ThemeColor::Accent);
            for i in 0..3 {
                let d = 4.0 + 4.0 * i as f32;
                sd.draw_rect(Rect::new(rect.right() - d - 2.0, rect.bottom() - 3.0, 2.0, 2.0), accent);
                sd.draw_rect(Rect::new(rect.right() - 3.0, rect.bottom() - d - 2.0, 2.0, 2.0), accent);
            }
        }
        if layout.scrollable() {
            let state = if self.drag.is_some() {
                WidgetState::Pressed
            } else if self.hover == Part::Thumb {
                WidgetState::Hovered
            } else {
                WidgetState::Normal
            };
            theme.draw_scrollbar(sd, layout.track(), layout.thumb(self.scroll), state);
        }
    }

    fn on_leave(&mut self) {
        self.hover = Part::None;
    }

    fn on_mouse_move(&mut self, x: f32, y: f32) {
        if let Some((grab, start)) = self.resize_grab {
            // The top-left corner stays put, so the grab point keeps its place in window space.
            let (w, h) = resized(start, grab, (x, y));
            self.base.rect.w = w;
            self.base.rect.h = h;
        } else if let Some(grab) = self.drag {
            let layout = self.layout();
            self.scroll = layout.scroll_for_thumb_top(y - grab);
        } else if let Some((gx, gy)) = self.move_grab {
            // The grab point stays under the cursor: the window follows the mouse by the
            // distance it moved. The next event's local coordinates are measured from the
            // new position, so the grab point is the same every time.
            let (px, py) = self.position();
            self.set_position(px + x - gx, py + y - gy);
        } else {
            self.hover = self.part_at(x, y);
        }
    }

    fn on_mouse_down(&mut self, e: &MouseEvent) {
        if e.button != MouseButton::Left {
            return;
        }
        self.pressed_close = false;
        let layout = self.layout();
        match self.part_at(e.x, e.y) {
            Part::Close => self.pressed_close = true,
            Part::TitleBar => self.move_grab = Some((e.x, e.y)),
            Part::Grip => self.resize_grab = Some(((e.x, e.y), self.size())),
            Part::Thumb => self.drag = Some(e.y - layout.thumb(self.scroll).y),
            Part::Track => {
                // Page up or down toward the click.
                let page = layout.client().h * 0.9;
                let toward_end = e.y > layout.thumb(self.scroll).y;
                let target = self.scroll + if toward_end { page } else { -page };
                self.scroll = target.clamp(0.0, layout.max_scroll());
            }
            Part::None => {}
        }
    }

    fn on_mouse_up(&mut self, e: &MouseEvent) {
        if e.button == MouseButton::Left {
            self.drag = None;
            self.move_grab = None;
            self.resize_grab = None;
        }
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if e.button == MouseButton::Left && self.pressed_close {
            self.pressed_close = false;
            if self.part_at(e.x, e.y) == Part::Close {
                self.close();
            }
        }
    }

    fn on_mouse_wheel(&mut self, delta: f32) -> bool {
        let max = self.layout().max_scroll();
        if max <= 0.0 {
            return false; // nothing to scroll: let a parent have it
        }
        self.scroll = (self.scroll - delta * WHEEL_STEP).clamp(0.0, max);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metrics() -> ThemeMetrics {
        ThemeMetrics {
            padding: 10.0,
            border_width: 2.0,
            title_bar_height: 30.0,
            close_button_size: 20.0,
            scrollbar_width: 16.0,
            min_scroll_thumb: 20.0,
            button_height: 40.0,
        }
    }

    fn layout(size: (f32, f32), title: bool, content: f32) -> WindowLayout {
        WindowLayout { size, has_title_bar: title, metrics: metrics(), content_height: content }
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    #[test]
    fn body_sits_inside_the_frame_below_the_title_bar() {
        let with = layout((200.0, 150.0), true, 0.0);
        assert_eq!(with.title_bar(), Rect::new(0.0, 0.0, 200.0, 30.0));
        assert_eq!(with.body(), Rect::new(2.0, 30.0, 196.0, 118.0));
        let without = layout((200.0, 150.0), false, 0.0);
        assert_eq!(without.title_bar().h, 0.0);
        assert_eq!(without.body(), Rect::new(2.0, 2.0, 196.0, 146.0));
    }

    #[test]
    fn scrollbar_only_when_the_content_does_not_fit() {
        let fits = layout((200.0, 150.0), true, 118.0); // exactly the body height
        assert!(!fits.scrollable());
        assert_eq!(fits.client(), fits.body());

        let tall = layout((200.0, 150.0), true, 300.0);
        assert!(tall.scrollable());
        assert!(approx(tall.max_scroll(), 300.0 - 118.0));
        // The client area gives up the scrollbar strip on the right.
        assert!(approx(tall.client().w, 196.0 - 16.0));
        assert_eq!(tall.track(), Rect::new(2.0 + 196.0 - 16.0, 30.0, 16.0, 118.0));
        // Content never pushes the layout beyond the window.
        assert!(layout((200.0, 150.0), true, 0.0).max_scroll() == 0.0);
    }

    #[test]
    fn thumb_size_and_position_follow_the_scroll() {
        let l = layout((200.0, 150.0), true, 354.0); // body 118, so 1/3 visible
        let track = l.track();
        let thumb = l.thumb(0.0);
        assert!(approx(thumb.h, track.h / 3.0), "{}", thumb.h);
        assert!(approx(thumb.y, track.y), "thumb starts at the top");
        let end = l.thumb(l.max_scroll());
        assert!(approx(end.bottom(), track.bottom()), "thumb ends at the bottom");
        let mid = l.thumb(l.max_scroll() * 0.5);
        assert!(approx(mid.y, track.y + (track.h - thumb.h) * 0.5));
        // Out-of-range scroll is clamped, never drawing outside the track.
        assert!(approx(l.thumb(-50.0).y, track.y) && approx(l.thumb(9999.0).bottom(), track.bottom()));
    }

    #[test]
    fn thumb_never_gets_smaller_than_the_minimum() {
        let huge = layout((200.0, 150.0), true, 100_000.0);
        assert!(approx(huge.thumb_length(), 20.0));
        let tiny = layout((200.0, 60.0), true, 5_000.0); // track shorter than the minimum
        assert!(tiny.thumb_length() <= tiny.track().h + 1e-3);
    }

    #[test]
    fn dragging_the_thumb_maps_back_to_a_scroll_offset() {
        let l = layout((200.0, 150.0), true, 354.0);
        let track = l.track();
        let travel = track.h - l.thumb_length();
        assert!(approx(l.scroll_for_thumb_top(track.y), 0.0));
        assert!(approx(l.scroll_for_thumb_top(track.y + travel), l.max_scroll()));
        assert!(approx(l.scroll_for_thumb_top(track.y + travel * 0.5), l.max_scroll() * 0.5));
        // Beyond the ends is clamped.
        assert!(approx(l.scroll_for_thumb_top(-1000.0), 0.0));
        assert!(approx(l.scroll_for_thumb_top(1000.0), l.max_scroll()));
        // Round trip: the thumb placed for a scroll maps back to that scroll.
        for s in [0.0, 17.0, 90.0, l.max_scroll()] {
            assert!(approx(l.scroll_for_thumb_top(l.thumb(s).y), s), "scroll {s}");
        }
    }

    #[test]
    fn a_window_widens_by_its_scrollbar_so_the_content_width_is_kept() {
        use crate::ui::{DefaultTheme, IPanel};
        let mut w = IWindow::new().at(0.0, 0.0).sized(200.0, 150.0).with_title("T");
        let client_before = w.client_rect().w;
        w.add_child(Box::new(IPanel::new().at(0.0, 0.0).sized(100.0, 400.0)));
        w.on_update(0.0, &DefaultTheme);
        assert!(w.is_scrollable());
        assert!(approx(w.size().0, 200.0 + 14.0), "{}", w.size().0);
        assert!(approx(w.client_rect().w, client_before));

        // Content that fits again: the window goes back to its own width.
        w.base_mut().children.clear();
        w.on_update(0.0, &DefaultTheme);
        assert!(!w.is_scrollable());
        assert!(approx(w.size().0, 200.0));
    }

    #[test]
    fn resizing_follows_the_mouse_and_stops_at_the_minimum() {
        assert_eq!(resized((200.0, 150.0), (190.0, 140.0), (230.0, 190.0)), (240.0, 200.0));
        assert_eq!(resized((200.0, 150.0), (190.0, 140.0), (0.0, 0.0)), (MIN_WINDOW_SIZE.0, MIN_WINDOW_SIZE.1));
    }

    #[test]
    fn the_grip_is_only_in_the_bottom_right_corner() {
        let g = grip_rect((200.0, 150.0));
        assert!(g.contains(199.0, 149.0));
        assert!(!g.contains(100.0, 100.0));
    }

    #[test]
    fn close_button_is_centered_in_the_title_bar_at_the_right() {
        let l = layout((200.0, 150.0), true, 0.0);
        let c = l.close_button();
        assert!(approx(c.w, 20.0) && approx(c.h, 20.0));
        assert!(approx(c.y, 5.0), "centered vertically in the 30px bar");
        assert!(approx(l.size.0 - c.right(), 5.0), "same margin on the right as the top");
        assert!(l.title_bar().contains(c.x, c.y) && l.title_bar().contains(c.right() - 1.0, c.bottom() - 1.0));
    }
}
