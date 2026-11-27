//! [`IControl`]: the interface every UI element implements, and [`ControlBase`], the shared
//! state every control embeds.

use std::sync::atomic::{AtomicU64, Ordering};

use glam::{Mat4, Vec3};

use crate::{MouseButton, Rect, SmartDraw};

use super::rotation::TDRotation;
use super::theme::AppTheme;

/// Unique id of a control, never reused.
pub type ControlId = u64;

/// A mouse press/release/click on a control. `x`/`y` are relative to the control's
/// top-left corner.
#[derive(Debug, Clone, Copy)]
pub struct MouseEvent {
    pub x: f32,
    pub y: f32,
    pub button: MouseButton,
}

/// State shared by all controls. Embed one in your control and return it from
/// [`IControl::base`] / [`IControl::base_mut`].
pub struct ControlBase {
    id: ControlId,
    /// Optional name, handy for debugging and lookups.
    pub name: String,
    /// Position and size in pixels, relative to the parent's top-left corner.
    pub rect: Rect,
    /// Invisible controls (and their children) are neither drawn nor hit-tested.
    pub visible: bool,
    /// Whether this control itself can be hovered/clicked. Its children are unaffected.
    pub mouse_enabled: bool,
    /// 3D rotation (and scale/depth) of this control; inherited by all its children.
    pub rotation: TDRotation,
    /// Clip this control's drawing and all its children to this control's bounds. The clip
    /// follows the control's 3D transform: a rotated control clips to its on-screen quad.
    /// Clipped-away parts are neither drawn nor hoverable/clickable.
    pub clip_children: bool,
    /// Keep this control covering its whole parent: every frame its rectangle is set to
    /// `(0, 0, parent width, parent height)`. Handy for backgrounds, which then follow
    /// the window size.
    pub fill_parent: bool,
    pub(crate) hovered: bool,
    pub(crate) pressed: bool,
    pub(crate) children: Vec<Box<dyn IControl>>,
}

impl ControlBase {
    pub fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            name: String::new(),
            rect: Rect::new(0.0, 0.0, 0.0, 0.0),
            visible: true,
            mouse_enabled: true,
            rotation: TDRotation::IDENTITY,
            clip_children: false,
            fill_parent: false,
            hovered: false,
            pressed: false,
            children: Vec::new(),
        }
    }

    pub fn with_rect(mut self, rect: Rect) -> Self {
        self.rect = rect;
        self
    }

    /// Transform from this control's own space (origin at its top-left corner) to its
    /// parent's: translate to `rect.x/y`, then apply the 3D [`rotation`](Self::rotation)
    /// about its pivot.
    pub fn local_transform(&self) -> Mat4 {
        Mat4::from_translation(Vec3::new(self.rect.x, self.rect.y, 0.0))
            * self.rotation.matrix((self.rect.w, self.rect.h))
    }
}

impl Default for ControlBase {
    fn default() -> Self {
        Self::new()
    }
}

/// The interface of every UI control.
///
/// Implement [`base`](Self::base) and [`base_mut`](Self::base_mut), then override whichever
/// `on_*` events you need; all of them have empty defaults. Events are delivered by
/// [`GameUI`](crate::GameUI).
pub trait IControl {
    fn base(&self) -> &ControlBase;
    fn base_mut(&mut self) -> &mut ControlBase;

    // ---- events (override these) ------------------------------------------------------

    /// Every frame, with the time since the last frame in seconds and the UI's theme (for
    /// sizes such as the title bar height).
    fn on_update(&mut self, _dt: f32, _theme: &dyn AppTheme) {}

    /// Draw this control. `SmartDraw` is already set up with this control's full transform
    /// (parent chain, position and 3D rotation) and clip, so draw in the control's own
    /// space: `rect` is `(0, 0, width, height)`. Take colors and widget looks from `theme`
    /// rather than hard-coding them. Children are drawn afterwards, on top. Called between
    /// `SmartDraw::begin` and `flush`.
    fn on_render(&mut self, _sd: &mut SmartDraw, _rect: Rect, _theme: &dyn AppTheme) {}

    /// The mouse started hovering this control.
    fn on_enter(&mut self) {}

    /// The mouse stopped hovering this control.
    fn on_leave(&mut self) {}

    /// The mouse moved over this control, or while a button pressed on it is still held.
    /// `x`/`y` are relative to the control.
    fn on_mouse_move(&mut self, _x: f32, _y: f32) {}

    /// A mouse button was pressed over this control.
    fn on_mouse_down(&mut self, _e: &MouseEvent) {}

    /// A mouse button pressed on this control was released (even if the mouse moved away).
    fn on_mouse_up(&mut self, _e: &MouseEvent) {}

    /// A button was pressed and released while over this control.
    fn on_click(&mut self, _e: &MouseEvent) {}

    /// The mouse wheel moved while over this control (positive = up). Return `true` if the
    /// control used it; if `false` the event passes to the parent, so a scrolling window
    /// still scrolls when the mouse is over a button inside it.
    fn on_mouse_wheel(&mut self, _delta: f32) -> bool {
        false
    }

    // ---- layout hooks (override for containers) ---------------------------------------------

    /// The part of this control (in its own space) where children live. It is what
    /// `clip_children` clips children to, and what `fill_parent` children fill. Defaults to
    /// the whole control; a window returns the area below its title bar.
    fn client_rect(&self) -> Rect {
        let r = self.base().rect;
        Rect::new(0.0, 0.0, r.w, r.h)
    }

    /// The rectangle, in the space children are positioned in (see
    /// [`child_origin`](Self::child_origin)), that a `fill_parent` child covers. Defaults to
    /// the client area; the UI's root overrides it to cover the whole screen.
    fn fill_rect(&self) -> Rect {
        let client = self.client_rect();
        Rect::new(0.0, 0.0, client.w, client.h)
    }

    /// Where children's `(0, 0)` is, in this control's own space. Defaults to the top-left
    /// corner; a window returns the top-left of its client area shifted up by the scroll
    /// offset, which is all it takes to scroll its content.
    fn child_origin(&self) -> (f32, f32) {
        (0.0, 0.0)
    }

    // ---- helpers (provided) -----------------------------------------------------------

    fn id(&self) -> ControlId {
        self.base().id
    }

    /// Position relative to the parent.
    fn position(&self) -> (f32, f32) {
        let r = self.base().rect;
        (r.x, r.y)
    }

    fn set_position(&mut self, x: f32, y: f32) {
        let r = &mut self.base_mut().rect;
        r.x = x;
        r.y = y;
    }

    fn size(&self) -> (f32, f32) {
        let r = self.base().rect;
        (r.w, r.h)
    }

    fn set_size(&mut self, w: f32, h: f32) {
        let r = &mut self.base_mut().rect;
        r.w = w;
        r.h = h;
    }

    fn set_rect(&mut self, rect: Rect) {
        self.base_mut().rect = rect;
    }

    fn is_visible(&self) -> bool {
        self.base().visible
    }

    fn set_visible(&mut self, visible: bool) {
        self.base_mut().visible = visible;
    }

    fn set_mouse_enabled(&mut self, enabled: bool) {
        self.base_mut().mouse_enabled = enabled;
    }

    /// 3D rotation of this control (and its children).
    fn rotation(&self) -> &TDRotation {
        &self.base().rotation
    }

    fn rotation_mut(&mut self) -> &mut TDRotation {
        &mut self.base_mut().rotation
    }

    fn set_rotation(&mut self, rotation: TDRotation) {
        self.base_mut().rotation = rotation;
    }

    /// Clip this control and its children to this control's bounds (3D-aware).
    fn set_clip_children(&mut self, clip: bool) {
        self.base_mut().clip_children = clip;
    }

    /// The mouse is currently over this control.
    fn is_hovered(&self) -> bool {
        self.base().hovered
    }

    /// A mouse button pressed on this control is still held.
    fn is_pressed(&self) -> bool {
        self.base().pressed
    }

    /// Adds `child` on top of the existing children. Its position is relative to this control.
    fn add_child(&mut self, child: Box<dyn IControl>) -> ControlId {
        let id = child.id();
        self.base_mut().children.push(child);
        id
    }

    /// Removes and returns a direct child.
    fn remove_child(&mut self, id: ControlId) -> Option<Box<dyn IControl>> {
        let children = &mut self.base_mut().children;
        let index = children.iter().position(|c| c.id() == id)?;
        Some(children.remove(index))
    }

    fn children(&self) -> &[Box<dyn IControl>] {
        &self.base().children
    }
}
