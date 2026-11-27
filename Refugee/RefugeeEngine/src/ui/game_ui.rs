//! [`GameUI`]: owns the root control and drives the whole UI.

use std::cell::Cell;
use std::rc::Rc;

use glam::{Mat4, Vec3};

use crate::{Camera, Input, MouseButton, Rect, SmartDraw};

use super::control::{ControlBase, ControlId, IControl, MouseEvent};
use super::theme::{AppTheme, DefaultTheme};

/// The UI's root control: sits at the design origin, so children are positioned in design
/// coordinates, but a `fill_parent` child covers the whole screen (which may reach past the
/// design area into negative coordinates).
struct RootPanel {
    base: ControlBase,
    visible: Rc<Cell<Rect>>,
}

impl IControl for RootPanel {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn fill_rect(&self) -> Rect {
        self.visible.get()
    }
}

/// Moves the origin of a control's children (see [`IControl::child_origin`]).
fn child_space(world: &Mat4, control: &dyn IControl) -> Mat4 {
    let (x, y) = control.child_origin();
    if x == 0.0 && y == 0.0 {
        *world
    } else {
        *world * Mat4::from_translation(Vec3::new(x, y, 0.0))
    }
}

/// Default distance from the camera to the screen plane, in pixels.
const DEFAULT_CAMERA_DISTANCE: f32 = 1000.0;

/// The resolution UIs are laid out for unless told otherwise.
const DEFAULT_DESIGN_SIZE: (f32, f32) = (1920.0, 1080.0);

/// The game's UI. Holds the root control, and each frame:
/// - [`update`](Self::update) runs control updates and turns mouse input into events
///   (enter / leave / move / down / up / click / wheel) for the control under the cursor,
/// - [`render`](Self::render) draws the tree, parents first and children on top.
///
/// Controls are positioned relative to their parent and can be rotated in 3D
/// ([`TDRotation`](crate::TDRotation)); the transform of a control applies to all its
/// children. The whole UI is seen through one camera at the center of the window, with a
/// perspective set by [`set_camera_distance`](Self::set_camera_distance). Hit testing,
/// hover/click coordinates and clipping all follow the on-screen (projected) shape of
/// each control. The root always covers the window.
pub struct GameUI {
    root: Box<dyn IControl>,
    hovered: Option<ControlId>,
    /// Control that received the press of each mouse button (it also gets the release).
    pressed: [Option<ControlId>; MouseButton::COUNT],
    last_mouse: (f32, f32),
    camera_distance: f32,
    theme: Rc<dyn AppTheme>,
    /// The whole screen in UI units, shared with the root control (which fills children
    /// with it).
    visible: Rc<Cell<Rect>>,
    /// The resolution the UI is laid out for. See [`set_design_size`](Self::set_design_size).
    design_size: (f32, f32),
    /// How the design area maps onto the screen; refreshed by `update`.
    view: View,
}

/// Mapping from UI units to screen pixels: a uniform scale, and where the design area's
/// top-left corner lands on the screen.
#[derive(Debug, Clone, Copy)]
struct View {
    screen: (f32, f32),
    scale: f32,
    origin: (f32, f32),
}

impl View {
    /// The design area is scaled uniformly as large as fits the screen and centered.
    fn fit(screen: (f32, f32), design: (f32, f32)) -> Self {
        let scale = (screen.0 / design.0).min(screen.1 / design.1);
        let origin = ((screen.0 - design.0 * scale) * 0.5, (screen.1 - design.1 * scale) * 0.5);
        Self { screen, scale, origin }
    }

    /// UI units -> screen pixels.
    fn matrix(&self) -> Mat4 {
        Mat4::from_translation(Vec3::new(self.origin.0, self.origin.1, 0.0))
            * Mat4::from_scale(Vec3::splat(self.scale))
    }

    /// The whole screen in UI units. Larger than the design area when the screen's aspect
    /// ratio differs from the design's (the design area stays centered in it).
    fn visible(&self) -> Rect {
        Rect::new(
            -self.origin.0 / self.scale,
            -self.origin.1 / self.scale,
            self.screen.0 / self.scale,
            self.screen.1 / self.scale,
        )
    }
}

impl GameUI {
    /// A UI with the plain default theme (no fonts, so no text). Use
    /// [`with_theme`](Self::with_theme) for a real look.
    pub fn new() -> Self {
        Self::with_theme(Rc::new(DefaultTheme))
    }

    /// A UI whose controls are drawn and sized by `theme`.
    pub fn with_theme(theme: Rc<dyn AppTheme>) -> Self {
        let visible = Rc::new(Cell::new(Rect::new(0.0, 0.0, 0.0, 0.0)));
        let mut root = RootPanel { base: ControlBase::new(), visible: visible.clone() };
        root.base.name = "root".into();
        root.base.mouse_enabled = false; // the root itself is never hovered
        Self {
            root: Box::new(root),
            visible,
            hovered: None,
            pressed: [None; MouseButton::COUNT],
            last_mouse: (f32::NAN, f32::NAN),
            camera_distance: DEFAULT_CAMERA_DISTANCE,
            theme,
            design_size: DEFAULT_DESIGN_SIZE,
            view: View::fit(DEFAULT_DESIGN_SIZE, DEFAULT_DESIGN_SIZE),
        }
    }

    /// The resolution the UI is laid out for, in UI units (default 1920 x 1080). Whatever the
    /// real screen resolution, the design area is scaled uniformly to fit it and centered, so
    /// the UI has the same proportions at every resolution. If the screen's aspect ratio
    /// differs, the extra space shows up beside (or above and below) the design area; the
    /// root control and `fill_parent` backgrounds cover all of it (see
    /// [`bounds`](Self::bounds)).
    pub fn set_design_size(&mut self, width: f32, height: f32) {
        self.design_size = (width.max(1.0), height.max(1.0));
        self.view = View::fit(self.view.screen, self.design_size);
    }

    pub fn design_size(&self) -> (f32, f32) {
        self.design_size
    }

    /// Screen pixels per UI unit.
    pub fn scale(&self) -> f32 {
        self.view.scale
    }

    /// The whole visible screen in UI units, as of the last `update`. It contains the design
    /// area `(0, 0, design width, design height)`, and extends past it (so `x` or `y` may be
    /// negative) when the screen is wider or taller than the design. Use it to anchor
    /// controls to the screen's edges.
    pub fn bounds(&self) -> Rect {
        self.view.visible()
    }

    /// UI units -> screen pixels.
    fn base_transform(&self) -> Mat4 {
        self.view.matrix()
    }

    pub fn set_theme(&mut self, theme: Rc<dyn AppTheme>) {
        self.theme = theme;
    }

    pub fn theme(&self) -> &Rc<dyn AppTheme> {
        &self.theme
    }

    /// The root control; it always spans the whole window.
    pub fn root(&mut self) -> &mut dyn IControl {
        self.root.as_mut()
    }

    /// Adds a control to the root. Shorthand for `root().add_child(..)`.
    pub fn add(&mut self, control: impl IControl + 'static) -> ControlId {
        self.root.add_child(Box::new(control))
    }

    /// Runs `f` on the control with `id` (anywhere in the tree) and returns its result, or
    /// `None` if there is no such control. Use it to move or change a control after adding it.
    pub fn with_control<R>(
        &mut self,
        id: ControlId,
        f: impl FnOnce(&mut dyn IControl) -> R,
    ) -> Option<R> {
        let mut f = Some(f);
        let mut result = None;
        let base = self.base_transform();
        with_control(self.root.as_mut(), id, &base, &mut |c, _| {
            if let Some(f) = f.take() {
                result = Some(f(c));
            }
        });
        result
    }

    /// Distance from the camera to the screen plane in pixels: smaller means stronger
    /// perspective. `f32::INFINITY` turns perspective off (orthographic). Default 1000.
    pub fn set_camera_distance(&mut self, distance: f32) {
        self.camera_distance = distance;
    }

    pub fn camera_distance(&self) -> f32 {
        self.camera_distance
    }

    /// The camera: looks at the middle of the screen. Its distance scales with the UI, so
    /// perspective looks the same at every resolution.
    pub(crate) fn camera(&self) -> Camera {
        Camera::new(
            (self.view.screen.0 * 0.5, self.view.screen.1 * 0.5),
            self.camera_distance * self.view.scale,
        )
    }

    /// Call once per frame from `App::update`.
    pub fn update(&mut self, input: &Input) {
        let screen = input.window_size();
        if screen.0 > 0.0 && screen.1 > 0.0 {
            self.view = View::fit(screen, self.design_size);
        }
        // The root sits at the design origin; `fill_parent` children cover the whole screen.
        self.root.set_rect(Rect::new(0.0, 0.0, self.design_size.0, self.design_size.1));
        self.visible.set(self.view.visible());

        update_tree(self.root.as_mut(), input.delta_time(), &*self.theme);
        self.dispatch_mouse(input);
    }

    /// Call between `sd.begin()` and `sd.flush()` so the UI is batched with everything else.
    /// Leaves `sd`'s camera and transform as it found them.
    pub fn render(&mut self, sd: &mut SmartDraw) {
        let camera = self.camera();
        let base = self.base_transform();
        let (previous_camera, previous_transform) = (sd.camera(), sd.transform());
        sd.set_camera(camera);
        render_tree(self.root.as_mut(), sd, &camera, &base, &*self.theme);
        sd.set_camera(previous_camera);
        sd.set_transform(previous_transform);
    }

    fn dispatch_mouse(&mut self, input: &Input) {
        let camera = self.camera();
        let base = self.base_transform();
        let (mx, my) = input.mouse_position();
        let hit = if input.mouse_in_window() {
            hit_test(self.root.as_ref(), &base, &camera, (mx, my))
        } else {
            None
        };
        // Position on the control's own plane under the cursor (control-local pixels).
        let local = |world: &Mat4| camera.screen_to_local(world, (mx, my)).unwrap_or((0.0, 0.0));

        // Enter / leave.
        if hit != self.hovered {
            if let Some(old) = self.hovered {
                with_control(self.root.as_mut(), old, &base, &mut |c, _| {
                    c.base_mut().hovered = false;
                    c.on_leave();
                });
            }
            if let Some(new) = hit {
                with_control(self.root.as_mut(), new, &base, &mut |c, _| {
                    c.base_mut().hovered = true;
                    c.on_enter();
                });
            }
            self.hovered = hit;
        }

        // Move: to the control holding a pressed button, else the one under the cursor.
        if (mx, my) != self.last_mouse {
            self.last_mouse = (mx, my);
            let target = self.pressed.iter().flatten().next().copied().or(hit);
            if let Some(id) = target {
                with_control(self.root.as_mut(), id, &base, &mut |c, world| {
                    let (x, y) = local(world);
                    c.on_mouse_move(x, y);
                });
            }
        }

        for button in MouseButton::ALL {
            // Press.
            if input.mouse_pressed(button) {
                if let Some(id) = hit {
                    self.pressed[button.index()] = Some(id);
                    with_control(self.root.as_mut(), id, &base, &mut |c, world| {
                        let (x, y) = local(world);
                        c.base_mut().pressed = true;
                        c.on_mouse_down(&MouseEvent { x, y, button });
                    });
                }
            }

            // Release goes to the control that got the press, wherever the mouse is now.
            if input.mouse_released(button) {
                if let Some(id) = self.pressed[button.index()].take() {
                    let still_pressed = self.pressed.iter().any(|p| *p == Some(id));
                    let clicked = hit == Some(id);
                    with_control(self.root.as_mut(), id, &base, &mut |c, world| {
                        let (x, y) = local(world);
                        let e = MouseEvent { x, y, button };
                        c.base_mut().pressed = still_pressed;
                        c.on_mouse_up(&e);
                        if clicked {
                            c.on_click(&e);
                        }
                    });
                }
            }
        }

        // Wheel: to the control under the cursor, then up through its parents until one
        // uses it.
        let scroll = input.scroll_delta();
        if scroll != 0.0 {
            if let Some(path) = hit.and_then(|id| path_to(self.root.as_ref(), id)) {
                for id in path.into_iter().rev() {
                    let mut used = false;
                    with_control(self.root.as_mut(), id, &base, &mut |c, _| {
                        used = c.on_mouse_wheel(scroll);
                    });
                    if used {
                        break;
                    }
                }
            }
        }
    }
}

impl Default for GameUI {
    fn default() -> Self {
        Self::new()
    }
}

fn update_tree(control: &mut dyn IControl, dt: f32, theme: &dyn AppTheme) {
    control.on_update(dt, theme);
    // `fill_parent` children cover the parent's fill area (its client area).
    let fill = control.fill_rect();
    for child in control.base_mut().children.iter_mut() {
        if child.base().fill_parent {
            child.set_rect(fill);
        }
        update_tree(child.as_mut(), dt, theme);
    }
}

fn render_tree(
    control: &mut dyn IControl,
    sd: &mut SmartDraw,
    camera: &Camera,
    parent: &Mat4,
    theme: &dyn AppTheme,
) {
    if !control.base().visible {
        return;
    }
    // Control space -> UI space: the parent's transform, then this control's own.
    let world = *parent * control.base().local_transform();
    if control.base().rotation.cull_back_face && !camera.is_front_facing(&world) {
        return; // its back is turned to us: hide it and everything inside it
    }

    let r = control.base().rect;
    let local = Rect::new(0.0, 0.0, r.w, r.h);
    let clip = control.base().clip_children;

    // The control's own drawing, clipped to its bounds if it clips.
    sd.set_transform(world);
    if clip {
        sd.push_clip(local);
    }
    control.on_render(sd, local, theme);
    if clip {
        sd.pop_clip();
    }

    // Its children, in the child space (scrolled / offset), clipped to the client area.
    let child_world = child_space(&world, control);
    if clip {
        sd.set_transform(world);
        sd.push_clip(control.client_rect());
    }
    for child in control.base_mut().children.iter_mut() {
        render_tree(child.as_mut(), sd, camera, &child_world, theme);
    }
    if clip {
        sd.pop_clip();
    }
}

/// The topmost hoverable control under `mouse`: children are tested last-to-first (the last
/// child is drawn on top), and a control's children are tested before the control itself.
///
/// Each control is tested on its own plane: the cursor is ray-cast onto the plane of the
/// (possibly rotated) control and checked against its rectangle, which is exactly the
/// on-screen quad that gets drawn. A control that clips its children hides them (and itself)
/// everywhere outside its own quad, matching the rendering.
fn hit_test(
    control: &dyn IControl,
    parent: &Mat4,
    camera: &Camera,
    mouse: (f32, f32),
) -> Option<ControlId> {
    let base = control.base();
    if !base.visible {
        return None;
    }
    let world = *parent * base.local_transform();
    if base.rotation.cull_back_face && !camera.is_front_facing(&world) {
        return None;
    }

    let local = camera.screen_to_local(&world, mouse);
    let bounds = Rect::new(0.0, 0.0, base.rect.w, base.rect.h);
    let inside = local.is_some_and(|(x, y)| bounds.contains(x, y));

    // Children are only reachable inside the client area if this control clips them.
    let children_reachable = if base.clip_children {
        let client = control.client_rect();
        local.is_some_and(|(x, y)| client.contains(x, y))
    } else {
        true
    };
    if children_reachable {
        let child_world = child_space(&world, control);
        for child in base.children.iter().rev() {
            if let Some(id) = hit_test(child.as_ref(), &child_world, camera, mouse) {
                return Some(id);
            }
        }
    }
    (base.mouse_enabled && inside).then_some(control.id())
}

/// The ids from `control` down to the control with `id`, both included.
fn path_to(control: &dyn IControl, id: ControlId) -> Option<Vec<ControlId>> {
    if control.id() == id {
        return Some(vec![id]);
    }
    for child in control.base().children.iter() {
        if let Some(mut path) = path_to(child.as_ref(), id) {
            path.insert(0, control.id());
            return Some(path);
        }
    }
    None
}

/// Finds the control with `id` and runs `f` on it with its world transform (control space ->
/// UI space). Returns whether it was found.
fn with_control(
    control: &mut dyn IControl,
    id: ControlId,
    parent: &Mat4,
    f: &mut dyn FnMut(&mut dyn IControl, &Mat4),
) -> bool {
    let world = *parent * control.base().local_transform();
    if control.id() == id {
        f(control, &world);
        return true;
    }
    let child_world = child_space(&world, control);
    control
        .base_mut()
        .children
        .iter_mut()
        .any(|child| with_control(child.as_mut(), id, &child_world, f))
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use super::*;
    use crate::{IPanel, TDRotation};
    use crate::ui::control::ControlBase;

    type Log = Rc<RefCell<Vec<String>>>;

    /// Records every event it receives as "<name>:<event>".
    struct Probe {
        base: ControlBase,
        name: &'static str,
        log: Log,
        /// Local coordinates of the last mouse press.
        down_at: Rc<Cell<(f32, f32)>>,
        /// Whether `on_mouse_wheel` reports the wheel as used (or lets it bubble up).
        wheel_used: bool,
    }

    impl Probe {
        fn new(name: &'static str, rect: Rect, log: &Log) -> Self {
            Self {
                base: ControlBase::new().with_rect(rect),
                name,
                log: log.clone(),
                down_at: Rc::new(Cell::new((f32::NAN, f32::NAN))),
                wheel_used: true,
            }
        }

        fn note(&self, what: String) {
            self.log.borrow_mut().push(format!("{}:{what}", self.name));
        }
    }

    impl IControl for Probe {
        fn base(&self) -> &ControlBase {
            &self.base
        }
        fn base_mut(&mut self) -> &mut ControlBase {
            &mut self.base
        }
        fn on_enter(&mut self) {
            self.note("enter".into());
        }
        fn on_leave(&mut self) {
            self.note("leave".into());
        }
        fn on_mouse_down(&mut self, e: &MouseEvent) {
            self.down_at.set((e.x, e.y));
            self.note(format!("down({},{})", e.x, e.y));
        }
        fn on_mouse_up(&mut self, _e: &MouseEvent) {
            self.note("up".into());
        }
        fn on_click(&mut self, _e: &MouseEvent) {
            self.note("click".into());
        }
        fn on_mouse_wheel(&mut self, d: f32) -> bool {
            self.note(format!("wheel({d})"));
            self.wheel_used
        }
    }

    /// Runs one UI frame with the mouse at (x, y) and the given left-button transition.
    fn frame(ui: &mut GameUI, input: &mut Input, x: f32, y: f32, left: Option<bool>) {
        input.set_mouse_position(x, y);
        if let Some(down) = left {
            input.set_button(MouseButton::Left, down);
        }
        ui.update(input);
        input.end_frame();
    }

    fn setup() -> (GameUI, Input, Log) {
        let mut input = Input::default();
        input.set_window_size(1280, 720);
        // The view of the screen is set by the first update, as in the engine. These tests
        // use a 1280x720 design on a 1280x720 screen, so UI units are screen pixels.
        let mut ui = GameUI::new();
        ui.set_design_size(1280.0, 720.0);
        ui.update(&input);
        (ui, input, Log::default())
    }

    fn take(log: &Log) -> Vec<String> {
        std::mem::take(&mut *log.borrow_mut())
    }

    /// Where the point `local` of a control with transform `world` appears on screen.
    fn screen_of(ui: &GameUI, world: &Mat4, local: (f32, f32)) -> (f32, f32) {
        let p = world.transform_point3(glam::Vec3::new(local.0, local.1, 0.0));
        let [x, y, w] = ui.camera().project(p);
        (x / w, y / w)
    }

    // ---- flat (2D) behaviour ----------------------------------------------------------

    #[test]
    fn hover_enter_and_leave() {
        let (mut ui, mut input, log) = setup();
        ui.add(Probe::new("a", Rect::new(100.0, 100.0, 50.0, 50.0), &log));

        frame(&mut ui, &mut input, 10.0, 10.0, None);
        assert!(take(&log).is_empty());
        frame(&mut ui, &mut input, 120.0, 120.0, None);
        assert_eq!(take(&log), ["a:enter"]);
        frame(&mut ui, &mut input, 125.0, 125.0, None); // still inside: no new event
        assert!(take(&log).is_empty());
        frame(&mut ui, &mut input, 300.0, 300.0, None);
        assert_eq!(take(&log), ["a:leave"]);
    }

    #[test]
    fn click_gives_down_up_click_with_local_coordinates() {
        let (mut ui, mut input, log) = setup();
        ui.add(Probe::new("a", Rect::new(100.0, 100.0, 50.0, 50.0), &log));

        frame(&mut ui, &mut input, 110.0, 120.0, None);
        take(&log);
        frame(&mut ui, &mut input, 110.0, 120.0, Some(true));
        assert_eq!(take(&log), ["a:down(10,20)"]);
        frame(&mut ui, &mut input, 110.0, 120.0, Some(false));
        assert_eq!(take(&log), ["a:up", "a:click"]);
    }

    #[test]
    fn releasing_off_the_control_is_up_without_click() {
        let (mut ui, mut input, log) = setup();
        ui.add(Probe::new("a", Rect::new(100.0, 100.0, 50.0, 50.0), &log));

        frame(&mut ui, &mut input, 110.0, 110.0, Some(true));
        take(&log);
        frame(&mut ui, &mut input, 400.0, 400.0, None); // drag away
        take(&log);
        frame(&mut ui, &mut input, 400.0, 400.0, Some(false));
        assert_eq!(take(&log), ["a:up"]);
    }

    #[test]
    fn topmost_child_wins_and_children_are_parent_relative() {
        let (mut ui, mut input, log) = setup();
        // Panel at (200,200); child at (10,10) inside it -> absolute (210,210).
        let mut panel = IPanel::new().at(200.0, 200.0).sized(200.0, 200.0);
        panel.add_child(Box::new(Probe::new("under", Rect::new(10.0, 10.0, 80.0, 80.0), &log)));
        panel.add_child(Box::new(Probe::new("over", Rect::new(30.0, 30.0, 80.0, 80.0), &log)));
        ui.add(panel);

        // Overlap area: both contain it; the later child ("over") is on top.
        frame(&mut ui, &mut input, 250.0, 250.0, Some(true));
        assert_eq!(take(&log), ["over:enter", "over:down(20,20)"]);
        frame(&mut ui, &mut input, 250.0, 250.0, Some(false));
        take(&log);
        // Only "under" covers this point (absolute 215,215 -> local 5,5 of under).
        frame(&mut ui, &mut input, 215.0, 215.0, None);
        assert_eq!(take(&log), ["over:leave", "under:enter"]);
    }

    #[test]
    fn hidden_and_mouse_disabled_controls_are_skipped() {
        let (mut ui, mut input, log) = setup();
        let mut hidden = Probe::new("hidden", Rect::new(0.0, 0.0, 100.0, 100.0), &log);
        hidden.set_visible(false);
        ui.add(hidden);
        let mut ghost = Probe::new("ghost", Rect::new(0.0, 0.0, 100.0, 100.0), &log);
        ghost.set_mouse_enabled(false);
        ui.add(ghost);

        frame(&mut ui, &mut input, 50.0, 50.0, Some(true));
        assert!(take(&log).is_empty());
    }

    #[test]
    fn fill_parent_follows_the_parent_size() {
        let (mut ui, mut input, log) = setup();
        let mut panel = IPanel::new().at(100.0, 50.0).sized(300.0, 200.0);
        let mut bg = Probe::new("bg", Rect::new(7.0, 9.0, 1.0, 1.0), &log);
        bg.base_mut().fill_parent = true;
        panel.add_child(Box::new(bg));
        let mut full = Probe::new("full", Rect::new(7.0, 9.0, 1.0, 1.0), &log);
        full.base_mut().fill_parent = true;
        ui.add(full);
        ui.add(panel);

        ui.update(&input);
        // Child of the panel fills the panel; child of the root fills the window.
        let r = ui.root.children()[1].children()[0].base().rect;
        assert_eq!((r.x, r.y, r.w, r.h), (0.0, 0.0, 300.0, 200.0));
        let r = ui.root.children()[0].base().rect;
        assert_eq!((r.x, r.y, r.w, r.h), (0.0, 0.0, 1280.0, 720.0));

        // And it follows a window resize. The design (1280x720) is scaled to fit 800x600 (a
        // taller 4:3 screen), so the visible area is 1280 x 960 UI units, reaching 120 units
        // above the design area; a filling child covers all of it.
        input.set_window_size(800, 600);
        ui.update(&input);
        let r = ui.root.children()[0].base().rect;
        assert_eq!((r.x, r.y, r.w, r.h), (0.0, -120.0, 1280.0, 960.0));
    }

    // ---- resolution independence --------------------------------------------------------------

    /// A UI with a 1920x1080 design on a screen of the given size, holding a probe at design
    /// position (100,100) sized 200x100.
    fn scaled_ui(screen: (u32, u32), log: &Log) -> (GameUI, Input, Rc<Cell<(f32, f32)>>) {
        let mut input = Input::default();
        input.set_window_size(screen.0, screen.1);
        let mut ui = GameUI::new();
        ui.set_design_size(1920.0, 1080.0);
        let probe = Probe::new("p", Rect::new(100.0, 100.0, 200.0, 100.0), log);
        let at = probe.down_at.clone();
        ui.add(probe);
        ui.update(&input);
        (ui, input, at)
    }

    #[test]
    fn the_design_area_is_scaled_uniformly_and_centered() {
        let log = Log::default();
        for (screen, scale) in [
            ((1920, 1080), 1.0),
            ((1280, 720), 2.0 / 3.0),
            ((2560, 1440), 4.0 / 3.0),
            ((3840, 2160), 2.0),
        ] {
            let (ui, _, _) = scaled_ui(screen, &log);
            assert!((ui.scale() - scale).abs() < 1e-5, "{screen:?}: scale {}", ui.scale());
            // Same aspect: the visible area is exactly the design area.
            let b = ui.bounds();
            assert!(b.x.abs() < 1e-3 && b.y.abs() < 1e-3, "{b:?}");
            assert!((b.w - 1920.0).abs() < 1e-2 && (b.h - 1080.0).abs() < 1e-2, "{b:?}");
        }
    }

    #[test]
    fn other_aspect_ratios_keep_the_design_proportions_and_extend_the_bounds() {
        let log = Log::default();
        // Ultrawide 3440x1440: scale set by the height; the design area is centered, with
        // extra room to the left and right.
        let (ui, _, _) = scaled_ui((3440, 1440), &log);
        assert!((ui.scale() - 1440.0 / 1080.0).abs() < 1e-5);
        let b = ui.bounds();
        assert!((b.w - 3440.0 / ui.scale()).abs() < 1e-2 && (b.h - 1080.0).abs() < 1e-2);
        assert!((b.x + (b.w - 1920.0) * 0.5).abs() < 1e-2, "centered: {b:?}");
        assert!(b.x < 0.0);
        // A 4:3 screen: scale set by the width, extra room above and below.
        let (ui, _, _) = scaled_ui((1600, 1200), &log);
        assert!((ui.scale() - 1600.0 / 1920.0).abs() < 1e-5);
        let b = ui.bounds();
        assert!((b.w - 1920.0).abs() < 1e-2 && b.h > 1080.0 && b.y < 0.0, "{b:?}");
    }

    #[test]
    fn controls_land_where_the_scale_puts_them_and_report_design_coordinates() {
        let log = Log::default();
        // 2560x1440 = scale 4/3: the probe (design 100,100 200x100) covers screen
        // (133.3, 133.3) to (400, 266.7).
        let (mut ui, mut input, at) = scaled_ui((2560, 1440), &log);
        frame(&mut ui, &mut input, 120.0, 120.0, None);
        assert!(take(&log).is_empty(), "just outside the scaled control");
        frame(&mut ui, &mut input, 140.0, 140.0, Some(true));
        assert_eq!(take(&log).first().map(String::as_str), Some("p:enter"));
        // The press is reported in the control's own (design) units: 140/(4/3) - 100 = 5.
        let (x, y) = at.get();
        assert!((x - 5.0).abs() < 1e-3 && (y - 5.0).abs() < 1e-3, "({x},{y})");
        frame(&mut ui, &mut input, 140.0, 140.0, Some(false));
        frame(&mut ui, &mut input, 410.0, 200.0, None);
        assert_eq!(take(&log).last().map(String::as_str), Some("p:leave"), "just past the right edge");
    }

    #[test]
    fn ultrawide_screens_offset_the_design_area_for_the_mouse_too() {
        let log = Log::default();
        // 3440x1440: scale 4/3, the design area is 2560 px wide, starting at screen x = 440.
        let (mut ui, mut input, at) = scaled_ui((3440, 1440), &log);
        frame(&mut ui, &mut input, 440.0 + 140.0, 140.0, Some(true));
        assert_eq!(take(&log).first().map(String::as_str), Some("p:enter"));
        let (x, y) = at.get();
        assert!((x - 5.0).abs() < 1e-3 && (y - 5.0).abs() < 1e-3, "({x},{y})");
        frame(&mut ui, &mut input, 440.0 + 140.0, 140.0, Some(false));
        take(&log);
        // The same screen x without the offset is outside the control.
        frame(&mut ui, &mut input, 140.0, 140.0, None);
        assert_eq!(take(&log), ["p:leave"]);
    }

    #[test]
    fn perspective_looks_the_same_at_every_resolution() {
        // A 60 degree yaw: relative to the control's own size, the projected width must be
        // the same at 1080p and at 4K.
        let width_ratio = |screen: (u32, u32)| {
            let mut input = Input::default();
            input.set_window_size(screen.0, screen.1);
            let mut ui = GameUI::new();
            ui.set_design_size(1920.0, 1080.0);
            let mut p = IPanel::new().at(700.0, 300.0).sized(500.0, 400.0);
            p.set_rotation(TDRotation::from_degrees(0.0, 60.0, 0.0));
            let local = p.base().local_transform();
            ui.add(p);
            ui.update(&input); // sets the screen mapping
            let world = ui.base_transform() * local;
            let cam = ui.camera();
            let x = |lx: f32| {
                let [px, _, w] = cam.project(world.transform_point3(Vec3::new(lx, 200.0, 0.0)));
                px / w
            };
            (x(500.0) - x(0.0)).abs() / ui.scale()
        };
        let (a, b) = (width_ratio((1920, 1080)), width_ratio((3840, 2160)));
        assert!((a - b).abs() < 0.01, "projected width in UI units: {a} vs {b}");
    }

    #[test]
    fn with_control_reaches_nested_controls() {
        let (mut ui, _input, log) = setup();
        let mut panel = IPanel::new().at(10.0, 10.0).sized(100.0, 100.0);
        let inner = Probe::new("inner", Rect::new(5.0, 5.0, 20.0, 20.0), &log);
        let inner_id = inner.id();
        panel.add_child(Box::new(inner));
        ui.add(panel);

        let moved = ui.with_control(inner_id, |c| {
            c.set_position(40.0, 50.0);
            c.position()
        });
        assert_eq!(moved, Some((40.0, 50.0)));
        assert_eq!(ui.with_control(u64::MAX, |_| ()), None, "unknown id");
    }

    #[test]
    fn wheel_goes_to_hovered_control_and_leaving_window_leaves() {
        let (mut ui, mut input, log) = setup();
        ui.add(Probe::new("a", Rect::new(0.0, 0.0, 100.0, 100.0), &log));

        frame(&mut ui, &mut input, 50.0, 50.0, None);
        take(&log);
        input.add_scroll(2.0);
        frame(&mut ui, &mut input, 50.0, 50.0, None);
        assert_eq!(take(&log), ["a:wheel(2)"]);

        input.set_mouse_inside(false);
        ui.update(&input);
        assert_eq!(take(&log), ["a:leave"]);
    }

    // ---- 3D rotation ------------------------------------------------------------------

    #[test]
    fn rotated_control_is_hit_where_it_is_drawn() {
        let (mut ui, mut input, log) = setup();
        let mut a = Probe::new("a", Rect::new(400.0, 200.0, 300.0, 200.0), &log);
        a.set_rotation(TDRotation::from_degrees(0.0, 50.0, 0.0));
        let world = a.base().local_transform();
        ui.add(a);

        // Its center is on the pivot, so the rotation does not move it.
        let (cx, cy) = screen_of(&ui, &world, (150.0, 100.0));
        frame(&mut ui, &mut input, cx, cy, None);
        assert_eq!(take(&log), ["a:enter"]);

        // Inside the original (unrotated) rectangle, but the rotated quad is narrower and
        // no longer covers it.
        let (lx, ly) = screen_of(&ui, &world, (0.0, 100.0));
        assert!(lx > 405.0, "rotated left edge should have moved inward, got {lx}");
        frame(&mut ui, &mut input, 403.0, 300.0, None);
        assert_eq!(take(&log), ["a:leave"]);
        // ... while just inside the rotated edge it is hit again.
        frame(&mut ui, &mut input, lx + 2.0, ly, None);
        assert_eq!(take(&log), ["a:enter"]);
    }

    #[test]
    fn rotated_control_reports_exact_local_coordinates() {
        let (mut ui, mut input, log) = setup();
        let mut a = Probe::new("a", Rect::new(400.0, 200.0, 300.0, 200.0), &log);
        a.set_rotation(TDRotation::from_degrees(25.0, -40.0, 15.0));
        let world = a.base().local_transform();
        let down_at = a.down_at.clone();
        ui.add(a);

        for &(lx, ly) in &[(30.0, 40.0), (250.0, 20.0), (150.0, 100.0), (290.0, 190.0)] {
            let (sx, sy) = screen_of(&ui, &world, (lx, ly));
            frame(&mut ui, &mut input, sx, sy, Some(true));
            let (gx, gy) = down_at.get();
            assert!(
                (gx - lx).abs() < 0.1 && (gy - ly).abs() < 0.1,
                "wanted ({lx},{ly}) got ({gx},{gy})"
            );
            frame(&mut ui, &mut input, sx, sy, Some(false));
        }
    }

    #[test]
    fn children_inherit_the_parent_rotation() {
        let (mut ui, mut input, log) = setup();
        let mut parent = IPanel::new().at(400.0, 200.0).sized(300.0, 200.0);
        parent.set_rotation(TDRotation::from_degrees(20.0, 45.0, 10.0));
        let child = Probe::new("child", Rect::new(20.0, 30.0, 100.0, 80.0), &log);
        let down_at = child.down_at.clone();
        let child_world = parent.base().local_transform() * child.base().local_transform();
        parent.add_child(Box::new(child));
        ui.add(parent);

        let (sx, sy) = screen_of(&ui, &child_world, (50.0, 40.0));
        frame(&mut ui, &mut input, sx, sy, Some(true));
        assert_eq!(take(&log).first().map(String::as_str), Some("child:enter"));
        let (gx, gy) = down_at.get();
        assert!((gx - 50.0).abs() < 0.1 && (gy - 40.0).abs() < 0.1, "got ({gx},{gy})");
    }

    #[test]
    fn nested_rotations_compose() {
        // Parent yaws 60°, child rolls 90° about its own pivot: child local point maps
        // through both transforms.
        let (mut ui, mut input, log) = setup();
        let mut parent = IPanel::new().at(300.0, 150.0).sized(400.0, 300.0);
        parent.set_rotation(TDRotation::from_degrees(0.0, 60.0, 0.0));
        let mut child = Probe::new("child", Rect::new(100.0, 100.0, 120.0, 60.0), &log);
        child.set_rotation(TDRotation::from_degrees(0.0, 0.0, 90.0));
        let down_at = child.down_at.clone();
        let world = parent.base().local_transform() * child.base().local_transform();
        parent.add_child(Box::new(child));
        ui.add(parent);

        let (sx, sy) = screen_of(&ui, &world, (100.0, 20.0));
        frame(&mut ui, &mut input, sx, sy, Some(true));
        let (gx, gy) = down_at.get();
        assert!((gx - 100.0).abs() < 0.1 && (gy - 20.0).abs() < 0.1, "got ({gx},{gy})");
    }

    #[test]
    fn back_face_culling_hides_the_control_and_its_children() {
        let (mut ui, mut input, log) = setup();
        let mut a = Probe::new("a", Rect::new(400.0, 200.0, 300.0, 200.0), &log);
        a.set_rotation(TDRotation::from_degrees(0.0, 180.0, 0.0).with_cull_back_face(true));
        ui.add(a);
        let mut b = Probe::new("b", Rect::new(800.0, 200.0, 300.0, 200.0), &log);
        b.set_rotation(TDRotation::from_degrees(0.0, 180.0, 0.0)); // not culled: shows its back
        ui.add(b);

        frame(&mut ui, &mut input, 550.0, 300.0, None);
        assert!(take(&log).is_empty(), "culled control must not be hoverable");
        frame(&mut ui, &mut input, 950.0, 300.0, None);
        assert_eq!(take(&log), ["b:enter"]);
    }

    // ---- clipping ---------------------------------------------------------------------

    #[test]
    fn clip_children_hides_the_overflow_from_the_mouse() {
        let (mut ui, mut input, log) = setup();
        let mut parent = IPanel::new().at(100.0, 100.0).sized(100.0, 100.0);
        parent.set_clip_children(true);
        // Child spans absolute (150..250, 150..250): half of it sticks out of the parent.
        parent.add_child(Box::new(Probe::new("child", Rect::new(50.0, 50.0, 100.0, 100.0), &log)));
        ui.add(parent);

        frame(&mut ui, &mut input, 180.0, 180.0, None); // inside the parent: visible part
        assert_eq!(take(&log), ["child:enter"]);
        frame(&mut ui, &mut input, 230.0, 230.0, None); // clipped away
        assert_eq!(take(&log), ["child:leave"]);
    }

    #[test]
    fn without_clip_the_overflow_is_hoverable() {
        let (mut ui, mut input, log) = setup();
        let mut parent = IPanel::new().at(100.0, 100.0).sized(100.0, 100.0);
        parent.add_child(Box::new(Probe::new("child", Rect::new(50.0, 50.0, 100.0, 100.0), &log)));
        ui.add(parent);

        frame(&mut ui, &mut input, 230.0, 230.0, None);
        assert_eq!(take(&log), ["child:enter"]);
    }

    #[test]
    fn clip_follows_the_rotation_of_the_clipping_control() {
        let (mut ui, mut input, log) = setup();
        let mut parent = IPanel::new().at(400.0, 200.0).sized(300.0, 200.0);
        parent.set_clip_children(true);
        parent.set_rotation(TDRotation::from_degrees(0.0, 55.0, 0.0));
        // A child much larger than the parent: it only shows within the parent's quad.
        let child = Probe::new("child", Rect::new(-200.0, -100.0, 700.0, 400.0), &log);
        let child_world = parent.base().local_transform() * child.base().local_transform();
        parent.add_child(Box::new(child));
        ui.add(parent);

        // On the parent's plane, local (-100, 100) is outside the parent's rect: clipped.
        let outside = screen_of(&ui, &child_world, (100.0, 200.0)); // = parent local (-100,100)
        frame(&mut ui, &mut input, outside.0, outside.1, None);
        assert!(take(&log).is_empty(), "outside the parent's quad must be clipped");
        // Parent-local (150,100) is its center: visible.
        let inside = screen_of(&ui, &child_world, (350.0, 200.0));
        frame(&mut ui, &mut input, inside.0, inside.1, None);
        assert_eq!(take(&log), ["child:enter"]);
    }

    // ---- widgets: IButton and IWindow (DefaultTheme metrics: border 1, title bar 28,
    //      close button 20, scrollbar 14, padding 8) -----------------------------------------

    use crate::{IButton, IWindow};

    fn counter() -> Rc<Cell<u32>> {
        Rc::new(Cell::new(0))
    }

    /// A 200x150 titled window at (100,100) holding a 400px-tall spacer and a small probe.
    fn scrolling_window(log: &Log) -> IWindow {
        let mut w = IWindow::new().at(100.0, 100.0).sized(200.0, 150.0).with_title("T");
        let mut spacer = Probe::new("spacer", Rect::new(10.0, 10.0, 100.0, 400.0), log);
        spacer.wheel_used = false; // lets the wheel bubble up to the window
        w.add_child(Box::new(spacer));
        w.add_child(Box::new(Probe::new("probe", Rect::new(10.0, 100.0, 100.0, 30.0), log)));
        w
    }

    #[test]
    fn button_runs_its_callback_on_a_left_click_inside_only() {
        let (mut ui, mut input, _log) = setup();
        let clicks = counter();
        let c = clicks.clone();
        ui.add(IButton::new("Go").at(100.0, 100.0).sized(120.0, 40.0).on_click(move || c.set(c.get() + 1)));

        frame(&mut ui, &mut input, 150.0, 120.0, Some(true));
        frame(&mut ui, &mut input, 150.0, 120.0, Some(false));
        assert_eq!(clicks.get(), 1, "press and release inside");

        frame(&mut ui, &mut input, 150.0, 120.0, Some(true));
        frame(&mut ui, &mut input, 500.0, 500.0, Some(false));
        assert_eq!(clicks.get(), 1, "released outside: no click");

        frame(&mut ui, &mut input, 500.0, 500.0, Some(true));
        frame(&mut ui, &mut input, 150.0, 120.0, Some(false));
        assert_eq!(clicks.get(), 1, "pressed outside: no click");

        input.set_mouse_position(150.0, 120.0);
        input.set_button(MouseButton::Right, true);
        ui.update(&input);
        input.end_frame();
        input.set_button(MouseButton::Right, false);
        ui.update(&input);
        input.end_frame();
        assert_eq!(clicks.get(), 1, "only the left button clicks");
    }

    #[test]
    fn a_disabled_button_ignores_clicks() {
        let (mut ui, mut input, _log) = setup();
        let clicks = counter();
        let c = clicks.clone();
        let mut button = IButton::new("Go").at(100.0, 100.0).sized(120.0, 40.0).on_click(move || c.set(c.get() + 1));
        button.set_enabled(false);
        ui.add(button);
        frame(&mut ui, &mut input, 150.0, 120.0, Some(true));
        frame(&mut ui, &mut input, 150.0, 120.0, Some(false));
        assert_eq!(clicks.get(), 0);
    }

    #[test]
    fn wheel_scrolls_a_window_even_over_its_children_and_stops_at_the_end() {
        let (mut ui, mut input, log) = setup();
        ui.add(scrolling_window(&log));

        // At scroll 0 the probe is on screen at y 228..258 (clipped to the client area).
        frame(&mut ui, &mut input, 120.0, 240.0, None);
        assert_eq!(take(&log), ["probe:enter"]);

        // One notch over the spacer: the spacer doesn't use the wheel, so the window does.
        input.add_scroll(-1.0);
        frame(&mut ui, &mut input, 120.0, 160.0, None);
        assert_eq!(take(&log), ["probe:leave", "spacer:enter", "spacer:wheel(-1)"]);
        // The content moved up by one 48px step: the probe is now at y 180..210.
        frame(&mut ui, &mut input, 120.0, 190.0, None);
        assert_eq!(take(&log), ["spacer:leave", "probe:enter"]);

        // Scroll far past the end: it stops with the content's end at the window's bottom.
        input.add_scroll(-100.0);
        frame(&mut ui, &mut input, 120.0, 160.0, None);
        take(&log);
        frame(&mut ui, &mut input, 120.0, 240.0, None); // still on the spacer's last pixels
        assert!(take(&log).is_empty());
        frame(&mut ui, &mut input, 120.0, 245.0, None); // below the spacer: the window's padding
        assert_eq!(take(&log), ["spacer:leave"]);
    }

    #[test]
    fn a_window_that_fits_its_content_does_not_scroll() {
        let (mut ui, mut input, log) = setup();
        let mut w = IWindow::new().at(100.0, 100.0).sized(200.0, 150.0).with_title("T");
        let mut small = Probe::new("small", Rect::new(10.0, 10.0, 100.0, 40.0), &log);
        small.wheel_used = false;
        let at = small.down_at.clone();
        w.add_child(Box::new(small));
        ui.add(w);

        input.add_scroll(-3.0);
        frame(&mut ui, &mut input, 120.0, 160.0, Some(true));
        // window (100,100) + client (1,28) + child (10,10): local = (120-111, 160-138)
        assert_eq!(at.get(), (9.0, 22.0));
    }

    #[test]
    fn dragging_the_scroll_thumb_scrolls_the_content() {
        let (mut ui, mut input, log) = setup();
        let mut w = IWindow::new().at(100.0, 100.0).sized(200.0, 150.0).with_title("T");
        let big = Probe::new("big", Rect::new(0.0, 0.0, 150.0, 400.0), &log); // content 408 tall
        let at = big.down_at.clone();
        w.add_child(Box::new(big));
        ui.add(w);

        // The window widened by the scrollbar's 14px, so its track is at screen x 298..312 and
        // starts at y 128. Grab the thumb 12px below its top.
        frame(&mut ui, &mut input, 305.0, 140.0, Some(true));
        // The thumb is 35.9px long on an 85.1px travel: dragging it half-way scrolls half-way.
        frame(&mut ui, &mut input, 305.0, 140.0 + 85.11 / 2.0, None);
        frame(&mut ui, &mut input, 305.0, 140.0 + 85.11 / 2.0, Some(false));

        // Max scroll is 408 - 121 = 287, so we are at 143.5. Press inside the content:
        frame(&mut ui, &mut input, 150.0, 200.0, Some(true));
        let (x, y) = at.get();
        assert!((x - 49.0).abs() < 0.01, "x {x}");
        assert!((y - (200.0 - 128.0 + 143.5)).abs() < 0.6, "y {y}");
    }

    #[test]
    fn dragging_the_title_bar_moves_the_window_with_the_mouse() {
        let (mut ui, mut input, _log) = setup();
        let id = ui.add(IWindow::new().at(100.0, 100.0).sized(200.0, 150.0).with_title("T"));
        let position = |ui: &mut GameUI| ui.with_control(id, |c| c.position()).unwrap();

        // Press on the title bar (window y 0..28 by default), then drag by (50, 20).
        frame(&mut ui, &mut input, 150.0, 110.0, Some(true));
        frame(&mut ui, &mut input, 200.0, 130.0, None);
        assert_eq!(position(&mut ui), (150.0, 120.0));

        // Keeps following the mouse by the distance it moves, grab point under the cursor.
        frame(&mut ui, &mut input, 210.0, 140.0, None);
        assert_eq!(position(&mut ui), (160.0, 130.0));

        // Released: moving the mouse no longer moves the window.
        frame(&mut ui, &mut input, 210.0, 140.0, Some(false));
        frame(&mut ui, &mut input, 300.0, 300.0, None);
        assert_eq!(position(&mut ui), (160.0, 130.0));
    }

    #[test]
    fn pressing_the_body_of_a_window_does_not_move_it() {
        let (mut ui, mut input, _log) = setup();
        let id = ui.add(IWindow::new().at(100.0, 100.0).sized(200.0, 150.0).with_title("T"));
        frame(&mut ui, &mut input, 150.0, 200.0, Some(true));
        frame(&mut ui, &mut input, 250.0, 240.0, None);
        assert_eq!(ui.with_control(id, |c| c.position()).unwrap(), (100.0, 100.0));
    }

    #[test]
    fn the_close_button_hides_the_window_and_runs_the_callback() {
        let (mut ui, mut input, log) = setup();
        let closed = counter();
        let c = closed.clone();
        let mut w = IWindow::new()
            .at(100.0, 100.0)
            .sized(200.0, 150.0)
            .with_title("T")
            .with_close_button()
            .on_close(move || c.set(c.get() + 1));
        w.add_child(Box::new(Probe::new("inner", Rect::new(10.0, 10.0, 100.0, 30.0), &log)));
        ui.add(w);

        frame(&mut ui, &mut input, 120.0, 150.0, None);
        assert_eq!(take(&log), ["inner:enter"]);

        // A click on the title bar away from the button does nothing.
        frame(&mut ui, &mut input, 150.0, 110.0, Some(true));
        frame(&mut ui, &mut input, 150.0, 110.0, Some(false));
        assert_eq!(closed.get(), 0);
        take(&log);

        // The close button is the 20px square at the right of the bar: window (176..196, 4..24).
        frame(&mut ui, &mut input, 286.0, 114.0, Some(true));
        frame(&mut ui, &mut input, 286.0, 114.0, Some(false));
        assert_eq!(closed.get(), 1);
        // The window and its content are gone: nothing is hoverable there any more.
        frame(&mut ui, &mut input, 120.0, 150.0, None);
        assert!(take(&log).iter().all(|e| e != "inner:enter"), "hidden window must not be hoverable");
    }

    #[test]
    fn a_button_inside_a_rotated_window_is_clickable_where_it_is_drawn() {
        let (mut ui, mut input, _log) = setup();
        let clicks = counter();
        let c = clicks.clone();
        let mut w = IWindow::new().at(400.0, 200.0).sized(300.0, 220.0).with_title("T");
        w.set_rotation(TDRotation::from_degrees(20.0, 35.0, 0.0));
        let button = IButton::new("B").at(20.0, 20.0).sized(200.0, 40.0).on_click(move || c.set(c.get() + 1));
        // window -> client area (1, 28) -> button
        let world = w.base().local_transform()
            * Mat4::from_translation(Vec3::new(1.0, 28.0, 0.0))
            * button.base().local_transform();
        w.add_child(Box::new(button));
        ui.add(w);

        for &(lx, ly) in &[(100.0, 20.0), (10.0, 5.0), (190.0, 35.0)] {
            let (sx, sy) = screen_of(&ui, &world, (lx, ly));
            let before = clicks.get();
            frame(&mut ui, &mut input, sx, sy, Some(true));
            frame(&mut ui, &mut input, sx, sy, Some(false));
            assert_eq!(clicks.get(), before + 1, "click at button-local ({lx},{ly}) -> screen ({sx:.1},{sy:.1})");
        }
    }
}
