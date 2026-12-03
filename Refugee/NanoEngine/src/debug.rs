//! Debug tools: a menu bar and an inspector, opened with Shift+F1.
//!
//! The tools draw on top of a running scene. Each frame, the app calls [`DebugTools::update`]
//! (with the scene, so the tools can show and change it) and then [`DebugTools::render`] from
//! its overlay. Nothing happens while the tools are closed.
//!
//! The menu bar has categories (View, Scene). Clicking one opens its dropdown; while a
//! dropdown is open, moving over another category opens that one instead, as in desktop apps.
//! Clicking anywhere else closes it.
//!
//! The inspector is a tree of every node in the scene, indented under its parent. A node with
//! children has a +/- button to open or close its branch. Each row has:
//! - a Visible checkbox: hides the node and everything below it, in drawing, shadows and lighting;
//! - a Print button: prints the node's world transform (position, forward, rotation and scale)
//!   to the console and the clipboard, and shows it at the top of the inspector.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;

use glam::Vec3;

use crate::scene::{NodeId, SceneGraph};
use crate::ui::{ControlBase, MenuBarState, MouseEvent};
use crate::{
    AppTheme, ControlId, FontRole, GameUI, IButton, IControl, IMenuBar, IVerticalMenu, IWindow, Input, KeyCode, MENU_BAR_HEIGHT,
    MENU_CATEGORY_WIDTH, MouseButton, Rect, ShadowQuality, SmartDraw, ThemeColor, WidgetState,
};

/// Height of one row of the tree, in UI units.
const ROW_HEIGHT: f32 = 28.0;
/// Horizontal space per level of the tree.
const INDENT: f32 = 16.0;
/// The +/- button of a branch.
const EXPANDER: f32 = 18.0;
/// The Visible checkbox's box, and the room its label takes.
const CHECK_BOX: f32 = 14.0;
const CHECK_WIDTH: f32 = 90.0;
const PRINT_WIDTH: f32 = 64.0;
const BUTTON_HEIGHT: f32 = 22.0;
const MENU_WIDTH: f32 = 220.0;
const INSPECTOR_SIZE: (f32, f32) = (460.0, 500.0);
const MARGIN: f32 = 12.0;
/// The menu bar's categories, left to right. Each has a dropdown (see `DebugTools::new`).
const CATEGORIES: [&str; 3] = ["View", "Scene", "Renderer"];
/// The shadow qualities the Renderer window offers, lowest first.
const SHADOW_OPTIONS: [ShadowQuality; 4] = [ShadowQuality::Ultra, ShadowQuality::High, ShadowQuality::Mid, ShadowQuality::Low];
/// The renderers the Renderer window offers, by index: forward (0) and deferred (1).
const RENDERER_OPTIONS: [&str; 2] = ["Forward", "Deferred"];
const RENDERER_WINDOW: (f32, f32) = (330.0, 120.0);
/// Where the Renderer window's two dropdown boxes sit, in the window's client area.
const BOX_X: f32 = 130.0;
const BOX_HEIGHT: f32 = 30.0;
const BOX_WIDTH: f32 = 180.0;
const BOX_ROWS: [f32; 2] = [10.0, 54.0];
const POPUP_WIDTH: f32 = 220.0;

/// The renderer settings the Renderer window chooses. The owner of the renderer reads them each
/// frame ([`DebugTools::renderer_choice`]) and applies them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RendererChoice {
    pub shadow: ShadowQuality,
    /// True for the deferred renderer, false for forward.
    pub deferred: bool,
}

/// A row's label, drawn as plain text.
struct ILabel {
    base: ControlBase,
    text: String,
}

impl IControl for ILabel {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        if let Some(font) = theme.font(FontRole::Body) {
            let y = rect.y + (rect.h - font.line_height()) * 0.5;
            sd.draw_text(font, &self.text, rect.x, y, theme.color(ThemeColor::Text));
        }
    }
}

/// A dropdown box: shows the current value and opens its list when clicked.
struct IEnumBox {
    base: ControlBase,
    value: Box<dyn Fn() -> String>,
    hovered: bool,
    on_click: Box<dyn FnMut()>,
}

impl IControl for IEnumBox {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        let state = if self.hovered { WidgetState::Hovered } else { WidgetState::Normal };
        let label = format!("{}   v", (self.value)());
        theme.draw_button(sd, rect, &label, state);
    }

    fn on_enter(&mut self) {
        self.hovered = true;
    }

    fn on_leave(&mut self) {
        self.hovered = false;
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if e.button == MouseButton::Left {
            (self.on_click)();
        }
    }
}

/// Something a control asked the tools to do. Controls cannot borrow the scene, so they queue
/// commands, and [`DebugTools::update`] applies them after the UI has run.
enum Command {
    SetVisible(NodeId, bool),
    Print(NodeId),
    ToggleExpand(NodeId),
    ToggleInspector,
    ExpandAll,
    CollapseAll,
    ShowAll,
    Close,
    SetShadow(ShadowQuality),
    SetDeferred(bool),
    OpenCombo(usize),
    ToggleRenderer,
    LoadScene(usize),
}

type Commands = Rc<RefCell<Vec<Command>>>;

/// What the inspector lists for a node: `mesh`, `light`, `camera`, or `None` for a plain node.
fn node_kind(scene: &SceneGraph, id: NodeId) -> Option<&'static str> {
    let node = scene.get(id)?;
    let components = node.components();
    if components.iter().any(|c| matches!(c.name(), "StaticMesh" | "SkeletalMesh")) {
        Some("mesh")
    } else if components.iter().any(|c| c.as_light().is_some()) {
        Some("light")
    } else if components.iter().any(|c| c.as_camera().is_some()) {
        Some("camera")
    } else {
        None
    }
}

/// The label of a node's row: its name, and its kind when it has one.
fn row_label(scene: &SceneGraph, id: NodeId) -> String {
    let name = scene.get(id).map_or("", |n| n.name.as_str());
    let name = if name.is_empty() { "(unnamed)" } else { name };
    match node_kind(scene, id) {
        Some(kind) => format!("{name} [{kind}]"),
        None => name.to_string(),
    }
}

/// One line describing a node's world transform, as the Print button shows it.
fn describe(scene: &SceneGraph, id: NodeId) -> String {
    let Some(node) = scene.get(id) else {
        return "[debug] that node no longer exists".to_string();
    };
    let name = if node.name.is_empty() { "(unnamed)" } else { node.name.as_str() };
    let (scale, rotation, position) = node.world().to_scale_rotation_translation();
    let forward = rotation * Vec3::NEG_Z;
    let ahead = position + forward * 10.0;
    format!(
        "[debug] \"{name}\": position ({:.3}, {:.3}, {:.3}), forward ({:.4}, {:.4}, {:.4}), \
         look 10 units ahead ({:.3}, {:.3}, {:.3}), rotation xyzw ({:.4}, {:.4}, {:.4}, {:.4}), \
         scale ({:.3}, {:.3}, {:.3})",
        position.x, position.y, position.z,
        forward.x, forward.y, forward.z,
        ahead.x, ahead.y, ahead.z,
        rotation.x, rotation.y, rotation.z, rotation.w,
        scale.x, scale.y, scale.z,
    )
}

/// The nodes in the order the tree shows them, with their depth and whether they have children.
/// A node's children are listed only while the node is expanded.
fn tree_order(scene: &SceneGraph, expanded: &HashSet<NodeId>) -> Vec<(NodeId, usize, bool)> {
    let mut out = Vec::new();
    let mut stack: Vec<(NodeId, usize)> = scene.roots().iter().rev().map(|&root| (root, 0)).collect();
    while let Some((id, depth)) = stack.pop() {
        let Some(node) = scene.get(id) else { continue };
        let has_children = !node.children().is_empty();
        out.push((id, depth, has_children));
        if has_children && expanded.contains(&id) {
            for &child in node.children().iter().rev() {
                stack.push((child, depth + 1));
            }
        }
    }
    out
}

/// A +/- button that opens or closes a branch of the tree.
struct IExpander {
    base: ControlBase,
    expanded: bool,
    has_children: bool,
    hovered: bool,
    on_click: Box<dyn FnMut()>,
}

impl IControl for IExpander {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        if !self.has_children {
            return;
        }
        let state = if self.hovered { WidgetState::Hovered } else { WidgetState::Normal };
        theme.draw_button(sd, rect, if self.expanded { "-" } else { "+" }, state);
    }

    fn on_enter(&mut self) {
        self.hovered = true;
    }

    fn on_leave(&mut self) {
        self.hovered = false;
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if self.has_children && e.button == MouseButton::Left {
            (self.on_click)();
        }
    }
}

/// A small checkbox with a label. Clicking it flips its state and tells the owner the new value.
struct ICheckbox {
    base: ControlBase,
    on: Rc<Cell<bool>>,
    hovered: bool,
    on_change: Box<dyn FnMut(bool)>,
}

impl IControl for ICheckbox {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        let on = self.on.get();
        let box_rect = Rect::new(rect.x, rect.y + (rect.h - CHECK_BOX) * 0.5, CHECK_BOX, CHECK_BOX);
        sd.draw_rect(box_rect, theme.color(ThemeColor::Border));
        let fill = if on { theme.color(ThemeColor::Accent) } else { theme.color(ThemeColor::Background) };
        sd.draw_rect(box_rect.inset(2.0), fill);
        if let Some(font) = theme.font(FontRole::Body) {
            let y = rect.y + (rect.h - font.line_height()) * 0.5;
            let color = if self.hovered { ThemeColor::Text } else { ThemeColor::TextDim };
            sd.draw_text(font, "Visible", box_rect.right() + 6.0, y, theme.color(color));
        }
    }

    fn on_enter(&mut self) {
        self.hovered = true;
    }

    fn on_leave(&mut self) {
        self.hovered = false;
    }

    fn on_click(&mut self, e: &MouseEvent) {
        if e.button == MouseButton::Left {
            let value = !self.on.get();
            self.on.set(value);
            (self.on_change)(value);
        }
    }
}

/// One row of the tree: indented name, +/- for a branch, a Visible checkbox and a Print button.
struct NodeRow {
    base: ControlBase,
    label: String,
    depth: usize,
}

impl NodeRow {
    fn new(id: NodeId, depth: usize, label: String, has_children: bool, expanded: bool, visible: Rc<Cell<bool>>, commands: Commands) -> Self {
        let mut base = ControlBase::new().with_rect(Rect::new(0.0, 0.0, 300.0, ROW_HEIGHT));
        base.name = label.clone();
        base.clip_children = true;
        let mut row = Self { base, label, depth };
        let expander_commands = commands.clone();
        row.add_child(Box::new(IExpander {
            base: ControlBase::new().with_rect(Rect::new(0.0, 0.0, EXPANDER, EXPANDER)),
            expanded,
            has_children,
            hovered: false,
            on_click: Box::new(move || expander_commands.borrow_mut().push(Command::ToggleExpand(id))),
        }));
        let check_commands = commands.clone();
        row.add_child(Box::new(ICheckbox {
            base: ControlBase::new().with_rect(Rect::new(0.0, 0.0, CHECK_WIDTH, ROW_HEIGHT)),
            on: visible,
            hovered: false,
            on_change: Box::new(move |on| check_commands.borrow_mut().push(Command::SetVisible(id, on))),
        }));
        row.add_child(Box::new(IButton::new("Print").sized(PRINT_WIDTH, BUTTON_HEIGHT).on_click(move || {
            commands.borrow_mut().push(Command::Print(id));
        })));
        row
    }
}

impl IControl for NodeRow {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_update(&mut self, _dt: f32, _theme: &dyn AppTheme) {
        let (w, h) = (self.base.rect.w, self.base.rect.h);
        let indent = self.depth as f32 * INDENT;
        if let Some(expander) = self.base.children.get_mut(0) {
            expander.set_rect(Rect::new(indent + 4.0, (h - EXPANDER) * 0.5, EXPANDER, EXPANDER));
        }
        let print_x = w - PRINT_WIDTH - 6.0;
        if let Some(check) = self.base.children.get_mut(1) {
            check.set_rect(Rect::new(print_x - CHECK_WIDTH - 8.0, 0.0, CHECK_WIDTH, h));
        }
        if let Some(print) = self.base.children.get_mut(2) {
            print.set_rect(Rect::new(print_x, (h - BUTTON_HEIGHT) * 0.5, PRINT_WIDTH, BUTTON_HEIGHT));
        }
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        sd.draw_rect(Rect::new(rect.x, rect.bottom() - 1.0, rect.w, 1.0), theme.color(ThemeColor::Border));
        if let Some(font) = theme.font(FontRole::Body) {
            let y = rect.y + (rect.h - font.line_height()) * 0.5;
            let x = self.depth as f32 * INDENT + EXPANDER + 12.0;
            sd.draw_text(font, &self.label, x, y, theme.color(ThemeColor::Text));
        }
    }
}

/// The first line of the inspector: shows the last transform printed.
struct StatusLine {
    base: ControlBase,
    text: Rc<RefCell<String>>,
}

impl IControl for StatusLine {
    fn base(&self) -> &ControlBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        &mut self.base
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        if let Some(font) = theme.font(FontRole::Body) {
            let y = rect.y + (rect.h - font.line_height()) * 0.5;
            let text = self.text.borrow();
            sd.draw_text(font, &text, rect.x + 8.0, y, theme.color(ThemeColor::TextDim));
        }
    }
}

/// The debug menu bar, its dropdowns and the inspector. Driven each frame by
/// [`update`](Self::update) and [`render`](Self::render).
pub struct DebugTools {
    ui: GameUI,
    enabled: bool,
    f1_was_down: bool,
    bar: ControlId,
    bar_state: MenuBarState,
    /// One dropdown per category, in the bar's order. Only the open one is shown.
    dropdowns: Vec<ControlId>,
    open: Option<usize>,
    inspector: ControlId,
    inspector_open: Rc<Cell<bool>>,
    placed: bool,
    /// The branches that are open.
    expanded: HashSet<NodeId>,
    expanded_started: bool,
    /// The rows as last built: node, depth, has children, open. Rebuilt when this changes.
    rows: Vec<(NodeId, usize, bool, bool)>,
    /// Each row's Visible flag, kept in step with the scene.
    row_visibility: Vec<(NodeId, Rc<Cell<bool>>)>,
    commands: Commands,
    status: Rc<RefCell<String>>,
    renderer_open: Rc<Cell<bool>>,
    renderer_window: ControlId,
    renderer_placed: bool,
    shadow: Rc<Cell<ShadowQuality>>,
    deferred: Rc<Cell<bool>>,
    /// The Renderer window's two dropdown boxes, as rectangles in its client area.
    box_rects: [Rect; 2],
    /// The dropdown list open from a box: which box, and the list's control.
    popup: Option<(usize, ControlId)>,
    /// The scene choices in the Scene dropdown, and the one showing (checked in the menu).
    scene_current: Rc<Cell<Option<usize>>>,
    /// The scene the menu asked for and the owner has not yet taken (see [`take_scene_request`](Self::take_scene_request)).
    scene_request: Rc<Cell<Option<usize>>>,
}

impl DebugTools {
    /// Debug tools laid out for a `design_size` UI, drawn with `theme`.
    pub fn new(theme: Rc<dyn AppTheme>, design_size: (f32, f32), initial: RendererChoice) -> Self {
        Self::with_scenes(theme, design_size, initial, &[])
    }

    /// Debug tools whose Scene dropdown lists `scenes` (by name). Picking one queues a request that
    /// the owner takes with [`take_scene_request`](Self::take_scene_request) and loads.
    pub fn with_scenes(theme: Rc<dyn AppTheme>, design_size: (f32, f32), initial: RendererChoice, scenes: &[&str]) -> Self {
        let scene_names: Vec<String> = scenes.iter().map(|name| name.to_string()).collect();
        let scene_current: Rc<Cell<Option<usize>>> = Rc::new(Cell::new(None));
        let scene_request: Rc<Cell<Option<usize>>> = Rc::new(Cell::new(None));
        let mut ui = GameUI::with_theme(theme);
        ui.set_design_size(design_size.0, design_size.1);
        let commands: Commands = Rc::new(RefCell::new(Vec::new()));

        let bar_state = MenuBarState::default();
        let bar = ui.add(IMenuBar::new(&CATEGORIES, bar_state.clone()));

        let inspector_open = Rc::new(Cell::new(false));
        let status = Rc::new(RefCell::new("Shift+F1 closes the debug tools. Print sends a node's transform here and to the console.".to_string()));
        let mut window = IWindow::new().with_title("Inspector").resizable().sized(INSPECTOR_SIZE.0, INSPECTOR_SIZE.1);
        window.add_child(Box::new(StatusLine {
            base: ControlBase::new().with_rect(Rect::new(0.0, 0.0, 300.0, ROW_HEIGHT)),
            text: status.clone(),
        }));
        window.set_visible(false);
        let inspector = ui.add(window);

        let renderer_open = Rc::new(Cell::new(false));
        let shadow = Rc::new(Cell::new(initial.shadow));
        let deferred = Rc::new(Cell::new(initial.deferred));
        let mut renderer_window = IWindow::new().with_title("Renderer").sized(RENDERER_WINDOW.0, RENDERER_WINDOW.1);
        let box_rects = [0, 1].map(|row| Rect::new(BOX_X, BOX_ROWS[row], BOX_WIDTH, BOX_HEIGHT));
        for (text, row) in [("Shadow quality", 0), ("Renderer", 1)] {
            renderer_window.add_child(Box::new(ILabel {
                base: ControlBase::new().with_rect(Rect::new(14.0, BOX_ROWS[row] + 6.0, BOX_X - 24.0, BOX_HEIGHT)),
                text: text.to_string(),
            }));
        }
        let shadow_value = shadow.clone();
        let shadow_box = IEnumBox {
            base: ControlBase::new().with_rect(box_rects[0]),
            value: Box::new(move || {
                let quality = shadow_value.get();
                format!("{} ({} px)", quality.name(), quality.resolution())
            }),
            hovered: false,
            on_click: open_combo(&commands, 0),
        };
        let deferred_value = deferred.clone();
        let renderer_box = IEnumBox {
            base: ControlBase::new().with_rect(box_rects[1]),
            value: Box::new(move || RENDERER_OPTIONS[usize::from(deferred_value.get())].to_string()),
            hovered: false,
            on_click: open_combo(&commands, 1),
        };
        renderer_window.add_child(Box::new(shadow_box));
        renderer_window.add_child(Box::new(renderer_box));
        renderer_window.set_visible(false);
        let renderer_window_id = ui.add(renderer_window);

        // The dropdowns are added last, so they draw over everything else.
        let mut dropdown_list = vec![view_menu(&inspector_open, &commands), scene_menu(&commands, &scene_names, &scene_current), renderer_menu(&renderer_open, &commands)];
        let dropdowns = dropdown_list
            .drain(..)
            .into_iter()
            .map(|menu| ui.add(menu))
            .collect();

        Self {
            ui,
            enabled: false,
            f1_was_down: false,
            bar,
            bar_state,
            dropdowns,
            open: None,
            inspector,
            inspector_open,
            placed: false,
            expanded: HashSet::new(),
            expanded_started: false,
            rows: Vec::new(),
            row_visibility: Vec::new(),
            commands,
            status,
            renderer_open,
            renderer_window: renderer_window_id,
            renderer_placed: false,
            shadow,
            deferred,
            box_rects,
            popup: None,
            scene_current,
            scene_request,
        }
    }

    /// The scene the Scene dropdown asked to load since the last call: its index in the list given
    /// to [`with_scenes`](Self::with_scenes). The owner loads it, then reports it with
    /// [`set_current_scene`](Self::set_current_scene). This is the hook: whatever reacts to a scene
    /// change (such as re-baking the world probes) does it after taking the request.
    pub fn take_scene_request(&mut self) -> Option<usize> {
        self.scene_request.take()
    }

    /// Marks which scene is showing, so its entry is checked in the Scene dropdown.
    pub fn set_current_scene(&mut self, index: Option<usize>) {
        self.scene_current.set(index);
    }

    /// Whether the debug tools are open (Shift+F1 toggles them).
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Call once per frame, with the scene the tools inspect. Handles Shift+F1, lays out the
    /// tools and applies what they asked for. Does nothing while they are closed.
    pub fn update(&mut self, input: &Input, scene: &mut SceneGraph) {
        let f1 = input.key_down(KeyCode::F1);
        let shift = input.key_down(KeyCode::ShiftLeft) || input.key_down(KeyCode::ShiftRight);
        if f1 && !self.f1_was_down && shift {
            self.enabled = !self.enabled;
        }
        self.f1_was_down = f1;
        if !self.enabled {
            return;
        }

        self.sync_tree(scene);
        let screen = self.ui.bounds();
        let bar = self.bar;
        self.ui.with_control(bar, |b| {
            b.set_position(screen.x, screen.y);
            b.set_size(screen.w, MENU_BAR_HEIGHT);
        });

        // The Renderer window, and the list open from one of its boxes, under that box.
        let boxes = self.box_screen_rects();
        let renderer_open = self.renderer_open.get();
        let renderer_window = self.renderer_window;
        let placed = self.renderer_placed;
        self.ui.with_control(renderer_window, |w| {
            w.set_visible(renderer_open);
            if !placed {
                w.set_position(screen.right() - INSPECTOR_SIZE.0 - RENDERER_WINDOW.0 - 2.0 * MARGIN, screen.y + MENU_BAR_HEIGHT + MARGIN);
            }
        });
        self.renderer_placed = true;
        if let Some((index, popup)) = self.popup {
            let (x, y) = (boxes[index].x, boxes[index].bottom());
            self.ui.with_control(popup, |m| m.set_position(x, y));
        }

        // A press outside the bar, the open dropdown and the open list closes them.
        if input.mouse_pressed(MouseButton::Left) {
            let (ux, uy) = self.to_ui(input.mouse_position());
            if let Some(open) = self.open {
                let on_bar = uy < screen.y + MENU_BAR_HEIGHT;
                let on_menu = self.ui.with_control(self.dropdowns[open], |m| m.base().rect.contains(ux, uy)).unwrap_or(false);
                if !on_bar && !on_menu {
                    self.open = None;
                }
            }
            if let Some((index, popup)) = self.popup {
                let on_list = self.ui.with_control(popup, |m| m.base().rect.contains(ux, uy)).unwrap_or(false);
                // A press on the box itself is left to the box, which opens or closes the list.
                if !on_list && !boxes[index].contains(ux, uy) {
                    self.close_popup();
                }
            }
        }

        self.ui.update(input);

        // The bar: a click opens or closes a category; while one is open, hovering another opens it.
        if let Some(clicked) = self.bar_state.clicked.take() {
            self.open = if self.open == Some(clicked) { None } else { Some(clicked) };
        }
        if self.open.is_some() {
            if let Some(hovered) = self.bar_state.hovered.get() {
                self.open = Some(hovered);
            }
        }
        self.bar_state.open.set(self.open);
        for (index, &menu) in self.dropdowns.iter().enumerate() {
            let visible = self.open == Some(index);
            let x = index as f32 * MENU_CATEGORY_WIDTH;
            self.ui.with_control(menu, |m| {
                m.set_visible(visible);
                m.set_position(screen.x + x, screen.y + MENU_BAR_HEIGHT);
            });
        }

        let inspector = self.inspector;
        let open = self.inspector_open.get();
        let placed = self.placed;
        self.ui.with_control(inspector, |w| {
            w.set_visible(open);
            if !placed {
                w.set_position(screen.right() - INSPECTOR_SIZE.0 - MARGIN, screen.y + MENU_BAR_HEIGHT + MARGIN);
            }
        });
        self.placed = true;

        self.apply_commands(scene);
    }

    /// Draws the tools over the scene. Call from the app's overlay, after the scene.
    pub fn render(&mut self, sd: &mut SmartDraw) {
        if self.enabled {
            self.ui.render(sd);
        }
    }

    /// Screen pixels to UI units.
    fn to_ui(&self, screen: (f32, f32)) -> (f32, f32) {
        let bounds = self.ui.bounds();
        let scale = self.ui.scale();
        (screen.0 / scale + bounds.x, screen.1 / scale + bounds.y)
    }

    /// Rebuilds the tree's rows when the open branches or the scene change, and keeps each row's
    /// Visible checkbox showing its node's state.
    fn sync_tree(&mut self, scene: &SceneGraph) {
        if !self.expanded_started {
            self.expanded_started = true;
            self.expanded.extend(scene.roots().iter().copied());
        }
        let rows: Vec<(NodeId, usize, bool, bool)> = tree_order(scene, &self.expanded)
            .into_iter()
            .map(|(id, depth, has_children)| (id, depth, has_children, self.expanded.contains(&id)))
            .collect();
        if rows != self.rows {
            let mut controls: Vec<Box<dyn IControl>> = Vec::with_capacity(rows.len());
            let mut visibility = Vec::with_capacity(rows.len());
            for &(id, depth, has_children, expanded) in &rows {
                let cell = Rc::new(Cell::new(scene.is_visible(id)));
                let label = row_label(scene, id);
                controls.push(Box::new(NodeRow::new(id, depth, label, has_children, expanded, cell.clone(), self.commands.clone())));
                visibility.push((id, cell));
            }
            let inspector = self.inspector;
            self.ui.with_control(inspector, |w| {
                // The status line is the first child; the rows follow it.
                w.base_mut().children.truncate(1);
                for row in controls {
                    w.base_mut().children.push(row);
                }
            });
            self.rows = rows;
            self.row_visibility = visibility;
        }
        for (id, cell) in &self.row_visibility {
            cell.set(scene.is_visible(*id));
        }
        // Stack the status line and the rows, one per row height, across the window's width.
        let inspector = self.inspector;
        self.ui.with_control(inspector, |w| {
            let width = w.client_rect().w;
            for (i, child) in w.base_mut().children.iter_mut().enumerate() {
                child.set_rect(Rect::new(0.0, i as f32 * ROW_HEIGHT, width, ROW_HEIGHT));
            }
        });
    }

    /// The renderer settings the Renderer window has chosen. Apply them to the renderer each frame.
    pub fn renderer_choice(&self) -> RendererChoice {
        RendererChoice { shadow: self.shadow.get(), deferred: self.deferred.get() }
    }

    /// Tells the Renderer window the shadow quality changed elsewhere (say, by a key), so it shows
    /// the current one.
    pub fn set_shadow_quality(&mut self, shadow: ShadowQuality) {
        self.shadow.set(shadow);
    }

    /// Where the Renderer window's two boxes are on screen, in UI units.
    fn box_screen_rects(&mut self) -> [Rect; 2] {
        let renderer_window = self.renderer_window;
        let (origin, client) = self
            .ui
            .with_control(renderer_window, |w| (w.position(), w.client_rect()))
            .unwrap_or(((0.0, 0.0), Rect::new(0.0, 0.0, 0.0, 0.0)));
        self.box_rects.map(|r| Rect::new(origin.0 + client.x + r.x, origin.1 + client.y + r.y, r.w, r.h))
    }

    /// Opens the list for box `index`, under the box.
    fn open_popup(&mut self, index: usize) {
        let menu = match index {
            0 => shadow_popup(&self.shadow, &self.commands),
            _ => deferred_popup(&self.deferred, &self.commands),
        };
        let id = self.ui.add(menu);
        let boxes = self.box_screen_rects();
        let (x, y) = (boxes[index].x, boxes[index].bottom());
        self.ui.with_control(id, |m| m.set_position(x, y));
        self.popup = Some((index, id));
    }

    /// Closes the open list, if any.
    fn close_popup(&mut self) {
        if let Some((_, id)) = self.popup.take() {
            self.ui.root().remove_child(id);
        }
    }

    fn apply_commands(&mut self, scene: &mut SceneGraph) {
        let commands: Vec<Command> = self.commands.borrow_mut().drain(..).collect();
        if commands.is_empty() {
            return;
        }
        // Any command comes from a click on a dropdown item, a row or a box, so the menus are done.
        // A click on a box that opened the list it was showing closes it, instead of reopening it.
        let previous = self.popup.map(|(index, _)| index);
        self.open = None;
        self.close_popup();
        for command in commands {
            match command {
                Command::OpenCombo(index) => {
                    if previous != Some(index) {
                        self.open_popup(index);
                    }
                }
                Command::SetShadow(quality) => self.shadow.set(quality),
                Command::SetDeferred(deferred) => self.deferred.set(deferred),
                Command::ToggleRenderer => self.renderer_open.set(!self.renderer_open.get()),
                Command::LoadScene(index) => self.scene_request.set(Some(index)),
                Command::SetVisible(id, visible) => scene.set_visible(id, visible),
                Command::Print(id) => {
                    let line = describe(scene, id);
                    println!("{line}");
                    // Also on the clipboard, so it can be pasted straight into a message.
                    let copied = arboard::Clipboard::new().and_then(|mut c| c.set_text(line.clone()));
                    let note = match copied {
                        Ok(()) => " (copied)",
                        Err(_) => " (clipboard unavailable)",
                    };
                    *self.status.borrow_mut() = format!("{line}{note}");
                }
                Command::ToggleExpand(id) => {
                    if !self.expanded.remove(&id) {
                        self.expanded.insert(id);
                    }
                }
                Command::ExpandAll => {
                    for id in scene.nodes_in_order() {
                        if scene.get(id).is_some_and(|n| !n.children().is_empty()) {
                            self.expanded.insert(id);
                        }
                    }
                }
                Command::CollapseAll => self.expanded.clear(),
                Command::ShowAll => {
                    for id in scene.nodes_in_order() {
                        scene.set_visible(id, true);
                    }
                }
                Command::ToggleInspector => self.inspector_open.set(!self.inspector_open.get()),
                Command::Close => self.enabled = false,
            }
        }
    }
}

/// The View dropdown: the inspector's switch, and closing the tools.
fn view_menu(inspector_open: &Rc<Cell<bool>>, commands: &Commands) -> IVerticalMenu {
    let label_open = inspector_open.clone();
    let inspector_commands = commands.clone();
    let close_commands = commands.clone();
    IVerticalMenu::new()
        .with_width(MENU_WIDTH)
        .checked_item(
            || "Inspector".to_string(),
            move || label_open.get(),
            move || inspector_commands.borrow_mut().push(Command::ToggleInspector),
        )
        .separator()
        .item(|| "Close debug tools (Shift+F1)".to_string(), move || close_commands.borrow_mut().push(Command::Close))
}

/// The Scene dropdown: the test scenes to load (with the one showing checked), then opening and
/// closing the whole tree, and showing every node.
fn scene_menu(commands: &Commands, names: &[String], current: &Rc<Cell<Option<usize>>>) -> IVerticalMenu {
    let (expand, collapse, show) = (commands.clone(), commands.clone(), commands.clone());
    let mut menu = IVerticalMenu::new().with_width(MENU_WIDTH);
    for (index, name) in names.iter().enumerate() {
        let label = name.clone();
        let showing = current.clone();
        let click = commands.clone();
        menu = menu.checked_item(
            move || label.clone(),
            move || showing.get() == Some(index),
            move || click.borrow_mut().push(Command::LoadScene(index)),
        );
    }
    if !names.is_empty() {
        menu = menu.separator();
    }
    menu.item(|| "Expand all".to_string(), move || expand.borrow_mut().push(Command::ExpandAll))
        .item(|| "Collapse all".to_string(), move || collapse.borrow_mut().push(Command::CollapseAll))
        .separator()
        .item(|| "Show all nodes".to_string(), move || show.borrow_mut().push(Command::ShowAll))
}

/// The Renderer dropdown: the settings window's switch.
fn renderer_menu(open: &Rc<Cell<bool>>, commands: &Commands) -> IVerticalMenu {
    let label_open = open.clone();
    let click = commands.clone();
    IVerticalMenu::new().with_width(MENU_WIDTH).checked_item(
        || "Settings".to_string(),
        move || label_open.get(),
        move || click.borrow_mut().push(Command::ToggleRenderer),
    )
}

/// The command that opens the list of box `index` (0: shadow quality, 1: renderer).
fn open_combo(commands: &Commands, index: usize) -> Box<dyn FnMut()> {
    let commands = commands.clone();
    Box::new(move || commands.borrow_mut().push(Command::OpenCombo(index)))
}

/// The list of shadow qualities, with the current one checked.
fn shadow_popup(shadow: &Rc<Cell<ShadowQuality>>, commands: &Commands) -> IVerticalMenu {
    let mut menu = IVerticalMenu::new().with_width(POPUP_WIDTH);
    for option in SHADOW_OPTIONS {
        let current = shadow.clone();
        let click = commands.clone();
        menu = menu.checked_item(
            move || format!("{} ({} px)", option.name(), option.resolution()),
            move || current.get() == option,
            move || click.borrow_mut().push(Command::SetShadow(option)),
        );
    }
    menu
}

/// The list of renderers, with the current one checked.
fn deferred_popup(deferred: &Rc<Cell<bool>>, commands: &Commands) -> IVerticalMenu {
    let mut menu = IVerticalMenu::new().with_width(POPUP_WIDTH);
    for (index, name) in RENDERER_OPTIONS.into_iter().enumerate() {
        let current = deferred.clone();
        let click = commands.clone();
        let wants_deferred = index == 1;
        menu = menu.checked_item(
            move || name.to_string(),
            move || current.get() == wants_deferred,
            move || click.borrow_mut().push(Command::SetDeferred(wants_deferred)),
        );
    }
    menu
}
