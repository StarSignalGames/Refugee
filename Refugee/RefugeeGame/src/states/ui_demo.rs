//! The 3D UI demo from earlier: an image tumbling in 3D with two sub images, plus a flat
//! hoverable button. Not part of the normal flow; push it from anywhere to see it:
//! `ctx.push(StateUiDemo::new())`.

use std::rc::Rc;

use refugee_engine::{
    AppState, AppTheme, Color, ControlBase, GameUI, IButton, IControl, IImage, IPanel, IWindow,
    Input, MouseEvent, Rect, SmartDraw, StateContext, TDRotation, Tex2D,
};

use crate::ASSETS;

/// An image that lights up on hover and darkens while pressed. The pattern for "inheriting"
/// from `IImage`: embed it, forward `base()` and `on_render`, override the events you need.
struct HoverImage {
    image: IImage,
    label: &'static str,
}

impl HoverImage {
    const HOVER: Color = Color::new(1.4, 1.4, 1.4, 1.0);
    const PRESSED: Color = Color::new(0.6, 0.6, 0.6, 1.0);

    fn new(label: &'static str, image: IImage) -> Self {
        let mut me = Self { image, label };
        me.base_mut().name = label.into();
        me
    }
}

impl IControl for HoverImage {
    fn base(&self) -> &ControlBase {
        self.image.base()
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        self.image.base_mut()
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        self.image.on_render(sd, rect, theme);
    }

    fn on_enter(&mut self) {
        self.image.tint = Self::HOVER;
        println!("[ui] {}: enter", self.label);
    }

    fn on_leave(&mut self) {
        self.image.tint = Color::WHITE;
        println!("[ui] {}: leave", self.label);
    }

    fn on_mouse_down(&mut self, e: &MouseEvent) {
        self.image.tint = Self::PRESSED;
        println!("[ui] {}: {:?} down at ({:.0}, {:.0})", self.label, e.button, e.x, e.y);
    }

    fn on_mouse_up(&mut self, e: &MouseEvent) {
        self.image.tint = if self.is_hovered() { Self::HOVER } else { Color::WHITE };
        println!("[ui] {}: {:?} up", self.label, e.button);
    }

    fn on_click(&mut self, e: &MouseEvent) {
        println!("[ui] {}: CLICK at ({:.0}, {:.0})", self.label, e.x, e.y);
    }
}

/// An image that tumbles in 3D. Its children tumble with it and are clipped to its bounds.
struct TumblingImage {
    image: IImage,
    time: f32,
}

impl TumblingImage {
    fn new(image: IImage) -> Self {
        let mut me = Self { image, time: 0.0 };
        me.base_mut().name = "tumbling-image".into();
        me.set_clip_children(true);
        me
    }
}

impl IControl for TumblingImage {
    fn base(&self) -> &ControlBase {
        self.image.base()
    }

    fn base_mut(&mut self) -> &mut ControlBase {
        self.image.base_mut()
    }

    fn on_update(&mut self, dt: f32, _theme: &dyn AppTheme) {
        self.time += dt;
        let t = self.time;
        self.set_rotation(TDRotation::from_degrees(
            (t * 0.7).sin() * 35.0,
            t * 45.0,
            (t * 0.5).sin() * 15.0,
        ));
    }

    fn on_render(&mut self, sd: &mut SmartDraw, rect: Rect, theme: &dyn AppTheme) {
        self.image.on_render(sd, rect, theme);
    }

    fn on_enter(&mut self) {
        self.image.tint = Color::new(1.35, 1.35, 1.35, 1.0);
    }

    fn on_leave(&mut self) {
        self.image.tint = Color::WHITE;
    }
}

/// 64x64 RGBA circle with a soft edge.
fn circle_pixels() -> Vec<u8> {
    let size = 64usize;
    let mut px = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        for x in 0..size {
            let d = ((x as f32 - 31.5).powi(2) + (y as f32 - 31.5).powi(2)).sqrt();
            let alpha = ((31.0 - d) / 3.0).clamp(0.0, 1.0);
            px.extend_from_slice(&[255, 150, 40, (alpha * 255.0) as u8]);
        }
    }
    px
}

pub struct StateUiDemo {
    ui: GameUI,
    built: bool,
}

impl StateUiDemo {
    pub fn new() -> Self {
        Self { ui: GameUI::new(), built: false }
    }
}

impl AppState for StateUiDemo {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.built {
            return;
        }
        self.ui.set_theme(ctx.theme());
        let gfx = ctx.graphics();
        let a = match Tex2D::load(gfx, format!("{ASSETS}/test.png")) {
            Ok(t) => Rc::new(t),
            Err(e) => return eprintln!("[ui demo] {e}"),
        };
        let b = match Tex2D::from_rgba8(gfx, 64, 64, &circle_pixels()) {
            Ok(t) => Rc::new(t),
            Err(e) => return eprintln!("[ui demo] {e}"),
        };
        self.built = true;

        self.ui.set_camera_distance(900.0);

        // Main image centered in a 1280x720 window, rotating in 3D around its center.
        let mut main = TumblingImage::new(IImage::new(a.clone()).at(460.0, 180.0).sized(360.0, 360.0));
        let mut circle = IImage::new(b.clone())
            .at(30.0, 30.0)
            .sized(120.0, 120.0)
            .with_tint(Color::new(0.3, 0.9, 1.0, 1.0));
        circle.set_mouse_enabled(false);
        main.add_child(Box::new(circle));
        // Hangs 30px over the main image's right and bottom edges: shows the 3D clipping.
        let mut corner = IImage::new(a.clone())
            .at(220.0, 220.0)
            .sized(170.0, 170.0)
            .with_source(Rect::new(0.0, 0.0, 128.0, 128.0))
            .with_tint(Color::new(1.0, 0.6, 0.6, 1.0));
        corner.set_mouse_enabled(false);
        main.add_child(Box::new(corner));
        self.ui.add(main);

        let mut panel = IPanel::new()
            .at(40.0, 520.0)
            .sized(180.0, 160.0)
            .with_background(Color::new(0.02, 0.03, 0.08, 0.85));
        panel.add_child(Box::new(HoverImage::new(
            "button-image",
            IImage::new(a).at(26.0, 16.0).sized(128.0, 128.0),
        )));
        self.ui.add(panel);

        // A window whose content (8 buttons) is taller than it is: it grows a scrollbar. It has
        // a title bar and a close button; the wheel scrolls it even over the buttons.
        let m = ctx.theme().metrics();
        let mut window = IWindow::new()
            .at(40.0, 40.0)
            .sized(320.0, 330.0)
            .with_title("Scroll test")
            .with_close_button()
            .on_close(|| println!("[ui demo] window closed"));
        for i in 0..8 {
            let y = m.padding + i as f32 * (m.button_height + 10.0);
            window.add_child(Box::new(
                IButton::new(format!("Button {}", i + 1))
                    .at(m.padding, y)
                    .sized(240.0, m.button_height)
                    .on_click(move || println!("[ui demo] Button {} clicked", i + 1)),
            ));
        }
        self.ui.add(window);
    }

    fn on_update(&mut self, _ctx: &mut StateContext, input: &Input) {
        self.ui.update(input);
    }

    fn on_render(&mut self, _ctx: &mut StateContext, sd: &mut SmartDraw) {
        // A faint flat reference grid so the perspective is easy to judge.
        let line = Color::new(0.05, 0.08, 0.14, 1.0);
        for i in 0..=16 {
            sd.draw_rect(Rect::new(i as f32 * 80.0 - 1.0, 0.0, 2.0, 720.0), line);
        }
        for j in 0..=9 {
            sd.draw_rect(Rect::new(0.0, j as f32 * 80.0 - 1.0, 1280.0, 2.0), line);
        }
        self.ui.render(sd);
    }
}
