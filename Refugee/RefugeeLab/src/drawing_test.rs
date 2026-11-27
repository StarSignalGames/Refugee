//! The SmartDraw test: one frame of drawing calls to look at. Solid and gradient rectangles,
//! textures (plain, tinted, a sub-region, turning), clipping, transforms, and perspective.
//! Everything in it is batched into as few draw calls as the picture allows.

use std::cell::Cell;
use std::rc::Rc;

use refugee_engine::glam::{Mat4, Vec3};
use refugee_engine::{
    AppState, Camera, Color, ControlId, FontRole, GameUI, Input, Rect, SmartDraw, StateContext,
    Tex2D, ThemeColor,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};

/// A checkerboard, so rotation and perspective are easy to judge.
fn checker(size: u32) -> Vec<u8> {
    let mut px = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let on = (x / 8 + y / 8) % 2 == 0;
            let (r, g, b) = if on { (255, 200, 255) } else { (40, 90, 120) };
            px.extend_from_slice(&[r, g, b, 255]);
        }
    }
    px
}

pub struct StateDrawingTest {
    ui: Option<GameUI>,
    back: Rc<Cell<bool>>,
    back_id: Option<ControlId>,
    texture: Option<Tex2D>,
    time: f32,
}

impl StateDrawingTest {
    pub fn new() -> Self {
        Self { ui: None, back: Rc::new(Cell::new(false)), back_id: None, texture: None, time: 0.0 }
    }
}

impl AppState for StateDrawingTest {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let theme = ctx.theme();
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*theme, &self.back));
        self.ui = Some(ui);
        match Tex2D::from_rgba8(ctx.graphics(), 64, 64, &checker(64)) {
            Ok(tex) => self.texture = Some(tex),
            Err(e) => eprintln!("[drawing test] {e}"),
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        self.time += input.delta_time();
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        let t = self.time;
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));

        // Solid rectangles: 144 of them, all in one batch.
        for i in 0..16 {
            for j in 0..9 {
                let c = Color::new(i as f32 / 15.0, j as f32 / 8.0, 0.6, 1.0);
                sd.draw_rect(Rect::new(40.0 + i as f32 * 36.0, 90.0 + j as f32 * 22.0, 32.0, 18.0), c);
            }
        }
        // A vertical gradient.
        sd.draw_rect_gradient(Rect::new(680.0, 90.0, 260.0, 120.0), Color::from_hex(0xFF5A36), Color::from_hex(0x2C6DB5));

        if let Some(tex) = &self.texture {
            // Textures: as is, tinted, a sub-region, and turning.
            sd.draw_tex_sized(tex, Rect::new(40.0, 300.0, 110.0, 110.0));
            sd.draw_tex_ex(tex, Rect::new(180.0, 300.0, 110.0, 110.0), None, Color::new(1.0, 0.4, 0.4, 1.0), 0.0);
            sd.draw_tex_ex(tex, Rect::new(320.0, 300.0, 110.0, 110.0), Some(Rect::new(0.0, 0.0, 32.0, 32.0)), Color::WHITE, 0.0);
            sd.draw_tex_ex(tex, Rect::new(460.0, 300.0, 110.0, 110.0), None, Color::WHITE, t);

            // Clipping: the big texture only shows inside the box.
            sd.push_clip(Rect::new(640.0, 300.0, 240.0, 110.0));
            sd.draw_tex_sized(tex, Rect::new(600.0, 270.0, 320.0, 320.0));
            sd.pop_clip();

            // Transform: a spinner moved and turned by the transform.
            sd.set_transform(Mat4::from_translation(Vec3::new(1010.0, 355.0, 0.0)) * Mat4::from_rotation_z(t));
            sd.draw_tex_ex(tex, Rect::new(-45.0, -45.0, 90.0, 90.0), None, Color::new(0.5, 1.0, 1.0, 1.0), 0.0);
            sd.reset_transform();

            // Perspective: a flat panel turned about its vertical axis, seen by a camera 700
            // pixels away. Its far edge is smaller than its near edge.
            let previous = sd.camera();
            sd.set_camera(Camera::new((640.0, 360.0), 700.0));
            sd.set_transform(
                Mat4::from_translation(Vec3::new(330.0, 505.0, 0.0))
                    * Mat4::from_rotation_y(0.9)
                    * Mat4::from_translation(Vec3::new(-100.0, -65.0, 0.0)),
            );
            sd.draw_tex_sized(tex, Rect::new(0.0, 0.0, 200.0, 130.0));
            sd.reset_transform();
            sd.set_camera(previous);
        }

        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "SmartDraw test", 40.0, 28.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let dim = theme.color(ThemeColor::TextDim);
            sd.draw_text(font, "Grid: 144 rectangles.   Gradient: top to bottom.", 40.0, 60.0, dim);
            sd.draw_text(font, "Textures: plain, tinted, sub-region, turning.", 40.0, 428.0, dim);
            sd.draw_text(font, "Clip: the big texture shows only in its box.", 640.0, 428.0, dim);
            sd.draw_text(font, "Transform: the spinner.   Perspective: the panel, camera 700 px away.", 40.0, 600.0, dim);
        }

        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
