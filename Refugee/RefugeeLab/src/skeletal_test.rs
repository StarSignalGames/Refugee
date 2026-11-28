//! Skeletal animation test: a static floor (`.rfmesh`) and an animated character (`.rfskel`) in
//! one scene. The character is posed on the GPU (compute skinning) and lit by a sun with a
//! scrolling variance shadow, so its shadow moves with it. N plays the next animation, Space
//! pauses; WASD and the right mouse button fly the camera.

use std::f32::consts::FRAC_PI_2;
use std::rc::Rc;

use refugee_engine::glam::{Mat4, Vec3};
use refugee_engine::scene::{CameraComponent, LightComponent, NodeId, SceneGraph, Transform, rfmesh, rfskel};
use refugee_engine::{
    AppState, ControlId, FontRole, GameUI, Input, KeyCode, PreFrame, Rect, Renderer3d, SmartDraw, StateContext, TexCube,
    ShadowView, ThemeColor,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::render_test::FlyCamera;

const FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/skeletaltest");
/// The environment that lights the scene softly, so the figure reads in the shade.
const ENV_FOLDER: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/earlytest/env/sky");
const CAMERA_FOV_DEGREES: f32 = 45.0;
/// How far from the camera the sun's shadows reach.
const SHADOW_DISTANCE: f32 = 14.0;
const AMBIENT: f32 = 0.35;

pub struct StateSkeletal {
    ui: Option<GameUI>,
    back: Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
    scene: Option<SceneGraph>,
    camera: Option<NodeId>,
    fly: Option<FlyCamera>,
    hero: Option<NodeId>,
    env: Option<Rc<TexCube>>,
    renderer: Option<Renderer3d>,
    report: Vec<String>,
    n_was_down: bool,
    space_was_down: bool,
    p_was_down: bool,
    paused: bool,
}

impl StateSkeletal {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: Rc::new(std::cell::Cell::new(false)),
            back_id: None,
            scene: None,
            camera: None,
            fly: None,
            hero: None,
            env: None,
            renderer: None,
            report: Vec::new(),
            n_was_down: false,
            space_was_down: false,
            p_was_down: false,
            paused: false,
        }
    }

    /// Loads the floor and the character under one root, turned from Blender's Z up to Y up.
    fn build_scene(&mut self) -> Result<SceneGraph, String> {
        let mut scene = SceneGraph::new();
        let root = scene.add("Blender scene", None).ok_or("no root")?;
        if let Some(node) = scene.get_mut(root) {
            node.transform = Transform::from_matrix(Mat4::from_rotation_x(-FRAC_PI_2));
        }

        let floor_path = format!("{FOLDER}/skeletaltest.rfmesh");
        let statics = rfmesh::load(&floor_path).map_err(|e| format!("Could not load {floor_path}: {e}"))?;
        let static_count = statics.len();
        rfmesh::instantiate(&mut scene, statics, Some(root)).ok_or("could not add the static meshes")?;

        let hero_path = format!("{FOLDER}/hero.rfskel");
        let hero = rfskel::load(&hero_path).map_err(|e| format!("Could not load {hero_path}: {e}"))?;
        let skinned = &hero.skinned;
        self.report.push(format!(
            "Scene: {static_count} static mesh(es) from .rfmesh + skeletal '{}' from .rfskel: {} bones, {} vertices, {} triangles",
            skinned.name,
            skinned.skeleton.bones.len(),
            skinned.mesh.vertices.len(),
            skinned.mesh.triangle_count()
        ));
        self.report.push(format!(
            "Animations in the file: {}",
            skinned.clips.iter().map(|c| format!("{} ({:.2} s)", c.name, c.duration())).collect::<Vec<_>>().join(", ")
        ));
        self.report.push("Skinning: GPU compute pass each frame; the skinned mesh then draws and casts shadows like a static one".into());
        self.hero = rfskel::instantiate(&mut scene, hero, Some(root));

        let fly = FlyCamera::look_at(Vec3::new(2.6, 1.7, 3.4), Vec3::new(0.0, 0.95, 0.0));
        let camera = scene.add("Camera", None).ok_or("no camera")?;
        if let Some(node) = scene.get_mut(camera) {
            node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
            node.add_component(CameraComponent::new(CAMERA_FOV_DEGREES, 0.05, 200.0));
        }
        scene.set_active_camera(Some(camera));
        self.camera = Some(camera);
        self.fly = Some(fly);

        let sun = scene.add("Sun", None).ok_or("no sun")?;
        if let Some(node) = scene.get_mut(sun) {
            let eye = Vec3::new(4.0, 6.0, 2.5);
            node.transform =
                Transform::from_matrix(refugee_engine::glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::Y).inverse());
            let mut light = LightComponent::directional(Vec3::new(1.0, 0.9, 0.75), 3.5);
            light.casts_shadows = true;
            node.add_component(light);
        }
        scene.update(0.0);
        Ok(scene)
    }

    /// Where the camera is and where it looks, exactly enough to put it back there.
    fn camera_line(&self) -> String {
        match self.fly {
            Some(fly) => {
                let f = fly.rotation() * Vec3::NEG_Z;
                let p = fly.position;
                format!("camera at ({:.3}, {:.3}, {:.3}) looking toward ({:.3}, {:.3}, {:.3})", p.x, p.y, p.z, f.x, f.y, f.z)
            }
            None => "no camera".to_string(),
        }
    }

    /// The playing clip: (name, its number, how many there are, seconds in, its length).
    fn clip_status(&mut self) -> Option<(String, usize, usize, f32, f32)> {
        let hero = self.hero?;
        let skeletal = self.scene.as_mut()?.get_mut(hero)?.skeletal_mut()?;
        let index = skeletal.current_clip()?;
        let clip = &skeletal.skinned().clips[index];
        Some((clip.name.clone(), index, skeletal.skinned().clips.len(), skeletal.time(), clip.duration()))
    }
}

impl AppState for StateSkeletal {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);
        match TexCube::load(ctx.graphics(), ENV_FOLDER) {
            Ok(cube) => self.env = Some(Rc::new(cube)),
            Err(error) => self.report.push(format!("Could not load the environment: {error}")),
        }
        match self.build_scene() {
            Ok(scene) => self.scene = Some(scene),
            Err(error) => self.report.push(error),
        }
        println!("[skeletal test] {}", self.report.join(" | "));
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        let next = input.key_down(KeyCode::KeyN);
        let space = input.key_down(KeyCode::Space);
        if let (Some(scene), Some(hero)) = (&mut self.scene, self.hero) {
            if let Some(skeletal) = scene.get_mut(hero).and_then(|n| n.skeletal_mut()) {
                // N plays the next clip, from its start; Space pauses and resumes.
                if next && !self.n_was_down {
                    let count = skeletal.skinned().clips.len();
                    if count > 0 {
                        let following = skeletal.current_clip().map_or(0, |i| (i + 1) % count);
                        skeletal.play_index(following);
                    }
                }
                if space && !self.space_was_down {
                    self.paused = !self.paused;
                }
                skeletal.speed = if self.paused { 0.0 } else { 1.0 };
            }
            if let (Some(fly), Some(camera)) = (&mut self.fly, self.camera) {
                fly.update(input, input.delta_time(), 2.5);
                if let Some(node) = scene.get_mut(camera) {
                    node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
                }
            }
            scene.update(input.delta_time());
        }
        self.n_was_down = next;
        self.space_was_down = space;
        // P prints the exact view (camera, clip, time) to the console, to reproduce it later.
        let print = input.key_down(KeyCode::KeyP);
        if print && !self.p_was_down {
            let camera = self.camera_line();
            let clip = match self.clip_status() {
                Some((name, _, _, time, _)) => format!("clip {name} at {time:.3} s"),
                None => "no clip".to_string(),
            };
            println!("[skeletal test] view: {camera}; {clip}; paused {}", self.paused);
        }
        self.p_was_down = print;
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        let Some(scene) = &self.scene else { return };
        if self.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(renderer) => self.renderer = Some(renderer),
                Err(error) => {
                    self.report.push(format!("Renderer could not be created: {error}"));
                    return;
                }
            }
        }
        let Some(renderer) = &mut self.renderer else { return };
        // Pose the character first: the shadow map and the frame both draw the posed vertices.
        if let Err(error) = renderer.skin_meshes(frame, scene) {
            eprintln!("[skeletal test] skinning failed: {error}");
        }
        if let Some(fly) = self.fly {
            let (width, height) = frame.size();
            let view = ShadowView {
                position: fly.position,
                forward: fly.rotation() * Vec3::NEG_Z,
                fov_y: CAMERA_FOV_DEGREES.to_radians(),
                aspect: width as f32 / height.max(1) as f32,
                distance: SHADOW_DISTANCE,
            };
            // The character moves every frame, so the shadow maps are redrawn whole.
            if let Err(error) = renderer.update_directional_shadows(frame, scene, &view, true) {
                eprintln!("[skeletal test] sun shadow failed: {error}");
            }
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));
        let mut drew = false;
        if let (Some(scene), Some(renderer)) = (&self.scene, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            frame.set_ambient(AMBIENT);
            if let Some(env) = &self.env {
                if let Err(error) = frame.use_environment(env) {
                    eprintln!("[skeletal test] environment could not be used: {error}");
                }
            }
            scene.render(&mut frame, aspect);
            drew = true;
        }
        if drew {
            sd.begin();
        }

        let clip_line = match self.clip_status() {
            Some((name, index, count, time, length)) => format!(
                "Animation: {name} ({} of {count})  {time:.2} / {length:.2} s{}.  N: next animation, Space: {}",
                index + 1,
                if self.paused { ", paused" } else { "" },
                if self.paused { "resume" } else { "pause" }
            ),
            None => "Animation: none".to_string(),
        };
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Skeletal Animation", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let mut y = 80.0;
            for line in &self.report {
                let color = if line.starts_with("Could not") || line.starts_with("Renderer") {
                    ThemeColor::AccentHover
                } else {
                    ThemeColor::Text
                };
                sd.draw_text(font, line, 40.0, y, theme.color(color));
                y += 26.0;
            }
            sd.draw_text(font, &clip_line, 40.0, 646.0, theme.color(ThemeColor::Text));
            let camera = format!(
                "{}. WASD to move, right mouse button to look, P to print this view to the console",
                self.camera_line()
            );
            sd.draw_text(font, &camera, 40.0, 668.0, theme.color(ThemeColor::TextDim));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
