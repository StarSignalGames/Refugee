//! The 3D render tests: the early test scene, drawn by the GPU renderer.
//!
//! - "Simple" has no lights: the scene is drawn unlit, with each mesh's colour texture only.
//! - "PBR" adds a sun and a bulb, so the scene is shaded in several passes: an ambient pass,
//!   then one pass per light, with additive blending. The camera is fixed.
//! - "Environment Mapping" is the PBR scene lit by an environment cube map as well, so the
//!   metallic and roughness maps decide how the surfaces reflect it. The camera flies: WASD to
//!   move, hold the right mouse button and move the mouse to turn.
//!
//! The camera starts at the same place in both lit tests. The scene was exported from Blender
//! (Z up), so it is turned onto its feet (Y up) at the root of the graph.

use std::f32::consts::FRAC_PI_2;
use std::path::Path;
use std::rc::Rc;

use nano_engine::glam::{Mat4, Quat, Vec3};
use nano_engine::scene::rfmesh::{self, RfMeshNode};
use nano_engine::scene::{CameraComponent, LightComponent, NodeId, SceneGraph, Transform};
use nano_engine::{
    ShadowView, AppState, ControlId, DirShadowUpdate, FontRole, GameUI, Input, KeyCode, MouseButton, PreFrame, Rect, RenderQuality, Renderer3d,
    SmartDraw, StateContext, Environment, ThemeColor,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};

/// The scene the Blender exporter wrote for the early test. Its `env` folder holds the cube maps.
const SCENE_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/earlytest/test_scene.rfmesh");
/// The environment cube maps, in the order E cycles through them. Folders under `env/`.
const ENV_NAMES: [&str; 3] = ["studio", "sky", "interior"];

/// Which of the three render tests this screen runs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Simple,
    Pbr,
    Environment,
    /// The envtest scene: the cube is a perfect mirror (metallic 1, roughness 0).
    Mirror,
    /// The earlytest scene with point-light shadows; Q cycles the shadow quality.
    Shadows,
    /// The earlytest scene lit by a turning sun with a scrolling variance shadow map; Q cycles
    /// the shadow quality, T pauses the sun.
    Sun,
    /// The earlytest scene lit by an environment, with the same environment drawn as the sky. E
    /// changes the environment, and both change together.
    Skybox,
}

/// How fast the sun turns around the scene in the directional shadow test (radians per second),
/// and how high it stands (radians above the horizon).
const SUN_TURN_SPEED: f32 = 0.15;
const SUN_ELEVATION: f32 = 0.7;
/// How far from the camera the sun's shadows reach, in scene radii (half the scene's diagonal).
const SHADOW_DISTANCE_RADII: f32 = 2.0;
/// The test camera's vertical field of view.
const CAMERA_FOV_DEGREES: f32 = 45.0;

/// The scene the mirror test loads, written by the envtest build.
const MIRROR_SCENE_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/envtest/test_scene.rfmesh");

/// A free-flying camera: a position, a yaw (turn about Y) and a pitch (look up or down).
#[derive(Clone, Copy)]
pub(crate) struct FlyCamera {
    pub(crate) position: Vec3,
    yaw: f32,
    pub(crate) pitch: f32,
}

impl FlyCamera {
    /// Looks from `eye` at `target`, using the same convention as the camera transform.
    pub(crate) fn look_at(eye: Vec3, target: Vec3) -> Self {
        let f = (target - eye).normalize_or_zero();
        let pitch = f.y.clamp(-1.0, 1.0).asin();
        let yaw = (-f.x).atan2(-f.z);
        Self { position: eye, yaw, pitch }
    }

    pub(crate) fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(self.pitch)
    }

    /// Moves and turns from this frame's input. W and S go along the direction the camera is
    /// looking, A and D along its right, so movement follows the camera's full rotation.
    pub(crate) fn update(&mut self, input: &Input, dt: f32, speed: f32) {
        if input.mouse_down(MouseButton::Right) {
            let (dx, dy) = input.mouse_delta();
            let sensitivity = 0.004;
            self.yaw -= dx * sensitivity;
            self.pitch = (self.pitch - dy * sensitivity).clamp(-1.5, 1.5);
        }
        let rotation = self.rotation();
        let forward = rotation * Vec3::NEG_Z;
        let right = rotation * Vec3::X;
        let mut step = Vec3::ZERO;
        if input.key_down(KeyCode::KeyW) {
            step += forward;
        }
        if input.key_down(KeyCode::KeyS) {
            step -= forward;
        }
        if input.key_down(KeyCode::KeyD) {
            step += right;
        }
        if input.key_down(KeyCode::KeyA) {
            step -= right;
        }
        if step != Vec3::ZERO {
            self.position += step.normalize() * speed * dt;
        }
    }
}

pub struct StateRender3d {
    mode: Mode,
    ui: Option<GameUI>,
    back: Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
    scene: Option<SceneGraph>,
    camera: Option<NodeId>,
    fly: Option<FlyCamera>,
    speed: f32,
    envs: Vec<(&'static str, Environment)>,
    env_index: usize,
    e_was_down: bool,
    g_was_down: bool,
    quality: RenderQuality,
    q_was_down: bool,
    renderer: Option<Renderer3d>,
    report: Vec<String>,
    /// The shadow test's bulbs, circling the cube.
    orbits: Vec<Orbit>,
    /// The directional shadow test's sun: its node, the point it circles, its angle around it,
    /// and whether it is turning (T toggles).
    sun: Option<NodeId>,
    sun_center: Vec3,
    sun_azimuth: f32,
    sun_turning: bool,
    t_was_down: bool,
    /// Half the scene's diagonal: sets the directional shadow distance.
    scene_radius: f32,
}

/// A light node moving in a horizontal circle around a centre.
struct Orbit {
    node: NodeId,
    center: Vec3,
    radius: f32,
    height: f32,
    /// Current angle (radians) and speed (radians per second).
    angle: f32,
    speed: f32,
}

impl Orbit {
    fn position(&self) -> Vec3 {
        self.center + Vec3::new(self.angle.cos() * self.radius, self.height, self.angle.sin() * self.radius)
    }
}

impl StateRender3d {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            ui: None,
            back: Rc::new(std::cell::Cell::new(false)),
            back_id: None,
            scene: None,
            camera: None,
            fly: None,
            speed: 1.0,
            envs: Vec::new(),
            env_index: 0,
            e_was_down: false,
            g_was_down: false,
            quality: {
                // RENDER_SHADOW_QUALITY=ultra|high|mid|low starts the shadow tests at that quality (Q still cycles it).
                let mut quality = RenderQuality::default();
                quality.shadows = match std::env::var("RENDER_SHADOW_QUALITY").as_deref() {
                    Ok("ultra") => nano_engine::ShadowQuality::Ultra,
                    Ok("high") => nano_engine::ShadowQuality::High,
                    Ok("low") => nano_engine::ShadowQuality::Low,
                    _ => quality.shadows,
                };
                quality
            },
            q_was_down: false,
            renderer: None,
            report: Vec::new(),
            orbits: Vec::new(),
            sun: None,
            sun_center: Vec3::ZERO,
            sun_azimuth: 0.9,
            sun_turning: true,
            t_was_down: false,
            scene_radius: 1.0,
        }
    }

    fn lit(&self) -> bool {
        self.mode != Mode::Simple
    }

    /// Whether this test uses the environment cube maps and the fly camera.
    fn has_env(&self) -> bool {
        matches!(self.mode, Mode::Environment | Mode::Mirror | Mode::Shadows | Mode::Sun | Mode::Skybox)
    }

    /// Whether Q cycles the shadow quality (the shadow tests).
    fn shadow_test(&self) -> bool {
        matches!(self.mode, Mode::Shadows | Mode::Sun)
    }

    /// The sun's transform at `azimuth`: standing `SUN_ELEVATION` above the horizon, shining at
    /// `center` (a directional light shines along its node's -Z).
    fn sun_transform(center: Vec3, distance: f32, azimuth: f32) -> Transform {
        let eye = center
            + Vec3::new(azimuth.cos() * SUN_ELEVATION.cos(), SUN_ELEVATION.sin(), azimuth.sin() * SUN_ELEVATION.cos()) * distance;
        Transform::from_matrix(nano_engine::glam::camera::rh::view::look_at_mat4(eye, center, Vec3::Y).inverse())
    }

    fn scene_path(&self) -> &'static str {
        match self.mode {
            Mode::Mirror => MIRROR_SCENE_PATH,
            _ => SCENE_PATH,
        }
    }
}

/// The bounding box of the file's meshes, in the scene's world space (`root` applied). With
/// `only`, just the meshes with that name.
fn file_bounds(nodes: &[RfMeshNode], root: Mat4, only: Option<&str>) -> Option<(Vec3, Vec3)> {
    let mut world: Vec<Mat4> = Vec::with_capacity(nodes.len());
    let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for node in nodes {
        // Parents come before their children in the file, so their world matrix is ready.
        let parent_world = match node.parent {
            Some(p) => world[p],
            None => root,
        };
        let w = parent_world * node.transform;
        world.push(w);
        if only.is_some_and(|name| name != node.name) {
            continue;
        }
        for v in &node.mesh.vertices {
            let p = w.transform_point3(Vec3::from(v.position));
            min = min.min(p);
            max = max.max(p);
        }
    }
    (min.x <= max.x).then_some((min, max))
}

impl AppState for StateRender3d {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);

        if self.has_env() {
            for name in ENV_NAMES {
                let folder = format!("{}/assets/earlytest/env/{name}", env!("CARGO_MANIFEST_DIR"));
                match Environment::load(ctx.graphics(), &folder) {
                    Ok(env) => self.envs.push((name, env)),
                    Err(error) => self.report.push(format!("Environment '{name}' could not be loaded: {error}")),
                }
            }
        }

        let path = Path::new(self.scene_path());
        match rfmesh::load(path) {
            Ok(nodes) => {
                let root_transform = Mat4::from_rotation_x(-FRAC_PI_2);
                let bounds = file_bounds(&nodes, root_transform, None);
                // The subject the lights are aimed at: the cube (its half-size sets the scale).
                let subject = file_bounds(&nodes, root_transform, Some("Cube"));
                let triangles: usize = nodes.iter().map(|n| n.mesh.triangle_count()).sum();
                let mesh_count = nodes.len();

                let mut scene = SceneGraph::new();
                let root = scene.add("Blender scene", None).expect("root");
                if let Some(node) = scene.get_mut(root) {
                    node.transform = Transform::from_matrix(root_transform);
                }
                rfmesh::instantiate(&mut scene, nodes, Some(root));

                let mut camera_line = "Camera: none (the scene has no bounds)".to_string();
                if let Some((min, max)) = bounds {
                    let center = (min + max) * 0.5;
                    let radius = ((max - min).length() * 0.5).max(0.5);
                    // RENDER_EYE_SCALE=<k> moves the camera k times as far from the centre (to compare views at two distances).
                    let scale = std::env::var("RENDER_EYE_SCALE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
                    let eye = center + Vec3::new(radius * 1.2, radius * 0.9, radius * 1.9) * scale;
                    let fly = FlyCamera::look_at(eye, center);
                    self.scene_radius = radius;
                    let camera = scene.add("Camera", None).expect("root");
                    if let Some(node) = scene.get_mut(camera) {
                        node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
                        node.add_component(CameraComponent::new(CAMERA_FOV_DEGREES, radius * 0.01, radius * 30.0));
                    }
                    scene.set_active_camera(Some(camera));
                    self.camera = Some(camera);
                    self.fly = Some(fly);
                    self.speed = radius * 0.6;
                    camera_line = format!("Camera: from ({:.1}, {:.1}, {:.1}) looking at the centre", eye.x, eye.y, eye.z);

                    if self.lit() {
                        // Aim the lights at the cube, from the camera's side. Offsets are in cube
                        // half-sizes, so the lights stay in proportion to the cube.
                        let (cube_center, half) = match subject {
                            Some((min, max)) => ((min + max) * 0.5, ((max - min) * 0.5).max_element().max(0.5)),
                            None => (center, radius * 0.2),
                        };
                        if self.mode == Mode::Sun {
                            // The directional shadow test: one sun, casting shadows, turning
                            // around the scene. No bulbs.
                            let sun = scene.add("Sun", None).expect("root");
                            self.sun_center = cube_center;
                            if let Some(node) = scene.get_mut(sun) {
                                node.transform = Self::sun_transform(cube_center, radius, self.sun_azimuth);
                                let mut light = LightComponent::directional(Vec3::new(1.0, 0.86, 0.68), 4.0);
                                light.casts_shadows = true;
                                node.add_component(light);
                            }
                            self.sun = Some(sun);
                        }
                        // The point shadow test lights the scene with the bulbs alone (no sun),
                        // so their shadows are the only ones.
                        if !matches!(self.mode, Mode::Shadows | Mode::Sun) {
                            // The sun is on the camera's side, so the cube's visible faces are lit by it.
                            let sun_eye = cube_center + Vec3::new(3.0, 5.0, 4.0) * half;
                            let sun = scene.add("Sun", None).expect("root");
                            if let Some(node) = scene.get_mut(sun) {
                                node.transform = Transform::from_matrix(
                                    nano_engine::glam::camera::rh::view::look_at_mat4(sun_eye, cube_center, Vec3::Y).inverse(),
                                );
                                node.add_component(LightComponent::directional(Vec3::new(1.0, 0.82, 0.55), 4.0));
                            }
                        }
                        // A cool blue point light above and beside the cube. In the shadow test it
                        // circles the cube, so the shadow sweeps across the floor in every direction.
                        let offset = Vec3::new(2.5, 2.4, 2.8) * half;
                        let bulb = scene.add("Bulb", None).expect("root");
                        if let Some(node) = scene.get_mut(bulb) {
                            node.transform = Transform::from_translation(cube_center + offset);
                            if self.mode != Mode::Sun {
                                node.add_component(LightComponent::point(Vec3::new(0.35, 0.6, 1.0), 40.0, half * 25.0));
                            }
                        }
                        if self.mode == Mode::Shadows {
                            let radius = Vec3::new(offset.x, 0.0, offset.z).length();
                            let angle = offset.z.atan2(offset.x);
                            self.orbits.push(Orbit { node: bulb, center: cube_center, radius, height: offset.y, angle, speed: 0.5 });

                            // A second, warm bulb: lower, closer, starting opposite and circling
                            // the other way, so the two shadows cross and overlap.
                            let warm = scene.add("Warm Bulb", None).expect("root");
                            let orbit = Orbit {
                                node: warm,
                                center: cube_center,
                                radius: radius * 0.75,
                                height: offset.y * 0.6,
                                angle: angle + std::f32::consts::PI,
                                speed: -0.35,
                            };
                            if let Some(node) = scene.get_mut(warm) {
                                node.transform = Transform::from_translation(orbit.position());
                                node.add_component(LightComponent::point(Vec3::new(1.0, 0.55, 0.25), 30.0, half * 25.0));
                            }
                            self.orbits.push(orbit);
                        }
                    }
                }
                scene.update(0.0);

                let lights = scene
                    .nodes_in_order()
                    .iter()
                    .filter_map(|&id| scene.get(id))
                    .flat_map(|n| n.components().iter())
                    .filter(|c| c.as_light().is_some())
                    .count();
                let mode = match self.mode {
                    Mode::Simple => "Mode: unlit (no lights): colour texture only, one pass".to_string(),
                    Mode::Pbr => format!("Mode: PBR: ambient pass + {lights} light pass(es), additive blending"),
                    Mode::Environment => format!(
                        "Mode: PBR + environment cube map, ambient pass lit by it, {lights} light pass(es)"
                    ),
                    Mode::Mirror => format!(
                        "Mode: mirror cube (metallic 1, roughness 0) + environment cube map, {lights} light pass(es)"
                    ),
                    Mode::Shadows => format!(
                        "Mode: PBR, two point lights circling the cube, each with a soft cube shadow, no ambient light, {lights} light pass(es)"
                    ),
                    Mode::Skybox => format!(
                        "Mode: PBR lit by the environment, with the same environment drawn as the sky, {lights} light pass(es)"
                    ),
                    Mode::Sun => format!(
                        "Mode: PBR, a turning sun with a scrolling EVSM shadow (follows the camera), no ambient light, {lights} light pass(es)"
                    ),
                };
                self.report.insert(0, format!("Scene: {mesh_count} meshes, {triangles} triangles"));
                self.report.insert(1, mode);
                self.report.insert(2, camera_line);
                if self.has_env() {
                    self.report.push("Controls: WASD to move relative to the camera, hold the right mouse button and move to look, E to change environment".to_string());
                }
                println!("[render test] {}", self.report.join(" | "));
                self.scene = Some(scene);
            }
            Err(error) => self.report.push(format!("Could not load {}: {error}", path.display())),
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        if self.shadow_test() {
            // Q cycles the shadow quality, once per press.
            let q_down = input.key_down(KeyCode::KeyQ);
            if q_down && !self.q_was_down {
                self.quality.shadows = self.quality.shadows.next();
            }
            self.q_was_down = q_down;
        }
        if let (Some(sun), Some(scene)) = (self.sun, &mut self.scene) {
            // T pauses and restarts the sun.
            let t_down = input.key_down(KeyCode::KeyT);
            if t_down && !self.t_was_down {
                self.sun_turning = !self.sun_turning;
            }
            self.t_was_down = t_down;
            if self.sun_turning {
                self.sun_azimuth = (self.sun_azimuth + SUN_TURN_SPEED * input.delta_time()) % std::f32::consts::TAU;
                if let Some(node) = scene.get_mut(sun) {
                    node.transform = Self::sun_transform(self.sun_center, self.scene_radius, self.sun_azimuth);
                }
            }
        }
        // G switches between the forward and the deferred renderer, once per press.
        let g_down = input.key_down(KeyCode::KeyG);
        if g_down && !self.g_was_down {
            if let Some(renderer) = &mut self.renderer {
                renderer.set_deferred(!renderer.deferred());
            }
        }
        self.g_was_down = g_down;
        if self.has_env() {
            // E cycles the environment, once per press.
            let e_down = input.key_down(KeyCode::KeyE);
            if e_down && !self.e_was_down && !self.envs.is_empty() {
                self.env_index = (self.env_index + 1) % self.envs.len();
            }
            self.e_was_down = e_down;
            if let (Some(fly), Some(camera), Some(scene)) = (&mut self.fly, self.camera, &mut self.scene) {
                fly.update(input, input.delta_time(), self.speed);
                if let Some(node) = scene.get_mut(camera) {
                    node.transform = Transform { translation: fly.position, rotation: fly.rotation(), scale: Vec3::ONE };
                }
            }
        }
        if let Some(scene) = &mut self.scene {
            for orbit in &mut self.orbits {
                // RENDER_FIXED_DT=<seconds> makes the orbits step by a fixed time each frame (so two runs can be compared).
                let dt = std::env::var("RENDER_FIXED_DT").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(input.delta_time());
                orbit.angle = (orbit.angle + orbit.speed * dt) % std::f32::consts::TAU;
                let position = orbit.position();
                if let Some(node) = scene.get_mut(orbit.node) {
                    node.transform.translation = position;
                }
            }
        }
        if let Some(scene) = &mut self.scene {
            scene.update(input.delta_time());
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, frame: &PreFrame) {
        if self.scene.is_none() {
            return;
        }
        if self.renderer.is_none() {
            match Renderer3d::new(frame) {
                Ok(mut renderer) => {
                    // RENDER_DEFERRED=1 starts in the deferred renderer (G still switches).
                    if std::env::var("RENDER_DEFERRED").is_ok_and(|v| v != "0") {
                        renderer.set_deferred(true);
                    }
                    self.renderer = Some(renderer)
                }
                Err(error) => {
                    self.report.push(format!("Renderer could not be created: {error}"));
                    return;
                }
            }
        }
        let (Some(scene), Some(renderer)) = (&self.scene, &mut self.renderer) else { return };
        renderer.set_quality(self.quality);
        // Point-light shadow maps for this frame, before the frame's own passes.
        match renderer.begin_shadows(frame) {
            Ok(mut shadows) => {
                scene.render_shadows(&mut shadows);
                shadows.finish();
            }
            Err(error) => eprintln!("[render test] shadow maps could not be drawn: {error}"),
        }
        // The deferred renderer's G-buffer, when it is on (the draw pass lights from it).
        let aspect = frame.size().0 as f32 / frame.size().1.max(1) as f32;
        if let Err(error) = renderer.render_gbuffer(frame, scene, aspect) {
            eprintln!("[render test] the G-buffer could not be drawn: {error}");
        }
        if self.mode == Mode::Sun {
            // The sun's cascades hold everything the camera sees up to the shadow distance, so
            // nothing on screen loses its shadow. Moving or turning the camera scrolls them.
            let Some(fly) = self.fly else { return };
            let (width, height) = frame.size();
            let view = ShadowView {
                position: fly.position,
                forward: fly.rotation() * Vec3::NEG_Z,
                fov_y: CAMERA_FOV_DEGREES.to_radians(),
                aspect: width as f32 / height.max(1) as f32,
                distance: self.scene_radius * SHADOW_DISTANCE_RADII,
            };
            if let Err(error) = renderer.update_directional_shadows(frame, scene, &view, false) {
                eprintln!("[render test] directional shadow map could not be drawn: {error}");
            }
        }
    }

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));

        // Draw the scene over the background (the 2D batch above is finished first).
        let mut drew = false;
        let shadow_test = self.shadow_test();
        if let (Some(scene), Some(renderer)) = (&mut self.scene, &mut self.renderer) {
            let aspect = sd.width() / sd.height();
            let mut frame = renderer.begin(sd);
            if shadow_test {
                // Direct light only, so the shadow is fully dark.
                frame.set_ambient(0.0);
            }
            if let Some((_, env)) = self.envs.get(self.env_index) {
                if let Err(error) = frame.use_environment(env) {
                    eprintln!("[render test] environment could not be used: {error}");
                }
            }
            if !scene.render(&mut frame, aspect) {
                eprintln!("[render test] the scene has no camera");
            }
            if self.mode == Mode::Skybox {
                if let Err(error) = frame.draw_sky() {
                    eprintln!("[render test] the sky could not be drawn: {error}");
                }
            }
            drew = true;
        }
        if drew {
            // Starting 3D flushed the 2D batch and ended the 2D frame: begin again for the text.
            sd.begin();
        }

        if let Some(font) = theme.font(FontRole::Title) {
            let title = match self.mode {
                Mode::Simple => "3D Render Test (Simple)",
                Mode::Pbr => "3D Render Test (PBR)",
                Mode::Environment => "Environment Mapping",
                Mode::Mirror => "Mirror Environment Test",
                Mode::Shadows => "Point Light Shadows",
                Mode::Sun => "Directional Light Shadows (VSM)",
                Mode::Skybox => "Skybox",
            };
            sd.draw_text(font, title, 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let mut y = 80.0;
            for (i, line) in self.report.iter().enumerate() {
                // The Environment test's camera line follows the fly camera, live.
                let live;
                let text = match (self.has_env(), self.fly) {
                    (true, Some(fly)) if i == 2 => {
                        let f = fly.rotation() * Vec3::NEG_Z;
                        live = format!(
                            "Camera: at ({:.1}, {:.1}, {:.1}), looking toward ({:.2}, {:.2}, {:.2})",
                            fly.position.x, fly.position.y, fly.position.z, f.x, f.y, f.z
                        );
                        live.as_str()
                    }
                    _ => line.as_str(),
                };
                let color = if line.starts_with("Could not") || line.starts_with("Renderer") || line.starts_with("Environment could") {
                    ThemeColor::AccentHover
                } else {
                    ThemeColor::Text
                };
                sd.draw_text(font, text, 40.0, y, theme.color(color));
                y += 26.0;
            }
        }
        if self.has_env() {
            if let (Some(font), Some((name, _))) = (theme.font(FontRole::Body), self.envs.get(self.env_index)) {
                let line = format!("Environment: {name} ({} of {})", self.env_index + 1, self.envs.len());
                sd.draw_text(font, &line, 40.0, 668.0, theme.color(ThemeColor::TextDim));
            }
        }
        if let (Some(font), Some(renderer)) = (theme.font(FontRole::Body), self.renderer.as_ref()) {
            let line = if renderer.deferred() { "Renderer: deferred (G for forward)" } else { "Renderer: forward (G for deferred)" };
            sd.draw_text(font, line, 40.0, 648.0, theme.color(ThemeColor::TextDim));
        }
        if self.mode == Mode::Shadows {
            if let Some(font) = theme.font(FontRole::Body) {
                let line = format!(
                    "Shadows: {} ({} px per face, {} PCF samples). Q to change quality.",
                    self.quality.shadows.name(),
                    self.quality.shadows.resolution(),
                    self.quality.shadows.pcf_samples()
                );
                sd.draw_text(font, &line, 40.0, 646.0, theme.color(ThemeColor::Text));
            }
        }
        if self.mode == Mode::Sun {
            if let Some(font) = theme.font(FontRole::Body) {
                let status = self.renderer.as_ref().map(|r| r.directional_shadow_status()).unwrap_or(&[]);
                let (settings, update) = match status {
                    [near, mid, far, ..] => (
                        format!(
                            "Sun shadow (raw depth, 3 cascades): {} ({} px, {}-tap PCF, windows {:.1} / {:.1} / {:.1} units). Q to change quality, T to {} the sun.",
                            self.quality.shadows.name(),
                            near.resolution,
                            near.filter_taps,
                            near.extent,
                            mid.extent,
                            far.extent,
                            if self.sun_turning { "pause" } else { "turn" }
                        ),
                        {
                            let describe = |s: &nano_engine::DirShadowStatus| match s.update {
                                DirShadowUpdate::Full => format!("full redraw ({} texels)", s.texels_rendered),
                                DirShadowUpdate::Scrolled => format!("scrolled, {} new texels", s.texels_rendered),
                                DirShadowUpdate::Cached => "cached".to_string(),
                            };
                            format!("Shadow maps this frame: near {}, middle {}, far {}", describe(near), describe(mid), describe(far))
                        },
                    ),
                    _ => ("Sun shadow: no map yet".to_string(), String::new()),
                };
                sd.draw_text(font, &settings, 40.0, 624.0, theme.color(ThemeColor::Text));
                sd.draw_text(font, &update, 40.0, 646.0, theme.color(ThemeColor::Text));
            }
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
