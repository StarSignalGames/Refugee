//! NanoEngine - core engine crate.
//!
//! Owns the window, the Vulkan renderer and the main loop.
//! Games implement [`App`] and hand it to [`run`].

mod app;
mod audio;
mod console;
mod font;
mod gamepad;
mod input;
pub mod properties;
mod renderer;
pub mod debug;
pub mod post;
pub mod profile;
pub mod render3d;
pub mod scene;
mod screenshot;
pub mod scripting;
mod state;
mod transform;
mod ui;
mod video;
mod version;

use std::rc::Rc;
use std::time::{Duration, Instant};

use renderer::Renderer;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Fullscreen, Window, WindowId};

pub use app::{App, AppConfig, WindowMode};
pub use renderer::PreFrame;
pub use properties::{Property, PropertyDesc, PropertyKind, PropertyValue};
pub use post::{JitterPattern, Ssr, SsrDebug, Taa, Bloom, Clouds, DepthOfField, GlobalIllumination, MotionBlur, PostBase, PostContext, PostImage, PostPush, PostProcess, PostStack, PostSetup, RayTracing, RayTracingQuality, RtCamera, SceneInputs, Volumetrics, FogNoise, FogVolume, MAX_FOG_VOLUMES};
pub use audio::{GameAudio, Music, PlaybackState, Sound, Voice};
pub use font::Font;
pub use screenshot::Screenshot;
pub use scripting::{HostFunction, RubyBridge, register_host_function, take_log as take_script_log};
pub use video::GameVideo;
pub use input::{Input, KeyCode, MouseButton};
pub use gamepad::Gamepad;
pub use debug::{DebugTools, RendererChoice};
pub use state::{AppState, StateContext, StateStack};
pub use transform::Camera;
pub use ui::{
    AppTheme, DefaultTheme, FontRole, IButton, IChoice, IDropdown, IHBox, IStepper, IToggle, ISlider, IVBox, IWindow, ThemeColor, ThemeMetrics, WidgetState,
    draw_outline,
    ControlBase, ControlId, GameUI, PropertyChanged, property_editor, IControl, IImage, IPanel, IMenuBar, IVerticalMenu, ImageFit, MENU_BAR_HEIGHT, MENU_CATEGORY_WIDTH, MenuBarState, MouseEvent, TDRotation,
};

/// Math types used by the transform API (`SmartDraw::set_transform`, ...).
pub use glam;
pub use serde_json;
pub use renderer::{Color, DrawStats, Graphics, Rect, SmartDraw, Tex2D, TexCube};
pub use render3d::{Sky, SkySettings, Sun, Moon, CloudLayer, CullStats, ShadowCullStats, DirShadowStatus, DirShadowUpdate, Environment, Frame3d, ShadowView, shadow_window_for_view, Renderer3d, RenderQuality, ShadowPass, ShadowQuality};
pub use scene::{
    CameraComponent, Component, DefaultMap, DefaultTextures, DrawList, GraphNode, LightComponent, LightKind,
    Mesh, NodeId, Pass, PbrMaterial, RenderSink, SceneGraph, StaticMeshComponent, Submesh, Transform, Vertex,
};
pub use version::Version;

/// Counts frames and prints the average FPS to the console every [`FpsCounter::INTERVAL`].
struct FpsCounter {
    frames: u32,
    since: Instant,
}

impl FpsCounter {
    const INTERVAL: Duration = Duration::from_secs(2);

    fn new() -> Self {
        Self { frames: 0, since: Instant::now() }
    }

    /// Counts a frame. Returns `(fps, ms_per_frame)` once per interval, for printing.
    fn tick(&mut self) -> Option<(f64, f64)> {
        self.frames += 1;
        let elapsed = self.since.elapsed();
        if elapsed < Self::INTERVAL {
            return None;
        }
        let secs = elapsed.as_secs_f64();
        let result = (self.frames as f64 / secs, secs * 1000.0 / self.frames as f64);
        self.frames = 0;
        self.since = Instant::now();
        Some(result)
    }
}

/// Drives an [`App`] from winit's event loop.
struct Runner<A: App> {
    config: AppConfig,
    app: A,
    fps: FpsCounter,
    input: Input,
    gamepads: gamepad::Gamepads,
    last_frame: Instant,
    audio: Option<GameAudio>,
    theme: Option<Rc<dyn AppTheme>>,
    // Field order matters: SmartDraw -> renderer (and its Vulkan surface) -> window.
    sd: Option<SmartDraw>,
    /// Draws the UI on the finished picture (the overlay), in the screen's format.
    overlay_sd: Option<SmartDraw>,
    renderer: Option<Renderer>,
    window: Option<Window>,
}

impl<A: App> Runner<A> {
    fn shutdown(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            self.app.shutdown(); // app releases GPU resources before the device goes away
        }
        self.theme = None; // the theme's fonts are GPU textures: before the renderer
        self.audio = None; // after the app has dropped its sounds and music
        self.sd = None;
        self.overlay_sd = None;
        self.renderer = None;
        self.window = None;
        event_loop.exit();
    }
}

impl<A: App> ApplicationHandler for Runner<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let fullscreen = match self.config.window_mode {
            WindowMode::Windowed => None,
            WindowMode::Fullscreen => Some(Fullscreen::Borderless(None)),
        };
        let attrs = Window::default_attributes()
            .with_title(self.config.title.clone())
            .with_inner_size(PhysicalSize::new(self.config.width, self.config.height))
            .with_fullscreen(fullscreen);
        let window = event_loop.create_window(attrs).expect("failed to create window");
        let size = window.inner_size();
        self.input.set_window_size(size.width, size.height);
        println!(
            "[engine] window created: {}x{} ({:?})",
            size.width, size.height, self.config.window_mode
        );

        let setup = Renderer::new(&window, self.config.vsync).and_then(|r| {
            let gfx = r.graphics();
            let sd = SmartDraw::new(&gfx, r.scene_format())?;
            let overlay = SmartDraw::new(&gfx, r.color_format())?;
            Ok((r, sd, overlay, gfx))
        });
        let gfx = match setup {
            Ok((renderer, sd, overlay, gfx)) => {
                self.renderer = Some(renderer);
                self.sd = Some(sd);
                self.overlay_sd = Some(overlay);
                gfx
            }
            Err(e) => {
                eprintln!("[engine] failed to initialise Vulkan: {e}");
                event_loop.exit();
                return;
            }
        };
        // Sound is optional: without an audio device the game runs silently.
        let audio = GameAudio::new().unwrap_or_else(|e| {
            eprintln!("[engine] audio disabled: {e}");
            GameAudio::disabled()
        });
        self.audio = Some(audio.clone());
        let theme = self.app.create_theme(&gfx);
        self.theme = Some(theme.clone());
        self.window = Some(window);
        self.app.start(&gfx, &audio, &theme);
        drop((gfx, audio, theme));
        self.fps = FpsCounter::new(); // don't count startup time
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                println!("[engine] close requested, shutting down");
                self.shutdown(event_loop);
            }
            WindowEvent::Resized(size) => {
                self.input.set_window_size(size.width, size.height);
                if let Some(r) = &mut self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.input.set_mouse_position(position.x as f32, position.y as f32);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let winit::keyboard::PhysicalKey::Code(code) = event.physical_key {
                    self.input.set_key(code, event.state == ElementState::Pressed);
                }
            }
            WindowEvent::CursorEntered { .. } => self.input.set_mouse_inside(true),
            WindowEvent::CursorLeft { .. } => self.input.set_mouse_inside(false),
            WindowEvent::MouseInput { state, button, .. } => {
                let button = match button {
                    winit::event::MouseButton::Left => Some(MouseButton::Left),
                    winit::event::MouseButton::Right => Some(MouseButton::Right),
                    winit::event::MouseButton::Middle => Some(MouseButton::Middle),
                    _ => None,
                };
                if let Some(button) = button {
                    self.input.set_button(button, state == ElementState::Pressed);
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.input.add_scroll(match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                });
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                profile::frame_begin();
                self.input.begin_frame(now.duration_since(self.last_frame).as_secs_f32());
                self.last_frame = now;
                self.input.set_gamepad(self.gamepads.poll());
                {
                    let _p = profile::scope("update");
                    self.app.update(&self.input);
                }
                self.input.end_frame();
                if let Some(audio) = &self.audio {
                    audio.update(); // keep streamed music fed
                }
                if self.app.wants_exit() {
                    println!("[engine] app requested exit");
                    self.shutdown(event_loop);
                    return;
                }
                let Some(r) = &mut self.renderer else { return };
                if self.app.wants_screenshot() {
                    r.request_capture();
                }
                {
                    let _p = profile::scope("post settings");
                    self.app.post_process(r.post_stack());
                }
                let (app, sd, overlay) = (&mut self.app, &mut self.sd, &mut self.overlay_sd);
                let result = r.render(self.config.clear_color, |stage| match stage {
                    renderer::FrameStage::Pre(pre) => app.pre_draw(pre),
                    renderer::FrameStage::Draw(frame) => {
                        if let Some(sd) = sd.as_mut() {
                            sd.bind_frame(frame.cmd, frame.extent, frame.frame_index);
                            app.draw(sd);
                            sd.finish_frame();
                        }
                    }
                    renderer::FrameStage::Overlay(frame) => {
                        if let Some(sd) = overlay.as_mut() {
                            sd.bind_frame(frame.cmd, frame.extent, frame.frame_index);
                            app.draw_overlay(sd);
                            sd.finish_frame();
                        }
                    }
                });
                profile::frame_end();
                match result {
                    Ok(true) => {
                        if let Some(shot) = r.take_capture() {
                            self.app.on_screenshot(&shot);
                        }
                        if let Some((fps, ms)) = self.fps.tick() {
                            let stats = self.sd.as_ref().map(SmartDraw::stats).unwrap_or_default();
                            println!(
                                "[engine] FPS: {fps:.1} ({ms:.2} ms/frame) | SmartDraw: {} quads, {} draw calls",
                                stats.quads, stats.draw_calls
                            );
                            // In a window, the frame rate shows in the title bar too.
                            if self.config.window_mode == WindowMode::Windowed
                                && let Some(window) = &self.window
                            {
                                window.set_title(&format!("{} | {fps:.0} FPS ({ms:.1} ms)", self.config.title));
                            }
                        }
                    }
                    Ok(false) => {}
                    Err(e) => {
                        eprintln!("[engine] render error: {e}");
                        self.shutdown(event_loop);
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

/// Opens the window and runs the main loop until the window is closed.
pub fn run<A: App>(app: A) {
    let config = app.config();
    console::ensure_visible(&format!("{} - console", config.title));
    profile::init_from_env();
    println!("[engine] NanoEngine v{}", env!("CARGO_PKG_VERSION"));
    println!("[engine] starting \"{}\"", config.title);

    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut runner = Runner {
        config,
        app,
        fps: FpsCounter::new(),
        input: Input::default(),
        gamepads: gamepad::Gamepads::new(),
        last_frame: Instant::now(),
        audio: None,
        theme: None,
        sd: None,
        overlay_sd: None,
        renderer: None,
        window: None,
    };
    event_loop.run_app(&mut runner).expect("event loop error");
}
