//! Ruby Pong: a whole game written in Ruby. The Rust side only starts it: it loads the Ruby files,
//! creates a `RubyPong` and two players (`PlayerHuman`, `PlayerAI`, both `PlayerBase`), registers
//! the players, then calls `update(dt)` and `render` each frame.
//!
//! Ruby draws by calling two Rust functions, `draw_rect` and `draw_text`. They queue drawing
//! commands, which this state runs on the real screen after Ruby's `render` returns. Ruby reads the
//! keyboard through `key_down`.
//!
//! The Ruby files are in `ruby/pong/`: `player_base.rb`, `player_human.rb`, `player_ai.rb`, `ruby_pong.rb`.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use refugee_engine::serde_json::{Value, json};
use refugee_engine::{
    AppState, Color, ControlId, FontRole, GameUI, Input, KeyCode, PreFrame, Rect, RubyBridge, SmartDraw, StateContext, ThemeColor,
    register_host_function, take_script_log,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};
use crate::ruby_test::{prepare_ruby_path, ruby_root};

/// The Ruby files, in the order they are loaded (the base class first).
const FILES: [&str; 4] = ["player_base.rb", "player_human.rb", "player_ai.rb", "ruby_pong.rb"];

/// One drawing command queued by Ruby.
enum Draw {
    Rect(Rect, Color),
    Text { text: String, rect: Rect, title: bool, color: Color },
}

/// Temporary timings: time spent inside Ruby per frame, and drawing calls made from Ruby.
#[derive(Default)]
struct Timing {
    update_ms: f64,
    render_ms: f64,
    draws: usize,
    frames: u32,
}
static TIMING: Mutex<Timing> = Mutex::new(Timing { update_ms: 0.0, render_ms: 0.0, draws: 0, frames: 0 });

/// What Ruby asked to draw this frame.
static DRAWS: Mutex<Vec<Draw>> = Mutex::new(Vec::new());
/// The keys held down, by the names Ruby uses.
static KEYS: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);

fn number(args: &[Value], at: usize) -> Result<f32, String> {
    args.get(at).and_then(Value::as_f64).map(|n| n as f32).ok_or_else(|| format!("argument {at} should be a number"))
}

fn rgb(args: &[Value], at: usize) -> Result<Color, String> {
    Ok(Color::new(number(args, at)?, number(args, at + 1)?, number(args, at + 2)?, 1.0))
}

/// The functions Ruby calls: `draw_rect`, `draw_text` and `key_down`.
fn register_functions() {
    register_host_function("draw_rect", |args| {
        let rect = Rect::new(number(args, 0)?, number(args, 1)?, number(args, 2)?, number(args, 3)?);
        DRAWS.lock().unwrap_or_else(|e| e.into_inner()).push(Draw::Rect(rect, rgb(args, 4)?));
        Ok(Value::Null)
    });
    register_host_function("draw_text", |args| {
        let text = args.first().and_then(Value::as_str).ok_or("draw_text wants text first")?.to_string();
        let rect = Rect::new(number(args, 1)?, number(args, 2)?, number(args, 3)?, number(args, 4)?);
        let title = args.get(5).and_then(Value::as_str) == Some("title");
        DRAWS.lock().unwrap_or_else(|e| e.into_inner()).push(Draw::Text { text, rect, title, color: rgb(args, 6)? });
        Ok(Value::Null)
    });
    register_host_function("key_down", |args| {
        let name = args.first().and_then(Value::as_str).unwrap_or("");
        let keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
        Ok(json!(keys.as_ref().is_some_and(|set| set.contains(name))))
    });
}

/// Copies the keys Ruby cares about from the engine's input.
fn publish_keys(input: &Input) {
    let mut set = HashSet::new();
    for (name, key) in [("w", KeyCode::KeyW), ("s", KeyCode::KeyS), ("up", KeyCode::ArrowUp), ("down", KeyCode::ArrowDown)] {
        if input.key_down(key) {
            set.insert(name);
        }
    }
    *KEYS.lock().unwrap_or_else(|e| e.into_inner()) = Some(set);
}

pub struct StateRubyPong {
    ui: Option<GameUI>,
    back: std::rc::Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
    bridge: Option<&'static RubyBridge>,
    /// The `RubyPong` object (a Ruby handle).
    game: Option<Value>,
    /// Why the game is not running, if it is not.
    error: Option<String>,
}

impl StateRubyPong {
    pub fn new() -> Self {
        Self { ui: None, back: std::rc::Rc::new(std::cell::Cell::new(false)), back_id: None, bridge: None, game: None, error: None }
    }

    /// Loads the Ruby files, creates the game and the two players, and registers them.
    fn start_game(&mut self) -> Result<(), String> {
        let t0 = Instant::now();
        let root = ruby_root();
        prepare_ruby_path(&root).ok_or("Ruby's DLL was not found: ship the runtime, install Ruby, or set RUBY_BIN.")?;
        let bridge = RubyBridge::start(root.join("refugee_ruby.dll"))?;
        eprintln!("[timing] start Ruby: {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
        self.bridge = Some(bridge);
        register_functions();
        let t1 = Instant::now();
        for file in FILES {
            let path: PathBuf = root.join("pong").join(file);
            let source = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            bridge.eval(&source).map_err(|e| format!("{file}: {e}"))?;
        }
        eprintln!("[timing] load 4 Ruby files: {:.1} ms", t1.elapsed().as_secs_f64() * 1000.0);
        let t2 = Instant::now();
        let game = bridge.eval_value(&format!("RubyPong.new({}.0, {}.0)", DESIGN.0 as i32, DESIGN.1 as i32))?;
        let human = bridge.eval_value("PlayerHuman.new")?;
        let ai = bridge.eval_value("PlayerAI.new")?;
        bridge.call_handle(&game, "register", &[human])?;
        bridge.call_handle(&game, "register", &[ai])?;
        eprintln!("[timing] create game and players: {:.1} ms", t2.elapsed().as_secs_f64() * 1000.0);
        eprintln!("[timing] total start: {:.1} ms", t0.elapsed().as_secs_f64() * 1000.0);
        self.game = Some(game);
        Ok(())
    }
}

impl AppState for StateRubyPong {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);
        if let Err(error) = self.start_game() {
            let log = take_script_log().join(" ");
            self.error = Some(format!("{error} {log}"));
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        publish_keys(input);
        if let (Some(bridge), Some(game), None) = (self.bridge, &self.game, &self.error) {
            // A long frame (a window drag, say) would let the ball jump through a paddle.
            let dt = input.delta_time().min(0.05);
            let t = Instant::now();
            if let Err(error) = bridge.call_handle(game, "update", &[json!(dt)]) {
                self.error = Some(format!("RubyPong.update: {error}"));
            }
            let mut timing = TIMING.lock().unwrap_or_else(|e| e.into_inner());
            timing.update_ms += t.elapsed().as_secs_f64() * 1000.0;
            timing.frames += 1;
            if timing.frames % 120 == 0 {
                eprintln!(
                    "[timing] per frame over 120: update {:.3} ms, render {:.3} ms, draw calls {:.1}",
                    timing.update_ms / 120.0,
                    timing.render_ms / 120.0,
                    timing.draws as f64 / 120.0
                );
                *timing = Timing { frames: 120, ..Timing::default() };
                timing.frames = 0;
            }
        }
        for line in take_script_log() {
            println!("[ruby] {line}");
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, _frame: &PreFrame) {}

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));
        DRAWS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let t = Instant::now();
        if let (Some(bridge), Some(game), None) = (self.bridge, &self.game, &self.error) {
            if let Err(error) = bridge.call_handle(game, "render", &[]) {
                self.error = Some(format!("RubyPong.render: {error}"));
            }
        }
        // Runs what Ruby queued, in order.
        let queued: Vec<Draw> = std::mem::take(&mut *DRAWS.lock().unwrap_or_else(|e| e.into_inner()));
        {
            let mut timing = TIMING.lock().unwrap_or_else(|e| e.into_inner());
            timing.render_ms += t.elapsed().as_secs_f64() * 1000.0;
            timing.draws += queued.len();
        }
        for draw in queued {
            match draw {
                Draw::Rect(rect, color) => sd.draw_rect(rect, color),
                Draw::Text { text, rect, title, color } => {
                    let role = if title { FontRole::Title } else { FontRole::Body };
                    if let Some(font) = theme.font(role) {
                        sd.draw_text_centered(font, &text, rect, color);
                    }
                }
            }
        }
        if let (Some(error), Some(font)) = (&self.error, theme.font(FontRole::Body)) {
            sd.draw_text(font, &format!("Ruby Pong stopped: {error}"), 40.0, 120.0, theme.color(ThemeColor::AccentHover));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
