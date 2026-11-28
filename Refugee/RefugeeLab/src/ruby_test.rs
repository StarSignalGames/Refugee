//! Ruby scripting test: runs the Ruby scripts in the `ruby/scripts` folder (in name order) through
//! the Ruby bridge DLL, shows what they print, and keeps calling `on_update` each frame.
//!
//! The Ruby folder is `ruby/` beside the game's exe when it has been shipped. When the lab runs
//! from the source tree, it is `assets/ruby`. A Ruby folder holds:
//! - `refugee_ruby.dll`: the bridge;
//! - `scripts/*.rb`: the scripts;
//! - `runtime/bin/x64-ucrt-ruby400.dll` and `runtime/lib/...`: Ruby itself, shipped with the game
//!   so players need no Ruby install. On a development machine the RubyInstaller folder is used
//!   instead (or the folder named by `RUBY_BIN`).

use std::path::{Path, PathBuf};
use std::rc::Rc;

use refugee_engine::{
    AppState, ControlId, FontRole, GameUI, Input, PreFrame, Rect, RubyBridge, SmartDraw, StateContext, ThemeColor,
    take_script_log,
};

use crate::common::{DESIGN, back_button, new_ui, place_back};

/// The Ruby folder in the source tree, used when the lab runs from the repository.
const SOURCE_RUBY_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/ruby");
/// Where RubyInstaller puts Ruby, on a development machine without a shipped runtime.
const INSTALLED_RUBY_BIN: &str = "C:\\Ruby40-x64\\bin";
/// Ruby's DLL for this build: x64, UCRT, Ruby 4.0.
const RUBY_DLL: &str = "x64-ucrt-ruby400.dll";
/// Lines kept on screen. Older ones scroll away.
const MAX_LINES: usize = 26;

/// The Ruby folder for this run: beside the exe if it has been shipped, else the source tree's.
pub fn ruby_root() -> PathBuf {
    let beside_exe = std::env::current_exe().ok().and_then(|exe| exe.parent().map(|dir| dir.join("ruby")));
    match beside_exe {
        Some(dir) if dir.join("refugee_ruby.dll").exists() => dir,
        _ => PathBuf::from(SOURCE_RUBY_DIR),
    }
}

/// Puts the folder holding Ruby's DLL first on the PATH for this process, so the bridge can load
/// it. Tried in order: `RUBY_BIN`, the shipped runtime, then RubyInstaller's default. Returns the
/// folder used, or `None` if Ruby's DLL is not in any of them.
pub fn prepare_ruby_path(root: &Path) -> Option<String> {
    let shipped = root.join("runtime").join("bin").to_string_lossy().into_owned();
    let candidates = [std::env::var("RUBY_BIN").unwrap_or_default(), shipped, INSTALLED_RUBY_BIN.to_string()];
    let bin = candidates.into_iter().find(|dir| !dir.is_empty() && Path::new(dir).join(RUBY_DLL).exists())?;
    let path = std::env::var("PATH").unwrap_or_default();
    if !path.split(';').any(|p| p.eq_ignore_ascii_case(&bin)) {
        // SAFETY: called from the UI thread before the lab starts any other thread.
        unsafe { std::env::set_var("PATH", format!("{bin};{path}")) };
    }
    Some(bin)
}

pub struct StateRubyTest {
    ui: Option<GameUI>,
    back: Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
    bridge: Option<&'static RubyBridge>,
    /// Lines to show: script headers, what scripts printed, and any errors.
    lines: Vec<(String, bool)>,
    /// Errors from `on_update` are shown once, not every frame.
    update_failed: bool,
    scripts: Vec<PathBuf>,
}

impl StateRubyTest {
    pub fn new() -> Self {
        Self {
            ui: None,
            back: Rc::new(std::cell::Cell::new(false)),
            back_id: None,
            bridge: None,
            lines: Vec::new(),
            update_failed: false,
            scripts: Vec::new(),
        }
    }

    fn push(&mut self, text: impl Into<String>, is_error: bool) {
        self.lines.push((text.into(), is_error));
        if self.lines.len() > MAX_LINES * 4 {
            self.lines.drain(..self.lines.len() - MAX_LINES * 4);
        }
    }

    /// Moves what scripts printed since the last call into the on-screen lines.
    fn collect_output(&mut self) {
        for line in take_script_log() {
            self.push(format!("  {line}"), false);
        }
    }

    fn run_script(&mut self, path: &Path) {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        self.push(format!("== {name} =="), false);
        let source = match std::fs::read_to_string(path) {
            Ok(source) => source,
            Err(error) => {
                self.push(format!("  could not read {name}: {error}"), true);
                return;
            }
        };
        let result = match &self.bridge {
            Some(bridge) => bridge.eval(&source),
            None => Err("Ruby is not running".to_string()),
        };
        self.collect_output();
        if let Err(message) = result {
            self.push(format!("  error: {message}"), true);
        }
    }
}

impl AppState for StateRubyTest {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);

        let root = ruby_root();
        let mut scripts: Vec<PathBuf> = std::fs::read_dir(root.join("scripts"))
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().is_some_and(|x| x == "rb"))
                    .collect()
            })
            .unwrap_or_default();
        scripts.sort();
        self.scripts = scripts;

        if prepare_ruby_path(&root).is_none() {
            self.push("Ruby's DLL was not found: ship the runtime, install Ruby, or set RUBY_BIN.", true);
        }
        match RubyBridge::start(root.join("refugee_ruby.dll")) {
            Ok(bridge) => {
                self.bridge = Some(bridge);
                // The bridge logs its own banner ("Ruby 4.0.x ready"): show it with the rest.
                self.collect_output();
            }
            Err(error) => self.push(format!("Ruby could not start: {error}"), true),
        }

        for script in self.scripts.clone() {
            self.run_script(&script);
        }
        if self.bridge.is_some() {
            self.push("Each frame the engine calls on_update(dt), defined by 03_update.rb.", false);
        }
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
        }
        if let Some(bridge) = &self.bridge {
            if !self.update_failed {
                let dt = input.delta_time();
                // Only calls on_update if a script defined it.
                let result = bridge.eval(&format!("on_update({dt}) if defined?(on_update)"));
                if let Err(message) = result {
                    self.update_failed = true;
                    self.collect_output();
                    self.push(format!("  on_update error: {message}"), true);
                }
            }
            self.collect_output();
        }
        if self.back.get() {
            ctx.pop();
        }
    }

    fn on_pre_render(&mut self, _ctx: &mut StateContext, _frame: &PreFrame) {}

    fn on_render(&mut self, ctx: &mut StateContext, sd: &mut SmartDraw) {
        let theme = ctx.theme();
        sd.draw_rect(Rect::new(0.0, 0.0, DESIGN.0, DESIGN.1), theme.color(ThemeColor::Background));
        if let Some(font) = theme.font(FontRole::Title) {
            sd.draw_text(font, "Ruby Scripts", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            let start = self.lines.len().saturating_sub(MAX_LINES);
            let mut y = 80.0;
            for (text, is_error) in &self.lines[start..] {
                let color = if *is_error { ThemeColor::AccentHover } else { ThemeColor::Text };
                sd.draw_text(font, text, 40.0, y, theme.color(color));
                y += 22.0;
            }
            let scripts = format!("Scripts: {} (run in name order when this test opens)", self.scripts.len());
            sd.draw_text(font, &scripts, 40.0, 668.0, theme.color(ThemeColor::TextDim));
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
