//! Ruby integration test: values, methods and classes passing between Rust and Ruby, both ways.
//!
//! Rust calls Ruby: functions, class methods, methods on Ruby objects, Ruby-defined methods,
//! and errors raised in Ruby. Ruby calls Rust: registered Rust functions, a Rust class (`Vec2`)
//! used from Ruby, Ruby objects passed back into Rust, and errors raised in Rust.
//!
//! The checks run once per process (the interpreter lives for the whole run), and the screen
//! shows PASS or FAIL for each.

use std::sync::{Mutex, OnceLock};

use nano_engine::{
    AppState, ControlId, FontRole, GameUI, Input, PreFrame, Rect, RubyBridge, SmartDraw, StateContext, ThemeColor,
    register_host_function,
};
use nano_engine::serde_json::{Value, json};

use crate::common::{DESIGN, back_button, new_ui, place_back};

/// The Ruby folder for this run: the one the Ruby Scripts test uses.
const SOURCE_RUBY_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/ruby");

/// Vec2 values, held by the Rust side. Ruby holds an index into this list, not the value itself.
static VEC2: Mutex<Vec<(f64, f64)>> = Mutex::new(Vec::new());

/// One finished check: its name, and what went wrong (or `None` if it passed).
type Outcome = (&'static str, Option<String>);

/// The checks' results, computed the first time the test opens.
static RESULTS: OnceLock<Result<Vec<Outcome>, String>> = OnceLock::new();

/// Adds the Rust functions and the Rust class that Ruby uses in the checks.
fn register_rust_side() {
    register_host_function("sum", |args| {
        let mut total = 0.0;
        for arg in args {
            total += arg.as_f64().ok_or_else(|| format!("sum wants numbers, got {arg}"))?;
        }
        Ok(json!(total))
    });
    register_host_function("fail", |args| {
        let _ = args;
        Err("boom from Rust".to_string())
    });
    register_host_function("Vec2.new", |args| {
        let x = args.first().and_then(Value::as_f64).ok_or("Vec2.new wants x and y")?;
        let y = args.get(1).and_then(Value::as_f64).ok_or("Vec2.new wants x and y")?;
        Ok(store_vec2((x, y)))
    });
    register_host_function("Vec2#x", |args| Ok(json!(vec2_of(args)?.0)));
    register_host_function("Vec2#y", |args| Ok(json!(vec2_of(args)?.1)));
    register_host_function("Vec2#add", |args| {
        let (ax, ay) = vec2_of(args)?;
        let other = args.get(1).ok_or("add wants another Vec2")?;
        let (bx, by) = vec2_of(std::slice::from_ref(other))?;
        Ok(store_vec2((ax + bx, ay + by)))
    });
}

fn store_vec2(value: (f64, f64)) -> Value {
    let mut list = VEC2.lock().unwrap_or_else(|e| e.into_inner());
    list.push(value);
    json!({"$host": list.len() - 1, "class": "Vec2"})
}

/// The Vec2 that a Ruby-side argument refers to.
fn vec2_of(args: &[Value]) -> Result<(f64, f64), String> {
    let id = args
        .first()
        .and_then(|v| v.get("$host"))
        .and_then(Value::as_u64)
        .ok_or("expected a Vec2 from Ruby")?;
    let list = VEC2.lock().unwrap_or_else(|e| e.into_inner());
    list.get(id as usize).copied().ok_or_else(|| "that Vec2 no longer exists".to_string())
}

/// Passes when `got` is the expected value.
fn expect_value(got: Result<Value, String>, want: Value) -> Result<(), String> {
    match got {
        Ok(value) if value == want || (value.is_number() && value.as_f64() == want.as_f64()) => Ok(()),
        Ok(value) => Err(format!("got {value}, expected {want}")),
        Err(error) => Err(format!("error: {error}")),
    }
}

/// Passes when the call fails and the message contains `text`.
fn expect_error(got: Result<Value, String>, text: &str) -> Result<(), String> {
    match got {
        Ok(value) => Err(format!("returned {value}, expected an error")),
        Err(error) if error.contains(text) => Ok(()),
        Err(error) => Err(format!("error was '{error}', expected it to mention '{text}'")),
    }
}

/// Runs every check, in order.
fn run_checks(bridge: &RubyBridge) -> Vec<Outcome> {
    register_rust_side();
    let mut outcomes: Vec<Outcome> = Vec::new();
    let mut check = |name: &'static str, result: Result<(), String>| outcomes.push((name, result.err()));

    // Rust calls Ruby.
    check(
        "Rust calls a Ruby function",
        expect_value(bridge.call("", "format", &[json!("%05.2f"), json!(3.14159)]), json!("03.14")),
    );
    check(
        "Rust calls a Ruby class method",
        expect_value(bridge.call("String", "new", &[json!("abc")]), json!("abc")),
    );
    check(
        "Ruby values come back as JSON",
        expect_value(bridge.eval_value("{ 'a' => 1, 'b' => [1, 2.5, nil] }"), json!({"a": 1, "b": [1, 2.5, null]})),
    );
    let handle = bridge.eval_value("Struct.new(:x).new(4)");
    check(
        "Ruby objects come back as handles",
        match &handle {
            Ok(value) if value.get("$handle").is_some() => Ok(()),
            Ok(value) => Err(format!("got {value}, expected a handle")),
            Err(error) => Err(format!("error: {error}")),
        },
    );
    check(
        "Rust calls a method on a Ruby object",
        match &handle {
            Ok(value) => expect_value(bridge.call_handle(value, "x", &[]), json!(4)),
            Err(error) => Err(format!("no handle: {error}")),
        },
    );
    check(
        "Rust calls a method a script defined",
        bridge.eval("def double_it(n) = n * 2").and_then(|_| expect_value(bridge.call("", "double_it", &[json!(21)]), json!(42))),
    );
    check(
        "Ruby errors reach Rust",
        expect_error(bridge.call("", "no_such_method_here", &[]), "no_such_method_here"),
    );

    // Ruby calls Rust.
    check(
        "Ruby calls a Rust function",
        expect_value(bridge.eval_value("Refugee.host('sum', 1, 2, 3.5)"), json!(6.5)),
    );
    check(
        "Rust errors reach Ruby",
        expect_error(bridge.eval_value("Refugee.host('fail')"), "boom from Rust"),
    );
    check(
        "A Ruby script calls Rust and returns the result",
        bridge
            .eval("def sum_with_rust(a, b) = Refugee.host('sum', a, b)")
            .and_then(|_| expect_value(bridge.call("", "sum_with_rust", &[json!(20), json!(22)]), json!(42))),
    );

    // A Rust class, used from Ruby.
    let defined = bridge.eval("Refugee.define_host_class('Vec2', %w[x y add])");
    check("Ruby defines a Rust class", defined.map(|_| ()));
    let made = bridge.eval("VEC_A = Vec2.new(1, 2)").and_then(|_| bridge.eval("VEC_B = Vec2.new(3, 4)"));
    check("Ruby creates Rust objects", made.map(|_| ()));
    check("Ruby reads a Rust object's value", expect_value(bridge.eval_value("VEC_A.x"), json!(1)));
    check(
        "Ruby calls a Rust method with a Rust object",
        expect_value(bridge.eval_value("VEC_A.add(VEC_B).x"), json!(4)),
    );
    check(
        "Rust receives a Ruby-held Rust object back",
        expect_value(bridge.eval_value("VEC_A.add(VEC_B).y"), json!(6)),
    );
    check(
        "A Rust object comes back to Rust as a Rust class",
        match bridge.eval_value("VEC_B") {
            Ok(value) if value.get("class") == Some(&json!("Vec2")) && value.get("$host").is_some() => Ok(()),
            Ok(value) => Err(format!("got {value}, expected a Vec2")),
            Err(error) => Err(format!("error: {error}")),
        },
    );

    outcomes
}

pub struct StateRubyIntegration {
    ui: Option<GameUI>,
    back: std::rc::Rc<std::cell::Cell<bool>>,
    back_id: Option<ControlId>,
}

impl StateRubyIntegration {
    pub fn new() -> Self {
        Self { ui: None, back: std::rc::Rc::new(std::cell::Cell::new(false)), back_id: None }
    }
}

impl AppState for StateRubyIntegration {
    fn on_enter(&mut self, ctx: &mut StateContext) {
        if self.ui.is_some() {
            return;
        }
        let mut ui = new_ui(ctx);
        self.back_id = Some(back_button(&mut ui, &*ctx.theme(), &self.back));
        self.ui = Some(ui);
        RESULTS.get_or_init(|| {
            let bridge = RubyBridge::start(std::path::Path::new(SOURCE_RUBY_DIR).join("refugee_ruby.dll"))?;
            Ok(run_checks(bridge))
        });
    }

    fn on_update(&mut self, ctx: &mut StateContext, input: &Input) {
        if let (Some(ui), Some(id)) = (&mut self.ui, self.back_id) {
            ui.update(input);
            place_back(ui, id);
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
            sd.draw_text(font, "Ruby Integration", 40.0, 30.0, theme.color(ThemeColor::Text));
        }
        if let Some(font) = theme.font(FontRole::Body) {
            match RESULTS.get() {
                None => sd.draw_text(font, "Starting Ruby...", 40.0, 80.0, theme.color(ThemeColor::Text)),
                Some(Err(error)) => {
                    sd.draw_text(font, &format!("Ruby could not start: {error}"), 40.0, 80.0, theme.color(ThemeColor::AccentHover));
                }
                Some(Ok(outcomes)) => {
                    let passed = outcomes.iter().filter(|(_, error)| error.is_none()).count();
                    let summary = format!("{passed} of {} checks passed", outcomes.len());
                    sd.draw_text(font, &summary, 40.0, 70.0, theme.color(ThemeColor::Text));
                    let mut y = 100.0;
                    for (name, error) in outcomes {
                        let (line, color) = match error {
                            None => (format!("PASS  {name}"), ThemeColor::Text),
                            Some(detail) => (format!("FAIL  {name}: {detail}"), ThemeColor::AccentHover),
                        };
                        sd.draw_text(font, &line, 40.0, y, theme.color(color));
                        y += 22.0;
                    }
                }
            }
        }
        if let Some(ui) = &mut self.ui {
            ui.render(sd);
        }
    }
}
