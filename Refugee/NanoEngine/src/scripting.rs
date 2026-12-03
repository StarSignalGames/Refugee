//! Ruby scripting: runs Ruby through the `refugee_ruby` bridge DLL, in both directions.
//!
//! - **Rust calls Ruby:** [`RubyBridge::eval`] runs source; [`RubyBridge::eval_value`] runs an
//!   expression and returns its value; [`RubyBridge::call`] calls a method on a Ruby constant (or
//!   a top-level function); [`RubyBridge::call_handle`] calls a method on an object Ruby returned.
//! - **Ruby calls Rust:** [`register_host_function`] makes a Rust function callable from Ruby as
//!   `Refugee.host("name", *args)`. A Rust class is exposed with `Refugee.define_host_class`, whose
//!   methods are Rust functions named `Class.new` and `Class#method`.
//!
//! Values cross the boundary as [`serde_json::Value`]. Ruby objects that have no JSON form are
//! kept on the Ruby side as handles: `{"$handle": n, "class": "..."}`.
//!
//! The bridge DLL is separate (see `RefugeeRubyBridge/`) and is loaded at run time, so the engine
//! does not link Ruby. Ruby starts once per process: [`RubyBridge::start`] shares one interpreter.

use std::ffi::{CStr, CString, c_char, c_int};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{Value, json};

type InitFn = unsafe extern "C" fn(extern "C" fn(*const c_char), extern "C" fn(*const c_char, *const c_char) -> *const c_char) -> c_int;
type EvalFn = unsafe extern "C" fn(*const c_char, *mut *const c_char) -> c_int;
type RequestFn = unsafe extern "C" fn(*const c_char, *mut *const c_char, *mut *const c_char) -> c_int;
type ShutdownFn = unsafe extern "C" fn();

/// A Rust function callable from Ruby: arguments in, a JSON value out (or an error message).
pub type HostFunction = Arc<dyn Fn(&[Value]) -> Result<Value, String> + Send + Sync>;

/// Lines printed by scripts since the last [`take_log`].
static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The Rust functions Ruby can call, by name.
static HOST_FUNCTIONS: Mutex<Vec<(String, HostFunction)>> = Mutex::new(Vec::new());

/// The last reply to Ruby, kept alive until Ruby's call has copied it.
static REPLY: Mutex<Option<CString>> = Mutex::new(None);

/// The one interpreter of this process.
static BRIDGE: OnceLock<RubyBridge> = OnceLock::new();

extern "C" fn collect_line(line: *const c_char) {
    if line.is_null() {
        return;
    }
    let text = unsafe { CStr::from_ptr(line) }.to_string_lossy().into_owned();
    if let Ok(mut log) = LOG.lock() {
        log.push(text);
    }
}

/// Answers Ruby's call to a Rust function: looks it up, runs it, returns its JSON reply.
extern "C" fn host_dispatch(name: *const c_char, args: *const c_char) -> *const c_char {
    let reply = catch_unwind(AssertUnwindSafe(|| dispatch(name, args))).unwrap_or_else(|_| json!({"$error": "the Rust function panicked"}));
    let text = CString::new(reply.to_string().replace('\0', "")).unwrap_or_default();
    let mut slot = REPLY.lock().unwrap_or_else(|e| e.into_inner());
    *slot = Some(text);
    slot.as_ref().map_or(std::ptr::null(), |t| t.as_ptr())
}

fn dispatch(name: *const c_char, args: *const c_char) -> Value {
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
    let args_text = unsafe { CStr::from_ptr(args) }.to_string_lossy();
    let args = match serde_json::from_str::<Value>(&args_text) {
        Ok(Value::Array(items)) => items,
        _ => return json!({"$error": "the arguments were not a list"}),
    };
    // Cloned out, so the lock is not held while the function runs (it may register more).
    let function = HOST_FUNCTIONS.lock().ok().and_then(|list| list.iter().find(|(n, _)| *n == name).map(|(_, f)| f.clone()));
    match function {
        Some(function) => match function(&args) {
            Ok(value) => value,
            Err(message) => json!({"$error": message}),
        },
        None => json!({"$error": format!("there is no Rust function named {name}")}),
    }
}

/// Returns and clears the lines scripts have printed.
pub fn take_log() -> Vec<String> {
    LOG.lock().map(|mut log| std::mem::take(&mut *log)).unwrap_or_default()
}

/// Makes a Rust function callable from Ruby as `Refugee.host(name, *args)`. Registering a name
/// again replaces the earlier function.
pub fn register_host_function(name: &str, function: impl Fn(&[Value]) -> Result<Value, String> + Send + Sync + 'static) {
    if let Ok(mut list) = HOST_FUNCTIONS.lock() {
        list.retain(|(n, _)| n != name);
        list.push((name.to_string(), Arc::new(function)));
    }
}

/// A running Ruby interpreter, behind the bridge DLL.
pub struct RubyBridge {
    // Kept loaded for as long as the function pointers below are in use.
    _library: libloading::Library,
    eval: EvalFn,
    request: RequestFn,
    shutdown: ShutdownFn,
}

impl RubyBridge {
    /// The process's interpreter: started from the bridge DLL at `path` the first time, and the
    /// same one afterwards. The DLL needs Ruby's own DLL to be findable (see `ship_ruby.ps1`).
    pub fn start(path: impl AsRef<Path>) -> Result<&'static RubyBridge, String> {
        if let Some(bridge) = BRIDGE.get() {
            return Ok(bridge);
        }
        let bridge = Self::load(path)?;
        Ok(BRIDGE.get_or_init(|| bridge))
    }

    fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let library = unsafe { libloading::Library::new(path) }.map_err(|e| format!("cannot load {}: {e}", path.display()))?;
        let init: InitFn = unsafe { library.get::<InitFn>(b"refugee_ruby_init") }.map(|s| *s).map_err(|e| format!("bridge has no init: {e}"))?;
        let eval: EvalFn = unsafe { library.get::<EvalFn>(b"refugee_ruby_eval") }.map(|s| *s).map_err(|e| format!("bridge has no eval: {e}"))?;
        let request: RequestFn =
            unsafe { library.get::<RequestFn>(b"refugee_ruby_request") }.map(|s| *s).map_err(|e| format!("bridge has no request: {e}"))?;
        let shutdown: ShutdownFn =
            unsafe { library.get::<ShutdownFn>(b"refugee_ruby_shutdown") }.map(|s| *s).map_err(|e| format!("bridge has no shutdown: {e}"))?;
        let status = unsafe { init(collect_line, host_dispatch) };
        match status {
            0 => Ok(Self { _library: library, eval, request, shutdown }),
            1 => Err("Ruby is already started in this process".to_string()),
            code => {
                let detail = take_log().join(" ");
                Err(format!("Ruby could not start (code {code}): {detail}"))
            }
        }
    }

    /// Runs Ruby source, discarding its value. On error, returns the exception's message.
    pub fn eval(&self, source: &str) -> Result<(), String> {
        let code = CString::new(source).map_err(|_| "the script contains a NUL byte".to_string())?;
        let mut error: *const c_char = std::ptr::null();
        let status = unsafe { (self.eval)(code.as_ptr(), &mut error) };
        if status == 0 {
            return Ok(());
        }
        Err(message(error))
    }

    /// Runs one request and returns its JSON result.
    fn request(&self, request: &Value) -> Result<Value, String> {
        let text = CString::new(request.to_string()).map_err(|_| "the request contains a NUL byte".to_string())?;
        let mut out: *const c_char = std::ptr::null();
        let mut error: *const c_char = std::ptr::null();
        let status = unsafe { (self.request)(text.as_ptr(), &mut out, &mut error) };
        if status != 0 {
            return Err(message(error));
        }
        let reply = message(out);
        serde_json::from_str(&reply).map_err(|e| format!("Ruby returned a value the engine cannot read: {e}"))
    }

    /// Runs an expression and returns its value. Objects without a JSON form come back as handles.
    pub fn eval_value(&self, expression: &str) -> Result<Value, String> {
        self.request(&json!({"eval": expression}))
    }

    /// Calls `method` with `args` on the constant at `path` (for example `"String"` or
    /// `"Outer::Inner"`). An empty `path` calls a top-level function, such as one a script defined.
    pub fn call(&self, path: &str, method: &str, args: &[Value]) -> Result<Value, String> {
        self.request(&json!({"receiver": {"path": path}, "method": method, "args": args}))
    }

    /// Calls `method` with `args` on an object Ruby returned, given its handle (the JSON object
    /// `{"$handle": n, ...}` from an earlier result).
    pub fn call_handle(&self, handle: &Value, method: &str, args: &[Value]) -> Result<Value, String> {
        let receiver = handle.get("$handle").map(|id| json!({"$handle": id})).ok_or("that value is not a Ruby handle")?;
        self.request(&json!({"receiver": receiver, "method": method, "args": args}))
    }
}

/// The message in a C string the bridge filled in, or a generic one.
fn message(text: *const c_char) -> String {
    if text.is_null() {
        return "unknown Ruby error".to_string();
    }
    unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
}

impl Drop for RubyBridge {
    fn drop(&mut self) {
        unsafe { (self.shutdown)() };
    }
}
