//! A Ruby interpreter behind a plain C interface, for the Refugee engine.
//!
//! The engine loads this DLL at run time (with `libloading`), so the engine itself does not link
//! Ruby and is built with the MSVC toolchain as before. The DLL is built with the GNU toolchain,
//! because Ruby's RubyInstaller build links with MinGW.
//!
//! Ruby's C API is declared here by hand, not generated with bindgen: only the few functions we
//! use. Values cross the boundary as JSON text, so no Ruby object pointers ever reach the engine.
//!
//! Locking: scripts run with no lock held, because a script may call back into the host. Shared
//! state is therefore either set once (`OnceLock`, `AtomicBool`) or locked only briefly.
//!
//! Exports (all `extern "C"`):
//! - `refugee_ruby_init(log, host) -> i32`: starts Ruby once. `log` receives each printed line.
//!   `host(name, args_json)` runs a Rust function and returns its JSON reply (valid until the
//!   next call). Returns 0 on success, 1 if already started.
//! - `refugee_ruby_eval(code, error) -> i32`: runs Ruby source, discarding the result.
//! - `refugee_ruby_request(request_json, out_json, error) -> i32`: the general call. The request
//!   is a JSON object, either `{"eval": "<Ruby code>"}` or `{"receiver": {...}, "method": "name",
//!   "args": [...]}`, where receiver is `{"path": "Const::Path"}` (empty for the main object) or
//!   `{"$handle": n}`. The result is written to `out_json` as Json. On failure returns 1 and
//!   writes the message to `error`. Pointers stay valid until the next call.
//! - `refugee_ruby_shutdown()`: stops the interpreter. It cannot be started again in this process.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Ruby's `VALUE`: a tagged pointer-sized word.
type Value = usize;

/// The host's log callback.
type LogFn = extern "C" fn(*const c_char);

/// The host's function dispatcher: (name, args as a JSON list) -> reply as Json.
type HostFn = extern "C" fn(*const c_char, *const c_char) -> *const c_char;

#[link(name = "x64-ucrt-ruby400")]
unsafe extern "C" {
    fn ruby_sysinit(argc: *mut c_int, argv: *mut *mut *mut c_char);
    fn ruby_init_stack(address: *mut c_void);
    fn ruby_init();
    fn ruby_setup() -> c_int;
    fn ruby_init_loadpath();
    fn ruby_options(argc: c_int, argv: *mut *mut c_char) -> *mut c_void;
    fn ruby_executable_node(node: *mut c_void, status: *mut c_int) -> c_int;
    fn ruby_exec_node(node: *mut c_void) -> c_int;
    fn ruby_cleanup(exit_code: c_int) -> c_int;
    fn rb_eval_string_protect(source: *const c_char, state: *mut c_int) -> Value;
    fn rb_errinfo() -> Value;
    fn rb_set_errinfo(error: Value);
    fn rb_define_module(name: *const c_char) -> Value;
    fn rb_define_module_function(module: Value, name: *const c_char, func: *const c_void, argc: c_int);
    fn rb_obj_as_string(object: Value) -> Value;
    fn rb_string_value_cstr(string: *mut Value) -> *const c_char;
    fn rb_str_new_cstr(text: *const c_char) -> Value;
    fn rb_gv_get(name: *const c_char) -> Value;
    fn rb_gv_set(name: *const c_char, value: Value) -> Value;
}

/// The top of this thread's stack, from the thread environment block (`StackBase`, at offset 8 on
/// x86-64 Windows).
#[cfg(target_arch = "x86_64")]
fn stack_base() -> *mut c_void {
    let base: usize;
    unsafe { std::arch::asm!("mov {}, gs:[0x08]", out(reg) base, options(nostack, readonly, pure)) };
    base as *mut c_void
}

/// Set once, by `refugee_ruby_init`.
static LOG_FN: OnceLock<LogFn> = OnceLock::new();
static HOST_FN: OnceLock<HostFn> = OnceLock::new();

static STARTED: AtomicBool = AtomicBool::new(false);

/// The last error message, kept alive for the host to read.
static ERROR: Mutex<Option<CString>> = Mutex::new(None);

/// The last result of `refugee_ruby_request`, kept alive for the host to read.
static REPLY: Mutex<Option<CString>> = Mutex::new(None);

/// The Ruby code run right after startup: the `Refugee` helpers, `puts` and `print` routed to
/// `Refugee.log`, and the JSON conversion both ways.
const PRELUDE: &str = r##"
module Kernel
  def puts(*lines)
    if lines.empty?
      Refugee.log("")
    else
      lines.flatten.each { |line| Refugee.log(line.to_s) }
    end
    nil
  end

  def print(*parts)
    Refugee.log(parts.join)
    nil
  end
end

module Refugee
  # A small JSON reader and writer for the values that cross the bridge: null, booleans, numbers,
  # strings, arrays and objects. Written here rather than taken from the json library, which does
  # not load in the embedded interpreter.
  module Json
    NUMBER = /\A-?\d+(\.\d+)?([eE][-+]?\d+)?/
    ESCAPES = {
      '"' => '\\"', "\\" => "\\\\", "\n" => "\\n", "\r" => "\\r", "\t" => "\\t", "\b" => "\\b", "\f" => "\\f"
    }.freeze

    class << self
      def generate(value)
        case value
        when nil then "null"
        when true then "true"
        when false then "false"
        when Integer then value.to_s
        when Float then value.to_s
        when String then quote(value)
        when Symbol then quote(value.to_s)
        when Array then "[" + value.map { |item| generate(item) }.join(",") + "]"
        when Hash then "{" + value.map { |key, item| quote(key.to_s) + ":" + generate(item) }.join(",") + "}"
        else raise TypeError, "#{value.class} has no JSON form"
        end
      end

      def parse(text)
        @source = text.dup.force_encoding("UTF-8")
        @at = 0
        value = read_value
        skip_space
        raise ArgumentError, "unexpected text after the JSON value" unless @at == @source.length
        value
      end

      private

      def quote(text)
        '"' + text.gsub(/["\\\x00-\x1f]/) { |c| ESCAPES.fetch(c) { format("\\u%04x", c.ord) } } + '"'
      end

      def skip_space
        @at += 1 while @at < @source.length && " \t\r\n".include?(@source[@at])
      end

      def read_value
        skip_space
        case @source[@at]
        when "{" then read_object
        when "[" then read_array
        when '"' then read_string
        when "t" then expect("true") && true
        when "f" then expect("false") && false
        when "n" then expect("null") && nil
        else read_number
        end
      end

      def expect(word)
        raise ArgumentError, "expected #{word}" unless @source[@at, word.length] == word
        @at += word.length
        true
      end

      def read_number
        match = NUMBER.match(@source[@at..])
        raise ArgumentError, "expected a value at #{@at}" unless match
        @at += match[0].length
        match[0].match?(/[.eE]/) ? match[0].to_f : match[0].to_i
      end

      def read_string
        @at += 1
        text = String.new
        while true
          char = @source[@at]
          raise ArgumentError, "unterminated string" if char.nil?
          if char == '"'
            @at += 1
            break
          elsif char == "\\"
            escape = @source[@at + 1]
            if escape == "u"
              text << [@source[@at + 2, 4].to_i(16)].pack("U")
              @at += 6
            else
              text << { "n" => "\n", "t" => "\t", "r" => "\r", "b" => "\b", "f" => "\f" }.fetch(escape, escape)
              @at += 2
            end
          else
            text << char
            @at += 1
          end
        end
        text
      end

      def read_array
        @at += 1
        items = []
        skip_space
        if @source[@at] == "]"
          @at += 1
          return items
        end
        while true
          items << read_value
          skip_space
          case @source[@at]
          when "," then @at += 1
          when "]" then @at += 1; return items
          else raise ArgumentError, "expected , or ] at #{@at}"
          end
        end
      end

      def read_object
        @at += 1
        object = {}
        skip_space
        if @source[@at] == "}"
          @at += 1
          return object
        end
        while true
          skip_space
          key = read_string
          skip_space
          raise ArgumentError, "expected : at #{@at}" unless @source[@at] == ":"
          @at += 1
          object[key] = read_value
          skip_space
          case @source[@at]
          when "," then @at += 1
          when "}" then @at += 1; return object
          else raise ArgumentError, "expected , or } at #{@at}"
          end
        end
      end
    end
  end

  HostObject = Module.new do
    attr_reader :__host_id

    def __set_host_id(id)
      @__host_id = id
    end
  end

  @handles = {}
  @next_handle = 0

  class << self
    # Called by the bridge for every request. Returns the result as JSON text.
    def __request(json)
      request = Json.parse(json)
      value =
        if request.key?("eval")
          TOPLEVEL_BINDING.eval(request["eval"])
        else
          receiver = resolve(request["receiver"])
          receiver.send(request["method"], *decode(request["args"]))
        end
      Json.generate(encode(value))
    end

    # Ruby calls a Rust function registered under `name`.
    def host(name, *args)
      reply = Json.parse(__host(name, Json.generate(encode(args))).force_encoding("UTF-8"))
      raise RuntimeError, reply["$error"] if reply.is_a?(Hash) && reply.key?("$error")
      decode(reply)
    end

    # Makes a Ruby class whose `new` and listed instance methods call Rust functions named
    # "Name.new" and "Name#method". The Rust side returns objects as {"$host": id, "class": name}.
    def define_host_class(name, methods)
      klass = Class.new
      klass.include(HostObject)
      Object.const_set(name, klass)
      klass.define_singleton_method(:__wrap) do |id|
        object = allocate
        object.__set_host_id(id)
        object
      end
      klass.define_singleton_method(:new) { |*args| Refugee.host("#{name}.new", *args) }
      methods.each do |method|
        klass.define_method(method) { |*args| Refugee.host("#{name}##{method}", self, *args) }
      end
      klass
    end

    def encode(value)
      case value
      when nil, true, false, Integer, Float, String
        value
      when Symbol
        value.to_s
      when Array
        value.map { |item| encode(item) }
      when Hash
        value.to_h { |key, item| [key.to_s, encode(item)] }
      else
        if value.is_a?(HostObject)
          { "$host" => value.__host_id, "class" => value.class.name }
        else
          id = (@next_handle += 1)
          @handles[id] = value
          { "$handle" => id, "class" => value.class.name }
        end
      end
    end

    def decode(value)
      case value
      when Array
        value.map { |item| decode(item) }
      when Hash
        if value.key?("$handle")
          @handles.fetch(value["$handle"])
        elsif value.key?("$host")
          Object.const_get(value["class"]).__wrap(value["$host"])
        else
          value.to_h { |key, item| [key, decode(item)] }
        end
      else
        value
      end
    end

    def resolve(spec)
      return @handles.fetch(spec["$handle"]) if spec.key?("$handle")
      path = spec["path"]
      return TOPLEVEL_BINDING.receiver if path.empty?
      path.split("::").inject(Object) { |scope, name| scope.const_get(name) }
    end
  end
end
"##;

/// `Refugee.log(text)`: called from Ruby. Forwards the text to the host.
extern "C" fn refugee_log(_self: Value, text: Value) -> Value {
    let mut value = unsafe { rb_obj_as_string(text) };
    let line = unsafe { rb_string_value_cstr(&mut value) };
    if let Some(log) = LOG_FN.get() {
        log(line);
    }
    0 // Qfalse: the return value is not used.
}

/// `Refugee.__host(name, args_json)`: called from Ruby. Runs the host's function and returns its
/// JSON reply as a Ruby string.
extern "C" fn refugee_host(_self: Value, name: Value, args: Value) -> Value {
    let mut name_value = name;
    let mut args_value = args;
    let name_text = unsafe { rb_string_value_cstr(&mut name_value) };
    let args_text = unsafe { rb_string_value_cstr(&mut args_value) };
    let reply = match HOST_FN.get() {
        Some(host) => host(name_text, args_text),
        None => std::ptr::null(),
    };
    if reply.is_null() {
        return unsafe { rb_str_new_cstr(c"{\"$error\":\"the host has no function dispatcher\"}".as_ptr()) };
    }
    unsafe { rb_str_new_cstr(reply) }
}

/// Stores `message` as the current error.
fn set_error(message: &str) {
    if let Ok(mut error) = ERROR.lock() {
        *error = CString::new(message.replace('\0', "?")).ok();
    }
}

/// Points `*out` at the stored error message, or at null if there is none.
fn publish_error(out: *mut *const c_char) {
    if out.is_null() {
        return;
    }
    let pointer = ERROR.lock().ok().and_then(|e| e.as_ref().map(|c| c.as_ptr())).unwrap_or(std::ptr::null());
    unsafe { *out = pointer };
}

/// Points `*out` at the stored reply, or at null if there is none.
fn publish_reply(out: *mut *const c_char) {
    if out.is_null() {
        return;
    }
    let pointer = REPLY.lock().ok().and_then(|r| r.as_ref().map(|c| c.as_ptr())).unwrap_or(std::ptr::null());
    unsafe { *out = pointer };
}

/// The message of the exception Ruby has pending, or a generic message. Clears the pending
/// exception, so Ruby does not print it again when it exits.
fn pending_error() -> String {
    let exception = unsafe { rb_errinfo() };
    if exception == 0 {
        return "unknown Ruby error".to_string();
    }
    let mut text = unsafe { rb_obj_as_string(exception) };
    let message = unsafe { rb_string_value_cstr(&mut text) };
    let result = if message.is_null() {
        "unknown Ruby error".to_string()
    } else {
        unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned()
    };
    // Clears the pending exception: it has been reported, and Ruby should not print it again at exit.
    // Ruby's nil value comes from evaluating `nil`, rather than a hard-coded constant.
    let mut nil_failed: c_int = 0;
    let nil_value = unsafe { rb_eval_string_protect(c"nil".as_ptr(), &mut nil_failed) };
    unsafe { rb_set_errinfo(nil_value) };
    result
}

// Ruby uses the C runtime of the Ruby build (ucrt), not the one this DLL links to, so the
// descriptor functions are taken from ucrtbase itself.
#[link(name = "ucrtbase")]
unsafe extern "C" {
    #[link_name = "_open"]
    fn ucrt_open(path: *const c_char, flags: c_int, ...) -> c_int;
    #[link_name = "_dup"]
    fn ucrt_dup(fd: c_int) -> c_int;
    #[link_name = "_dup2"]
    fn ucrt_dup2(source: c_int, target: c_int) -> c_int;
    #[link_name = "_close"]
    fn ucrt_close(fd: c_int) -> c_int;
}

/// Points C descriptors 0, 1 and 2 (standard input, output and error) at the NUL device, and
/// returns copies of the ones they were (-1 where there was none). Ruby's setup hangs when they
/// are the console (the lab run from a terminal). Scripts print through `Refugee.log`, so Ruby
/// does not need them during setup. The caller restores them with `restore_std_fds`.
unsafe fn point_std_fds_at_nul() -> [c_int; 3] {
    const O_RDONLY: c_int = 0;
    const O_WRONLY: c_int = 1;
    let mut saved = [-1; 3];
    let nul = c"NUL";
    let input = unsafe { ucrt_open(nul.as_ptr(), O_RDONLY) };
    let output = unsafe { ucrt_open(nul.as_ptr(), O_WRONLY) };
    if input < 0 || output < 0 {
        return saved;
    }
    for fd in 0..3 {
        saved[fd as usize] = unsafe { ucrt_dup(fd) };
        let target = if fd == 0 { input } else { output };
        unsafe { ucrt_dup2(target, fd) };
    }
    unsafe {
        ucrt_close(input);
        ucrt_close(output);
    }
    saved
}

/// Puts back the descriptors that `point_std_fds_at_nul` saved.
unsafe fn restore_std_fds(saved: [c_int; 3]) {
    for (fd, copy) in saved.into_iter().enumerate() {
        if copy >= 0 {
            unsafe {
                ucrt_dup2(copy, fd as c_int);
                ucrt_close(copy);
            }
        }
    }
}

/// Starts Ruby once, with `log` receiving every line scripts print and `host` answering Ruby's
/// calls to Rust functions.
///
/// # Safety
/// `log` and `host` must stay valid for the life of the process. Call from one thread; scripts run
/// on the thread that calls the other exports.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn refugee_ruby_init(log: LogFn, host: HostFn) -> c_int {
    if STARTED.load(Ordering::SeqCst) || LOG_FN.set(log).is_err() {
        return 1;
    }
    let _ = HOST_FN.set(host);

    // Ruby keeps these argv pointers for its whole life, so they are never freed.
    let program = CString::new("refugee").expect("no NUL in the name").into_raw();
    let flag = CString::new("-e").expect("no NUL").into_raw();
    let code = CString::new("nil").expect("no NUL").into_raw();
    let mut argv_items: Vec<*mut c_char> = vec![program, flag, code];
    let mut argv_ptr = argv_items.as_mut_ptr();
    std::mem::forget(argv_items);
    let mut argc: c_int = 3;

    unsafe {
        let saved_fds = point_std_fds_at_nul();
        ruby_sysinit(&mut argc, &mut argv_ptr);
        // Ruby's garbage collector scans the stack from the current position up to this base. It
        // must be the top of the thread's stack: the engine calls Ruby from frames of different
        // depths, and a base set from one frame would leave the others unscanned.
        ruby_init_stack(stack_base());
        ruby_init();
        ruby_init_loadpath();
        // ruby_options finishes Ruby's setup: the built-in prelude (Kernel#class, Class#new and
        // similar, written in Ruby). `-e nil` gives it nothing to run.
        let node = ruby_options(argc, argv_ptr);
        let mut status: c_int = 0;
        if ruby_executable_node(node, &mut status) != 0 {
            status = ruby_exec_node(node);
        }
        restore_std_fds(saved_fds);
        if status != 0 {
            return 2;
        }

        let module = rb_define_module(c"Refugee".as_ptr());
        rb_define_module_function(module, c"log".as_ptr(), refugee_log as *const c_void, 1);
        rb_define_module_function(module, c"__host".as_ptr(), refugee_host as *const c_void, 2);

        let mut failed: c_int = 0;
        let prelude = CString::new(PRELUDE).expect("no NUL in the prelude");
        rb_eval_string_protect(prelude.as_ptr(), &mut failed);
        if failed != 0 {
            let message = format!("prelude failed: {}", pending_error());
            // Sent to the log as well, so the host can show why Ruby did not start.
            if let (Some(log), Ok(text)) = (LOG_FN.get(), CString::new(message.replace('\0', "?"))) {
                log(text.as_ptr());
            }
            set_error(&message);
            return 3;
        }

        let mut failed: c_int = 0;
        let banner = CString::new("Refugee.log(\"Ruby \" + RUBY_VERSION + \" ready\")").expect("no NUL");
        rb_eval_string_protect(banner.as_ptr(), &mut failed);
    }
    STARTED.store(true, Ordering::SeqCst);
    0
}

/// Runs Ruby source, discarding its value. On failure, `*error` is set to the message.
///
/// # Safety
/// `code` must be a valid NUL-terminated string, and `error` a valid pointer to write to (or null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn refugee_ruby_eval(code: *const c_char, error: *mut *const c_char) -> c_int {
    if !STARTED.load(Ordering::SeqCst) {
        set_error("Ruby has not been started");
        publish_error(error);
        return 1;
    }
    let mut failed: c_int = 0;
    // No lock is held here: the script may call back into the host.
    unsafe { rb_eval_string_protect(code, &mut failed) };
    if failed == 0 {
        return 0;
    }
    set_error(&pending_error());
    publish_error(error);
    1
}

/// Runs a request (see the module comment) and writes its JSON result to `out_json`.
///
/// # Safety
/// `request` must be a valid NUL-terminated string, and `out_json` and `error` valid pointers to
/// write to (or null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn refugee_ruby_request(
    request: *const c_char,
    out_json: *mut *const c_char,
    error: *mut *const c_char,
) -> c_int {
    if !STARTED.load(Ordering::SeqCst) {
        set_error("Ruby has not been started");
        publish_error(error);
        return 1;
    }
    unsafe {
        // The request goes to Ruby in a global, so no Ruby source has to contain it.
        let input = rb_str_new_cstr(request);
        rb_gv_set(c"$refugee_in".as_ptr(), input);
        let mut failed: c_int = 0;
        let code = c"$refugee_out = Refugee.__request($refugee_in)";
        rb_eval_string_protect(code.as_ptr(), &mut failed);
        if failed != 0 {
            set_error(&pending_error());
            publish_error(error);
            return 1;
        }
        let mut output = rb_gv_get(c"$refugee_out".as_ptr());
        let text = rb_string_value_cstr(&mut output);
        let copy = CStr::from_ptr(text).to_owned();
        if let Ok(mut reply) = REPLY.lock() {
            *reply = Some(copy);
        }
    }
    publish_reply(out_json);
    0
}

/// Stops the interpreter. Ruby cannot be started again in this process.
///
/// # Safety
/// No Ruby code may run after this returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn refugee_ruby_shutdown() {
    if STARTED.swap(false, Ordering::SeqCst) {
        unsafe { ruby_cleanup(0) };
    }
}
