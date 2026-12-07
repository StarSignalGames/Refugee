//! A frame profiler: where the CPU's and the GPU's time goes, per named pass, without changing what it measures.
//!
//! Turn it on with `NANO_PROFILE=1` (or [`set_enabled`]). Off, a scope costs one atomic load.
//!
//! - CPU scopes: [`scope`] returns a guard; its life is timed (two clock reads). Nested scopes nest.
//! - GPU scopes: [`gpu`] writes a timestamp query into the command buffer at its start and at its end (the guard's drop). The
//!   queries of a frame are read back when that frame's slot comes round again, after its fence has signalled, so reading them
//!   never waits for the GPU; the GPU's numbers trail the CPU's by the frames in flight.
//! - [`both`] does both under one name (the CPU time is the time to record the pass, the GPU time the time to run it).
//!
//! Every `NANO_PROFILE_INTERVAL` seconds (2 by default) a table goes to stdout: each scope's average and worst time per frame,
//! GPU and CPU, in the order and nesting they ran. `NANO_PROFILE_TRACE=path.json` also writes a timeline of
//! `NANO_PROFILE_TRACE_FRAMES` frames (`start,count`, default `300,120`) in the Chrome trace format (open it in
//! https://ui.perfetto.dev or chrome://tracing): the CPU and the GPU on their own tracks.
//!
//! Single-threaded (the engine records on its main thread): the state is thread-local.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ash::{Device, vk};

static ENABLED: AtomicBool = AtomicBool::new(false);
const QUERIES: u32 = 512;

/// Whether the profiler is recording.
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Turns the profiler on or off.
pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Cpu,
    Gpu,
}

/// A scope's running totals over the reporting interval.
#[derive(Default, Clone)]
struct Acc {
    total_ms: f64,
    max_ms: f64,
    calls: u64,
    depth: u8,
    order: usize,
}

struct GpuOpen {
    name: &'static str,
    begin: u32,
    depth: u8,
}

struct GpuDone {
    name: &'static str,
    begin: u32,
    end: u32,
    depth: u8,
}

struct GpuSlot {
    pool: vk::QueryPool,
    used: u32,
    open: Vec<GpuOpen>,
    done: Vec<GpuDone>,
    /// The CPU time the frame was recorded at (to place the GPU's track in the trace) and its frame number.
    cpu_at: Option<(Instant, u64)>,
}

struct Gpu {
    device: Device,
    period_ns: f64,
    mask: u64,
    slots: Vec<GpuSlot>,
    current: usize,
    results: Vec<u64>,
}

struct TraceEvent {
    name: &'static str,
    gpu: bool,
    start_us: f64,
    dur_us: f64,
}

struct Trace {
    path: String,
    first: u64,
    count: u64,
    events: Vec<TraceEvent>,
    written: bool,
}

struct State {
    origin: Instant,
    depth: u8,
    stats: HashMap<(&'static str, Kind), Acc>,
    next_order: usize,
    frames: u64,
    frame: u64,
    window_start: Instant,
    frame_start: Option<Instant>,
    frame_cpu_ms: f64,
    frame_gpu_ms: f64,
    gpu_frames: u64,
    interval: f64,
    gpu: Option<Gpu>,
    trace: Option<Trace>,
}

impl State {
    fn new() -> Self {
        let now = Instant::now();
        Self {
            origin: now,
            depth: 0,
            stats: HashMap::new(),
            next_order: 0,
            frames: 0,
            frame: 0,
            window_start: now,
            frame_start: None,
            frame_cpu_ms: 0.0,
            frame_gpu_ms: 0.0,
            gpu_frames: 0,
            interval: 2.0,
            gpu: None,
            trace: None,
        }
    }

    /// Gives a scope its row (in the order scopes start), if it has none yet.
    fn claim(&mut self, name: &'static str, kind: Kind, depth: u8) {
        if !self.stats.contains_key(&(name, kind)) {
            let order = self.next_order;
            self.next_order += 1;
            self.stats.insert((name, kind), Acc { depth, order, ..Acc::default() });
        }
    }

    fn add(&mut self, name: &'static str, kind: Kind, ms: f64, depth: u8) {
        self.claim(name, kind, depth);
        let acc = self.stats.get_mut(&(name, kind)).expect("claimed");
        acc.total_ms += ms;
        acc.max_ms = acc.max_ms.max(ms);
        acc.calls += 1;
    }

    fn tracing(&self) -> bool {
        self.trace.as_ref().is_some_and(|t| !t.written && self.frame >= t.first && self.frame < t.first + t.count)
    }
}

thread_local! {
    static STATE: RefCell<State> = RefCell::new(State::new());
}

/// Reads the settings from the environment (`NANO_PROFILE`, `NANO_PROFILE_INTERVAL`, `NANO_PROFILE_TRACE`,
/// `NANO_PROFILE_TRACE_FRAMES`). The engine calls it at start.
pub fn init_from_env() {
    let on = std::env::var("NANO_PROFILE").is_ok_and(|v| v != "0");
    set_enabled(on);
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(seconds) = std::env::var("NANO_PROFILE_INTERVAL").ok().and_then(|v| v.parse().ok()) {
            s.interval = seconds;
        }
        if let Ok(path) = std::env::var("NANO_PROFILE_TRACE") {
            let (first, count) = std::env::var("NANO_PROFILE_TRACE_FRAMES")
                .ok()
                .and_then(|v| {
                    let mut parts = v.split(',').map(|p| p.trim().parse::<u64>());
                    Some((parts.next()?.ok()?, parts.next()?.ok()?))
                })
                .unwrap_or((300, 120));
            s.trace = Some(Trace { path, first, count, events: Vec::new(), written: false });
        }
    });
    if on {
        println!("[profile] on: a report every few seconds (NANO_PROFILE_INTERVAL), a trace with NANO_PROFILE_TRACE");
    }
}

// ---------------------------------------------------------------- CPU scopes
/// A CPU scope: timed from [`scope`] to its drop.
#[must_use = "a scope is timed until it is dropped"]
pub struct Scope {
    name: &'static str,
    start: Option<Instant>,
    depth: u8,
    gpu: Option<(vk::CommandBuffer, u32)>,
}

/// Times the CPU from now until the returned guard is dropped.
pub fn scope(name: &'static str) -> Scope {
    if !enabled() {
        return Scope { name, start: None, depth: 0, gpu: None };
    }
    let depth = STATE.with(|s| {
        let mut s = s.borrow_mut();
        s.depth += 1;
        let depth = s.depth - 1;
        s.claim(name, Kind::Cpu, depth);
        depth
    });
    Scope { name, start: Some(Instant::now()), depth, gpu: None }
}

/// Times both the CPU (recording) and the GPU (running) of what is recorded into `cmd` until the guard is dropped.
pub fn both(cmd: vk::CommandBuffer, name: &'static str) -> Scope {
    let mut s = scope(name);
    if s.start.is_some() {
        s.gpu = gpu_begin(cmd, name);
    }
    s
}

/// Times only the GPU for what is recorded into `cmd` until the guard is dropped.
pub fn gpu(cmd: vk::CommandBuffer, name: &'static str) -> Scope {
    let gpu = if enabled() { gpu_begin(cmd, name) } else { None };
    Scope { name, start: None, depth: 0, gpu }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some((cmd, _)) = self.gpu {
            gpu_end(cmd);
        }
        let Some(start) = self.start else { return };
        let end = Instant::now();
        let name = self.name;
        let depth = self.depth;
        STATE.with(|s| {
            let mut s = s.borrow_mut();
            s.depth = s.depth.saturating_sub(1);
            let ms = end.duration_since(start).as_secs_f64() * 1000.0;
            s.add(name, Kind::Cpu, ms, depth);
            if s.tracing() {
                let origin = s.origin;
                if let Some(t) = &mut s.trace {
                    t.events.push(TraceEvent {
                        name,
                        gpu: false,
                        start_us: start.duration_since(origin).as_secs_f64() * 1e6,
                        dur_us: ms * 1000.0,
                    });
                }
            }
        });
    }
}

// ---------------------------------------------------------------- GPU timestamps
/// Makes the query pools (one per frame in flight). The renderer calls it once, if the queue has timestamps.
pub(crate) fn gpu_init(device: &Device, period_ns: f32, valid_bits: u32, frames: usize) {
    if valid_bits == 0 {
        println!("[profile] the GPU queue has no timestamps: GPU times are off");
        return;
    }
    let mut slots = Vec::new();
    for _ in 0..frames {
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERIES);
        match unsafe { device.create_query_pool(&info, None) } {
            Ok(pool) => slots.push(GpuSlot { pool, used: 0, open: Vec::new(), done: Vec::new(), cpu_at: None }),
            Err(e) => {
                eprintln!("[profile] no query pool: {e}");
                return;
            }
        }
    }
    let mask = if valid_bits >= 64 { u64::MAX } else { (1u64 << valid_bits) - 1 };
    STATE.with(|s| {
        s.borrow_mut().gpu = Some(Gpu { device: device.clone(), period_ns: period_ns as f64, mask, slots, current: 0, results: vec![0; QUERIES as usize] })
    });
}

/// Frees the query pools. Call before the device goes.
pub(crate) fn gpu_shutdown() {
    STATE.with(|s| {
        if let Some(gpu) = s.borrow_mut().gpu.take() {
            for slot in gpu.slots {
                unsafe { gpu.device.destroy_query_pool(slot.pool, None) };
            }
        }
    });
}

/// Starts a frame's GPU recording in `cmd` (frame slot `frame`, whose fence has signalled): its last results are read and
/// counted, its queries reset, and the frame's own scope opened.
pub(crate) fn gpu_frame_begin(cmd: vk::CommandBuffer, frame: usize) {
    if !enabled() {
        return;
    }
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let st = &mut *st;
        let Some(gpu) = st.gpu.as_mut() else { return };
        let Some(slot) = gpu.slots.get_mut(frame) else { return };
        // The results of this slot's last frame: finished, since its fence has signalled.
        let mut lines: Vec<(&'static str, f64, u8, f64)> = Vec::new();
        let mut trace_at = None;
        if slot.used > 0 && !slot.done.is_empty() {
            let count = slot.used as usize;
            let ok = unsafe {
                gpu.device.get_query_pool_results(slot.pool, 0, &mut gpu.results[..count], vk::QueryResultFlags::TYPE_64)
            };
            if ok.is_ok() {
                let base = gpu.results[slot.done.iter().map(|d| d.begin).min().unwrap_or(0) as usize] & gpu.mask;
                for d in &slot.done {
                    let (a, b) = (gpu.results[d.begin as usize] & gpu.mask, gpu.results[d.end as usize] & gpu.mask);
                    let ms = b.wrapping_sub(a) as f64 * gpu.period_ns / 1e6;
                    let offset_ms = a.wrapping_sub(base) as f64 * gpu.period_ns / 1e6;
                    lines.push((d.name, ms, d.depth, offset_ms));
                }
                trace_at = slot.cpu_at;
            }
        }
        slot.used = 0;
        slot.done.clear();
        slot.open.clear();
        unsafe { gpu.device.cmd_reset_query_pool(cmd, slot.pool, 0, QUERIES) };
        gpu.current = frame;
        let frame_no = st.frame;
        if let Some(slot) = st.gpu.as_mut().and_then(|g| g.slots.get_mut(frame)) {
            slot.cpu_at = Some((Instant::now(), frame_no));
        }
        if !lines.is_empty() {
            st.gpu_frames += 1;
            lines.sort_by(|a, b| a.3.total_cmp(&b.3).then(a.2.cmp(&b.2)));
            for &(name, ms, depth, _) in &lines {
                if name == "GPU frame" {
                    st.frame_gpu_ms += ms;
                }
                st.add(name, Kind::Gpu, ms, depth);
            }
            if let (Some((at, recorded)), Some(t)) = (trace_at, st.trace.as_mut()) {
                if !t.written && recorded >= t.first && recorded < t.first + t.count {
                    let start = at.duration_since(st.origin).as_secs_f64() * 1e6;
                    for &(name, ms, _, offset) in &lines {
                        t.events.push(TraceEvent { name, gpu: true, start_us: start + offset * 1000.0, dur_us: ms * 1000.0 });
                    }
                }
            }
        }
    });
    if enabled() {
        gpu_begin(cmd, "GPU frame");
    }
}

/// Closes the frame's own GPU scope (before the command buffer ends).
pub(crate) fn gpu_frame_end(cmd: vk::CommandBuffer) {
    if enabled() {
        gpu_end(cmd);
    }
}

fn gpu_begin(cmd: vk::CommandBuffer, name: &'static str) -> Option<(vk::CommandBuffer, u32)> {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let gpu = st.gpu.as_mut()?;
        let current = gpu.current;
        let slot = gpu.slots.get_mut(current)?;
        if slot.used + 2 > QUERIES {
            return None;
        }
        let index = slot.used;
        slot.used += 1;
        let depth = slot.open.len() as u8;
        unsafe { gpu.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, slot.pool, index) };
        slot.open.push(GpuOpen { name, begin: index, depth });
        Some((cmd, index))
    })
}

fn gpu_end(cmd: vk::CommandBuffer) {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let Some(gpu) = st.gpu.as_mut() else { return };
        let current = gpu.current;
        let Some(slot) = gpu.slots.get_mut(current) else { return };
        let Some(open) = slot.open.pop() else { return };
        if slot.used >= QUERIES {
            return;
        }
        let index = slot.used;
        slot.used += 1;
        unsafe { gpu.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, slot.pool, index) };
        slot.done.push(GpuDone { name: open.name, begin: open.begin, end: index, depth: open.depth });
    });
}

// ---------------------------------------------------------------- frames and reports
/// Marks the start of a frame (the engine calls it).
pub(crate) fn frame_begin() {
    if !enabled() {
        return;
    }
    STATE.with(|s| s.borrow_mut().frame_start = Some(Instant::now()));
}

/// Marks the end of a frame (the engine calls it): counts it, and prints the report when the interval is up.
pub(crate) fn frame_end() {
    if !enabled() {
        return;
    }
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if let Some(start) = st.frame_start.take() {
            st.frame_cpu_ms += start.elapsed().as_secs_f64() * 1000.0;
        }
        st.frames += 1;
        st.frame += 1;
        if let Some(t) = &st.trace {
            if !t.written && st.frame >= t.first + t.count + 4 {
                write_trace(&mut st);
            }
        }
        let elapsed = st.window_start.elapsed().as_secs_f64();
        if elapsed >= st.interval {
            print_report(&st, elapsed);
            st.stats.clear();
            st.next_order = 0;
            st.frames = 0;
            st.gpu_frames = 0;
            st.frame_cpu_ms = 0.0;
            st.frame_gpu_ms = 0.0;
            st.window_start = Instant::now();
        }
    });
}

fn print_report(st: &State, elapsed: f64) {
    let frames = st.frames.max(1) as f64;
    let gpu_frames = st.gpu_frames.max(1) as f64;
    let frame_ms = elapsed * 1000.0 / frames;
    let mut out = String::new();
    out.push_str(&format!(
        "[profile] {:.1} s, {} frames: {:.2} ms a frame ({:.0} fps) | CPU busy {:.2} ms | GPU busy {:.2} ms\n",
        elapsed,
        st.frames,
        frame_ms,
        1000.0 / frame_ms,
        st.frame_cpu_ms / frames,
        st.frame_gpu_ms / gpu_frames
    ));
    for (kind, title, per) in [(Kind::Gpu, "GPU", gpu_frames), (Kind::Cpu, "CPU", frames)] {
        let mut rows: Vec<(&'static str, &Acc)> = st.stats.iter().filter(|((_, k), _)| *k == kind).map(|((n, _), a)| (*n, a)).collect();
        if rows.is_empty() {
            continue;
        }
        rows.sort_by_key(|(_, a)| a.order);
        out.push_str(&format!("  {title:<44} {:>9} {:>9} {:>7}\n", "ms/frame", "worst", "calls"));
        for (name, acc) in rows {
            let indent = "  ".repeat(acc.depth as usize);
            let label = format!("{indent}{name}");
            out.push_str(&format!(
                "  {label:<44} {:>9.3} {:>9.3} {:>7.1}\n",
                acc.total_ms / per,
                acc.max_ms,
                acc.calls as f64 / per
            ));
        }
    }
    print!("{out}");
    let _ = std::io::stdout().flush();
}

fn write_trace(st: &mut State) {
    let Some(t) = st.trace.as_mut() else { return };
    t.written = true;
    let mut json = String::from("{\"traceEvents\":[\n");
    json.push_str("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":1,\"args\":{\"name\":\"CPU\"}},\n");
    json.push_str("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":1,\"tid\":2,\"args\":{\"name\":\"GPU\"}}");
    for e in &t.events {
        json.push_str(&format!(
            ",\n{{\"name\":\"{}\",\"ph\":\"X\",\"pid\":1,\"tid\":{},\"ts\":{:.3},\"dur\":{:.3}}}",
            e.name,
            if e.gpu { 2 } else { 1 },
            e.start_us,
            e.dur_us
        ));
    }
    json.push_str("\n]}\n");
    match std::fs::write(&t.path, json) {
        Ok(()) => println!("[profile] trace of frames {}..{} written to {}", t.first, t.first + t.count, t.path),
        Err(e) => eprintln!("[profile] {}: {e}", t.path),
    }
    t.events = Vec::new();
}
