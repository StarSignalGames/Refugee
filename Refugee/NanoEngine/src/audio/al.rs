//! A minimal OpenAL 1.1 binding, loaded at runtime.
//!
//! The OpenAL library (`OpenAL32.dll` on Windows) is opened with `libloading` and only the
//! handful of functions we use are looked up, so there is nothing to link at build time. If
//! the library is missing, [`OpenAl::open`] fails and the game runs without sound.
//!
//! All calls must be made from one thread (the one that opened the device).

use std::ffi::{CStr, c_char, c_void};

use libloading::Library;

// ---- constants (from al.h / alc.h) ---------------------------------------------------------

pub const AL_FALSE: i32 = 0;
pub const AL_TRUE: i32 = 1;
pub const AL_SOURCE_RELATIVE: i32 = 0x0202;
pub const AL_PITCH: i32 = 0x1003;
pub const AL_POSITION: i32 = 0x1004;
pub const AL_LOOPING: i32 = 0x1007;
pub const AL_BUFFER: i32 = 0x1009;
pub const AL_GAIN: i32 = 0x100A;
pub const AL_ORIENTATION: i32 = 0x100F;
pub const AL_SOURCE_STATE: i32 = 0x1010;
pub const AL_PLAYING: i32 = 0x1012;
pub const AL_PAUSED: i32 = 0x1013;
pub const AL_BUFFERS_PROCESSED: i32 = 0x1016;
pub const AL_SEC_OFFSET: i32 = 0x1024;
pub const AL_SAMPLE_OFFSET: i32 = 0x1025;
pub const AL_VENDOR: i32 = 0xB001;
pub const AL_VERSION: i32 = 0xB002;
pub const AL_RENDERER: i32 = 0xB003;
pub const AL_FORMAT_MONO16: i32 = 0x1101;
pub const AL_FORMAT_STEREO16: i32 = 0x1103;

// ---- function signatures ---------------------------------------------------------------------

type AlcOpenDevice = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type AlcCloseDevice = unsafe extern "C" fn(*mut c_void) -> c_char;
type AlcCreateContext = unsafe extern "C" fn(*mut c_void, *const i32) -> *mut c_void;
type AlcMakeContextCurrent = unsafe extern "C" fn(*mut c_void) -> c_char;
type AlcDestroyContext = unsafe extern "C" fn(*mut c_void);
type AlGetError = unsafe extern "C" fn() -> i32;
type AlGetString = unsafe extern "C" fn(i32) -> *const c_char;
type AlGen = unsafe extern "C" fn(i32, *mut u32);
type AlDelete = unsafe extern "C" fn(i32, *const u32);
type AlBufferData = unsafe extern "C" fn(u32, i32, *const c_void, i32, i32);
type AlSourcei = unsafe extern "C" fn(u32, i32, i32);
type AlSourcef = unsafe extern "C" fn(u32, i32, f32);
type AlSource3f = unsafe extern "C" fn(u32, i32, f32, f32, f32);
type AlGetSourcei = unsafe extern "C" fn(u32, i32, *mut i32);
type AlGetSourcef = unsafe extern "C" fn(u32, i32, *mut f32);
type AlSourceCmd = unsafe extern "C" fn(u32);
type AlQueue = unsafe extern "C" fn(u32, i32, *const u32);
type AlUnqueue = unsafe extern "C" fn(u32, i32, *mut u32);
type AlListenerf = unsafe extern "C" fn(i32, f32);
type AlListener3f = unsafe extern "C" fn(i32, f32, f32, f32);
type AlListenerfv = unsafe extern "C" fn(i32, *const f32);

/// An open OpenAL device with its context made current.
pub struct OpenAl {
    alc_close_device: AlcCloseDevice,
    alc_make_context_current: AlcMakeContextCurrent,
    alc_destroy_context: AlcDestroyContext,
    al_get_error: AlGetError,
    al_gen_sources: AlGen,
    al_delete_sources: AlDelete,
    al_gen_buffers: AlGen,
    al_delete_buffers: AlDelete,
    al_buffer_data: AlBufferData,
    al_sourcei: AlSourcei,
    al_sourcef: AlSourcef,
    al_source3f: AlSource3f,
    al_get_sourcei: AlGetSourcei,
    al_get_sourcef: AlGetSourcef,
    al_source_play: AlSourceCmd,
    al_source_pause: AlSourceCmd,
    al_source_stop: AlSourceCmd,
    al_source_queue_buffers: AlQueue,
    al_source_unqueue_buffers: AlUnqueue,
    al_listenerf: AlListenerf,
    al_listener3f: AlListener3f,
    al_listenerfv: AlListenerfv,
    device: *mut c_void,
    context: *mut c_void,
    /// "vendor / renderer / version", for the log.
    pub description: String,
    /// Keeps the library loaded; the function pointers above are only valid while it is.
    _lib: Library,
}

fn symbol<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
    // SAFETY: `T` is the function pointer type declared for this symbol above.
    unsafe {
        lib.get::<T>(name).map(|s| *s).map_err(|e| {
            format!("OpenAL is missing {}: {e}", String::from_utf8_lossy(&name[..name.len() - 1]))
        })
    }
}

impl OpenAl {
    /// Loads OpenAL, opens the default output device and makes a context current.
    pub fn open() -> Result<Self, String> {
        let names: &[&str] = if cfg!(windows) {
            &["OpenAL32.dll", "soft_oal.dll"]
        } else if cfg!(target_os = "macos") {
            &["/System/Library/Frameworks/OpenAL.framework/OpenAL"]
        } else {
            &["libopenal.so.1", "libopenal.so"]
        };
        // SAFETY: loading a shared library runs its initialisers; OpenAL is a normal library.
        let lib = names
            .iter()
            .find_map(|&n| unsafe { Library::new(n) }.ok())
            .ok_or_else(|| format!("could not load OpenAL (tried {})", names.join(", ")))?;

        let alc_open_device: AlcOpenDevice = symbol(&lib, b"alcOpenDevice\0")?;
        let alc_create_context: AlcCreateContext = symbol(&lib, b"alcCreateContext\0")?;
        let al_get_string: AlGetString = symbol(&lib, b"alGetString\0")?;

        // SAFETY: plain OpenAL calls with valid arguments.
        let (device, context) = unsafe {
            let device = alc_open_device(std::ptr::null());
            if device.is_null() {
                return Err("OpenAL could not open an audio output device".into());
            }
            let context = alc_create_context(device, std::ptr::null());
            if context.is_null() {
                let close: AlcCloseDevice = symbol(&lib, b"alcCloseDevice\0")?;
                close(device);
                return Err("OpenAL could not create a context".into());
            }
            (device, context)
        };

        let mut al = Self {
            alc_close_device: symbol(&lib, b"alcCloseDevice\0")?,
            alc_make_context_current: symbol(&lib, b"alcMakeContextCurrent\0")?,
            alc_destroy_context: symbol(&lib, b"alcDestroyContext\0")?,
            al_get_error: symbol(&lib, b"alGetError\0")?,
            al_gen_sources: symbol(&lib, b"alGenSources\0")?,
            al_delete_sources: symbol(&lib, b"alDeleteSources\0")?,
            al_gen_buffers: symbol(&lib, b"alGenBuffers\0")?,
            al_delete_buffers: symbol(&lib, b"alDeleteBuffers\0")?,
            al_buffer_data: symbol(&lib, b"alBufferData\0")?,
            al_sourcei: symbol(&lib, b"alSourcei\0")?,
            al_sourcef: symbol(&lib, b"alSourcef\0")?,
            al_source3f: symbol(&lib, b"alSource3f\0")?,
            al_get_sourcei: symbol(&lib, b"alGetSourcei\0")?,
            al_get_sourcef: symbol(&lib, b"alGetSourcef\0")?,
            al_source_play: symbol(&lib, b"alSourcePlay\0")?,
            al_source_pause: symbol(&lib, b"alSourcePause\0")?,
            al_source_stop: symbol(&lib, b"alSourceStop\0")?,
            al_source_queue_buffers: symbol(&lib, b"alSourceQueueBuffers\0")?,
            al_source_unqueue_buffers: symbol(&lib, b"alSourceUnqueueBuffers\0")?,
            al_listenerf: symbol(&lib, b"alListenerf\0")?,
            al_listener3f: symbol(&lib, b"alListener3f\0")?,
            al_listenerfv: symbol(&lib, b"alListenerfv\0")?,
            device,
            context,
            description: String::new(),
            _lib: lib,
        };

        // SAFETY: the context was just created for this device.
        unsafe {
            if (al.alc_make_context_current)(context) == 0 {
                return Err("OpenAL could not activate its context".into());
            }
        }
        let text = |what: i32| {
            // SAFETY: alGetString returns a static NUL-terminated string (or null).
            let p = unsafe { al_get_string(what) };
            if p.is_null() {
                String::new()
            } else {
                unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
            }
        };
        al.description =
            format!("{} / {} / OpenAL {}", text(AL_VENDOR), text(AL_RENDERER), text(AL_VERSION));
        Ok(al)
    }

    /// Reports (and clears) a pending OpenAL error, tagged with what we were doing.
    pub fn check(&self, what: &str) {
        // SAFETY: valid call with a current context.
        let err = unsafe { (self.al_get_error)() };
        if err != 0 {
            eprintln!("[audio] OpenAL error 0x{err:04X} during {what}");
        }
    }

    // ---- sources and buffers --------------------------------------------------------------

    /// A new source, or `None` if the implementation is out of sources.
    pub fn gen_source(&self) -> Option<u32> {
        let mut id = 0u32;
        // SAFETY: writes one id.
        unsafe { (self.al_gen_sources)(1, &mut id) };
        let ok = id != 0 && unsafe { (self.al_get_error)() } == 0;
        ok.then_some(id)
    }

    pub fn delete_source(&self, id: u32) {
        // SAFETY: deleting one source id.
        unsafe { (self.al_delete_sources)(1, &id) };
    }

    pub fn gen_buffer(&self) -> Option<u32> {
        let mut id = 0u32;
        // SAFETY: writes one id.
        unsafe { (self.al_gen_buffers)(1, &mut id) };
        let ok = id != 0 && unsafe { (self.al_get_error)() } == 0;
        ok.then_some(id)
    }

    pub fn delete_buffer(&self, id: u32) {
        // SAFETY: deleting one buffer id (it must not be attached to a source).
        unsafe { (self.al_delete_buffers)(1, &id) };
    }

    /// Uploads 16-bit PCM (`channels` is 1 or 2) into `buffer`; OpenAL copies the data.
    pub fn buffer_data(&self, buffer: u32, channels: u16, samples: &[i16], sample_rate: u32) {
        let format = if channels == 1 { AL_FORMAT_MONO16 } else { AL_FORMAT_STEREO16 };
        // SAFETY: pointer and byte length describe `samples`.
        unsafe {
            (self.al_buffer_data)(
                buffer,
                format,
                samples.as_ptr().cast(),
                std::mem::size_of_val(samples) as i32,
                sample_rate as i32,
            );
        }
        self.check("alBufferData");
    }

    pub fn queue_buffer(&self, source: u32, buffer: u32) {
        // SAFETY: queues one buffer.
        unsafe { (self.al_source_queue_buffers)(source, 1, &buffer) };
        self.check("alSourceQueueBuffers");
    }

    /// Removes the `count` oldest processed buffers from the source's queue and returns them.
    pub fn unqueue_buffers(&self, source: u32, count: usize) -> Vec<u32> {
        let mut ids = vec![0u32; count];
        // SAFETY: `ids` has room for `count` ids.
        unsafe { (self.al_source_unqueue_buffers)(source, count as i32, ids.as_mut_ptr()) };
        self.check("alSourceUnqueueBuffers");
        ids
    }

    // ---- source properties ------------------------------------------------------------------

    pub fn source_i(&self, source: u32, param: i32, value: i32) {
        // SAFETY: plain setter.
        unsafe { (self.al_sourcei)(source, param, value) };
    }

    pub fn source_f(&self, source: u32, param: i32, value: f32) {
        // SAFETY: plain setter.
        unsafe { (self.al_sourcef)(source, param, value) };
    }

    pub fn source_3f(&self, source: u32, param: i32, x: f32, y: f32, z: f32) {
        // SAFETY: plain setter.
        unsafe { (self.al_source3f)(source, param, x, y, z) };
    }

    pub fn get_source_i(&self, source: u32, param: i32) -> i32 {
        let mut value = 0;
        // SAFETY: writes one int.
        unsafe { (self.al_get_sourcei)(source, param, &mut value) };
        value
    }

    pub fn get_source_f(&self, source: u32, param: i32) -> f32 {
        let mut value = 0.0;
        // SAFETY: writes one float.
        unsafe { (self.al_get_sourcef)(source, param, &mut value) };
        value
    }

    pub fn play(&self, source: u32) {
        // SAFETY: plain command.
        unsafe { (self.al_source_play)(source) };
    }

    pub fn pause(&self, source: u32) {
        // SAFETY: plain command.
        unsafe { (self.al_source_pause)(source) };
    }

    pub fn stop(&self, source: u32) {
        // SAFETY: plain command.
        unsafe { (self.al_source_stop)(source) };
    }

    // ---- listener ---------------------------------------------------------------------------

    pub fn listener_gain(&self, gain: f32) {
        // SAFETY: plain setter.
        unsafe { (self.al_listenerf)(AL_GAIN, gain) };
    }

    pub fn listener_position(&self, x: f32, y: f32, z: f32) {
        // SAFETY: plain setter.
        unsafe { (self.al_listener3f)(AL_POSITION, x, y, z) };
    }

    /// `at` is the direction the listener faces, `up` its up vector.
    pub fn listener_orientation(&self, at: [f32; 3], up: [f32; 3]) {
        let values = [at[0], at[1], at[2], up[0], up[1], up[2]];
        // SAFETY: reads six floats.
        unsafe { (self.al_listenerfv)(AL_ORIENTATION, values.as_ptr()) };
    }
}

impl Drop for OpenAl {
    fn drop(&mut self) {
        // SAFETY: tears down the context and device we created, in the required order.
        unsafe {
            (self.alc_make_context_current)(std::ptr::null_mut());
            (self.alc_destroy_context)(self.context);
            (self.alc_close_device)(self.device);
        }
    }
}
