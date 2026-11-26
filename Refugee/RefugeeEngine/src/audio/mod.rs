//! GameAudio: sound effects and streamed music through OpenAL.
//!
//! * [`Sound`]: a wav/mp3 decoded fully into memory, for effects. Play it with
//!   [`GameAudio::play`] / [`GameAudio::play_once`]; a playing instance is a [`Voice`].
//! * [`Music`]: a wav/mp3 streamed from disk through a background decoder thread, for long
//!   tracks. Only a few seconds of audio are in memory at any time.
//! * [`GameAudio::start_music`] / [`stop_music`](GameAudio::stop_music): a single looping
//!   background track.
//!
//! Decoding is done by `symphonia`; playback goes through OpenAL, loaded at runtime. Call
//! [`GameAudio::update`] once per frame (the engine does) to keep streams fed.
//!
//! If OpenAL is not available the engine runs with [`GameAudio::disabled`]: loading a sound
//! returns an error and everything else does nothing.
//!
//! The engine opens exactly one `GameAudio`; clone it rather than calling
//! [`GameAudio::new`] again, because OpenAL has a single current context per process.

mod al;
mod decoder;
mod music;
mod sound;

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};

use al::OpenAl;

pub use music::Music;
pub(crate) use music::{Command, Message};
pub use sound::{Sound, Voice};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Whether a sound or music track is playing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackState {
    /// Not playing (never started, stopped, or finished). Playing again starts from the top.
    Stopped,
    Playing,
    Paused,
}

/// Something that needs a little attention every frame.
pub(crate) trait Service {
    fn update(&mut self);
}

/// State shared by every sound, voice and stream.
pub(crate) struct Core {
    pub al: Option<OpenAl>,
    music_volume: Cell<f32>,
    sound_volume: Cell<f32>,
    master_volume: Cell<f32>,
    /// Bumped whenever a volume changes so playing sources refresh their gain.
    pub epoch: Cell<u64>,
    services: RefCell<Vec<Weak<RefCell<dyn Service>>>>,
}

impl Core {
    pub fn music_volume(&self) -> f32 {
        self.music_volume.get()
    }

    pub fn sound_volume(&self) -> f32 {
        self.sound_volume.get()
    }

    pub fn register(&self, service: Weak<RefCell<dyn Service>>) {
        self.services.borrow_mut().push(service);
    }
}

/// The audio system. Cloning is cheap; clones share the same device.
#[derive(Clone)]
pub struct GameAudio {
    core: Rc<Core>,
    /// Fire-and-forget voices, kept until they finish.
    detached: Rc<RefCell<Vec<Voice>>>,
    /// The current background music and the file it came from.
    background: Rc<RefCell<Option<(PathBuf, Music)>>>,
}

impl GameAudio {
    /// Opens the default audio device.
    pub fn new() -> Result<Self> {
        let al = OpenAl::open()?;
        println!("[audio] {}", al.description);
        Ok(Self::with_backend(Some(al)))
    }

    /// An audio system that does nothing (used when no audio device is available).
    pub fn disabled() -> Self {
        Self::with_backend(None)
    }

    fn with_backend(al: Option<OpenAl>) -> Self {
        Self {
            core: Rc::new(Core {
                al,
                music_volume: Cell::new(1.0),
                sound_volume: Cell::new(1.0),
                master_volume: Cell::new(1.0),
                epoch: Cell::new(0),
                services: RefCell::new(Vec::new()),
            }),
            detached: Rc::default(),
            background: Rc::default(),
        }
    }

    /// Whether there is a working audio device behind this.
    pub fn is_enabled(&self) -> bool {
        self.core.al.is_some()
    }

    /// Keeps streams fed and cleans up finished one-shot sounds. The engine calls this
    /// every frame.
    pub fn update(&self) {
        // Collect first so no registry borrow is held while services run.
        let services: Vec<Rc<RefCell<dyn Service>>> = {
            let mut list = self.core.services.borrow_mut();
            list.retain(|w| w.strong_count() > 0);
            list.iter().filter_map(Weak::upgrade).collect()
        };
        for service in services {
            service.borrow_mut().update();
        }
        self.detached.borrow_mut().retain(|v| v.state() != PlaybackState::Stopped);
    }

    // ---- volume -------------------------------------------------------------------------

    /// Overall volume, 0.0 (silent) to 1.0 or more.
    pub fn set_master_volume(&self, volume: f32) {
        let volume = volume.max(0.0);
        self.core.master_volume.set(volume);
        if let Some(al) = &self.core.al {
            al.listener_gain(volume);
        }
    }

    pub fn master_volume(&self) -> f32 {
        self.core.master_volume.get()
    }

    /// Volume of all [`Music`], on top of the master volume.
    pub fn set_music_volume(&self, volume: f32) {
        self.core.music_volume.set(volume.max(0.0));
        self.core.epoch.set(self.core.epoch.get() + 1);
    }

    /// Volume of all [`Sound`] effects, on top of the master volume.
    pub fn set_sound_volume(&self, volume: f32) {
        self.core.sound_volume.set(volume.max(0.0));
        self.core.epoch.set(self.core.epoch.get() + 1);
    }

    // ---- sound effects --------------------------------------------------------------------

    /// A new voice for `sound`, not started yet.
    pub fn voice(&self, sound: &Sound) -> Voice {
        Voice::new(self, sound)
    }

    /// Starts `sound` and returns its voice. Keep the voice to control it; dropping it stops
    /// the sound.
    pub fn play(&self, sound: &Sound) -> Voice {
        let voice = self.voice(sound);
        voice.play();
        voice
    }

    /// Plays `sound` once at `volume` and forgets about it: it finishes on its own.
    pub fn play_once(&self, sound: &Sound, volume: f32) {
        let voice = self.voice(sound);
        voice.set_volume(volume);
        voice.play();
        self.detached.borrow_mut().push(voice);
    }

    // ---- background music -----------------------------------------------------------------

    /// Starts `path` as the looping background music, replacing whatever was playing.
    /// Starting the track that is already playing does nothing, so states can call this
    /// freely when they are entered.
    pub fn start_music(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some((current, music)) = &*self.background.borrow() {
            if current == path && music.state() != PlaybackState::Stopped {
                return Ok(());
            }
        }
        self.stop_music();
        let music = Music::open(self, path)?;
        music.set_looping(true);
        music.play();
        println!("[audio] music: {}", path.display());
        *self.background.borrow_mut() = Some((path.to_path_buf(), music));
        Ok(())
    }

    /// Stops and releases the background music.
    pub fn stop_music(&self) {
        // Take it out first so the stream is dropped (and its decoder thread joined) after
        // the borrow ends.
        let old = self.background.borrow_mut().take();
        drop(old);
    }

    /// The background music, if any, for seeking, pausing and so on.
    pub fn background_music(&self) -> Option<std::cell::Ref<'_, Music>> {
        std::cell::Ref::filter_map(self.background.borrow(), |b| b.as_ref().map(|(_, m)| m)).ok()
    }

    // ---- listener (for positioned sounds) ---------------------------------------------------

    /// Where the listener is. Only sounds given a position with `Voice::set_position`
    /// (and mono sounds; OpenAL does not position stereo) are affected.
    pub fn set_listener_position(&self, x: f32, y: f32, z: f32) {
        if let Some(al) = &self.core.al {
            al.listener_position(x, y, z);
        }
    }

    /// Which way the listener faces (`at`) and which way is up (`up`).
    pub fn set_listener_orientation(&self, at: [f32; 3], up: [f32; 3]) {
        if let Some(al) = &self.core.al {
            al.listener_orientation(at, up);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// OpenAL has one process-wide current context, so tests that open a device must not
    /// overlap (the game itself only ever opens one).
    static AUDIO_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Opens real audio (silenced: master volume 0), or skips the test if there is no device.
    /// Hold the returned guard for the whole test.
    fn audio_or_skip() -> Option<(std::sync::MutexGuard<'static, ()>, GameAudio)> {
        let guard = AUDIO_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        match GameAudio::new() {
            Ok(a) => {
                a.set_master_volume(0.0);
                Some((guard, a))
            }
            Err(e) => {
                eprintln!("skipping: no audio ({e})");
                None
            }
        }
    }

    /// Runs `audio.update()` for `seconds` of real time.
    fn run_for(audio: &GameAudio, seconds: f64) {
        let start = Instant::now();
        while start.elapsed().as_secs_f64() < seconds {
            audio.update();
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn theme() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../RefugeeGame/assets/Music/Menu/ThemeSong.mp3")
    }

    fn write_tone(name: &str, seconds: f32) -> PathBuf {
        let rate = 22_050u32;
        let frames = (rate as f32 * seconds) as u32;
        let mut data = Vec::new();
        for i in 0..frames {
            let s = ((i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * 8_000.0) as i16;
            data.extend_from_slice(&s.to_le_bytes());
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        let path = std::env::temp_dir().join(format!("refugee_audio_tone_{name}.wav"));
        std::fs::write(&path, wav).unwrap();
        path
    }

    #[test]
    fn a_sound_plays_to_the_end_and_stops() {
        let Some((_guard, audio)) = audio_or_skip() else { return };
        let sound = Sound::load(&audio, write_tone("short", 0.4)).unwrap();
        assert!((sound.duration() - 0.4).abs() < 0.01);

        let voice = audio.play(&sound);
        assert_eq!(voice.state(), PlaybackState::Playing);
        run_for(&audio, 0.15);
        let p = voice.position();
        assert!(p > 0.05 && p < 0.4, "position {p}");
        voice.pause();
        assert_eq!(voice.state(), PlaybackState::Paused);
        voice.seek(0.3);
        assert!((voice.position() - 0.3).abs() < 0.02, "seeked to {}", voice.position());
        voice.play();
        run_for(&audio, 0.4);
        assert_eq!(voice.state(), PlaybackState::Stopped, "should have finished");
    }

    #[test]
    fn play_once_cleans_up_after_itself() {
        let Some((_guard, audio)) = audio_or_skip() else { return };
        let sound = Sound::load(&audio, write_tone("once", 0.2)).unwrap();
        audio.play_once(&sound, 0.5);
        audio.play_once(&sound, 0.5);
        assert_eq!(audio.detached.borrow().len(), 2);
        run_for(&audio, 0.5);
        assert_eq!(audio.detached.borrow().len(), 0);
    }

    #[test]
    fn music_streams_from_disk_with_a_moving_position() {
        let Some((_guard, audio)) = audio_or_skip() else { return };
        if !theme().exists() {
            return eprintln!("skipping: theme not found");
        }
        let music = Music::open(&audio, theme()).unwrap();
        assert!(music.duration().is_some_and(|d| d > 60.0), "{:?}", music.duration());
        assert_eq!(music.state(), PlaybackState::Stopped);
        music.play();
        run_for(&audio, 1.0);
        assert_eq!(music.state(), PlaybackState::Playing);
        let p = music.position();
        assert!(p > 0.5 && p < 1.6, "after ~1 s the position was {p}");

        // Pausing freezes the position.
        music.pause();
        let frozen = music.position();
        run_for(&audio, 0.3);
        assert_eq!(music.state(), PlaybackState::Paused);
        assert!((music.position() - frozen).abs() < 0.02);

        // Seeking while playing jumps there and keeps going.
        music.seek(120.0);
        music.play();
        run_for(&audio, 0.8);
        let p = music.position();
        assert!(p > 120.2 && p < 121.5, "after seek the position was {p}");
        assert_eq!(music.state(), PlaybackState::Playing);

        // Stopping rewinds.
        music.stop();
        assert_eq!(music.state(), PlaybackState::Stopped);
        assert!(music.position() < 0.01);
        music.play();
        run_for(&audio, 0.5);
        assert!(music.position() > 0.1 && music.position() < 1.0, "{}", music.position());
    }

    #[test]
    fn music_loops_and_finishes() {
        let Some((_guard, audio)) = audio_or_skip() else { return };
        let music = Music::open(&audio, write_tone("loop", 0.5)).unwrap();
        // Without looping it plays out and stops by itself.
        music.play();
        run_for(&audio, 1.2);
        assert_eq!(music.state(), PlaybackState::Stopped);
        // With looping it keeps going well past its length.
        music.set_looping(true);
        music.play();
        run_for(&audio, 1.5);
        assert_eq!(music.state(), PlaybackState::Playing);
        assert!(music.position() < 0.51, "position wraps around: {}", music.position());
    }

    #[test]
    fn background_music_is_idempotent_and_stoppable() {
        let Some((_guard, audio)) = audio_or_skip() else { return };
        if !theme().exists() {
            return eprintln!("skipping: theme not found");
        }
        audio.start_music(theme()).unwrap();
        run_for(&audio, 0.5);
        let p1 = audio.background_music().unwrap().position();
        // Asking for the same track again must not restart it.
        audio.start_music(theme()).unwrap();
        run_for(&audio, 0.3);
        let p2 = audio.background_music().unwrap().position();
        assert!(p2 > p1, "music restarted: {p1} -> {p2}");
        audio.stop_music();
        assert!(audio.background_music().is_none());
    }

    #[test]
    fn a_missing_file_is_an_error_not_a_crash() {
        let Some((_guard, audio)) = audio_or_skip() else { return };
        assert!(Sound::load(&audio, "no/such.wav").is_err());
        assert!(Music::open(&audio, "no/such.mp3").is_err());
        assert!(audio.start_music("no/such.mp3").is_err());
    }

    #[test]
    fn disabled_audio_is_inert() {
        let audio = GameAudio::disabled();
        assert!(!audio.is_enabled());
        assert!(Sound::load(&audio, theme()).is_err());
        assert!(audio.start_music(theme()).is_err());
        audio.update();
        audio.stop_music();
    }
}
