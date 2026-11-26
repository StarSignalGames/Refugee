//! [`Sound`] (a clip decoded into memory) and [`Voice`] (one playing instance of it).

use std::cell::RefCell;
use std::path::Path;
use std::rc::{Rc, Weak};

use super::al::{self, OpenAl};
use super::decoder::decode_all;
use super::{Core, GameAudio, PlaybackState, Result, Service};

pub(super) struct SoundData {
    core: Rc<Core>,
    buffer: u32,
    frames: usize,
    channels: u16,
    sample_rate: u32,
}

impl Drop for SoundData {
    fn drop(&mut self) {
        if let Some(al) = &self.core.al {
            al.delete_buffer(self.buffer);
        }
    }
}

/// A wav or mp3 file decoded fully into memory (as 16-bit PCM), ready to play instantly and
/// any number of times at once. For long tracks use [`Music`](super::Music) instead.
///
/// Cloning is cheap; clones share the decoded audio.
#[derive(Clone)]
pub struct Sound {
    data: Rc<SoundData>,
}

impl Sound {
    /// Decodes the file (wav or mp3) and uploads it to OpenAL.
    pub fn load(audio: &GameAudio, path: impl AsRef<Path>) -> Result<Self> {
        let core = audio.core.clone();
        let al = core.al.as_ref().ok_or("audio is not available")?;
        let path = path.as_ref();
        let decoded = decode_all(path)?;
        let buffer = al.gen_buffer().ok_or("OpenAL could not create a buffer")?;
        al.buffer_data(buffer, decoded.channels, &decoded.samples, decoded.sample_rate);
        let frames = decoded.samples.len() / decoded.channels as usize;
        println!(
            "[audio] Sound loaded '{}' ({:.1}s, {} Hz, {} ch)",
            path.display(),
            frames as f32 / decoded.sample_rate as f32,
            decoded.sample_rate,
            decoded.channels
        );
        Ok(Self {
            data: Rc::new(SoundData {
                core,
                buffer,
                frames,
                channels: decoded.channels,
                sample_rate: decoded.sample_rate,
            }),
        })
    }

    /// Length in seconds.
    pub fn duration(&self) -> f32 {
        self.data.frames as f32 / self.data.sample_rate as f32
    }

    pub fn sample_rate(&self) -> u32 {
        self.data.sample_rate
    }

    /// 1 (mono) or 2 (stereo).
    pub fn channels(&self) -> u16 {
        self.data.channels
    }
}

struct VoiceInner {
    core: Rc<Core>,
    /// OpenAL source, or 0 if none could be created (the voice then does nothing).
    source: u32,
    sound: Rc<SoundData>,
    volume: f32,
    applied_epoch: u64,
}

impl VoiceInner {
    fn al(&self) -> Option<&OpenAl> {
        if self.source == 0 { None } else { self.core.al.as_ref() }
    }

    fn apply_gain(&mut self) {
        self.applied_epoch = self.core.epoch.get();
        let gain = self.volume * self.core.sound_volume();
        if let Some(al) = self.al() {
            al.source_f(self.source, al::AL_GAIN, gain);
        }
    }
}

impl Service for VoiceInner {
    fn update(&mut self) {
        if self.applied_epoch != self.core.epoch.get() {
            self.apply_gain();
        }
    }
}

impl Drop for VoiceInner {
    fn drop(&mut self) {
        if let Some(al) = self.al() {
            al.stop(self.source);
            al.source_i(self.source, al::AL_BUFFER, 0);
            al.delete_source(self.source);
        }
        // `sound` is released after the source is gone, so its buffer can be deleted.
    }
}

/// One instance of a [`Sound`], with its own playback position, volume and pitch.
///
/// Dropping the voice stops the sound. To let a sound run to the end without keeping the
/// voice, use [`GameAudio::play_once`].
pub struct Voice {
    inner: Rc<RefCell<VoiceInner>>,
}

impl Voice {
    pub(super) fn new(audio: &GameAudio, sound: &Sound) -> Self {
        let core = audio.core.clone();
        let source = core.al.as_ref().and_then(|al| al.gen_source()).unwrap_or(0);
        let mut inner = VoiceInner {
            core: core.clone(),
            source,
            sound: sound.data.clone(),
            volume: 1.0,
            applied_epoch: 0,
        };
        if let Some(al) = inner.al() {
            al.source_i(source, al::AL_BUFFER, sound.data.buffer as i32);
            // 2D by default: played at the listener, not placed in the world.
            al.source_i(source, al::AL_SOURCE_RELATIVE, al::AL_TRUE);
            al.source_3f(source, al::AL_POSITION, 0.0, 0.0, 0.0);
            al.check("voice setup");
        }
        inner.apply_gain();
        let inner = Rc::new(RefCell::new(inner));
        core.register(Rc::downgrade(&inner) as Weak<RefCell<dyn Service>>);
        Self { inner }
    }

    /// Plays from the current position, or from the start if it had finished.
    pub fn play(&self) {
        let v = self.inner.borrow();
        if let Some(al) = v.al() {
            al.play(v.source);
        }
    }

    pub fn pause(&self) {
        let v = self.inner.borrow();
        if let Some(al) = v.al() {
            al.pause(v.source);
        }
    }

    /// Stops and rewinds to the start.
    pub fn stop(&self) {
        let v = self.inner.borrow();
        if let Some(al) = v.al() {
            al.stop(v.source);
        }
    }

    pub fn state(&self) -> PlaybackState {
        let v = self.inner.borrow();
        match v.al().map(|al| al.get_source_i(v.source, al::AL_SOURCE_STATE)) {
            Some(al::AL_PLAYING) => PlaybackState::Playing,
            Some(al::AL_PAUSED) => PlaybackState::Paused,
            _ => PlaybackState::Stopped,
        }
    }

    pub fn is_playing(&self) -> bool {
        self.state() == PlaybackState::Playing
    }

    /// 0.0 (silent) to 1.0 (full); more amplifies. Combined with the sound-effect volume.
    pub fn set_volume(&self, volume: f32) {
        let mut v = self.inner.borrow_mut();
        v.volume = volume.max(0.0);
        v.apply_gain();
    }

    pub fn volume(&self) -> f32 {
        self.inner.borrow().volume
    }

    /// Playback speed and pitch: 1.0 normal, 2.0 an octave up and twice as fast.
    pub fn set_pitch(&self, pitch: f32) {
        let v = self.inner.borrow();
        if let Some(al) = v.al() {
            al.source_f(v.source, al::AL_PITCH, pitch.max(0.01));
        }
    }

    pub fn set_looping(&self, looping: bool) {
        let v = self.inner.borrow();
        if let Some(al) = v.al() {
            al.source_i(v.source, al::AL_LOOPING, if looping { al::AL_TRUE } else { al::AL_FALSE });
        }
    }

    /// Jumps to `seconds` from the start, instantly (the whole sound is in memory), while
    /// playing or paused.
    pub fn seek(&self, seconds: f32) {
        let v = self.inner.borrow();
        let seconds = seconds.clamp(0.0, v.sound.frames as f32 / v.sound.sample_rate as f32);
        if let Some(al) = v.al() {
            al.source_f(v.source, al::AL_SEC_OFFSET, seconds);
        }
    }

    /// Playback position in seconds.
    pub fn position(&self) -> f32 {
        let v = self.inner.borrow();
        v.al().map_or(0.0, |al| al.get_source_f(v.source, al::AL_SEC_OFFSET))
    }

    pub fn duration(&self) -> f32 {
        let v = self.inner.borrow();
        v.sound.frames as f32 / v.sound.sample_rate as f32
    }

    /// Places the sound in the world (relative to the listener set with
    /// `GameAudio::set_listener_position`). Only mono sounds are positioned by OpenAL.
    pub fn set_position(&self, x: f32, y: f32, z: f32) {
        let v = self.inner.borrow();
        if let Some(al) = v.al() {
            al.source_i(v.source, al::AL_SOURCE_RELATIVE, al::AL_FALSE);
            al.source_3f(v.source, al::AL_POSITION, x, y, z);
        }
    }
}
