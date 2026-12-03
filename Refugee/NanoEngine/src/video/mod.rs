//! GameVideo: video playback with FFmpeg, drawn by SmartDraw, with sound through OpenAL.
//!
//! ```ignore
//! let mut video = GameVideo::open(gfx, audio, "intro.mp4")?;
//! video.play();
//! // every frame:
//! video.update(dt);
//! sd.draw_video(&video, video.contain(screen_rect), Color::WHITE);
//! if video.is_finished() { /* next screen */ }
//! ```
//!
//! # How it works
//! * FFmpeg's libav libraries demux and decode on a background thread ([`decoder`]).
//! * Pictures stay in the decoder's native planar YUV and are uploaded as three single-channel
//!   textures; SmartDraw draws them with a YUV shader, so the CPU never converts pixels.
//! * The sound is decoded and resampled to 16-bit PCM and fed into the same OpenAL buffer
//!   queue that streamed music uses, so it follows the master and music volumes.
//! * The audio is the master clock: a picture is shown when the sound has reached its
//!   timestamp, which keeps picture and sound in sync. With no audio, or after the audio has
//!   ended, the clock runs from real time.

mod decoder;

use std::path::Path;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::JoinHandle;

use crate::audio::{Command, Music, PlaybackState};
use crate::renderer::{YuvConversion, YuvTexture};
use crate::{GameAudio, Graphics, Rect};

use decoder::VideoFrame;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct GameVideo {
    frames: Receiver<VideoFrame>,
    commands: Sender<Command>,
    thread: Option<JoinHandle<()>>,
    texture: YuvTexture,
    audio: Option<Music>,
    fps: f64,
    duration: Option<f64>,

    state: PlaybackState,
    /// Media time in seconds: what the viewer is at.
    clock: f64,
    /// The sound has begun to play (so its position can be trusted as the clock).
    audio_started: bool,
    /// A decoded picture that is not due yet.
    pending: Option<VideoFrame>,
    /// The decoder has no more pictures.
    video_ended: bool,
    finished: bool,
    frames_shown: u64,
    warned_upload: bool,
}

impl GameVideo {
    /// Opens a video file (mp4, mkv, webm, anything FFmpeg reads) and starts decoding ahead.
    /// It does not play until [`play`](Self::play). If `audio` has no working device the
    /// video plays silently.
    pub fn open(gfx: &Graphics, audio: &GameAudio, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let (info, handle) = decoder::spawn(path, audio.is_enabled())?;
        let decoder::DecoderHandle { frames, audio: audio_rx, commands, thread } = handle;

        let texture = YuvTexture::new(
            gfx,
            info.width,
            info.height,
            YuvConversion { space: info.space, full_range: info.full_range },
        )?;

        // The sound goes through the OpenAL stream queue. The queue wants a command channel
        // to the producer for seeking and looping; a video has neither, so nobody listens.
        let music = match (audio_rx, &info.audio) {
            (Some(rx), Some(a)) => {
                let (unused_tx, unused_rx) = mpsc::channel();
                drop(unused_rx);
                match Music::from_stream(audio, a.channels, a.sample_rate, None, unused_tx, rx, None) {
                    Ok(m) => Some(m),
                    Err(e) => {
                        eprintln!("[video] playing without sound: {e}");
                        None
                    }
                }
            }
            _ => None,
        };

        println!(
            "[video] opened '{}' ({}x{}, {:.2} fps, {}, {})",
            path.display(),
            info.width,
            info.height,
            info.fps,
            info.duration.map_or("unknown length".into(), |d| format!("{d:.1}s")),
            if music.is_some() { "with sound" } else { "no sound" },
        );

        Ok(Self {
            frames,
            commands,
            thread: Some(thread),
            texture,
            audio: music,
            fps: info.fps,
            duration: info.duration,
            state: PlaybackState::Stopped,
            clock: 0.0,
            audio_started: false,
            pending: None,
            video_ended: false,
            finished: false,
            frames_shown: 0,
            warned_upload: false,
        })
    }

    // ---- information ------------------------------------------------------------------------

    /// Picture size in pixels.
    pub fn size(&self) -> (u32, u32) {
        self.texture.size()
    }

    /// Frames per second the file declares.
    pub fn fps(&self) -> f64 {
        self.fps
    }

    /// Length in seconds, if the file states it.
    pub fn duration(&self) -> Option<f64> {
        self.duration
    }

    pub fn has_audio(&self) -> bool {
        self.audio.is_some()
    }

    /// Playback position in seconds.
    pub fn position(&self) -> f64 {
        self.clock
    }

    pub fn state(&self) -> PlaybackState {
        self.state
    }

    /// Playback reached the end (or [`stop`](Self::stop) was called). A finished video cannot
    /// be played again; open it again to replay.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// How many pictures have been shown so far.
    pub fn frames_shown(&self) -> u64 {
        self.frames_shown
    }

    /// The largest rectangle with this video's aspect ratio that fits inside `target`,
    /// centered in it. Draw into this to avoid stretching the picture.
    pub fn contain(&self, target: Rect) -> Rect {
        contain_rect(target, self.size())
    }

    // ---- control ----------------------------------------------------------------------------

    /// Starts or resumes playback.
    pub fn play(&mut self) {
        if self.finished {
            return;
        }
        self.state = PlaybackState::Playing;
        if let Some(audio) = &self.audio {
            audio.play();
        }
    }

    pub fn pause(&mut self) {
        if self.state == PlaybackState::Playing {
            self.state = PlaybackState::Paused;
            if let Some(audio) = &self.audio {
                audio.pause();
            }
        }
    }

    /// Ends playback now: silences the sound and shuts the decoder down. The video is then
    /// finished.
    pub fn stop(&mut self) {
        self.state = PlaybackState::Stopped;
        self.finished = true;
        self.audio = None; // stops and releases the sound
        let _ = self.commands.send(Command::Stop);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }

    /// Volume of the sound: 0.0 silent, 1.0 full; on top of the music and master volumes.
    pub fn set_volume(&mut self, volume: f32) {
        if let Some(audio) = &self.audio {
            audio.set_volume(volume);
        }
    }

    // ---- per frame --------------------------------------------------------------------------

    /// Advances the clock, picks the picture that is due and uploads it. Call once per frame
    /// with the time since the last frame, before drawing.
    pub fn update(&mut self, dt: f32) {
        if self.state != PlaybackState::Playing {
            return;
        }

        // The clock: the sound's position while it plays; real time without sound or after
        // the sound has ended. Until the sound has really started, wait.
        match &self.audio {
            Some(audio) => {
                if audio.state() == PlaybackState::Playing {
                    let position = audio.position();
                    if position > 0.0 {
                        self.audio_started = true;
                    }
                    if self.audio_started {
                        self.clock = self.clock.max(position);
                    }
                } else if self.audio_started {
                    self.clock += dt as f64;
                }
            }
            None => self.clock += dt as f64,
        }

        // Take every picture that is due; only the newest of them is worth showing.
        let mut due: Option<VideoFrame> = None;
        loop {
            let next = match self.pending.take() {
                Some(frame) => frame,
                None => match self.frames.try_recv() {
                    Ok(frame) => frame,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        self.video_ended = true;
                        break;
                    }
                },
            };
            if next.pts <= self.clock + 0.001 {
                due = Some(next);
            } else {
                self.pending = Some(next);
                break;
            }
        }
        if let Some(frame) = due {
            match self.texture.upload(&frame.y, &frame.u, &frame.v) {
                Ok(()) => self.frames_shown += 1,
                Err(e) if !self.warned_upload => {
                    self.warned_upload = true;
                    eprintln!("[video] cannot show a frame: {e}");
                }
                Err(_) => {}
            }
        }

        // Done when the pictures are used up and the sound has played out.
        if self.video_ended && self.pending.is_none() {
            let sound_done = self.audio.as_ref().is_none_or(|a| a.state() != PlaybackState::Playing);
            if sound_done {
                self.stop();
            }
        }
    }

    /// The picture texture, for `SmartDraw::draw_video`.
    pub(crate) fn texture(&self) -> Option<&YuvTexture> {
        Some(&self.texture)
    }
}

/// The largest rectangle with the aspect ratio of `size` that fits in `target`, centered.
fn contain_rect(target: Rect, size: (u32, u32)) -> Rect {
    let (w, h) = (size.0 as f32, size.1 as f32);
    let scale = (target.w / w).min(target.h / h);
    let (fw, fh) = (w * scale, h * scale);
    Rect::new(target.x + (target.w - fw) * 0.5, target.y + (target.h - fh) * 0.5, fw, fh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contain_letterboxes_and_pillarboxes() {
        // 16:9 video on a 16:9 screen fills it.
        assert_eq!(contain_rect(Rect::new(0.0, 0.0, 1280.0, 720.0), (1920, 1080)), Rect::new(0.0, 0.0, 1280.0, 720.0));
        // On a taller (4:3) screen: full width, bars above and below.
        let r = contain_rect(Rect::new(0.0, 0.0, 800.0, 600.0), (1920, 1080));
        assert!((r.w - 800.0).abs() < 1e-3 && (r.h - 450.0).abs() < 1e-3 && (r.y - 75.0).abs() < 1e-3, "{r:?}");
        // On a wider screen: full height, bars left and right.
        let r = contain_rect(Rect::new(0.0, 0.0, 2000.0, 500.0), (1000, 1000));
        assert!((r.h - 500.0).abs() < 1e-3 && (r.w - 500.0).abs() < 1e-3 && (r.x - 750.0).abs() < 1e-3, "{r:?}");
        // The target's own offset is respected.
        let r = contain_rect(Rect::new(100.0, 50.0, 400.0, 400.0), (200, 100));
        assert!((r.x - 100.0).abs() < 1e-3 && (r.y - 150.0).abs() < 1e-3 && (r.h - 200.0).abs() < 1e-3, "{r:?}");
    }
}

impl Drop for GameVideo {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Stop);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
