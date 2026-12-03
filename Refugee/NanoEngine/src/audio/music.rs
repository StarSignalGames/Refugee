//! [`Music`]: a wav/mp3 streamed from disk.
//!
//! # How streaming works
//! A background thread decodes the file into chunks of PCM and sends them through a small
//! bounded channel, so it never runs far ahead. The OpenAL source gets a *queue* of buffers.
//! Every frame [`Service::update`] runs `pump`, on the thread that owns OpenAL:
//!
//! 1. buffers the source has finished playing are unqueued and become free again,
//! 2. free buffers are filled with the next decoded chunks and queued,
//! 3. if the source ran dry (it stops itself when its queue empties) it is started again.
//!
//! With four buffers of ~0.35 s each there is over a second of slack, so a slow frame does
//! not cause a gap. Seeking restarts the decoder at the new position and drops everything
//! queued; chunks still in flight from before the seek carry an old *generation* number and
//! are thrown away.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::Path;
use std::rc::{Rc, Weak};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError};
use std::thread::JoinHandle;
use std::time::Duration;

use super::al::{self, OpenAl};
use super::decoder::PcmDecoder;
use super::{Core, GameAudio, PlaybackState, Result, Service};

/// Frames decoded per chunk (about 0.37 s at 44.1 kHz).
const CHUNK_FRAMES: usize = 16_384;
/// OpenAL buffers in the source's queue.
const NUM_BUFFERS: usize = 4;
/// Decoded chunks the decoder thread may have waiting.
const CHUNKS_AHEAD: usize = 3;

pub(crate) enum Command {
    /// Continue decoding from `seconds`; chunks from now on carry `generation`.
    Seek { generation: u64, seconds: f64 },
    SetLooping(bool),
    Stop,
}

pub(crate) enum Message {
    Chunk { generation: u64, start_frame: u64, samples: Vec<i16> },
    /// The end of the file was reached (and looping is off).
    End { generation: u64 },
}

/// Decodes ahead of the player until told to stop.
fn decoder_thread(mut decoder: PcmDecoder, commands: Receiver<Command>, out: SyncSender<Message>) {
    let (mut generation, mut looping) = (0u64, false);
    let mut pending: Option<Message> = None;
    let mut at_end = false;
    let mut just_looped = false;

    loop {
        // Commands first, so a seek takes effect promptly.
        loop {
            match commands.try_recv() {
                Ok(Command::Stop) | Err(TryRecvError::Disconnected) => return,
                Ok(Command::SetLooping(l)) => looping = l,
                Ok(Command::Seek { generation: g, seconds }) => {
                    generation = g;
                    pending = None;
                    at_end = false;
                    just_looped = false;
                    if let Err(e) = decoder.seek(seconds) {
                        eprintln!("[audio] {e}");
                        at_end = true;
                        pending = Some(Message::End { generation });
                    }
                }
                Err(TryRecvError::Empty) => break,
            }
        }

        // Deliver what we have; if the player is not ready for it, wait a little.
        if let Some(message) = pending.take() {
            match out.try_send(message) {
                Ok(()) => {}
                Err(TrySendError::Full(message)) => {
                    pending = Some(message);
                    std::thread::sleep(Duration::from_millis(4));
                }
                Err(TrySendError::Disconnected(_)) => return,
            }
            continue;
        }
        if at_end {
            std::thread::sleep(Duration::from_millis(10));
            continue;
        }

        match decoder.read_chunk(CHUNK_FRAMES) {
            Ok(Some(chunk)) => {
                just_looped = false;
                pending = Some(Message::Chunk {
                    generation,
                    start_frame: chunk.start_frame,
                    samples: chunk.samples,
                });
            }
            Ok(None) if looping && !just_looped => {
                // Wrap around. (`just_looped` stops an empty file from spinning forever.)
                just_looped = true;
                if decoder.seek(0.0).is_err() {
                    at_end = true;
                    pending = Some(Message::End { generation });
                }
            }
            Ok(None) => {
                at_end = true;
                pending = Some(Message::End { generation });
            }
            Err(e) => {
                eprintln!("[audio] decoding stopped: {e}");
                at_end = true;
                pending = Some(Message::End { generation });
            }
        }
    }
}

/// A chunk of audio that is in the source's queue.
struct Queued {
    start_frame: u64,
    frames: u64,
}

struct StreamInner {
    core: Rc<Core>,
    source: u32,
    channels: u16,
    sample_rate: u32,
    total_frames: Option<u64>,

    /// Every OpenAL buffer we own.
    buffers: Vec<u32>,
    /// Buffers not currently in the queue.
    free: Vec<u32>,
    /// Chunks in the source's queue, oldest first (parallel to the queue itself).
    queued: VecDeque<Queued>,

    commands: Sender<Command>,
    messages: Receiver<Message>,
    thread: Option<JoinHandle<()>>,
    /// Incremented by every seek; older chunks are discarded.
    generation: u64,

    desired: PlaybackState,
    /// The decoder reached the end of the file; once the queue drains, playback is over.
    ended: bool,
    /// Playback finished by itself: the next `play` starts from the beginning.
    needs_rewind: bool,
    looping: bool,
    volume: f32,
    applied_epoch: u64,
    /// Position (in frames) to report while nothing is queued.
    base_frame: u64,
    /// Frame after the last queued chunk.
    last_end_frame: u64,
}

impl StreamInner {
    fn al(&self) -> Option<&OpenAl> {
        if self.source == 0 { None } else { self.core.al.as_ref() }
    }

    fn format_gain(&self) -> f32 {
        self.volume * self.core.music_volume()
    }

    fn apply_gain(&mut self) {
        self.applied_epoch = self.core.epoch.get();
        let gain = self.format_gain();
        if let Some(al) = self.al() {
            al.source_f(self.source, al::AL_GAIN, gain);
        }
    }

    /// Frame currently being played.
    fn position_frames(&self) -> u64 {
        let Some(al) = self.al() else { return self.base_frame };
        if self.queued.is_empty() {
            return self.base_frame;
        }
        // The offset counts from the start of the queue, across the chunks in it. (They are
        // not necessarily consecutive in the file: looping wraps back to 0.)
        let mut offset = al.get_source_i(self.source, al::AL_SAMPLE_OFFSET).max(0) as u64;
        for chunk in &self.queued {
            if offset < chunk.frames {
                return chunk.start_frame + offset;
            }
            offset -= chunk.frames;
        }
        self.last_end_frame
    }

    /// Recycle finished buffers, queue freshly decoded chunks, and keep the source running.
    fn pump(&mut self) {
        let core = self.core.clone();
        let Some(al) = core.al.as_ref().filter(|_| self.source != 0) else { return };
        let source = self.source;

        // 1. Buffers the source has finished with become free again.
        let processed = al.get_source_i(source, al::AL_BUFFERS_PROCESSED).max(0) as usize;
        if processed > 0 {
            self.free.extend(al.unqueue_buffers(source, processed));
            for _ in 0..processed {
                self.queued.pop_front();
            }
        }

        // 2. Fill free buffers from the decoder thread.
        while !self.free.is_empty() {
            match self.messages.try_recv() {
                Ok(Message::Chunk { generation, .. }) if generation != self.generation => {
                    // From before a seek: discard.
                }
                Ok(Message::Chunk { start_frame, samples, .. }) => {
                    let buffer = self.free.pop().expect("checked non-empty");
                    let frames = (samples.len() / self.channels as usize) as u64;
                    al.buffer_data(buffer, self.channels, &samples, self.sample_rate);
                    al.queue_buffer(source, buffer);
                    self.queued.push_back(Queued { start_frame, frames });
                    self.last_end_frame = start_frame + frames;
                }
                Ok(Message::End { generation }) => {
                    if generation == self.generation {
                        self.ended = true;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.ended = true;
                    break;
                }
            }
        }

        // 3. Start, restart after running dry, or notice that we are done.
        if self.desired == PlaybackState::Playing {
            if !self.queued.is_empty() {
                if al.get_source_i(source, al::AL_SOURCE_STATE) != al::AL_PLAYING {
                    al.play(source);
                }
            } else if self.ended {
                self.desired = PlaybackState::Stopped;
                self.needs_rewind = true;
                self.base_frame = self.last_end_frame;
            }
        }
    }

    /// Drops everything queued and restarts the decoder at `seconds`.
    fn restart_at(&mut self, seconds: f64) {
        self.generation += 1;
        let _ = self.commands.send(Command::Seek { generation: self.generation, seconds });
        if let Some(al) = self.al() {
            al.stop(self.source);
        }
        let count = self.queued.len();
        let recycled = match self.al() {
            Some(al) if count > 0 => al.unqueue_buffers(self.source, count),
            _ => Vec::new(),
        };
        self.free.extend(recycled);
        self.queued.clear();

        let mut frame = (seconds.max(0.0) * self.sample_rate as f64).round() as u64;
        if let Some(total) = self.total_frames {
            frame = frame.min(total);
        }
        self.base_frame = frame;
        self.last_end_frame = frame;
        self.ended = false;
        self.needs_rewind = false;
    }
}

impl Service for StreamInner {
    fn update(&mut self) {
        if self.applied_epoch != self.core.epoch.get() {
            self.apply_gain();
        }
        self.pump();
    }
}

impl Drop for StreamInner {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Stop);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(al) = self.core.al.as_ref().filter(|_| self.source != 0) {
            al.stop(self.source);
            let count = self.queued.len();
            if count > 0 {
                al.unqueue_buffers(self.source, count);
            }
            al.delete_source(self.source);
            for &buffer in &self.buffers {
                al.delete_buffer(buffer);
            }
        }
    }
}

/// A wav or mp3 streamed from disk, for music and other long tracks.
///
/// Only a couple of seconds of audio are held in memory at a time. Dropping the `Music`
/// stops it and ends its decoder thread.
pub struct Music {
    inner: Rc<RefCell<StreamInner>>,
}

impl Music {
    /// Opens `path` (wav or mp3) for streaming. Does not start playing.
    pub fn open(audio: &GameAudio, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let decoder = PcmDecoder::open(path)?;
        let (channels, sample_rate, total_frames) =
            (decoder.channels(), decoder.sample_rate(), decoder.total_frames());
        if audio.core.al.is_none() {
            return Err("audio is not available".into());
        }

        let (command_tx, command_rx) = mpsc::channel();
        let (message_tx, message_rx) = mpsc::sync_channel(CHUNKS_AHEAD);
        let thread = std::thread::Builder::new()
            .name("audio-decoder".into())
            .spawn(move || decoder_thread(decoder, command_rx, message_tx))
            .map_err(|e| format!("could not start the audio decoder thread: {e}"))?;

        println!(
            "[audio] Music opened '{}' ({} Hz, {} ch{})",
            path.display(),
            sample_rate,
            channels,
            total_frames
                .map(|f| format!(", {:.1}s", f as f64 / sample_rate as f64))
                .unwrap_or_default()
        );
        Self::from_stream(audio, channels, sample_rate, total_frames, command_tx, message_rx, Some(thread))
    }

    /// Plays audio produced by something else (such as a video decoder) through the same
    /// OpenAL buffer queue as streamed music. The producer sends interleaved 16-bit chunks
    /// as [`Message::Chunk`] (and [`Message::End`] when done) and must obey
    /// [`Command::Stop`]. `thread`, if any, is joined when the `Music` is dropped.
    pub(crate) fn from_stream(
        audio: &GameAudio,
        channels: u16,
        sample_rate: u32,
        total_frames: Option<u64>,
        command_tx: Sender<Command>,
        message_rx: Receiver<Message>,
        thread: Option<JoinHandle<()>>,
    ) -> Result<Self> {
        let core = audio.core.clone();
        let al = core.al.as_ref().ok_or("audio is not available")?;

        let source = al.gen_source().ok_or("OpenAL has no free source")?;
        let buffers: Vec<u32> = (0..NUM_BUFFERS).filter_map(|_| al.gen_buffer()).collect();
        if buffers.len() != NUM_BUFFERS {
            for &b in &buffers {
                al.delete_buffer(b);
            }
            al.delete_source(source);
            return Err("OpenAL could not create the stream buffers".into());
        }
        // 2D: played at the listener.
        al.source_i(source, al::AL_SOURCE_RELATIVE, al::AL_TRUE);
        al.source_3f(source, al::AL_POSITION, 0.0, 0.0, 0.0);
        al.check("music setup");

        let mut inner = StreamInner {
            core: core.clone(),
            source,
            channels,
            sample_rate,
            total_frames,
            free: buffers.clone(),
            buffers,
            queued: VecDeque::new(),
            commands: command_tx,
            messages: message_rx,
            thread,
            generation: 0,
            desired: PlaybackState::Stopped,
            ended: false,
            needs_rewind: false,
            looping: false,
            volume: 1.0,
            applied_epoch: 0,
            base_frame: 0,
            last_end_frame: 0,
        };
        inner.apply_gain();
        let inner = Rc::new(RefCell::new(inner));
        core.register(Rc::downgrade(&inner) as Weak<RefCell<dyn Service>>);
        Ok(Self { inner })
    }

    /// Plays from the current position (from the start if it had finished or was stopped).
    pub fn play(&self) {
        let mut m = self.inner.borrow_mut();
        match m.desired {
            PlaybackState::Playing => {}
            PlaybackState::Paused => {
                m.desired = PlaybackState::Playing;
                m.pump(); // restarts the source if needed
                if let Some(al) = m.al() {
                    if !m.queued.is_empty() {
                        al.play(m.source);
                    }
                }
            }
            PlaybackState::Stopped => {
                if m.needs_rewind {
                    m.restart_at(0.0);
                }
                m.desired = PlaybackState::Playing;
                m.pump();
            }
        }
    }

    pub fn pause(&self) {
        let mut m = self.inner.borrow_mut();
        if m.desired == PlaybackState::Playing {
            m.desired = PlaybackState::Paused;
            if let Some(al) = m.al() {
                al.pause(m.source);
            }
        }
    }

    /// Stops and rewinds to the start.
    pub fn stop(&self) {
        let mut m = self.inner.borrow_mut();
        m.desired = PlaybackState::Stopped;
        m.restart_at(0.0);
    }

    pub fn state(&self) -> PlaybackState {
        self.inner.borrow().desired
    }

    pub fn is_playing(&self) -> bool {
        self.state() == PlaybackState::Playing
    }

    /// 0.0 (silent) to 1.0 (full); more amplifies. Combined with the music volume.
    pub fn set_volume(&self, volume: f32) {
        let mut m = self.inner.borrow_mut();
        m.volume = volume.max(0.0);
        m.apply_gain();
    }

    pub fn volume(&self) -> f32 {
        self.inner.borrow().volume
    }

    /// When on, the track starts over seamlessly instead of ending.
    pub fn set_looping(&self, looping: bool) {
        let mut m = self.inner.borrow_mut();
        m.looping = looping;
        let _ = m.commands.send(Command::SetLooping(looping));
    }

    pub fn looping(&self) -> bool {
        self.inner.borrow().looping
    }

    /// Jumps to `seconds` from the start, while playing, paused or stopped. The decoder has
    /// to reposition and refill, so playback resumes after a short delay (typically a few
    /// milliseconds). mp3 seeks land on the exact frame.
    pub fn seek(&self, seconds: f64) {
        self.inner.borrow_mut().restart_at(seconds);
    }

    /// Playback position in seconds.
    pub fn position(&self) -> f64 {
        let m = self.inner.borrow();
        m.position_frames() as f64 / m.sample_rate as f64
    }

    /// Length in seconds, if the file states it.
    pub fn duration(&self) -> Option<f64> {
        let m = self.inner.borrow();
        m.total_frames.map(|f| f as f64 / m.sample_rate as f64)
    }
}
