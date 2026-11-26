//! The libav side of video playback: a background thread that opens the file, decodes it and
//! hands finished pictures and audio to the main thread.
//!
//! Video comes out as planar YUV 4:2:0 exactly as the decoder produced it (no RGB conversion
//! on the CPU; the GPU does that). Anything that is not already 4:2:0 is converted to it by
//! `swscale`. Audio is decoded, resampled to 16-bit stereo/mono with `swresample`, and sent
//! in chunks in the format the OpenAL stream queue expects.
//!
//! The decoder runs ahead of playback, but only by a few frames: the channel it sends
//! pictures through is small, so it blocks (politely, still watching for a stop request)
//! until the player has caught up.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender, TryRecvError, TrySendError};
use std::sync::Once;
use std::thread::JoinHandle;
use std::time::Duration;

use ffmpeg_next as ffmpeg;
use ffmpeg::format::{Pixel, Sample, sample::Type as SampleType};
use ffmpeg::software::{resampling, scaling};
use ffmpeg::{ChannelLayout, Packet, codec, color, format, frame, media};

use crate::audio::{Command, Message};
use crate::renderer::YuvColorSpace;

/// Decoded pictures that may wait for the player. Small, to bound memory: a 1080p frame
/// is about 3 MB.
const VIDEO_AHEAD: usize = 8;
/// Audio frames (samples per channel) per chunk sent to OpenAL.
const AUDIO_CHUNK_FRAMES: usize = 8192;

/// One decoded picture: three tightly packed planes (no row padding).
pub(crate) struct VideoFrame {
    /// Presentation time in seconds, from the first frame of the video.
    pub pts: f64,
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
}

pub(crate) struct AudioInfo {
    /// 1 or 2.
    pub channels: u16,
    pub sample_rate: u32,
}

pub(crate) struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration: Option<f64>,
    pub space: YuvColorSpace,
    pub full_range: bool,
    pub audio: Option<AudioInfo>,
}

/// What the main thread keeps to talk to a running decoder.
pub(crate) struct DecoderHandle {
    pub frames: Receiver<VideoFrame>,
    /// Present if the file has audio and it was asked for.
    pub audio: Option<Receiver<Message>>,
    pub commands: Sender<Command>,
    pub thread: JoinHandle<()>,
}

fn init_ffmpeg() -> Result<(), String> {
    static INIT: Once = Once::new();
    let mut result = Ok(());
    INIT.call_once(|| {
        result = ffmpeg::init().map_err(|e| format!("could not initialise FFmpeg: {e}"));
        ffmpeg::log::set_level(ffmpeg::log::Level::Error);
    });
    result
}

/// Opens `path` on a new thread and starts decoding. Returns what the file contains and the
/// handle to receive it. With `want_audio` false the audio track is ignored.
pub(crate) fn spawn(path: &Path, want_audio: bool) -> Result<(VideoInfo, DecoderHandle), String> {
    init_ffmpeg()?;
    let (info_tx, info_rx) = mpsc::channel();
    let (frame_tx, frame_rx) = mpsc::sync_channel(VIDEO_AHEAD);
    let (audio_tx, audio_rx) = mpsc::channel();
    let (command_tx, command_rx) = mpsc::channel();

    let path: PathBuf = path.to_path_buf();
    let thread = std::thread::Builder::new()
        .name("video-decoder".into())
        .spawn(move || {
            let audio_sink = want_audio.then_some(audio_tx);
            if let Err(e) = run(&path, info_tx.clone(), frame_tx, audio_sink, command_rx) {
                // Before the info was sent this is an open failure; afterwards, a mid-stream
                // problem (the stream simply ends).
                let _ = info_tx.send(Err(e.clone()));
                eprintln!("[video] {e}");
            }
        })
        .map_err(|e| format!("could not start the video decoder thread: {e}"))?;

    let info = info_rx
        .recv_timeout(Duration::from_secs(20))
        .map_err(|_| "timed out opening the video".to_string())??;
    let audio = info.audio.is_some().then_some(audio_rx);
    Ok((info, DecoderHandle { frames: frame_rx, audio, commands: command_tx, thread }))
}

/// True once the player asked us to stop (or went away).
fn stop_requested(commands: &Receiver<Command>) -> bool {
    loop {
        match commands.try_recv() {
            Ok(Command::Stop) | Err(TryRecvError::Disconnected) => return true,
            Ok(_) => continue,
            Err(TryRecvError::Empty) => return false,
        }
    }
}

/// Sends a picture, waiting while the player is not ready for it. `false` means stop.
fn send_picture(tx: &SyncSender<VideoFrame>, mut frame: VideoFrame, commands: &Receiver<Command>) -> bool {
    loop {
        match tx.try_send(frame) {
            Ok(()) => return true,
            Err(TrySendError::Full(f)) => {
                frame = f;
                if stop_requested(commands) {
                    return false;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(TrySendError::Disconnected(_)) => return false,
        }
    }
}

/// Copies a plane without the row padding the decoder leaves at the end of each row.
fn pack_plane(frame: &frame::Video, plane: usize) -> Vec<u8> {
    let (width, height) = (frame.plane_width(plane) as usize, frame.plane_height(plane) as usize);
    let (stride, data) = (frame.stride(plane), frame.data(plane));
    let mut out = Vec::with_capacity(width * height);
    for row in 0..height {
        out.extend_from_slice(&data[row * stride..row * stride + width]);
    }
    out
}

fn map_color_space(space: color::Space, height: u32) -> YuvColorSpace {
    match space {
        color::Space::BT709 => YuvColorSpace::Bt709,
        color::Space::BT470BG | color::Space::SMPTE170M => YuvColorSpace::Bt601,
        color::Space::BT2020NCL | color::Space::BT2020CL => YuvColorSpace::Bt2020,
        // Not stated: players assume HD is 709 and SD is 601.
        _ if height >= 720 => YuvColorSpace::Bt709,
        _ => YuvColorSpace::Bt601,
    }
}

struct AudioPipe {
    decoder: ffmpeg::decoder::Audio,
    index: usize,
    resampler: Option<resampling::Context>,
    channels: u16,
    /// Interleaved samples waiting to fill a chunk.
    pending: Vec<i16>,
    frames_sent: u64,
    /// `None` once the player stopped listening.
    tx: Option<Sender<Message>>,
}

impl AudioPipe {
    fn flush_chunks(&mut self, force: bool) {
        let chunk = AUDIO_CHUNK_FRAMES * self.channels as usize;
        while self.pending.len() >= chunk || (force && !self.pending.is_empty()) {
            let take = self.pending.len().min(chunk);
            let samples: Vec<i16> = self.pending.drain(..take).collect();
            let frames = (samples.len() / self.channels as usize) as u64;
            if let Some(tx) = &self.tx {
                let message = Message::Chunk { generation: 0, start_frame: self.frames_sent, samples };
                if tx.send(message).is_err() {
                    self.tx = None;
                }
            }
            self.frames_sent += frames;
        }
    }

    fn take_output(&mut self, out: &frame::Audio) {
        let count = out.samples() * self.channels as usize;
        if count == 0 {
            return;
        }
        let bytes = &out.data(0)[..count * 2];
        self.pending.extend(bytes.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])));
    }

    fn decode_packet(&mut self, packet: &Packet) {
        if self.decoder.send_packet(packet).is_err() {
            return;
        }
        self.drain();
    }

    fn drain(&mut self) {
        let mut decoded = frame::Audio::empty();
        while self.decoder.receive_frame(&mut decoded).is_ok() {
            if decoded.channel_layout().is_empty() {
                decoded.set_channel_layout(ChannelLayout::default(decoded.channels() as i32));
            }
            if self.resampler.is_none() {
                let layout = if self.channels == 1 { ChannelLayout::MONO } else { ChannelLayout::STEREO };
                match resampling::Context::get(
                    decoded.format(),
                    decoded.channel_layout(),
                    decoded.rate(),
                    Sample::I16(SampleType::Packed),
                    layout,
                    decoded.rate(),
                ) {
                    Ok(r) => self.resampler = Some(r),
                    Err(e) => {
                        eprintln!("[video] cannot convert the audio: {e}");
                        self.tx = None;
                        return;
                    }
                }
            }
            let resampler = self.resampler.as_mut().expect("just created");
            let mut out = frame::Audio::empty();
            if resampler.run(&decoded, &mut out).is_ok() {
                self.take_output(&out);
            }
            self.flush_chunks(false);
        }
    }

    /// End of file: finish decoding, drain the resampler and send what is left.
    fn finish(&mut self) {
        let _ = self.decoder.send_eof();
        self.drain();
        let mut tails = Vec::new();
        if let Some(resampler) = self.resampler.as_mut() {
            loop {
                let mut out = frame::Audio::empty();
                if resampler.flush(&mut out).is_err() || out.samples() == 0 {
                    break;
                }
                tails.push(out);
            }
        }
        for out in &tails {
            self.take_output(out);
        }
        self.flush_chunks(true);
        if let Some(tx) = &self.tx {
            let _ = tx.send(Message::End { generation: 0 });
        }
    }
}

struct VideoPipe {
    decoder: ffmpeg::decoder::Video,
    index: usize,
    time_base: f64,
    /// Presentation time of the first frame, subtracted so playback starts at 0.
    first_pts: Option<f64>,
    scaler: Option<(Pixel, u32, u32, scaling::Context)>,
    tx: SyncSender<VideoFrame>,
}

impl VideoPipe {
    /// Decodes a packet and sends every picture it yields. `false` means stop.
    fn decode_packet(&mut self, packet: &Packet, commands: &Receiver<Command>) -> bool {
        if self.decoder.send_packet(packet).is_err() {
            return true; // a damaged packet: skip it
        }
        self.drain(commands)
    }

    fn drain(&mut self, commands: &Receiver<Command>) -> bool {
        let mut decoded = frame::Video::empty();
        while self.decoder.receive_frame(&mut decoded).is_ok() {
            let pts = decoded.pts().or_else(|| decoded.timestamp()).unwrap_or(0) as f64 * self.time_base;
            let first = *self.first_pts.get_or_insert(pts);

            let planes = match decoded.format() {
                // The usual case: already planar 4:2:0, uploaded as it is.
                Pixel::YUV420P | Pixel::YUVJ420P => {
                    [pack_plane(&decoded, 0), pack_plane(&decoded, 1), pack_plane(&decoded, 2)]
                }
                // Anything else (4:2:2, 10-bit, NV12, RGB, ...) is converted to 4:2:0 first.
                other => {
                    let (w, h) = (decoded.width(), decoded.height());
                    let stale = !matches!(&self.scaler, Some((f, sw, sh, _)) if *f == other && *sw == w && *sh == h);
                    if stale {
                        match scaling::Context::get(other, w, h, Pixel::YUV420P, w, h, scaling::Flags::BILINEAR) {
                            Ok(s) => self.scaler = Some((other, w, h, s)),
                            Err(e) => {
                                eprintln!("[video] cannot convert {other:?} frames: {e}");
                                return false;
                            }
                        }
                    }
                    let scaler = &mut self.scaler.as_mut().expect("just created").3;
                    let mut converted = frame::Video::new(Pixel::YUV420P, w, h);
                    if scaler.run(&decoded, &mut converted).is_err() {
                        continue;
                    }
                    [pack_plane(&converted, 0), pack_plane(&converted, 1), pack_plane(&converted, 2)]
                }
            };
            let [y, u, v] = planes;
            if !send_picture(&self.tx, VideoFrame { pts: (pts - first).max(0.0), y, u, v }, commands) {
                return false;
            }
        }
        true
    }
}

/// The decoder thread: probe, send the info, then demux and decode until the end of the
/// file or a stop request.
fn run(
    path: &Path,
    info_tx: Sender<Result<VideoInfo, String>>,
    frame_tx: SyncSender<VideoFrame>,
    audio_tx: Option<Sender<Message>>,
    commands: Receiver<Command>,
) -> Result<(), String> {
    let mut input = format::input(&path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;

    // Video stream.
    let (video_index, video_parameters, video_time_base, fps) = {
        let stream = input
            .streams()
            .best(media::Type::Video)
            .ok_or_else(|| format!("'{}' has no video stream", path.display()))?;
        let rate = stream.avg_frame_rate();
        let fps = if rate.denominator() != 0 { rate.numerator() as f64 / rate.denominator() as f64 } else { 0.0 };
        let tb = stream.time_base();
        (stream.index(), stream.parameters(), tb.numerator() as f64 / tb.denominator().max(1) as f64, fps)
    };
    let decoder = codec::context::Context::from_parameters(video_parameters)
        .and_then(|c| c.decoder().video())
        .map_err(|e| format!("cannot decode the video of '{}': {e}", path.display()))?;
    let (width, height) = (decoder.width(), decoder.height());
    let full_range = decoder.color_range() == color::Range::JPEG
        || matches!(decoder.format(), Pixel::YUVJ420P | Pixel::YUVJ422P | Pixel::YUVJ444P);
    let space = map_color_space(decoder.color_space(), height);

    // Audio stream (optional).
    let mut audio: Option<AudioPipe> = None;
    if audio_tx.is_some() {
        let found = input.streams().best(media::Type::Audio).map(|s| (s.index(), s.parameters()));
        if let Some((index, parameters)) = found {
            match codec::context::Context::from_parameters(parameters).and_then(|c| c.decoder().audio()) {
                Ok(decoder) => {
                    let channels = if decoder.channels() >= 2 { 2 } else { 1 };
                    audio = Some(AudioPipe {
                        decoder,
                        index,
                        resampler: None,
                        channels,
                        pending: Vec::new(),
                        frames_sent: 0,
                        tx: audio_tx,
                    });
                }
                Err(e) => eprintln!("[video] cannot decode the audio of '{}': {e}", path.display()),
            }
        }
    }

    let duration = (input.duration() > 0).then(|| input.duration() as f64 / 1_000_000.0);
    let audio_info = audio.as_ref().map(|a| AudioInfo { channels: a.channels, sample_rate: a.decoder.rate() });
    let _ = info_tx.send(Ok(VideoInfo {
        width,
        height,
        fps,
        duration,
        space,
        full_range,
        audio: audio_info,
    }));

    let mut video = VideoPipe {
        decoder,
        index: video_index,
        time_base: video_time_base,
        first_pts: None,
        scaler: None,
        tx: frame_tx,
    };

    for (stream, packet) in input.packets() {
        if stop_requested(&commands) {
            return Ok(());
        }
        let index = stream.index();
        if index == video.index {
            if !video.decode_packet(&packet, &commands) {
                return Ok(());
            }
        } else if let Some(a) = audio.as_mut().filter(|a| a.index == index) {
            a.decode_packet(&packet);
        }
    }

    // End of file: let both decoders finish what they are holding.
    let _ = video.decoder.send_eof();
    if !video.drain(&commands) {
        return Ok(());
    }
    if let Some(a) = audio.as_mut() {
        a.finish();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn presents() -> Option<PathBuf> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../RefugeeGame/assets/Video/Menu/Presents.mp4");
        p.exists().then_some(p)
    }

    /// Reads from a channel until `done` or the timeout, collecting everything.
    fn collect_frames(handle: &DecoderHandle, count: usize) -> Vec<VideoFrame> {
        let mut frames = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(20);
        while frames.len() < count && Instant::now() < deadline {
            match handle.frames.recv_timeout(Duration::from_millis(200)) {
                Ok(f) => frames.push(f),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        frames
    }

    fn stop(handle: DecoderHandle) {
        let _ = handle.commands.send(Command::Stop);
        let _ = handle.thread.join();
    }

    #[test]
    fn reports_what_the_file_contains() {
        let Some(path) = presents() else { return eprintln!("skipping: Presents.mp4 not found") };
        let (info, handle) = spawn(&path, true).unwrap();
        assert_eq!((info.width, info.height), (1920, 1080));
        assert!((info.fps - 24.0).abs() < 0.01, "fps {}", info.fps);
        assert!(info.duration.is_some_and(|d| (d - 19.26).abs() < 0.1), "{:?}", info.duration);
        assert_eq!(info.space, YuvColorSpace::Bt709);
        assert!(!info.full_range, "TV range");
        let audio = info.audio.as_ref().expect("has audio");
        assert_eq!((audio.channels, audio.sample_rate), (2, 48_000));
        stop(handle);
    }

    #[test]
    fn frames_arrive_as_packed_yuv420_in_time_order() {
        let Some(path) = presents() else { return };
        let (_, handle) = spawn(&path, false).unwrap();
        let frames = collect_frames(&handle, 30);
        assert_eq!(frames.len(), 30);
        for f in &frames {
            assert_eq!(f.y.len(), 1920 * 1080);
            assert_eq!(f.u.len(), 960 * 540);
            assert_eq!(f.v.len(), 960 * 540);
        }
        assert_eq!(frames[0].pts, 0.0);
        for pair in frames.windows(2) {
            let step = pair[1].pts - pair[0].pts;
            assert!((step - 1.0 / 24.0).abs() < 0.005, "frame step {step}");
        }
        // Real pictures, not blank: luma varies, and is within the limited range.
        let y = &frames[20].y;
        let (min, max) = (y.iter().min().unwrap(), y.iter().max().unwrap());
        assert!(max > &(min + 30), "picture should have contrast ({min}..{max})");
        stop(handle);
    }

    #[test]
    fn audio_is_delivered_as_16_bit_chunks_covering_the_whole_track() {
        let Some(path) = presents() else { return };
        let (info, handle) = spawn(&path, true).unwrap();
        let audio = handle.audio.as_ref().expect("audio receiver");
        let (mut frames, mut next_start, mut ended) = (0u64, 0u64, false);
        let deadline = Instant::now() + Duration::from_secs(30);
        while !ended && Instant::now() < deadline {
            // Keep the picture channel drained so the decoder is never blocked on it.
            while handle.frames.try_recv().is_ok() {}
            match audio.recv_timeout(Duration::from_millis(50)) {
                Ok(Message::Chunk { start_frame, samples, .. }) => {
                    assert_eq!(start_frame, next_start, "chunks are contiguous");
                    let n = (samples.len() / 2) as u64;
                    next_start += n;
                    frames += n;
                }
                Ok(Message::End { .. }) => ended = true,
                Err(_) => {}
            }
        }
        assert!(ended, "audio should end");
        let seconds = frames as f64 / 48_000.0;
        let expected = info.duration.unwrap();
        assert!((seconds - expected).abs() < 0.15, "decoded {seconds}s of audio, file is {expected}s");
        stop(handle);
    }

    #[test]
    fn a_missing_or_bad_file_is_an_error() {
        assert!(spawn(Path::new("no/such/video.mp4"), true).is_err());
        let bogus = std::env::temp_dir().join("refugee_not_a_video.mp4");
        std::fs::write(&bogus, b"this is not a video").unwrap();
        assert!(spawn(&bogus, true).is_err());
    }

    #[test]
    fn stopping_ends_the_thread_even_while_it_is_blocked() {
        let Some(path) = presents() else { return };
        let (_, handle) = spawn(&path, false).unwrap();
        // Nobody reads pictures, so the decoder fills the channel and blocks. It must still
        // notice the stop request promptly.
        std::thread::sleep(Duration::from_millis(500));
        let started = Instant::now();
        stop(handle);
        assert!(started.elapsed() < Duration::from_secs(2), "took {:?}", started.elapsed());
    }
}
