//! Decoding wav and mp3 files to 16-bit PCM, chunk by chunk, with seeking.
//!
//! This is plain CPU code with no OpenAL in it, so it can run on a background thread (music
//! streaming) or be drained at once (sound effects).
//!
//! The decode loop is the usual one: read a packet from the container, skip packets of
//! other tracks, decode it, convert the samples. Decoded audio is converted to interleaved
//! `i16`, which every OpenAL implementation accepts; mono stays mono and everything else
//! becomes stereo (the first two channels of surround files are kept).

use std::fs::File;
use std::path::Path;

use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, SeekMode, SeekTo, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::Timestamp;

pub(crate) type DecodeResult<T> = Result<T, String>;

/// A run of decoded audio.
pub(crate) struct PcmChunk {
    /// Index of the first frame of `samples` within the track (a frame is one sample per
    /// channel).
    pub start_frame: u64,
    /// Interleaved 16-bit samples.
    pub samples: Vec<i16>,
}

pub(crate) struct PcmDecoder {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
    track_id: u32,
    /// Seconds per timestamp tick, as numerator / denominator.
    time_base: (f64, f64),
    /// Output channels: 1 or 2.
    channels: u16,
    /// Channels in the source file.
    source_channels: usize,
    sample_rate: u32,
    total_frames: Option<u64>,
    /// Index of the next frame the decoder will produce.
    next_frame: u64,
    /// Frames still to throw away after a seek (to land exactly on the requested frame).
    discard: u64,
    scratch: Vec<i16>,
}

impl PcmDecoder {
    pub fn open(path: &Path) -> DecodeResult<Self> {
        let file = File::open(path).map_err(|e| format!("cannot open '{}': {e}", path.display()))?;
        let stream = MediaSourceStream::new(Box::new(file), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let format = symphonia::default::get_probe()
            .probe(&hint, stream, FormatOptions::default(), MetadataOptions::default())
            .map_err(|e| format!("'{}' is not a supported audio file: {e}", path.display()))?;

        let track = format
            .default_track(TrackType::Audio)
            .ok_or_else(|| format!("'{}' has no audio track", path.display()))?;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .ok_or_else(|| format!("'{}' has no usable audio parameters", path.display()))?;
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|e| format!("cannot decode '{}': {e}", path.display()))?;

        let sample_rate = params
            .sample_rate
            .ok_or_else(|| format!("'{}' does not state a sample rate", path.display()))?;
        let source_channels = params.channels.as_ref().map_or(2, |c| c.count()).max(1);
        let time_base = track
            .time_base
            .map(|t| (t.numer.get() as f64, t.denom.get() as f64))
            .unwrap_or((1.0, sample_rate as f64));
        let (track_id, total_frames) = (track.id, track.num_frames);

        Ok(Self {
            format,
            decoder,
            track_id,
            time_base,
            channels: if source_channels == 1 { 1 } else { 2 },
            source_channels,
            sample_rate,
            total_frames,
            next_frame: 0,
            discard: 0,
            scratch: Vec::new(),
        })
    }

    /// 1 (mono) or 2 (stereo; interleaved).
    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Length in frames, if the file states it (wav always does; mp3 only sometimes).
    pub fn total_frames(&self) -> Option<u64> {
        self.total_frames
    }

    /// Index of the next frame that will be decoded.
    #[allow(dead_code)]
    pub fn next_frame(&self) -> u64 {
        self.next_frame
    }

    /// Decodes at least `min_frames` frames (a little more, as whole packets are decoded).
    /// Returns `None` once the end of the file has been reached.
    pub fn read_chunk(&mut self, min_frames: usize) -> DecodeResult<Option<PcmChunk>> {
        let start_frame = self.next_frame + self.discard;
        let mut samples: Vec<i16> = Vec::with_capacity((min_frames + 2048) * self.channels as usize);
        while samples.len() < min_frames * self.channels as usize {
            if !self.decode_packet(&mut samples)? {
                break;
            }
        }
        if samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(PcmChunk { start_frame, samples }))
    }

    /// Decodes the next packet and appends its samples. Returns `false` at the end of the file.
    fn decode_packet(&mut self, out: &mut Vec<i16>) -> DecodeResult<bool> {
        loop {
            let packet = match self.format.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => return Ok(false),
                // Some mp3 files simply end without a clean marker.
                Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    return Ok(false);
                }
                Err(Error::ResetRequired) => return Ok(false),
                Err(e) => return Err(format!("read error: {e}")),
            };
            if packet.track_id != self.track_id {
                continue;
            }
            match self.decoder.decode(&packet) {
                Ok(decoded) => {
                    decoded.copy_to_vec_interleaved::<i16>(&mut self.scratch);
                    self.append(out);
                    return Ok(true);
                }
                // A damaged packet: skip it and keep going.
                Err(Error::DecodeError(_)) | Err(Error::IoError(_)) => continue,
                Err(e) => return Err(format!("decode error: {e}")),
            }
        }
    }

    /// Moves the decoded samples in `scratch` to `out`, dropping frames that a seek asked us
    /// to skip and folding surround down to stereo.
    fn append(&mut self, out: &mut Vec<i16>) {
        let src = self.source_channels;
        let frames = self.scratch.len() / src;
        let skip = (self.discard as usize).min(frames);
        self.discard -= skip as u64;
        self.next_frame += frames as u64;

        let samples = &self.scratch[skip * src..frames * src];
        if src == self.channels as usize {
            out.extend_from_slice(samples);
        } else {
            for frame in samples.chunks_exact(src) {
                out.extend_from_slice(&frame[..2]);
            }
        }
    }

    /// Moves to `seconds` from the start. The next chunk begins exactly at that frame.
    pub fn seek(&mut self, seconds: f64) -> DecodeResult<()> {
        let rate = self.sample_rate as f64;
        let mut target = (seconds.max(0.0) * rate).round() as u64;
        if let Some(total) = self.total_frames {
            target = target.min(total);
        }
        let ts = (target as f64 / rate * self.time_base.1 / self.time_base.0).round() as i64;
        let seeked = self
            .format
            .seek(
                SeekMode::Accurate,
                SeekTo::Timestamp { ts: Timestamp::new(ts), track_id: self.track_id },
            )
            .map_err(|e| format!("seek failed: {e}"))?;
        self.decoder.reset();

        // Where the container actually put us (at or before the target); decode forward and
        // throw away the difference so we land exactly on the requested frame.
        let actual = (seeked.actual_ts.get().max(0) as f64 * self.time_base.0 / self.time_base.1
            * rate)
            .round() as u64;
        self.next_frame = actual.min(target);
        self.discard = target - self.next_frame;
        Ok(())
    }
}

/// A whole file decoded into memory.
pub(crate) struct DecodedAudio {
    pub samples: Vec<i16>,
    pub channels: u16,
    pub sample_rate: u32,
}

/// Decodes an entire file (for short sounds that are played from memory).
pub(crate) fn decode_all(path: &Path) -> DecodeResult<DecodedAudio> {
    let mut decoder = PcmDecoder::open(path)?;
    let mut samples = Vec::new();
    while let Some(chunk) = decoder.read_chunk(32_768)? {
        samples.extend_from_slice(&chunk.samples);
    }
    if samples.is_empty() {
        return Err(format!("'{}' contains no audio", path.display()));
    }
    Ok(DecodedAudio { samples, channels: decoder.channels(), sample_rate: decoder.sample_rate() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Writes a 16-bit PCM wav whose sample at frame `i` is `ramp(i, channel)`.
    fn write_wav(name: &str, channels: u16, rate: u32, frames: u32, ramp: impl Fn(u32, u16) -> i16) -> PathBuf {
        let mut data = Vec::new();
        for i in 0..frames {
            for c in 0..channels {
                data.extend_from_slice(&ramp(i, c).to_le_bytes());
            }
        }
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
        wav.extend_from_slice(&(channels * 2).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        let path = std::env::temp_dir().join(format!("refugee_audio_test_{name}.wav"));
        std::fs::write(&path, wav).unwrap();
        path
    }

    /// A value that identifies its frame, so we can tell exactly which frame we got.
    fn ramp(i: u32, c: u16) -> i16 {
        ((i % 20_000) as i16) * if c == 0 { 1 } else { -1 }
    }

    #[test]
    fn decodes_a_mono_wav_exactly() {
        let path = write_wav("mono", 1, 22_050, 10_000, ramp);
        let audio = decode_all(&path).unwrap();
        assert_eq!((audio.channels, audio.sample_rate), (1, 22_050));
        assert_eq!(audio.samples.len(), 10_000);
        assert!(audio.samples.iter().enumerate().all(|(i, &s)| s == ramp(i as u32, 0)));
    }

    #[test]
    fn decodes_a_stereo_wav_interleaved() {
        let path = write_wav("stereo", 2, 44_100, 5_000, ramp);
        let audio = decode_all(&path).unwrap();
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.samples.len(), 10_000);
        assert_eq!(&audio.samples[..4], &[0, 0, 1, -1]);
        assert_eq!(audio.samples[2 * 4_321 + 1], -4_321);
    }

    #[test]
    fn chunks_are_contiguous_and_complete() {
        let path = write_wav("chunks", 2, 44_100, 50_000, ramp);
        let mut d = PcmDecoder::open(&path).unwrap();
        assert_eq!(d.total_frames(), Some(50_000));
        let (mut expected_start, mut chunks) = (0u64, 0);
        while let Some(chunk) = d.read_chunk(8_192).unwrap() {
            assert_eq!(chunk.start_frame, expected_start);
            expected_start += (chunk.samples.len() / 2) as u64;
            chunks += 1;
        }
        assert_eq!(expected_start, 50_000);
        assert!(chunks >= 5, "expected several chunks, got {chunks}");
    }

    #[test]
    fn seek_lands_exactly_on_the_requested_frame() {
        let path = write_wav("seek", 2, 40_000, 120_000, ramp);
        let mut d = PcmDecoder::open(&path).unwrap();
        d.read_chunk(4_096).unwrap();
        // 1.25 s at 40 kHz = frame 50 000.
        d.seek(1.25).unwrap();
        let chunk = d.read_chunk(4_096).unwrap().unwrap();
        assert_eq!(chunk.start_frame, 50_000);
        assert_eq!(chunk.samples[0], ramp(50_000, 0));
        assert_eq!(chunk.samples[1], ramp(50_000, 1));
        // Back to the very start.
        d.seek(0.0).unwrap();
        let chunk = d.read_chunk(4_096).unwrap().unwrap();
        assert_eq!((chunk.start_frame, chunk.samples[2]), (0, ramp(1, 0)));
    }

    #[test]
    fn seeking_past_the_end_yields_end_of_stream() {
        let path = write_wav("past_end", 1, 8_000, 8_000, ramp);
        let mut d = PcmDecoder::open(&path).unwrap();
        d.seek(99.0).unwrap();
        assert!(d.read_chunk(1_000).unwrap().is_none());
    }

    #[test]
    fn missing_and_invalid_files_are_errors() {
        assert!(PcmDecoder::open(Path::new("no/such/file.mp3")).is_err());
        let bogus = std::env::temp_dir().join("refugee_audio_test_bogus.mp3");
        std::fs::write(&bogus, b"this is not audio at all, just text").unwrap();
        assert!(PcmDecoder::open(&bogus).is_err());
    }

    /// The real music file shipped with the game (skipped if absent).
    #[test]
    fn decodes_and_seeks_the_theme_mp3() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../RefugeeGame/assets/Music/Menu/ThemeSong.mp3");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let mut d = PcmDecoder::open(&path).unwrap();
        assert!(d.sample_rate() >= 8_000 && d.channels() >= 1);
        println!(
            "ThemeSong.mp3: {} Hz, {} ch, {:?} frames",
            d.sample_rate(),
            d.channels(),
            d.total_frames()
        );
        let first = d.read_chunk(16_384).unwrap().unwrap();
        assert_eq!(first.start_frame, 0);
        assert!(first.samples.iter().any(|&s| s != 0), "decoded audio should not be silence");

        // Seek 20 s in: the next chunk starts at exactly that frame.
        d.seek(20.0).unwrap();
        let chunk = d.read_chunk(16_384).unwrap().unwrap();
        assert_eq!(chunk.start_frame, 20 * d.sample_rate() as u64);
        assert!(!chunk.samples.is_empty());
    }
}
