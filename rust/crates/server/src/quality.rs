//! What a media file is and how good it looks and sounds (a port of `backend/quality_detector.py`).
//!
//! * `probe_metadata` reads the container and its streams with ffprobe: size as shown (turned for phone videos), frame
//!   rate, duration (from the container, else from the streams), codecs, bit rates and the audio's rate and channels.
//! * `analyze_frames` measures 16 keyframes (sharpness, sensor noise, compression blocks, contrast, exposure, colour)
//!   with numpy's exact arithmetic (`npy`), so the scores match what the Python showed.
//! * `analyze_audio_ebur128` and `analyze_audio_noise` measure loudness and noise.
//! * `report` (behind `POST /api/quality/analyze`) puts it all together with suggested fixes and a 0..100 score.

use std::path::Path;
use std::time::Duration;

use serde::Serialize;
use serde_json::{Value, json};

use crate::config::Config;
use crate::media::display_rotation;
use crate::npy;
use crate::tools;
use crate::util::{py_clamp, py_float, py_float_str, py_max, py_min, py_round};

/// Container and stream facts (quality_detector.VideoMetadata, same field order for the JSON).
#[derive(Clone, Debug, Serialize)]
pub struct VideoMetadata {
    pub width: i64,
    pub height: i64,
    pub aspect_ratio: String,
    pub is_portrait: bool,
    pub fps: f64,
    pub duration: f64,
    pub vcodec: String,
    pub acodec: String,
    pub pix_fmt: String,
    pub bitrate_kbps: i64,
    pub size_bytes: u64,
    pub color_primaries: String,
    pub color_transfer: String,
    pub has_video: bool,
    pub has_audio: bool,
    pub audio_sample_rate: i64,
    pub audio_channels: i64,
    pub audio_bitrate_kbps: i64,
}

impl Default for VideoMetadata {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            aspect_ratio: "16:9".into(),
            is_portrait: false,
            fps: 30.0,
            duration: 0.0,
            vcodec: String::new(),
            acodec: String::new(),
            pix_fmt: "yuv420p".into(),
            bitrate_kbps: 0,
            size_bytes: 0,
            color_primaries: "bt709".into(),
            color_transfer: "bt709".into(),
            has_video: false,
            has_audio: false,
            audio_sample_rate: 44100,
            audio_channels: 2,
            audio_bitrate_kbps: 0,
        }
    }
}

fn parse_rate(v: Option<&Value>) -> f64 {
    let text = v.map(crate::util::py_str).unwrap_or_default();
    let Some((n, d)) = text.split_once('/') else { return 0.0 };
    match (n.trim().parse::<f64>(), d.trim().parse::<f64>()) {
        (Ok(n), Ok(d)) if d != 0.0 => n / d,
        _ => 0.0,
    }
}

/// Best-effort duration from stream data when the container gives none.
fn duration_from_streams(streams: &[Value]) -> f64 {
    let mut best = 0.0f64;
    for s in streams {
        let truthy = |k: &str| s.get(k).is_some_and(crate::util::py_truthy);
        let d = if truthy("duration") {
            s.get("duration").and_then(py_float).unwrap_or(0.0)
        } else if truthy("nb_frames") && parse_rate(s.get("r_frame_rate")) != 0.0 {
            s.get("nb_frames").and_then(py_float).unwrap_or(0.0) / parse_rate(s.get("r_frame_rate"))
        } else if truthy("duration_ts") && truthy("time_base") {
            s.get("duration_ts").and_then(py_float).unwrap_or(0.0) * parse_rate(s.get("time_base"))
        } else {
            0.0
        };
        if d > best {
            best = d;
        }
    }
    best
}

async fn ffprobe_json(cfg: &Config, args: &[&str]) -> Result<Value, String> {
    let out = tools::run(&cfg.root, "ffprobe", args, Duration::from_secs(30)).await;
    if !out.ok && out.stderr.starts_with("ffprobe took longer than") {
        let name = args.last().map(|p| Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).unwrap_or_default();
        return Err(format!("ffprobe timed out after 30s: {name}"));
    }
    if !out.ok {
        let tail = out.stderr.trim().replace('\n', " ");
        let tail: String = if tail.is_empty() { "unknown error".into() } else { tail.chars().rev().take(200).collect::<Vec<_>>().into_iter().rev().collect() };
        return Err(format!("ffprobe failed: {tail}"));
    }
    serde_json::from_slice(&out.stdout).map_err(|_| "ffprobe failed: unreadable probe output".to_owned())
}

/// Container and stream metadata (quality_detector.probe_metadata). Err as Python's ValueError text.
pub async fn probe_metadata(cfg: &Config, path: &Path) -> Result<VideoMetadata, String> {
    let p = path.canonicalize().map_err(|_| format!("Video file not found: {}", path.display()))?;
    if !p.is_file() {
        return Err(format!("Not a regular media file: {}", p.display()));
    }
    let ps = p.to_string_lossy().into_owned();
    let data = ffprobe_json(cfg, &["-v", "error", "-print_format", "json", "-show_format", "-show_streams", &ps]).await?;
    let streams = data.get("streams").and_then(Value::as_array).cloned().unwrap_or_default();
    if streams.is_empty() {
        return Err(format!("ffprobe failed: no media streams found in {}", p.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()));
    }
    let mut m = VideoMetadata { size_bytes: std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0), ..Default::default() };
    let fmt = data.get("format").cloned().unwrap_or(Value::Null);
    m.duration = fmt.get("duration").filter(|v| crate::util::py_truthy(v)).and_then(py_float).unwrap_or(0.0);
    if m.duration <= 0.0 {
        m.duration = duration_from_streams(&streams);
        if m.duration == 0.0 {
            m.duration = match ffprobe_json(cfg, &["-v", "error", "-of", "json", "-show_streams", &ps]).await {
                Ok(d) => duration_from_streams(d.get("streams").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])),
                Err(_) => 0.0,
            };
        }
    }
    m.bitrate_kbps = (fmt.get("bit_rate").filter(|v| crate::util::py_truthy(v)).and_then(py_float).unwrap_or(0.0) / 1000.0) as i64;
    for s in &streams {
        let text = |k: &str, d: &str| s.get(k).filter(|v| crate::util::py_truthy(v)).map(crate::util::py_str).unwrap_or_else(|| d.to_owned());
        match s.get("codec_type").and_then(Value::as_str) {
            Some("video") if m.vcodec.is_empty() => {
                m.has_video = true;
                let (w, h) = (s.get("width").and_then(Value::as_i64).unwrap_or(0), s.get("height").and_then(Value::as_i64).unwrap_or(0));
                let (w, h) = if matches!(display_rotation(s), 90 | 270) { (h, w) } else { (w, h) };
                m.width = if w != 0 { w } else { 1920 };
                m.height = if h != 0 { h } else { 1080 };
                m.vcodec = text("codec_name", "");
                m.pix_fmt = text("pix_fmt", "yuv420p");
                m.color_primaries = text("color_primaries", "bt709");
                m.color_transfer = text("color_transfer", "bt709");
                let rate = s.get("r_frame_rate").filter(|v| crate::util::py_truthy(v)).or_else(|| s.get("avg_frame_rate").filter(|v| crate::util::py_truthy(v)));
                let rate_text = rate.map(crate::util::py_str).unwrap_or_else(|| "30/1".into());
                m.fps = match rate_text.split_once('/').map(|(n, d)| (n.trim().parse::<f64>(), d.trim().parse::<f64>())) {
                    Some((Ok(n), Ok(d))) if d != 0.0 => n / d,
                    _ => 30.0,
                };
                m.is_portrait = m.height > m.width;
                let (wf, hf) = (m.width as f64, m.height as f64);
                m.aspect_ratio = if m.is_portrait {
                    if (hf / wf - 16.0 / 9.0).abs() < 0.1 { "9:16".into() } else { format!("{}:{}", m.width, m.height) }
                } else if (wf / hf - 16.0 / 9.0).abs() < 0.1 {
                    "16:9".into()
                } else {
                    format!("{}:{}", m.width, m.height)
                };
            }
            Some("audio") if m.acodec.is_empty() => {
                m.has_audio = true;
                m.acodec = text("codec_name", "");
                m.audio_sample_rate = s.get("sample_rate").filter(|v| crate::util::py_truthy(v)).and_then(py_float).map_or(44100, |x| x as i64);
                m.audio_channels = s.get("channels").filter(|v| crate::util::py_truthy(v)).and_then(py_float).map_or(2, |x| x as i64);
                if let Some(ab) = s.get("bit_rate").filter(|v| crate::util::py_truthy(v)).and_then(py_float) {
                    m.audio_bitrate_kbps = (ab / 1000.0) as i64;
                }
            }
            _ => {}
        }
    }
    Ok(m)
}

// ── Picture ─────────────────────────────────────────────────────────────────────────────────────────────────────────

/// Picture measurements (quality_detector.VisualMetrics, same field order). Scores run 0..100.
#[derive(Clone, Debug, Serialize)]
pub struct VisualMetrics {
    /// From the variance of the Laplacian (edge strength), on a log scale.
    pub sharpness_score: f64,
    pub sharpness_raw: f64,
    /// From the mean small frame-to-frame change (sensor noise) between samples.
    pub noise_score: f64,
    pub noise_raw: f64,
    /// How much stronger the jumps across 8x8 block edges are than inside blocks (compression blocks).
    pub blockiness_score: f64,
    /// Brightness span between the 5th and 95th percentile.
    pub contrast_score: f64,
    pub exposure_status: String,
    /// Spread of the colour planes.
    pub vibrance_score: f64,
    pub banding_detected: bool,
    pub letterbox_detected: bool,
    pub crop_recommendation: Option<String>,
    /// False when not one sample could be measured.
    pub metrics_available: bool,
}

impl Default for VisualMetrics {
    fn default() -> Self {
        Self {
            sharpness_score: 50.0,
            sharpness_raw: 100.0,
            noise_score: 10.0,
            noise_raw: 2.0,
            blockiness_score: 0.0,
            contrast_score: 50.0,
            exposure_status: "balanced".into(),
            vibrance_score: 50.0,
            banding_detected: false,
            letterbox_detected: false,
            crop_recommendation: None,
            metrics_available: true,
        }
    }
}

impl VisualMetrics {
    fn unavailable() -> Self {
        Self { metrics_available: false, ..Self::default() }
    }
}

/// The first video stream as PyAV saw it: its index, time base and length in time-base ticks.
struct VideoStream {
    tb_num: i64,
    tb_den: i64,
    duration_ts: Option<i64>,
    width: usize,
    height: usize,
}

async fn first_video_stream(cfg: &Config, path: &Path) -> Option<VideoStream> {
    let p = path.to_string_lossy().into_owned();
    let data = ffprobe_json(cfg, &["-v", "error", "-show_entries", "stream=codec_type,time_base,duration_ts,width,height", "-of", "json", &p]).await.ok()?;
    let s = data.get("streams")?.as_array()?.iter().find(|s| s.get("codec_type").and_then(Value::as_str) == Some("video"))?;
    let (num, den) = s.get("time_base").and_then(Value::as_str)?.split_once('/')?;
    Some(VideoStream {
        tb_num: num.parse().ok()?,
        tb_den: den.parse().ok().filter(|d: &i64| *d != 0)?,
        duration_ts: s.get("duration_ts").and_then(Value::as_i64),
        width: s.get("width").and_then(Value::as_u64)? as usize,
        height: s.get("height").and_then(Value::as_u64)? as usize,
    })
}

/// One decoded frame as raw yuv420p bytes, the way the Python sampled it with PyAV: `container.seek(ticks)` lands on
/// the keyframe at or before `ticks` (in the stream's time base) and the first frame decoded from there is taken.
/// ffmpeg is told the same tick: `-seek_timestamp` stops it adding the file's start time, `-noaccurate_seek` keeps
/// the keyframe instead of decoding on to the exact time, `-noautorotate` keeps the stored (unturned) picture as PyAV
/// gives it. The microsecond value given to `-ss` maps back to exactly `ticks` for any time base coarser than 1 us.
async fn sample_frame(cfg: Config, path: std::path::PathBuf, ticks: i64, tb: (i64, i64), size: usize) -> Option<Vec<u8>> {
    let (num, den) = (i128::from(tb.0), i128::from(tb.1));
    let us = (i128::from(ticks) * num * 2_000_000 + den) / (2 * den);
    let ss = format!("{}.{:06}", us / 1_000_000, us % 1_000_000);
    let p = path.to_string_lossy().into_owned();
    let args = [
        "-v", "error", "-noautorotate", "-seek_timestamp", "1", "-ss", &ss, "-noaccurate_seek", "-i", &p, "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", "1",
        "-fps_mode", "passthrough", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-",
    ];
    let out = tools::run(&cfg.root, "ffmpeg", &args, Duration::from_secs(120)).await;
    (out.stdout.len() == size).then_some(out.stdout)
}

/// What one sample adds to each list in quality_detector.analyze_frames.
struct FrameStats {
    lap_var: f64,
    contrast: f64,
    p50: f64,
    vibrance: f64,
    blockiness: Option<f64>,
    noise: Option<f64>,
}

/// The measurements of one yuv420p frame (`w` x `h`, both even), and its brightness plane for the next sample's
/// noise estimate. The planes are read as PyAV's `to_ndarray("yuv420p")` lays them out: an array `w` wide and `1.5 h`
/// tall, where the Python then took the left half of rows `h .. h + h/4` as "U" and of the rest as "V".
fn frame_stats(yuv: &[u8], w: usize, h: usize, prev: Option<&[f32]>) -> (FrameStats, Vec<f32>) {
    let y: Vec<f32> = yuv[..w * h].iter().map(|&b| f32::from(b)).collect();
    let at = |r: usize, c: usize| y[r * w + c];
    // Laplacian [[0,1,0],[1,-4,1],[0,1,0]] over the inside of the picture (whole numbers, so exact in float32).
    let mut lap = Vec::with_capacity((w - 2) * (h - 2));
    for r in 1..h - 1 {
        for c in 1..w - 1 {
            lap.push(at(r, c + 1) + at(r, c - 1) + at(r + 1, c) + at(r - 1, c) - 4.0 * at(r, c));
        }
    }
    // Percentiles of 0..255 values: the k-th smallest from a histogram instead of sorting two million numbers.
    let mut hist = [0usize; 256];
    yuv[..w * h].iter().for_each(|&b| hist[b as usize] += 1);
    let kth = |k: usize| {
        let mut seen = 0;
        for (v, n) in hist.iter().enumerate() {
            seen += n;
            if seen > k {
                return v as f32;
            }
        }
        255.0
    };
    let ps = npy::percentiles(w * h, kth, &[5.0, 50.0, 95.0]);
    let plane = |from: usize, to: usize| -> Vec<f32> { (from..to).flat_map(|r| yuv[r * w..r * w + w / 2].iter().map(|&b| f32::from(b))).collect() };
    let (u, v) = (plane(h, h + h / 4), plane(h + h / 4, h * 3 / 2));
    let vibrance = f64::from(npy::std32(&u)) + f64::from(npy::std32(&v));
    let blockiness = (h >= 64 && w >= 64).then(|| {
        // Column pairs across a block edge (8k+7 | 8k+8) against pairs inside a block (8k+3 | 8k+4), in y[:, 8:-8].
        let cols = w - 16;
        let n = if cols > 8 { (cols - 9) / 8 + 1 } else { 0 };
        let diffs = |a: usize, b: usize| -> Vec<f32> { (0..h).flat_map(|r| (0..n).map(move |j| (at(r, 8 + a + 8 * j) - at(r, 8 + b + 8 * j)).abs())).collect() };
        let mean_b = f64::from(npy::mean32(&diffs(7, 8)));
        let mean_i = f64::from(npy::mean32(&diffs(3, 4))) + 1e-4;
        mean_b / mean_i
    });
    // Sensor noise: small changes since the previous sample (big ones are motion, not noise).
    let noise = prev.filter(|p| p.len() == y.len()).and_then(|p| {
        let subtle: Vec<f32> = y.iter().zip(p).map(|(a, b)| (a - b).abs()).filter(|d| *d > 0.5 && *d < 20.0).collect();
        (subtle.len() > 500).then(|| f64::from(npy::mean32(&subtle)))
    });
    let stats = FrameStats { lap_var: f64::from(npy::var32(&lap)), contrast: ps[2] - ps[0], p50: ps[1], vibrance, blockiness, noise };
    (stats, y)
}

/// Sixteen keyframes spread over the middle 90 % of the video, measured for sharpness, noise, blockiness, contrast,
/// exposure and colour (quality_detector.analyze_frames). The frames are decoded side by side, then measured in order.
pub async fn analyze_frames(cfg: &Config, path: &Path) -> VisualMetrics {
    const SAMPLES: usize = 16;
    let Some(vs) = first_video_stream(cfg, path).await else {
        return VisualMetrics::unavailable();
    };
    let tb = vs.tb_num as f64 / vs.tb_den as f64;
    let mut duration = vs.duration_ts.filter(|d| *d != 0).map_or(10.0, |d| (d * vs.tb_num) as f64 / vs.tb_den as f64);
    if duration <= 0.0 {
        duration = 10.0;
    }
    let step = (duration * 0.90) / SAMPLES as f64;
    let (w, h) = (vs.width, vs.height);
    let even = w % 2 == 0 && h % 2 == 0 && w >= 3 && h >= 3;
    let jobs: Vec<_> = (0..SAMPLES)
        .map(|i| {
            let ticks = ((duration * 0.05 + i as f64 * step) / tb) as i64;
            tokio::spawn(sample_frame(cfg.clone(), path.to_path_buf(), ticks, (vs.tb_num, vs.tb_den), w * h * 3 / 2))
        })
        .collect();
    let (mut sharp, mut contrast, mut p50, mut vib, mut block, mut noise) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut prev: Option<Vec<f32>> = None;
    let mut ok = 0;
    for job in jobs {
        // PyAV refuses odd-sized yuv420p frames, which cost the Python that sample.
        let Some(yuv) = job.await.ok().flatten().filter(|_| even) else { continue };
        let (s, y) = frame_stats(&yuv, w, h, prev.as_deref());
        sharp.push(s.lap_var);
        contrast.push(s.contrast);
        p50.push(s.p50);
        vib.push(s.vibrance);
        block.extend(s.blockiness);
        noise.extend(s.noise);
        prev = Some(y);
        ok += 1;
    }
    let avg = |list: &[f64], empty: f64| if list.is_empty() { empty } else { npy::mean64(list) };
    let mut m = VisualMetrics { metrics_available: ok > 0, ..VisualMetrics::default() };
    let avg_sharp = avg(&sharp, 100.0);
    m.sharpness_raw = py_round(avg_sharp, 2);
    // Log scale: 50 gives about 35, 150 about 59, 400 about 80.
    m.sharpness_score = py_round(py_clamp((py_max(avg_sharp, 1.0).log10() - 1.0) / 2.0 * 100.0, 0.0, 100.0), 1);
    m.contrast_score = py_round(py_clamp(avg(&contrast, 120.0) / 200.0 * 100.0, 0.0, 100.0), 1);
    let avg_p50 = avg(&p50, 128.0);
    m.exposure_status = if avg_p50 < 80.0 {
        "underexposed"
    } else if avg_p50 > 175.0 {
        "overexposed"
    } else {
        "balanced"
    }
    .into();
    m.vibrance_score = py_round(py_clamp(avg(&vib, 35.0) / 50.0 * 100.0, 0.0, 100.0), 1);
    let avg_noise = avg(&noise, 2.5);
    m.noise_raw = py_round(avg_noise, 2);
    // 1.5 is very clean, 5.0 is noisy.
    m.noise_score = py_round(py_clamp(avg_noise / 6.0 * 100.0, 0.0, 100.0), 1);
    let avg_block = avg(&block, 1.0);
    m.blockiness_score = if avg_block > 1.12 { py_round(py_min(100.0, (avg_block - 1.0) * 400.0), 1) } else { 0.0 };
    m
}

// ── Sound ───────────────────────────────────────────────────────────────────────────────────────────────────────────

/// Sound measurements (quality_detector.AudioMetrics, same field order).
#[derive(Clone, Debug, Serialize)]
pub struct AudioMetrics {
    pub integrated_loudness_lufs: f64,
    pub loudness_range_lu: f64,
    pub true_peak_dbfs: f64,
    /// Share of the energy below 75 Hz.
    pub low_rumble_ratio: f64,
    pub vocal_presence_score: f64,
    /// RMS of the quietest 15 % of windows.
    pub noise_floor_db: f64,
    /// 0..100, higher is more audible noise.
    pub noise_score: f64,
    pub hiss_ratio: f64,
    /// "quiet", "optimal", "loud", "clipping" or "unavailable".
    pub loudness_status: String,
    /// False when the loudness could not be measured.
    pub metrics_available: bool,
}

impl Default for AudioMetrics {
    fn default() -> Self {
        Self {
            integrated_loudness_lufs: -24.0,
            loudness_range_lu: 7.0,
            true_peak_dbfs: -2.0,
            low_rumble_ratio: 0.05,
            vocal_presence_score: 50.0,
            noise_floor_db: -60.0,
            noise_score: 0.0,
            hiss_ratio: 0.0,
            loudness_status: "quiet".into(),
            metrics_available: true,
        }
    }
}

/// Python's `re.search(r"^\s+<label>\s+(-?[\d.]+)\s+<unit>", text, re.M)` (with `\b` after the unit when asked): the
/// number of the first line that is indented and reads `<label> <number> <unit>`. `\s` takes newlines too, so a match
/// may also start on an empty line just above. Err when the matched text is not a number (Python's float() failed).
fn summary_value(text: &str, label: &str, unit: &str, word_end: bool) -> Result<Option<f64>, String> {
    let b = text.as_bytes();
    let ws = |i: usize| i < b.len() && (b[i] as char).is_ascii_whitespace();
    let starts = std::iter::once(0).chain(text.match_indices('\n').map(|(i, _)| i + 1));
    for start in starts {
        let mut i = start;
        while ws(i) {
            i += 1;
        }
        if i == start || !text[i..].starts_with(label) {
            continue;
        }
        i += label.len();
        let gap = i;
        while ws(i) {
            i += 1;
        }
        if i == gap {
            continue;
        }
        let num_start = i;
        if i < b.len() && b[i] == b'-' {
            i += 1;
        }
        let digits = i;
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
            i += 1;
        }
        if i == digits {
            continue;
        }
        let num_end = i;
        while ws(i) {
            i += 1;
        }
        if i == num_end || !text[i..].starts_with(unit) {
            continue;
        }
        let after = i + unit.len();
        if word_end && after < b.len() && (b[after].is_ascii_alphanumeric() || b[after] == b'_') {
            continue;
        }
        let number = &text[num_start..num_end];
        return number.parse().map(Some).map_err(|_| format!("could not convert string to float: '{number}'"));
    }
    Ok(None)
}

/// Loudness from ffmpeg's ebur128 summary (quality_detector.analyze_audio_ebur128). Only the indented summary counts:
/// the running meter prints the -23 LUFS target on every frame. Err as the Python's raised ValueError.
pub async fn analyze_audio_ebur128(cfg: &Config, path: &Path) -> Result<AudioMetrics, String> {
    let p = path.to_string_lossy().into_owned();
    let args = ["-hide_banner", "-nostats", "-i", &p, "-vn", "-sn", "-dn", "-filter:a", "ebur128=peak=true", "-f", "null", "-"];
    let out = tools::run_unlimited(&cfg.root, "ffmpeg", &args, Duration::from_secs(900)).await;
    if out.stderr.starts_with("ffmpeg took longer than") {
        return Err(format!("ffmpeg ebur128 analysis timed out after 900s: {}", path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()));
    }
    let mut m = AudioMetrics::default();
    let summary = out.stderr.split_once("Summary:").map_or("", |(_, rest)| rest);
    let integrated = summary_value(summary, "I:", "LUFS", false)?;
    let range = summary_value(summary, "LRA:", "LU", true)?;
    let peak = summary_value(summary, "Peak:", "dBFS", false)?;
    let Some(integrated) = integrated.filter(|_| out.ok) else {
        // Not measured: say so instead of showing -24 LUFS / "quiet" as if it were.
        m.metrics_available = false;
        m.loudness_status = "unavailable".into();
        return Ok(m);
    };
    m.integrated_loudness_lufs = py_round(integrated, 1);
    if let Some(r) = range {
        m.loudness_range_lu = py_round(r, 1);
    }
    if let Some(p) = peak {
        m.true_peak_dbfs = py_round(p, 1);
    }
    m.loudness_status = if m.true_peak_dbfs > -0.1 {
        "clipping"
    } else if m.integrated_loudness_lufs < -20.0 {
        "quiet"
    } else if m.integrated_loudness_lufs > -11.0 {
        "loud"
    } else {
        "optimal"
    }
    .into();
    Ok(m)
}

/// Hiss, rumble and the noise floor of 18 s of sound from 0.4 s in (quality_detector.analyze_audio_noise); None when
/// it could not be measured, so no made-up defaults are shown as measurements.
pub async fn analyze_audio_noise(cfg: &Config, path: &Path) -> Option<Value> {
    let p = path.to_string_lossy().into_owned();
    let args = ["-y", "-hide_banner", "-ss", "0.4", "-t", "18", "-i", &p, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "s16le", "-"];
    let out = tools::run(&cfg.root, "ffmpeg", &args, Duration::from_secs(300)).await;
    if !out.ok {
        return None;
    }
    // soundfile reads 16-bit samples as value / 32768.
    let data: Vec<f64> = out.stdout.as_chunks::<2>().0.iter().map(|c| f64::from(i16::from_le_bytes(*c)) / 32768.0).collect();
    Some(crate::audio_restorer::measure_noise_profile(&data, 16000))
}

// ── Report ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/// The whole quality report with its suggested fixes (VideoQualityDetector.analyze; the JSON of `asdict(report)`).
/// Err is the probe's error, which the route answers with 422. Picture and sound are measured side by side.
pub async fn report(cfg: &Config, path: &Path) -> Result<Value, String> {
    let meta = probe_metadata(cfg, path).await?;
    let has_audio = meta.has_audio;
    let (visual, audio, noise) = tokio::join!(
        analyze_frames(cfg, path),
        async {
            if has_audio { analyze_audio_ebur128(cfg, path).await.unwrap_or_default() } else { AudioMetrics::default() }
        },
        async {
            if has_audio { analyze_audio_noise(cfg, path).await } else { None }
        },
    );
    let mut audio = audio;
    if let Some(n) = noise.filter(|_| has_audio) {
        let g = |k: &str, d: f64| n.get(k).and_then(Value::as_f64).unwrap_or(d);
        audio.noise_floor_db = g("noise_floor_db", -60.0);
        audio.noise_score = g("noise_score", 0.0);
        audio.hiss_ratio = g("hiss_ratio", 0.0);
        audio.low_rumble_ratio = g("rumble_ratio", audio.low_rumble_ratio);
    }
    let mut recs: Vec<String> = Vec::new();
    let mut fixes = serde_json::Map::new();
    let num = py_float_str;
    // 1. Resolution.
    let (tw, th) = if meta.is_portrait { (1080, 1920) } else { (1920, 1080) };
    let needs_upscale = meta.width < tw || meta.height < th;
    if needs_upscale {
        recs.push(format!("Resolution is {}x{}. Recommend high-fidelity Lanczos upscaling to {tw}x{th}.", meta.width, meta.height));
        fixes.insert(
            "upscale".into(),
            json!({"enabled": true, "target_width": tw, "target_height": th, "filter": "lanczos", "dither": "error_diffusion"}),
        );
    }
    // 2. Sharpness.
    if visual.sharpness_score < 60.0 {
        let cas = if visual.sharpness_score < 40.0 { 0.42 } else { 0.32 };
        recs.push(format!(
            "Video appears slightly soft (Sharpness Score: {}/100). Recommend AMD Contrast Adaptive Sharpening (CAS {}).",
            num(visual.sharpness_score),
            num(cas)
        ));
        fixes.insert("sharpen".into(), json!({"enabled": true, "type": "cas", "strength": cas}));
    } else {
        fixes.insert("sharpen".into(), json!({"enabled": false, "type": "cas", "strength": 0.15}));
    }
    // 3. Noise.
    if visual.noise_score > 35.0 || visual.noise_raw > 3.0 {
        recs.push(format!("Detected camera/sensor noise (Noise Score: {}/100). Recommend dual temporal/spatial denoising.", num(visual.noise_score)));
        fixes.insert("denoise".into(), json!({"enabled": true, "temporal": 0.08, "spatial": 2.0}));
    } else {
        fixes.insert("denoise".into(), json!({"enabled": false, "temporal": 0.04, "spatial": 1.0}));
    }
    // 4. Compression blocks.
    if visual.blockiness_score > 20.0 {
        recs.push("Compression macroblocking detected. Recommend deblocking filter.".into());
        fixes.insert("deblock".into(), json!({"enabled": true, "filter": "weak", "block": 4}));
    } else {
        fixes.insert("deblock".into(), json!({"enabled": false}));
    }
    // 5. Contrast, colour and exposure.
    let (mut contrast, mut saturation, mut brightness) = (1.0, 1.0, 0.0);
    if visual.contrast_score < 60.0 {
        contrast = 1.06;
        recs.push("Contrast is slightly flat. Recommend adaptive curve enhancement.".into());
    }
    if visual.vibrance_score < 60.0 {
        saturation = 1.08;
        recs.push("Color saturation is subdued. Recommend vibrance enhancement.".into());
    }
    match visual.exposure_status.as_str() {
        "underexposed" => {
            brightness = 0.02;
            recs.push("Footage is underexposed in shadow regions.".into());
        }
        "overexposed" => {
            brightness = -0.02;
            recs.push("Highlights appear washed out.".into());
        }
        _ => {}
    }
    let graded = contrast != 1.0 || saturation != 1.0 || brightness != 0.0;
    fixes.insert("color_grade".into(), json!({"enabled": graded, "contrast": contrast, "saturation": saturation, "brightness": brightness, "deband": true}));
    // 6. Sound: noise removal, presence and loudness.
    if has_audio {
        let cfg_audio = crate::audio_restorer::suggest(
            &cfg.root,
            audio.noise_score,
            audio.noise_floor_db,
            audio.low_rumble_ratio,
            &audio.loudness_status,
            audio.integrated_loudness_lufs,
        );
        if cfg_audio["denoise"] == json!(true) {
            let engine = if cfg_audio["denoise_engine"] == json!("ai") { "RNNoise AI" } else { "FFT" };
            recs.push(format!(
                "Audio noise floor is {} dB (score {}/100). Recommend {engine} noise removal plus vocal restoration.",
                num(audio.noise_floor_db),
                num(audio.noise_score)
            ));
        }
        if cfg_audio["loudnorm"] == json!(true) {
            recs.push(format!(
                "Audio loudness is {} LUFS ({}). Recommend standardizing to -14 LUFS.",
                num(audio.integrated_loudness_lufs),
                audio.loudness_status
            ));
        }
        fixes.insert("audio".into(), cfg_audio);
    }
    // 7. Compression.
    let bloated = meta.bitrate_kbps > 15000;
    recs.push(format!(
        "Source bitrate is {} kbps ({:.1} MB). High efficiency compression can save ~60% size while preserving full visual quality.",
        meta.bitrate_kbps,
        meta.size_bytes as f64 / (1024.0 * 1024.0)
    ));
    let compression = json!({
        "recommended_codec": "h264",
        "recommended_cq": 21,
        "estimated_saving_pct": if bloated { 60 } else { 35 },
        "preset": "p6",
        "target_options": [
            {"label": "Universal Compatible (H.264)", "codec": "h264", "cq": 20, "desc": "Plays on every device and inside this app"},
            {"label": "Smart Lossless (CQ 21)", "codec": "h264", "cq": 21, "desc": "Visually indistinguishable, much smaller"},
            {"label": "Discord / Email (< 25 MB)", "codec": "h264", "target_mb": 24, "desc": "Strict budget under 25MB"},
            {"label": "AV1 Ultra Efficiency", "codec": "av1", "cq": 23, "desc": "Next-gen AV1, maximum compression"},
            {"label": "HEVC Smallest (may not preview)", "codec": "hevc", "cq": 21, "desc": "Smallest files — HEVC often cannot play in the browser"},
        ]
    });
    let mut score: i64 = 80;
    if needs_upscale {
        score -= 10;
    }
    if visual.sharpness_score < 50.0 {
        score -= 8;
    }
    if visual.noise_score > 40.0 {
        score -= 8;
    }
    if visual.contrast_score < 50.0 {
        score -= 6;
    }
    if has_audio {
        if matches!(audio.loudness_status.as_str(), "quiet" | "clipping") {
            score -= 5;
        }
        if audio.noise_score > 45.0 {
            score -= 8;
        }
    }
    let score = score.clamp(20, 98);
    let summary = format!(
        "{}x{} {} ({}) video, {:.1} fps, {:.1}s. Quality Score: {score}/100. {} enhancement opportunities identified.",
        meta.width,
        meta.height,
        meta.aspect_ratio,
        if meta.is_portrait { "Portrait" } else { "Landscape" },
        meta.fps,
        meta.duration,
        recs.len()
    );
    Ok(json!({
        "file_path": path.to_string_lossy(),
        "metadata": meta,
        "visual": visual,
        "audio": audio,
        "overall_quality_score": score,
        "summary": summary,
        "recommendations": recs,
        "suggested_enhancements": fixes,
        "suggested_compression": compression,
    }))
}

/// `POST /api/quality/analyze {video_path}`: the quality report. A file that cannot be read is a 422 with the reason.
pub async fn route(axum::extract::State(st): axum::extract::State<std::sync::Arc<crate::AppState>>, request: axum::extract::Request) -> axum::response::Response {
    use axum::response::IntoResponse;
    let guest = crate::media::is_guest(&request);
    let run = async {
        let body = axum::body::to_bytes(request.into_body(), 1024 * 1024).await.map_err(|e| crate::util::err(axum::http::StatusCode::BAD_REQUEST, e.to_string()))?;
        let v = crate::model::check(&crate::util::body_json(&body)?, &[crate::model::req("video_path", crate::model::Kind::Str)])?;
        let p = crate::media::resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        let r = report(&st.cfg, &p).await.map_err(|e| crate::util::err(axum::http::StatusCode::UNPROCESSABLE_ENTITY, e))?;
        Ok::<_, crate::media::ApiError>(axum::Json(r).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ebur128_summary() {
        let text = "\n  Integrated loudness:\n    I:         -16.3 LUFS\n    Threshold: -26.5 LUFS\n\n  Loudness range:\n    LRA:         5.2 LU\n    LRA low:   -20.1 LUFS\n\n  True peak:\n    Peak:       -0.4 dBFS\n";
        assert_eq!(summary_value(text, "I:", "LUFS", false), Ok(Some(-16.3)));
        assert_eq!(summary_value(text, "LRA:", "LU", true), Ok(Some(5.2)));
        assert_eq!(summary_value(text, "Peak:", "dBFS", false), Ok(Some(-0.4)));
        assert_eq!(summary_value("I: -1 LUFS", "I:", "LUFS", false), Ok(None));
    }
}
