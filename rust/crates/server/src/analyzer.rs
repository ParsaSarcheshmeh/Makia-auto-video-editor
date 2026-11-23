//! "Where does this video need work?" (a port of `backend/analyzer.py`, behind `POST /api/analyze`).
//!
//! The clip is read once for sound and once for picture, and the measurements become one-click suggestions:
//!
//! * sound: ffmpeg decodes mono 16 kHz float PCM; the loudness (RMS, in dB) of every 50 ms window gives the silent
//!   stretches (quieter than 25 dB under the talking level), the loudest moment of each second and the peak.
//! * picture: ffmpeg decodes tiny 64x36 grey frames at 5 fps; the mean change from frame to frame gives motion per
//!   second, scene cuts (big jumps), static stretches (almost no change) and black frames (very dark).
//!
//! Each suggestion has a `kind`, a time range in source seconds and an `action` the editor knows (cut, title, image,
//! music, zoom, normalize). Nothing here edits the video.
//!
//! The numbers must be the ones numpy gave, because the UI shows them and the thresholds are compared against them.
//! numpy works in float32 here, so this file does too, with numpy's own orders of operations (`npy`). One more numpy
//! rule shows up below: comparing a float32 array with a Python number turns the number into float32 first (NEP 50),
//! so thresholds are cast before they are compared.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::config::Config;
use crate::media::{ApiError, is_guest, resolve_media_path_as};
use crate::model::{Kind, f, req};
use crate::npy;
use crate::util::{err, py_max, py_min, py_round, py_round_int, py_sum};

const PCM_RATE: usize = 16000;
const WINDOW: f64 = 0.05;
const VIDEO_FPS: f64 = 5.0;
const THUMB_W: usize = 64;
const THUMB_H: usize = 36;
const MAX_SECONDS: f64 = 3.0 * 3600.0;

async fn decode(cfg: &Config, args: &[&str]) -> Result<Vec<u8>, String> {
    let out = crate::tools::run(&cfg.root, "ffmpeg", args, Duration::from_secs(4 * 3600)).await;
    Ok(if out.ok || !out.stdout.is_empty() { out.stdout } else { Vec::new() })
}

/// Mono float PCM at `rate` (analyzer._decode_pcm); empty when ffmpeg gave nothing.
pub async fn decode_pcm(cfg: &Config, path: &Path, rate: usize, max_seconds: f64) -> Result<Vec<f32>, String> {
    let (p, t, r) = (path.to_string_lossy().into_owned(), format!("{max_seconds:.0}"), rate.to_string());
    let raw = decode(cfg, &["-v", "error", "-i", &p, "-t", &t, "-vn", "-ac", "1", "-ar", &r, "-f", "f32le", "-"]).await?;
    if raw.len() % 4 != 0 {
        return Err("buffer size must be a multiple of element size".into());
    }
    Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

/// Grey 64x36 frames at 5 fps, one `Vec<f32>` of 2304 pixels each (analyzer._decode_frames).
async fn decode_frames(cfg: &Config, path: &Path) -> Result<Vec<Vec<f32>>, String> {
    let p = path.to_string_lossy().into_owned();
    let (t, vf) = (format!("{MAX_SECONDS:.0}"), format!("fps={VIDEO_FPS:?},scale={THUMB_W}:{THUMB_H},format=gray"));
    let out = crate::tools::run(&cfg.root, "ffmpeg", &["-v", "error", "-i", &p, "-t", &t, "-an", "-vf", &vf, "-f", "rawvideo", "-"], Duration::from_secs(4 * 3600)).await;
    Ok(out.stdout.as_chunks::<{ THUMB_W * THUMB_H }>().0.iter().map(|c| c.iter().map(|&b| f32::from(b)).collect()).collect())
}

/// Runs of `true` as (start, end) seconds, each at least `min_len` long (analyzer._runs).
fn runs(mask: &[bool], step: f64, min_len: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &flag) in mask.iter().chain(std::iter::once(&false)).enumerate() {
        if flag && start.is_none() {
            start = Some(i);
        } else if !flag && let Some(s) = start {
            let (a, b) = (s as f64 * step, i as f64 * step);
            if b - a >= min_len {
                out.push((py_round(a, 2), py_round(b, 2)));
            }
            start = None;
        }
    }
    out
}

fn ranges(r: &[(f64, f64)]) -> Value {
    Value::Array(r.iter().map(|(a, b)| json!({"start": a, "end": b})).collect())
}

/// The sound half of the analysis (analyzer.analyze_audio).
pub fn analyze_audio_pcm(pcm: &[f32], silence_db: Option<f64>, min_silence: f64) -> Value {
    if pcm.len() < PCM_RATE / 2 {
        return json!({"has_audio": false, "silences": [], "loudness": [], "speech_ratio": 0.0});
    }
    let hop = (PCM_RATE as f64 * WINDOW) as usize;
    let n = pcm.len() / hop;
    let (tiny, floor) = (1e-12f64 as f32, 1e-9f64 as f32);
    let db: Vec<f32> = pcm[..n * hop]
        .chunks_exact(hop)
        .map(|w| {
            let sq: Vec<f32> = w.iter().map(|x| x * x).collect();
            let rms = (npy::mean32(&sq) + tiny).sqrt();
            20.0 * (rms + floor).log10()
        })
        .collect();
    let speech_level = npy::percentile_weak(&db, 90.0);
    let threshold = silence_db.unwrap_or_else(|| py_max(-60.0, py_min(-30.0, speech_level - 25.0)));
    let t32 = threshold as f32;
    let mut quiet: Vec<bool> = db.iter().map(|d| *d < t32).collect();
    // A click or breath shorter than 150 ms must not break a silence in two.
    let blip = (0.15 / WINDOW) as usize;
    let mut i = 0;
    while i < n {
        if !quiet[i] {
            let mut j = i;
            while j < n && !quiet[j] {
                j += 1;
            }
            if 0 < i && j < n && j - i <= blip {
                quiet[i..j].iter_mut().for_each(|q| *q = true);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    let silences = runs(&quiet, WINDOW, min_silence);
    let per_sec = ((1.0 / WINDOW) as usize).max(1);
    let loud: Vec<f64> = (0..n / per_sec).map(|s| py_round(db[s * per_sec..(s + 1) * per_sec].iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64, 1)).collect();
    let silent_total = py_sum(silences.iter().map(|(a, b)| b - a));
    let total = n as f64 * WINDOW;
    let peak = db.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    json!({
        "has_audio": true,
        "threshold_db": py_round(threshold, 1),
        "speech_level_db": py_round(speech_level, 1),
        "silences": ranges(&silences),
        // Python's sum() of no silences is the integer 0, and round(0, 2) stays an integer.
        "silent_seconds": if silences.is_empty() { json!(0) } else { json!(py_round(silent_total, 2)) },
        "speech_ratio": py_round(1.0 - silent_total / py_max(0.1, total), 3),
        "loudness": loud,
        "peak_db": py_round(peak, 1),
    })
}

/// The picture half of the analysis (analyzer.analyze_video) from grey frames.
pub fn analyze_video_frames(frames: &[Vec<f32>]) -> Value {
    if frames.len() < 2 {
        return json!({"scenes": [], "static": [], "black": [], "motion": []});
    }
    let diff: Vec<f32> = frames.windows(2).map(|w| npy::mean32(&w[1].iter().zip(&w[0]).map(|(b, a)| (b - a).abs()).collect::<Vec<_>>())).collect();
    let step = 1.0 / VIDEO_FPS;
    let brightness: Vec<f32> = frames.iter().map(|f| npy::mean32(f)).collect();
    // A scene cut is a jump far above the local motion level.
    let med = npy::median32(&diff) as f64 + 1e-3;
    let jump = py_max(22.0, med * 6.0) as f32;
    let mut scenes = Vec::new();
    let mut last = -10.0;
    for (i, d) in diff.iter().enumerate() {
        let t = (i + 1) as f64 * step;
        if *d > jump && t - last > 0.8 {
            scenes.push(py_round(t, 2));
            last = t;
        }
    }
    let still = 1.2f64 as f32;
    let static_mask: Vec<bool> = std::iter::once(false).chain(diff.iter().map(|d| *d < still)).collect();
    let statics = runs(&static_mask, step, 3.0);
    let black = runs(&brightness.iter().map(|b| *b < 18.0).collect::<Vec<_>>(), step, 0.4);
    let per_sec = VIDEO_FPS as usize;
    let motion: Vec<f64> = (0..diff.len() / per_sec).map(|i| py_round(npy::mean32(&diff[i * per_sec..(i + 1) * per_sec]) as f64, 2)).collect();
    json!({
        "scenes": scenes,
        "static": ranges(&statics),
        "black": ranges(&black),
        "motion": motion,
        "avg_motion": py_round(npy::mean32(&diff) as f64, 2),
    })
}

fn num(v: &Value, k: &str) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

fn spans(v: &Value, k: &str) -> Vec<(f64, f64)> {
    v.get(k).and_then(Value::as_array).into_iter().flatten().map(|s| (num(s, "start"), num(s, "end"))).collect()
}

/// The suggestions, most urgent first and then by time (analyzer._suggest).
fn suggest(audio: &Value, video: &Value, duration: f64, pad: f64) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut add = |kind: &str, start: f64, end: f64, title: &str, detail: String, action: &str, severity: &str| {
        out.push(json!({
            "id": format!("{kind}_{}", out.len()), "kind": kind, "start": py_round(py_max(0.0, start), 2),
            "end": py_round(py_min(duration, end), 2), "title": title, "detail": detail, "action": action, "severity": severity,
        }));
    };
    for (a, b) in spans(audio, "silences") {
        let length = b - a;
        if a < 0.2 && length < 3.0 {
            add("dead_start", a, b - pad, "Slow start", format!("{length:.1}s of quiet before anyone speaks — viewers swipe away in the first second."), "cut", "high");
        } else if b > duration - 0.2 {
            add("dead_end", a + pad, b, "Quiet ending", format!("The last {length:.1}s are silent."), "cut", "medium");
        } else if length >= 2.5 {
            add("long_pause", a, b, "Long pause", format!("{length:.1}s without speech. Cut it, or cover it with a picture, music or a title."), "image", "high");
        } else if a + pad < b - pad {
            add("pause", a + pad, b - pad, "Pause", format!("{length:.1}s gap — a jump cut keeps the pace up."), "cut", "low");
        }
    }
    for (a, b) in spans(video, "black") {
        add("black", a, b, "Black frames", format!("{:.1}s of black picture.", b - a), "cut", "high");
    }
    for (a, b) in spans(video, "static") {
        let length = b - a;
        let detail = format!("The frame hardly changes for {length:.1}s. A zoom, sticker, image or title here holds attention.");
        add("static", a, b, "Static shot", detail, if length < 8.0 { "zoom" } else { "image" }, "medium");
    }
    // Long shots with no cut (talking-head fatigue).
    let mut cuts = vec![0.0];
    cuts.extend(video.get("scenes").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64));
    cuts.push(duration);
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b - a > 12.0 {
            let mid = a + (b - a) / 2.0;
            let detail = format!("{:.0}s without a cut. A zoom punch-in or B-roll around {mid:.0}s breaks it up.", b - a);
            add("long_shot", mid - 1.0, mid + 1.0, "Long single shot", detail, "zoom", "low");
        }
    }
    let has_audio = audio.get("has_audio").and_then(Value::as_bool).unwrap_or(false);
    if duration > 3.0 {
        add("hook", 0.0, py_min(3.0, duration), "Add a hook title", "Reels and Shorts decide in the first 3 seconds — a big title here helps.".into(), "title", "medium");
    }
    if has_audio && audio.get("speech_ratio").and_then(Value::as_f64).unwrap_or(1.0) < 0.35 && duration > 5.0 {
        add("music", 0.0, duration, "Mostly quiet video", "Less than a third has sound — background music would help.".into(), "music", "medium");
    }
    if !has_audio && duration > 2.0 {
        add("music", 0.0, duration, "Silent video", "This clip has no sound track. Add music from the library.".into(), "music", "high");
    }
    if let Some(peak) = audio.get("peak_db").and_then(Value::as_f64).filter(|p| has_audio && *p < -12.0) {
        add("quiet", 0.0, duration, "Sound is quiet", format!("Loudest moment is only {peak:.0} dBFS — turn on Normalize in Audio."), "normalize", "medium");
    }
    if duration > 90.0 {
        add("length", 0.0, duration, "Long for Reels", format!("{duration:.0}s — Instagram Reels and Shorts work best under 90s."), "none", "low");
    }
    let order = |s: &Value| match s["severity"].as_str() {
        Some("high") => 0,
        Some("medium") => 1,
        Some("low") => 2,
        _ => 3,
    };
    out.sort_by(|x, y| order(x).cmp(&order(y)).then(num(x, "start").total_cmp(&num(y, "start"))));
    out
}

/// The whole report for a clip of `duration` seconds (analyzer.analyze).
pub fn report(audio: Value, video: Value, duration: f64, pad: f64) -> Value {
    let suggestions = suggest(&audio, &video, duration, pad);
    // Pace score: rewards speech density and cuts, penalises dead air and static shots.
    let has_audio = audio.get("has_audio").and_then(Value::as_bool).unwrap_or(false);
    let speech = if has_audio { audio.get("speech_ratio").and_then(Value::as_f64).unwrap_or(0.5) } else { 0.5 };
    let scenes = video.get("scenes").and_then(Value::as_array).map_or(0, Vec::len);
    let cuts_per_min = scenes as f64 / py_max(1.0 / 60.0, duration / 60.0);
    let static_ratio = py_sum(spans(&video, "static").iter().map(|(a, b)| b - a)) / py_max(0.1, duration);
    let score = 40.0 * speech + py_min(30.0, cuts_per_min * 3.0) + 30.0 * (1.0 - static_ratio);
    json!({
        "duration": py_round(duration, 2),
        "audio": audio,
        "video": video,
        "suggestions": suggestions,
        "pace_score": py_round_int(py_max(0.0, py_min(100.0, score))),
        "cuts_per_minute": py_round(cuts_per_min, 1),
    })
}

pub async fn analyze(cfg: &Config, path: &Path, duration: f64, pad: f64, min_silence: f64, silence_db: Option<f64>) -> Result<Value, String> {
    let (pcm, frames) = tokio::join!(decode_pcm(cfg, path, PCM_RATE, MAX_SECONDS), decode_frames(cfg, path));
    let audio = analyze_audio_pcm(&pcm?, silence_db, min_silence);
    let video = analyze_video_frames(&frames?);
    Ok(report(audio, video, duration, pad))
}

/// `POST /api/analyze` `{video_path, min_silence, pad, silence_db, task_id}`: starts the analysis and answers
/// `{task_id, status: "started"}`; the report arrives on the progress socket with the `completed` message.
pub async fn route(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let run = async {
        let body = axum::body::to_bytes(request.into_body(), 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
        let fields = [
            req("video_path", Kind::Str),
            f("min_silence", Kind::Float, json!(0.6)),
            f("pad", Kind::Float, json!(0.12)),
            f("silence_db", Kind::OptFloat, Value::Null),
            f("task_id", Kind::OptStr, Value::Null),
        ];
        let v: Map<String, Value> = crate::model::check(&crate::util::body_json(&body)?, &fields)?;
        let path = resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        let task_id = crate::export::safe_task_id(v.get("task_id"), "task_an");
        let pad = py_max(0.0, py_min(0.5, v["pad"].as_f64().unwrap_or(0.12)));
        let min_silence = py_max(0.2, py_min(5.0, v["min_silence"].as_f64().unwrap_or(0.6)));
        let silence_db = v.get("silence_db").and_then(Value::as_f64);
        let (st2, id) = (st.clone(), task_id.clone());
        tokio::spawn(async move {
            st2.progress.publish(&id, json!({"stage": "analyzing", "percent": 10.0}));
            let done = match crate::media::probe(&st2.cfg, &path).await {
                Ok(info) => analyze(&st2.cfg, &path, info.duration, pad, min_silence, silence_db).await,
                Err(e) => Err(e),
            };
            st2.progress.publish(
                &id,
                match done {
                    Ok(analysis) => json!({"stage": "completed", "percent": 100.0, "done": true, "analysis": analysis}),
                    Err(e) => json!({"stage": "error", "error": e, "done": true}),
                },
            );
        });
        Ok::<_, ApiError>(Json(json!({"task_id": task_id, "status": "started"})).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_of_true() {
        assert_eq!(runs(&[false, true, true, true, false], 0.2, 0.4), vec![(0.2, 0.8)]);
        assert_eq!(runs(&[true, false, true], 0.5, 0.6), vec![]);
    }
}
