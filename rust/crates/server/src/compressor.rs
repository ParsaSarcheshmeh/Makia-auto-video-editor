//! Making a video smaller (a port of `backend/compressor.py` and `POST /api/compression/run`).
//!
//! The config picks a codec family ("h264", "hevc", "av1") or an encoder name; the graphics card's encoder is used
//! when it really works and the processor's otherwise (`encoders::pick`). Two ways to size the result:
//!
//! * quality (`cq`, the default "smart_cq" mode): constant quality, the file is as big as it needs to be;
//! * `mode: "target_size"` with `target_mb`: the bit rate is worked out from the length so the file lands near that size
//!   (`target_mb * 8192 / seconds` kbit/s in total, minus the sound's share, never under 250).
//!
//! The picture is always 8-bit 4:2:0 (plays everywhere; NVENC refuses 4:4:4), the sound AAC.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::config::Config;
use crate::media::{ApiError, is_guest, resolve_media_path_as};
use crate::model::{Kind, f, req};
use crate::util::{err, py_str, py_to_float, py_to_int, py_truthy, py_type_name};

/// `cfg.get(key, default)` given to Popen as one argument: it has to be text.
fn text_arg(cfg: &Map<String, Value>, key: &str, default: &str) -> Result<String, String> {
    match cfg.get(key) {
        None => Ok(default.into()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(other) => Err(format!("expected str, bytes or os.PathLike object, not {}", py_type_name(other))),
    }
}

/// `int(cfg.get(key, default))`.
fn int_of(cfg: &Map<String, Value>, key: &str, default: Value) -> Result<i64, String> {
    py_to_int(cfg.get(key).unwrap_or(&default))
}

/// The ffmpeg command for a compression config (the first half of compressor.compress_video).
pub async fn build_command(cfg: &Config, input: &Path, output: &Path, c: &Map<String, Value>, duration: f64) -> Result<Vec<String>, String> {
    let requested = c.get("codec").filter(|v| py_truthy(v)).map_or_else(|| "h264".to_owned(), py_str);
    let codec = crate::encoders::pick(crate::encoders::usable(&cfg.root).await, &requested, "libx264");
    let audio_kbps = int_of(c, "audio_bitrate_kbps", json!(160))?;
    let seconds = if duration > 0.0 { duration } else { 10.0 };
    let mut v_kbps: Option<i64> = None;
    if c.get("mode").is_some_and(|m| m == "target_size") {
        let target_mb = c.get("target_mb").map_or(Ok(24.0), py_to_float)?;
        let total = target_mb * 8192.0 / seconds - audio_kbps as f64;
        if !total.is_finite() {
            return Err(format!("cannot convert float {} to integer", if total.is_nan() { "NaN" } else { "infinity" }));
        }
        v_kbps = Some((total.trunc() as i64).max(250));
    }
    let mut bad_arg: Option<String> = None;
    let mut cmd: Vec<String> = ["ffmpeg", "-y", "-i", &input.to_string_lossy(), "-map", "0:v:0", "-map", "0:a?"].iter().map(|s| s.to_string()).collect();
    let add = |cmd: &mut Vec<String>, a: &[&str]| cmd.extend(a.iter().map(|s| s.to_string()));
    let rate = |k: i64| [format!("{k}k"), format!("{}k", (k as f64 * 1.35) as i64), format!("{}k", (k as f64 * 2.0) as i64)];
    match codec.as_str() {
        "hevc_nvenc" | "av1_nvenc" | "h264_nvenc" => {
            // Python only found a preset that is not text when ffmpeg was started, after every other check.
            let preset = text_arg(c, "preset", "p6");
            add(&mut cmd, &["-c:v", &codec, "-preset", preset.as_deref().unwrap_or("")]);
            bad_arg = preset.err();
            match v_kbps {
                Some(k) => {
                    let [b, max, buf] = rate(k);
                    add(&mut cmd, &["-b:v", &b, "-maxrate", &max, "-bufsize", &buf, "-rc", "vbr"]);
                }
                None => {
                    let cq = int_of(c, "cq", json!(21))?.to_string();
                    add(&mut cmd, &["-rc", "vbr", "-cq", &cq, "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1"]);
                }
            }
        }
        "libsvtav1" => match v_kbps {
            Some(k) => add(&mut cmd, &["-c:v", "libsvtav1", "-b:v", &format!("{k}k"), "-preset", "6"]),
            None => {
                let crf = int_of(c, "cq", c.get("crf").cloned().unwrap_or(json!(26)))?.to_string();
                add(&mut cmd, &["-c:v", "libsvtav1", "-crf", &crf, "-preset", "6"]);
            }
        },
        "libx265" | "libx264" => match v_kbps {
            Some(k) => {
                let [b, max, buf] = rate(k);
                add(&mut cmd, &["-c:v", &codec, "-b:v", &b, "-maxrate", &max, "-bufsize", &buf, "-preset", "medium"]);
            }
            None => {
                let default = if codec == "libx265" { 22 } else { 20 };
                let crf = int_of(c, "cq", c.get("crf").cloned().unwrap_or(json!(default)))?.to_string();
                add(&mut cmd, &["-c:v", &codec, "-crf", &crf, "-preset", "medium"]);
            }
        },
        _ => {}
    }
    add(&mut cmd, &["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", &format!("{audio_kbps}k"), "-movflags", "+faststart", &output.to_string_lossy()]);
    bad_arg.map_or(Ok(cmd), Err)
}

/// Compresses `input` into `output` with progress (compressor.compress_video).
pub async fn compress_video(cfg: &Config, input: &Path, output: &Path, c: &Map<String, Value>, duration: f64, mut progress: impl FnMut(Value)) -> Result<PathBuf, String> {
    let input = input.canonicalize().map_err(|e| e.to_string())?;
    if let Some(dir) = output.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let cmd = build_command(cfg, &input, output, c, duration).await?;
    crate::editor::run_ffmpeg_coded(cfg, &cmd, |t, speed, fps| {
        if duration > 0.0 {
            progress(crate::enhancer::progress_message("compressing", t, speed, fps, duration));
        }
    })
    .await
    .map_err(|(code, tail)| format!("FFmpeg compression failed (code {code}):\n{tail}\n"))?;
    progress(json!({"stage": "compressing", "percent": 100.0}));
    Ok(output.to_path_buf())
}

pub async fn route(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let run = async {
        let bytes = axum::body::to_bytes(request.into_body(), 16 * 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
        let fields = [req("video_path", Kind::Str), req("config", Kind::DictAny), f("task_id", Kind::OptStr, Value::Null)];
        let v = crate::model::check(&crate::util::body_json(&bytes)?, &fields)?;
        let p = resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        let task_id = crate::export::safe_task_id(v.get("task_id"), "task_comp");
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let out = st.cfg.output.join(format!("{stem}_compressed.mp4"));
        let reply = json!({"task_id": task_id, "output_path": out.to_string_lossy()});
        let c = v.get("config").and_then(Value::as_object).cloned().unwrap_or_default();
        let st2 = st.clone();
        tokio::spawn(async move {
            let send = |d: Value| st2.progress.publish(&task_id, d);
            let result = async {
                let meta = crate::quality::probe_metadata(&st2.cfg, &p).await?;
                compress_video(&st2.cfg, &p, &out, &c, meta.duration, send).await?;
                std::fs::metadata(&out).map(|m| m.len()).map_err(|e| e.to_string())
            }
            .await;
            send(match result {
                Ok(size) => json!({
                    "stage": "completed", "percent": 100.0, "done": true, "output_path": out.to_string_lossy(),
                    "output_name": out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), "size_bytes": size,
                }),
                Err(e) => json!({"stage": "error", "error": e, "done": true}),
            });
        });
        Ok::<_, ApiError>(Json(reply).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}
