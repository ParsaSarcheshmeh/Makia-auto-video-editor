//! The "Enhance" step: deblock, denoise, upscale, sharpen, deband and colour grade the picture, clean up the sound,
//! and an instant before/after frame for the UI (a port of `backend/enhancer.py` and its two routes).
//!
//! The config comes from the quality report's `suggested_enhancements` (possibly edited by the user, possibly by an
//! AI), so every value is checked before it reaches a filter graph: names must be one of a fixed list
//! (`safe_token`), numbers are clamped (`safe_int`, `safe_float`). Bad values fall back to defaults, never into the
//! command.
//!
//! * `POST /api/quality/preview {video_path, config, timestamp_sec}`: one JPEG, original on the left and enhanced on
//!   the right, 720 px tall, in `cache/` (old ones are pruned after six hours).
//! * `POST /api/quality/enhance {video_path, config, task_id, label}`: renders `output/<stem>_<label>.mp4` in the
//!   background with progress on the task's socket. A run that only touches the sound copies the picture untouched,
//!   and the other way round.

use std::path::{Path, PathBuf};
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
use crate::util::{err, py_clamp, py_float, py_float_str, py_min, py_repr_list, py_round, py_str, py_truthy, py_type_name};

const DEBLOCK_FILTERS: &[&str] = &["weak", "strong"];
const SHARPEN_TYPES: &[&str] = &["cas", "unsharp"];
const ZSCALE_FILTERS: &[&str] = &["point", "bilinear", "bicubic", "spline16", "spline36", "spline64", "lanczos"];
const ZSCALE_DITHERS: &[&str] = &["none", "ordered", "random", "error_diffusion"];

/// Cache files that only live for a while: A/B frames, sound previews, export subtitles, effect previews.
const CACHE_ARTIFACTS: &[(&str, &str)] = &[("ab_preview_", ".jpg"), ("audio_preview_", ".wav"), ("export_", ".ass"), ("fxpreview_", ".jpg")];

/// Removes those cache files once they are older than six hours (api._prune_cache_artifacts).
pub fn prune_cache_artifacts(cache: &Path) {
    let now = std::time::SystemTime::now();
    for entry in std::fs::read_dir(cache).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !CACHE_ARTIFACTS.iter().any(|(pre, suf)| name.starts_with(pre) && name.ends_with(suf)) {
            continue;
        }
        let old = entry.metadata().ok().and_then(|m| m.modified().ok()).and_then(|t| now.duration_since(t).ok()).is_some_and(|age| age.as_secs_f64() > 6.0 * 3600.0);
        if old {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// A config text allowed into a filter graph: one of `allowed` (after trimming), else `default`.
fn safe_token(v: Option<&Value>, allowed: &[&str], default: &str) -> String {
    match v.and_then(Value::as_str).map(str::trim) {
        Some(t) if !t.is_empty() && t.chars().all(|c| c.is_ascii_alphanumeric() || "_.-".contains(c)) && allowed.contains(&t) => t.to_owned(),
        _ => default.to_owned(),
    }
}

/// `max(lo, min(hi, int(float(v))))`, `default` when it is no number. Infinity fails as it did in Python.
fn safe_int(v: Option<&Value>, default: i64, lo: i64, hi: i64) -> Result<i64, String> {
    match v.filter(|x| !x.is_object() && !x.is_array()).and_then(py_float) {
        None => Ok(default),
        Some(x) if x.is_nan() => Ok(default),
        Some(x) if x.is_infinite() => Err("cannot convert float infinity to integer".into()),
        Some(x) => Ok((x.trunc() as i64).clamp(lo, hi)),
    }
}

/// `max(lo, min(hi, float(v)))`, `default` when it is no number or NaN.
fn safe_float(v: Option<&Value>, default: f64, lo: f64, hi: f64) -> f64 {
    match v.filter(|x| !x.is_object() && !x.is_array()).and_then(py_float) {
        Some(x) if !x.is_nan() => py_clamp(x, lo, hi),
        _ => default,
    }
}

/// `cfg.get(key, {})`: a missing part is empty; a part that is not an object fails like Python's `.get` on it.
fn part<'a>(cfg: &'a Map<String, Value>, key: &str, empty: &'a Map<String, Value>) -> Result<&'a Map<String, Value>, String> {
    match cfg.get(key) {
        None => Ok(empty),
        Some(Value::Object(m)) => Ok(m),
        Some(other) => Err(format!("'{}' object has no attribute 'get'", py_type_name(other))),
    }
}

/// Width and height of the first video stream, or None.
async fn probe_video_size(cfg: &Config, path: &Path) -> Option<(i64, i64)> {
    let p = path.to_string_lossy().into_owned();
    let out = crate::tools::run(&cfg.root, "ffprobe", &["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", &p], Duration::from_secs(15)).await;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    let (w, h) = text.split_once('x').unwrap_or((&text, ""));
    let (w, h) = (w.trim().parse::<i64>().ok()?, h.trim().parse::<i64>().ok()?);
    (w > 0 && h > 0).then_some((w, h))
}

/// The largest even size inside `tw` x `th` with the source's shape.
fn fit_within(sw: i64, sh: i64, tw: i64, th: i64) -> (i64, i64) {
    let k = py_min(tw as f64 / sw as f64, th as f64 / sh as f64);
    (((sw as f64 * k) as i64 / 2 * 2).max(2), ((sh as f64 * k) as i64 / 2 * 2).max(2))
}

/// The picture and sound filter chains for an enhancement config (enhancer.build_enhancement_filters).
pub async fn build_filters(cfg: &Config, ecfg: &Map<String, Value>, input: Option<&Path>) -> Result<(Option<String>, Option<String>), String> {
    let empty = Map::new();
    let on = |m: &Map<String, Value>, k: &str| m.get(k).is_some_and(py_truthy);
    let mut v: Vec<String> = Vec::new();
    let deblock = part(ecfg, "deblock", &empty)?;
    if on(deblock, "enabled") {
        let filt = safe_token(deblock.get("filter"), DEBLOCK_FILTERS, "weak");
        v.push(format!("deblock=filter={filt}:block={}", safe_int(deblock.get("block"), 4, 2, 64)?));
    }
    let denoise = part(ecfg, "denoise", &empty)?;
    if on(denoise, "enabled") {
        let t = safe_float(denoise.get("temporal"), 0.08, 0.001, 1.0);
        let s = safe_float(denoise.get("spatial"), 2.0, 0.0, 30.0);
        v.push(format!("atadenoise=0a={t:.4}:0b={t:.4}"));
        v.push(format!("hqdn3d={s:.2}:{s:.2}:{:.2}:{:.2}", s * 1.5, s * 1.5));
    }
    let upscale = part(ecfg, "upscale", &empty)?;
    if on(upscale, "enabled") {
        let mut tw = safe_int(upscale.get("target_width"), 1080, 16, 7680)?;
        let mut th = safe_int(upscale.get("target_height"), 1920, 16, 7680)?;
        let filt = safe_token(upscale.get("filter"), ZSCALE_FILTERS, "lanczos");
        let dither = safe_token(upscale.get("dither"), ZSCALE_DITHERS, "error_diffusion");
        if let Some(path) = input
            && let Some((sw, sh)) = probe_video_size(cfg, path).await
        {
            (tw, th) = fit_within(sw, sh, tw, th);
        }
        v.push(format!("zscale=w={}:h={}:filter={filt}:dither={dither}", (tw / 2 * 2).max(2), (th / 2 * 2).max(2)));
    }
    let sharpen = part(ecfg, "sharpen", &empty)?;
    if on(sharpen, "enabled") {
        let st = safe_float(sharpen.get("strength"), 0.40, 0.0, 1.0);
        if safe_token(sharpen.get("type"), SHARPEN_TYPES, "cas") == "cas" {
            v.push(format!("cas=strength={st:.2}"));
        } else {
            v.push(format!("unsharp=5:5:{:.2}:5:5:0.0", st * 2.0));
        }
    }
    // Deband only with a colour grade: otherwise a sound-only run would re-encode a debanded picture.
    let grade = part(ecfg, "color_grade", &empty)?;
    if on(grade, "enabled") && grade.get("deband").is_none_or(py_truthy) {
        v.push("deband=range=16:blur=false:direction=6.28".into());
    }
    if on(grade, "enabled") {
        let c = safe_float(grade.get("contrast"), 1.05, 0.1, 3.0);
        let s = safe_float(grade.get("saturation"), 1.08, 0.0, 3.0);
        let b = safe_float(grade.get("brightness"), 0.0, -1.0, 1.0);
        v.push(format!("eq=contrast={c:.4}:saturation={s:.4}:brightness={b:.4}"));
    }
    let audio = crate::audio_restorer::build_audio_filters(&cfg.root, &Value::Object(ecfg.clone()))?;
    Ok(((!v.is_empty()).then(|| v.join(",")), audio))
}

/// The before/after JPEG (enhancer.generate_ab_comparison_frame). Err as the Python's exception text.
pub async fn ab_frame(cfg: &Config, video: &Path, out: &Path, ecfg: &Map<String, Value>, at: f64) -> Result<(), String> {
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let (vf, _) = build_filters(cfg, ecfg, Some(video)).await?;
    let enh = vf.unwrap_or_else(|| "null".into());
    let fc = format!(
        "[0:v]split=2[orig][to_enh];[to_enh]{enh}[enh];\
         [orig]scale=-2:720,setsar=1,drawtext=text='ORIGINAL':fontcolor=white:fontsize=28:box=1:boxcolor=black@0.6:boxborderw=6:x=20:y=20[left];\
         [enh]scale=-2:720,setsar=1,drawtext=text='ENHANCED':fontcolor=yellow:fontsize=28:box=1:boxcolor=black@0.6:boxborderw=6:x=20:y=20[right];\
         [left][right]hstack=inputs=2[outv]"
    );
    let cmd: Vec<String> = ["ffmpeg", "-y", "-ss", &py_float_str(at), "-i", &video.to_string_lossy(), "-filter_complex", &fc, "-map", "[outv]", "-vframes", "1", "-q:v", "2", &out.to_string_lossy()]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let args: Vec<&str> = cmd[1..].iter().map(String::as_str).collect();
    let res = crate::tools::run(&cfg.root, "ffmpeg", &args, Duration::from_secs(600)).await;
    if res.ok {
        Ok(())
    } else {
        // CalledProcessError's text; ffmpeg's code as Python saw it (a signal shows as -N there, rare enough to call -1).
        Err(format!("Command '{}' returned non-zero exit status {}.", py_repr_list(&cmd), res.code.unwrap_or(-1)))
    }
}

/// A progress message for a running ffmpeg job (`stage` "enhancing" / "compressing").
pub fn progress_message(stage: &str, done: f64, speed: &str, fps: f64, total: f64) -> Value {
    json!({
        "stage": stage, "percent": py_min(99.9, py_round(done / total * 100.0, 1)), "fps": fps, "speed": speed, "time_sec": done, "total_sec": total,
    })
}

/// Renders the enhanced file (enhancer.enhance_video), with the card's H.264 encoder when it works.
pub async fn enhance_video(cfg: &Config, input: &Path, output: &Path, ecfg: &Map<String, Value>, total: f64, channels: i64, mut progress: impl FnMut(Value)) -> Result<PathBuf, String> {
    let input = input.canonicalize().map_err(|e| e.to_string())?;
    if let Some(dir) = output.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let (vf, af) = build_filters(cfg, ecfg, Some(&input)).await?;
    let mut cmd: Vec<String> = vec!["ffmpeg".into(), "-y".into(), "-i".into(), input.to_string_lossy().into_owned()];
    if let Some(v) = &vf {
        cmd.extend(["-vf".into(), v.clone()]);
    }
    if let Some(a) = &af {
        cmd.extend(["-af".into(), a.clone()]);
    }
    let usable = crate::encoders::usable(&cfg.root).await;
    let encoders: Vec<&str> = ["hevc_nvenc", "h264_nvenc", "av1_nvenc", "libx264"].into_iter().filter(|n| usable.contains(n)).collect();
    let mut codec = ecfg.get("video_codec").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default();
    if !encoders.contains(&codec.as_str()) {
        // H.264 first: HEVC and AV1 files often cannot play in the browser.
        codec = ["h264_nvenc", "libx264"].into_iter().find(|n| encoders.contains(n)).or(encoders.first().copied()).unwrap_or("libx264").into();
    }
    let add = |cmd: &mut Vec<String>, a: &[&str]| cmd.extend(a.iter().map(|s| s.to_string()));
    if vf.is_none() {
        add(&mut cmd, &["-c:v", "copy"]);
    } else if codec.ends_with("_nvenc") {
        add(&mut cmd, &["-c:v", &codec, "-preset", "p6", "-rc", "vbr", "-cq", "18", "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "yuv420p"]);
    } else {
        add(&mut cmd, &["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]);
    }
    if af.is_none() {
        add(&mut cmd, &["-c:a", "copy"]);
    } else {
        add(&mut cmd, &["-c:a", "aac", "-b:a", "192k", "-ac", &channels.max(1).to_string()]);
    }
    add(&mut cmd, &["-movflags", "+faststart", &output.to_string_lossy()]);
    crate::editor::run_ffmpeg_coded(cfg, &cmd, |t, speed, fps| {
        if total > 0.0 {
            progress(progress_message("enhancing", t, speed, fps, total));
        }
    })
    .await
    .map_err(|(code, tail)| format!("FFmpeg enhancement failed (code {code}):\n{tail}\n"))?;
    progress(json!({"stage": "enhancing", "percent": 100.0}));
    Ok(output.to_path_buf())
}

async fn body(request: Request, fields: &[crate::model::Field]) -> Result<Map<String, Value>, ApiError> {
    let bytes = axum::body::to_bytes(request.into_body(), 16 * 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    crate::model::check(&crate::util::body_json(&bytes)?, fields)
}

pub async fn preview_route(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let run = async {
        let v = body(request, &[req("video_path", Kind::Str), req("config", Kind::DictAny), f("timestamp_sec", Kind::Float, json!(3.0))]).await?;
        let p = resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        prune_cache_artifacts(&st.cfg.cache);
        let out = st.cfg.cache.join(format!("ab_preview_{}.jpg", crate::util::random_id(6)));
        let ecfg = v.get("config").and_then(Value::as_object).cloned().unwrap_or_default();
        let at = crate::util::py_max(0.0, v["timestamp_sec"].as_f64().unwrap_or(3.0));
        ab_frame(&st.cfg, &p, &out, &ecfg, at).await.map_err(|e| err(StatusCode::UNPROCESSABLE_ENTITY, format!("Failed to generate A/B preview: {e}")))?;
        let name = out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok::<_, ApiError>(Json(json!({"preview_url": format!("/api/cache/{name}"), "preview_path": out.to_string_lossy()})).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

pub async fn enhance_route(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let run = async {
        let fields = [req("video_path", Kind::Str), req("config", Kind::DictAny), f("task_id", Kind::OptStr, Value::Null), f("label", Kind::Str, json!("enhanced"))];
        let v = body(request, &fields).await?;
        let p = resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        let task_id = crate::export::safe_task_id(v.get("task_id"), "task_enh");
        let label = v.get("label").and_then(Value::as_str).filter(|l| ["enhanced", "denoised", "sharpened"].contains(l)).unwrap_or("enhanced");
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let out = st.cfg.output.join(format!("{stem}_{label}.mp4"));
        let reply = json!({"task_id": task_id, "output_path": out.to_string_lossy()});
        let ecfg = v.get("config").and_then(Value::as_object).cloned().unwrap_or_default();
        let st2 = st.clone();
        tokio::spawn(async move {
            let send = |d: Value| st2.progress.publish(&task_id, d);
            let result = async {
                let meta = crate::quality::probe_metadata(&st2.cfg, &p).await?;
                let channels = if meta.audio_channels != 0 { meta.audio_channels } else { 2 };
                enhance_video(&st2.cfg, &p, &out, &ecfg, meta.duration, channels, send).await
            }
            .await;
            send(match result {
                Ok(_) => json!({
                    "stage": "completed", "percent": 100.0, "done": true, "output_path": out.to_string_lossy(),
                    "output_name": out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                }),
                Err(e) => json!({"stage": "error", "error": e, "done": true}),
            });
        });
        Ok::<_, ApiError>(Json(reply).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_checked() {
        assert_eq!(safe_token(Some(&json!(" strong ")), DEBLOCK_FILTERS, "weak"), "strong");
        assert_eq!(safe_token(Some(&json!("strong;rm")), DEBLOCK_FILTERS, "weak"), "weak");
        assert_eq!(safe_int(Some(&json!("9.7")), 4, 2, 64), Ok(9));
        assert_eq!(safe_int(Some(&json!(null)), 4, 2, 64), Ok(4));
        assert_eq!(safe_float(Some(&json!("nan")), 0.08, 0.001, 1.0), 0.08);
        assert_eq!(safe_float(Some(&json!(5)), 0.08, 0.001, 1.0), 1.0);
        assert_eq!(fit_within(1280, 720, 1080, 1920), (1080, 606));
    }
}
