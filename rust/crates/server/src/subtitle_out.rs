//! Captions leaving the studio (ports of `/api/render` and `/api/export` in backend/api.py, and of
//! `ass_engine.burn_subtitles_nvenc`).
//!
//! * `POST /api/render {video_path, captions, preset, task_id}`: writes the styled ASS file for the clip's real size
//!   to `cache/<stem>_<task>.ass`, then burns it into `output/<stem>_subtitled.mp4` in the background (libass through
//!   ffmpeg's `subtitles` filter; the card's H.264 encoder when it works, x264 otherwise; the sound is copied).
//! * `POST /api/export {captions, preset, format, video_path}`: the captions as text, `{content, mime, filename}`:
//!   SRT, WebVTT, or ASS (drawn for the clip's size when `video_path` is given, else for 1080x1920).

use std::path::Path;
use std::sync::Arc;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::audio_restorer::escape_filter_path;
use crate::config::Config;
use crate::media::{ApiError, is_guest, resolve_media_path_as};
use crate::model::{Kind, f, req};
use crate::util::{err, py_divmod, py_float, py_str, py_truthy};

/// Burns `ass` into `video` (ass_engine.burn_subtitles_nvenc), with "burning" progress messages.
pub async fn burn(cfg: &Config, video: &Path, ass: &Path, out: &Path, total: f64, mut progress: impl FnMut(Value)) -> Result<(), String> {
    let video = video.canonicalize().map_err(|e| e.to_string())?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let fonts = cfg.fonts.canonicalize().unwrap_or_else(|_| cfg.fonts.clone());
    let vf = format!("subtitles=filename='{}':fontsdir='{}'", escape_filter_path(ass), escape_filter_path(&fonts));
    // H.264 by default so the burned file plays back in the app's own preview.
    let codec: &[&str] = if crate::encoders::usable(&cfg.root).await.contains("h264_nvenc") {
        &["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "19", "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "yuv420p"]
    } else {
        &["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
    };
    let mut cmd: Vec<String> = vec!["ffmpeg".into(), "-y".into(), "-i".into(), video.to_string_lossy().into_owned(), "-vf".into(), vf];
    cmd.extend(codec.iter().map(|s| s.to_string()));
    cmd.extend(["-c:a", "copy", "-movflags", "+faststart"].iter().map(|s| s.to_string()));
    cmd.push(out.to_string_lossy().into_owned());
    crate::editor::run_ffmpeg_coded(cfg, &cmd, |t, speed, fps| {
        if total > 0.0 {
            progress(crate::enhancer::progress_message("burning", t, speed, fps, total));
        }
    })
    .await
    .map_err(|(code, tail)| format!("FFmpeg burn failed (code {code}):\n{tail}\n"))?;
    progress(json!({"stage": "burning", "percent": 100.0, "done": true}));
    Ok(())
}

async fn body_of(request: Request, fields: &[crate::model::Field]) -> Result<Map<String, Value>, ApiError> {
    let bytes = axum::body::to_bytes(request.into_body(), 64 * 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    crate::model::check(&crate::util::body_json(&bytes)?, fields)
}

fn ass_paths(cfg: &Config) -> crate::ass::Paths<'_> {
    crate::ass::Paths { root: &cfg.root, fonts: &cfg.fonts, cache: &cfg.cache }
}

pub async fn render(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let run = async {
        let fields = [req("video_path", Kind::Str), req("captions", Kind::ListDictAnyRequired), req("preset", Kind::DictAny), f("task_id", Kind::OptStr, Value::Null)];
        let v = body_of(request, &fields).await?;
        let p = resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        let task_id = crate::export::safe_task_id(v.get("task_id"), "task_render");
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let out_ass = st.cfg.cache.join(format!("{stem}_{task_id}.ass"));
        let out = st.cfg.output.join(format!("{stem}_subtitled.mp4"));
        let meta = crate::quality::probe_metadata(&st.cfg, &p).await.map_err(|e| err(StatusCode::UNPROCESSABLE_ENTITY, format!("Cannot probe video: {e}")))?;
        let captions = v.get("captions").and_then(Value::as_array).cloned().unwrap_or_default();
        let preset = v.get("preset").and_then(Value::as_object).cloned().unwrap_or_default();
        let text = crate::ass::generate(&ass_paths(&st.cfg), &captions, &preset, meta.width, meta.height).await;
        std::fs::create_dir_all(&st.cfg.cache).and_then(|_| std::fs::write(&out_ass, text)).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let reply = json!({"task_id": task_id, "ass_path": out_ass.to_string_lossy(), "output_path": out.to_string_lossy()});
        let st2 = st.clone();
        tokio::spawn(async move {
            let send = |d: Value| st2.progress.publish(&task_id, d);
            let result = async {
                burn(&st2.cfg, &p, &out_ass, &out, meta.duration, send).await?;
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

/// `HH:MM:SS<sep>mmm` the way the Python wrote it, with Python's floor division and modulo (so a negative time keeps
/// Python's odd but stable look). None where Python's int() failed (NaN or infinity), which was a bare 500 there.
fn clock(s: f64, sep: char) -> Option<String> {
    let int = |x: f64| x.is_finite().then(|| x.trunc() as i64);
    let hours = int(py_divmod(s, 3600.0).0)?;
    let minutes = int(py_divmod(py_divmod(s, 3600.0).1, 60.0).0)?;
    let secs = int(py_divmod(s, 60.0).1)?;
    let ms = int(py_divmod(s, 1.0).1 * 1000.0)?;
    Some(format!("{hours:02}:{minutes:02}:{secs:02}{sep}{ms:03}"))
}

/// The numbered cue list shared by SRT and WebVTT; cues whose times are not numbers are skipped (their number too).
fn cues(captions: &[Value], sep: char) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for (i, cap) in captions.iter().enumerate() {
        let time = |k: &str| match cap.get(k) {
            None => Some(0.0),
            Some(v) if v.is_array() || v.is_object() || v.is_null() => None,
            Some(v) => py_float(v),
        };
        let (Some(s), Some(e)) = (time("start"), time("end")) else { continue };
        let text = cap.get("text").filter(|t| py_truthy(t)).map(py_str).unwrap_or_default();
        out.push(format!("{}\n{} --> {}\n{text}\n", i + 1, clock(s, sep)?, clock(e, sep)?));
    }
    Some(out)
}

pub async fn export(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let run = async {
        let fields = [
            req("captions", Kind::ListDictAnyRequired),
            f("preset", Kind::OptDictAny, Value::Null),
            f("format", Kind::Str, json!("srt")),
            f("video_path", Kind::OptStr, Value::Null),
        ];
        let v = body_of(request, &fields).await?;
        let captions = v.get("captions").and_then(Value::as_array).cloned().unwrap_or_default();
        let bare_500 = || Ok((StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error").into_response());
        match v.get("format").and_then(Value::as_str).unwrap_or("") {
            "srt" => match cues(&captions, ',') {
                Some(lines) => Ok(Json(json!({"content": lines.join("\n"), "mime": "text/plain", "filename": "subtitles.srt"})).into_response()),
                None => bare_500(),
            },
            "vtt" => match cues(&captions, '.') {
                Some(lines) => {
                    let mut all = vec!["WEBVTT\n".to_owned()];
                    all.extend(lines);
                    Ok(Json(json!({"content": all.join("\n"), "mime": "text/vtt", "filename": "subtitles.vtt"})).into_response())
                }
                None => bare_500(),
            },
            "ass" => {
                let preset = match v.get("preset").and_then(Value::as_object).filter(|p| !p.is_empty()) {
                    Some(p) => p.clone(),
                    None => st.presets.all(&st).first().and_then(Value::as_object).cloned().unwrap_or_default(),
                };
                // Draw for the real clip so positions and sizes hold; a clip that cannot be read keeps 1080x1920.
                let (mut w, mut h) = (1080, 1920);
                if let Some(raw) = v.get("video_path").and_then(Value::as_str).filter(|s| !s.is_empty())
                    && let Ok(p) = resolve_media_path_as(&st.cfg, Some(raw), guest)
                    && let Ok(meta) = crate::quality::probe_metadata(&st.cfg, &p).await
                {
                    (w, h) = (meta.width, meta.height);
                }
                let text = crate::ass::generate(&ass_paths(&st.cfg), &captions, &preset, w, h).await;
                // Python wrote the file and read it back, which turns \r\n and \r into \n.
                let content = text.replace("\r\n", "\n").replace('\r', "\n");
                Ok(Json(json!({"content": content, "mime": "text/x-ssa", "filename": "subtitles.ass"})).into_response())
            }
            _ => Err(err(StatusCode::BAD_REQUEST, "Unsupported format. Supported: srt, ass, vtt")),
        }
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clocks_like_python() {
        // Python: the same f-string over 3661.5, 59.9996, -1.25
        assert_eq!(clock(3661.5, ',').as_deref(), Some("01:01:01,500"));
        assert_eq!(clock(59.9996, '.').as_deref(), Some("00:00:59.999"));
        assert_eq!(clock(-1.25, ',').as_deref(), Some("-1:59:58,750"));
        assert_eq!(clock(f64::NAN, ','), None);
    }
}
