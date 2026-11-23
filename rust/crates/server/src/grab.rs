//! Pieces taken out of a media file on request (ports of two routes in backend/api.py):
//!
//! * `POST /api/frame` `{video_path, time}`: the frame under the playhead as a full-size PNG in `output/`
//!   (`<stem>_frame_<ms>.png`), answered with its path, name and `/api/output/...` URL.
//! * `POST /api/media/extract-audio` `{path, start, end}`: the sound of a video (or a stretch of it) as its own AAC
//!   file in `uploads/`, so the editor can move it apart from the picture. `end` at or before `start` means "to the end".

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use percent_encoding::utf8_percent_encode;
use serde_json::{Value, json};

use crate::AppState;
use crate::media::{ApiError, QUOTE, is_guest, resolve_media_path_as, stream_url};
use crate::model::{Kind, f};
use crate::tools;
use crate::util::err;

async fn body_of(req: Request, fields: &[crate::model::Field]) -> Result<serde_json::Map<String, Value>, ApiError> {
    let body = axum::body::to_bytes(req.into_body(), 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    crate::model::check(&crate::util::body_json(&body)?, fields)
}

fn num(v: &serde_json::Map<String, Value>, k: &str) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

/// The last `n` characters of `s` (Python's `s[-n:]`).
fn tail(s: &str, n: usize) -> String {
    let count = s.chars().count();
    s.chars().skip(count.saturating_sub(n)).collect()
}

pub async fn frame(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let guest = is_guest(&req);
    let run = async {
        let v = body_of(req, &[crate::model::req("video_path", Kind::Str), f("time", Kind::Float, json!(0.0))]).await?;
        let p = resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        let t = num(&v, "time").max(0.0);
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let out = st.cfg.output.join(format!("{stem}_frame_{}.png", (t * 1000.0) as i64));
        let (ps, os, ts) = (p.to_string_lossy().into_owned(), out.to_string_lossy().into_owned(), format!("{t:.3}"));
        let res = tools::run(&st.cfg.root, "ffmpeg", &["-v", "error", "-y", "-ss", &ts, "-i", &ps, "-frames:v", "1", &os], Duration::from_secs(600)).await;
        if !res.ok || !out.is_file() {
            return Err(err(StatusCode::UNPROCESSABLE_ENTITY, format!("Could not grab the frame: {}", tail(&res.stderr, 300))));
        }
        let name = out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Json(json!({"output_path": os, "output_name": name, "url": format!("/api/output/{}", utf8_percent_encode(&name, QUOTE))})).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

pub async fn extract_audio(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let guest = is_guest(&req);
    let run = async {
        let v = body_of(req, &[crate::model::req("path", Kind::Str), f("start", Kind::Float, json!(0.0)), f("end", Kind::Float, json!(0.0))]).await?;
        let src = resolve_media_path_as(&st.cfg, v.get("path").and_then(Value::as_str), guest)?;
        // Python let a failed probe escape here, which FastAPI answers with a bare 500.
        let Ok(info) = crate::media::probe(&st.cfg, &src).await else {
            return Ok((StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error").into_response());
        };
        if !info.has_audio {
            return Err(err(StatusCode::UNPROCESSABLE_ENTITY, "This video has no sound"));
        }
        let start = num(&v, "start").max(0.0);
        let end = if num(&v, "end") > start { num(&v, "end") } else { info.duration };
        let length = (end - start).max(0.1);
        let stem = src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let out = st.cfg.uploads.join(format!("audio_{stem}_{}_{}.m4a", (start * 1000.0) as i64, crate::util::random_id(5)));
        // A start before the picture's first frame must not be an input seek: it would drop the sound before that frame
        // (`media::Opening`). Then the file is read from the top and the start is cut off at the output instead.
        let open = crate::media::Opening::new(start, info.lead);
        let (ls, ps, os) = (format!("{:.3}", open.read(length)), src.to_string_lossy().into_owned(), out.to_string_lossy().into_owned());
        let mut args: Vec<String> = ["-v", "error", "-y"].map(String::from).to_vec();
        if let Some(seek) = open.seek {
            args.extend(["-ss".to_owned(), format!("{seek:.3}")]);
        }
        args.extend(["-t".to_owned(), ls, "-i".to_owned(), ps]);
        if open.skip > 0.0005 {
            args.extend(["-ss".to_owned(), format!("{:.3}", open.skip)]);
        }
        args.extend(["-vn", "-c:a", "aac", "-b:a", "256k"].map(String::from));
        args.push(os.clone());
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let res = tools::run(&st.cfg.root, "ffmpeg", &args, Duration::from_secs(300)).await;
        if !res.ok || !out.is_file() {
            return Err(err(StatusCode::UNPROCESSABLE_ENTITY, "Could not take the sound out of this video"));
        }
        let name = out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Json(json!({"path": os, "name": name, "url": stream_url(&out), "duration": length})).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}
