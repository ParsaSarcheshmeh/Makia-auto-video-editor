//! Files coming in and finished files going out.
//!
//! ```text
//! POST   /api/upload           multipart field `file` -> {status, file_path, file_name, size_bytes}
//! POST   /api/load-local       {path}  an existing file, checked like any media path -> same shape
//! GET    /api/outputs          finished exports, newest first, with their share link token
//! DELETE /api/outputs/{name}   an export (owner only)
//! GET    /api/library/audio    sound already on this computer (uploads named audio_* or music_*)
//! ```
//!
//! An upload is written straight to disk as it arrives (any size up to 10 GB, never held in memory) under a fresh
//! name (`video_1a2b3c4d.mp4`, `image_...`, `audio_...`): the name the browser sent only decides the kind and the
//! extension, so it can never point anywhere else. A failed or aborted upload leaves nothing behind.

use std::path::Path;
use std::sync::Arc;

use axum::Json;
use axum::extract::{Multipart, Path as UrlPath, Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;

use crate::AppState;
use crate::media::{self, ApiError, is_guest, problem, stream_url};
use crate::util::{self, err};

const MAX_UPLOAD: u64 = 10 * 1024 * 1024 * 1024;
const IMAGE: &[&str] = &[".png", ".jpg", ".jpeg", ".webp", ".gif"];
const VIDEO: &[&str] = &[".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"];
const AUDIO: &[&str] = &[".mp3", ".wav", ".aac", ".flac", ".ogg", ".m4a", ".opus", ".webm"];

/// Python's `Path(name).suffix.lower()`: the last ".xyz" of the file name, or "".
fn suffix(name: &str) -> String {
    let base = name.rsplit('/').next().unwrap_or(name);
    match base.rfind('.') {
        Some(i) if i > 0 && i + 1 < base.len() => base[i..].to_lowercase(),
        _ => String::new(),
    }
}

/// The stored name's prefix and extension for an upload, or None when it is not a kind the studio takes.
pub fn kind_of(filename: &str, content_type: &str) -> Option<(&'static str, String)> {
    let mut ext = suffix(filename);
    let kind = content_type.to_lowercase();
    if IMAGE.contains(&ext.as_str()) || kind.starts_with("image/") {
        if !IMAGE.contains(&ext.as_str()) {
            ext = ".png".into();
        }
        return Some(("image", ext));
    }
    if kind.starts_with("audio/") || (AUDIO.contains(&ext.as_str()) && !VIDEO.contains(&ext.as_str())) {
        if !AUDIO.contains(&ext.as_str()) {
            ext = if kind.contains("webm") {
                ".webm"
            } else if kind.contains("ogg") {
                ".ogg"
            } else {
                ".mp3"
            }
            .into();
        }
        return Some(("audio", ext));
    }
    VIDEO.contains(&ext.as_str()).then_some(("video", ext))
}

fn saved(path: &Path) -> Value {
    json!({
        "status": "success",
        "file_path": path.to_string_lossy(),
        "file_name": path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        "size_bytes": std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
    })
}

pub async fn upload(State(st): State<Arc<AppState>>, form: Multipart) -> Response {
    let run = async { Ok::<_, ApiError>(Json(take(&st, form).await?).into_response()) };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

/// Writes the first `file` field of `form` into `uploads/` under a fresh name and answers as `saved` does. Shared with
/// the phone's "send to studio" (`pairing::send`), which adds the phone to the answer.
pub async fn take(st: &AppState, mut form: Multipart) -> Result<Value, ApiError> {
    let missing = || ApiError::invalid(vec![problem("missing", json!(["body", "file"]), "Field required", Value::Null)]);
    let mut field = loop {
        match form.next_field().await {
            Ok(Some(f)) if f.name() == Some("file") => break f,
            Ok(Some(_)) => continue,
            Ok(None) => return Err(missing()),
            Err(e) => return Err(err(StatusCode::BAD_REQUEST, format!("The upload was cut off: {e}"))),
        }
    };
    let filename = field.file_name().unwrap_or("video.mp4").to_owned();
    let filename = if filename.is_empty() { "video.mp4".to_owned() } else { filename };
    let content_type = field.content_type().unwrap_or("").to_owned();
    let (prefix, ext) = kind_of(&filename, &content_type)
        .ok_or_else(|| err(StatusCode::BAD_REQUEST, "Upload a supported video, image or audio format"))?;
    let dest = st.cfg.uploads.join(format!("{prefix}_{}{ext}", util::random_id(8)));
    let mut file = tokio::fs::File::create(&dest).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut total: u64 = 0;
    let result: Result<(), ApiError> = async {
        while let Some(chunk) = field.chunk().await.map_err(|e| err(StatusCode::BAD_REQUEST, format!("The upload was cut off: {e}")))? {
            total += chunk.len() as u64;
            if total > MAX_UPLOAD {
                return Err(err(StatusCode::PAYLOAD_TOO_LARGE, "File size exceeds maximum allowed limit (10 GB)"));
            }
            file.write_all(&chunk).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        }
        file.flush().await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
    }
    .await;
    drop(file);
    if let Err(e) = result {
        let _ = tokio::fs::remove_file(&dest).await;
        return Err(e);
    }
    // The name the phone or the browser sent is kept beside the stored one: the stored name is fresh and random, but the
    // person recognises their own file ("beach.mp4"), so the Share tab shows theirs and keeps this one for the path.
    let mut out = saved(&dest);
    out["original_name"] = json!(filename);
    Ok(out)
}

pub async fn load_local(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let guest = is_guest(&req);
    let run = async {
        let body = axum::body::to_bytes(req.into_body(), 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
        let v = util::body_json(&body)?;
        let Some(raw) = v.get("path").and_then(Value::as_str) else { return Err(util::missing_field("path", &v)) };
        let p = media::resolve_media_path_as(&st.cfg, Some(raw), guest)?;
        Ok(Json(saved(&p)).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

/// (path, metadata) of the files directly in `dir`, newest first.
fn newest_first(dir: &Path) -> Vec<(std::path::PathBuf, std::fs::Metadata)> {
    let mut files: Vec<_> =
        std::fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|e| Some((e.path(), e.metadata().ok()?))).collect();
    files.sort_by(|a, b| util::mtime(&b.1).total_cmp(&util::mtime(&a.1)));
    files
}

fn ext_in(path: &Path, list: &[&str]) -> bool {
    path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).is_some_and(|e| list.contains(&e.as_str()))
}

/// How many finished videos (and pictures, sounds) are in `output/` — the phone page's "in your studio" line.
pub fn output_count(st: &AppState) -> usize {
    newest_first(&st.cfg.output).into_iter().filter(|(p, m)| m.is_file() && ext_in(p, media::MEDIA_EXTENSIONS)).count()
}

pub async fn outputs(State(st): State<Arc<AppState>>) -> Response {
    let shared: std::collections::HashMap<String, String> = crate::sharing::list(&st)
        .into_iter()
        .filter_map(|s| Some((s.get("path")?.as_str()?.to_owned(), s.get("token")?.as_str()?.to_owned())))
        .collect();
    let items: Vec<Value> = newest_first(&st.cfg.output)
        .into_iter()
        .filter(|(p, m)| m.is_file() && ext_in(p, media::MEDIA_EXTENSIONS))
        .take(300)
        .map(|(p, m)| {
            let path = p.to_string_lossy().into_owned();
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            json!({
                "path": path,
                "name": name,
                "size_bytes": m.len(),
                "modified": util::mtime(&m),
                "url": format!("/api/output/{}", percent_encoding::utf8_percent_encode(&name, media::QUOTE)),
                "share_token": shared.get(&path),
            })
        })
        .collect();
    Json(items).into_response()
}

pub async fn delete_output(State(st): State<Arc<AppState>>, UrlPath(name): UrlPath<String>, req: Request) -> Response {
    if is_guest(&req) {
        return err(StatusCode::FORBIDDEN, "Only the laptop owner can change this").into_response();
    }
    let target = st.cfg.output.join(&name);
    let real = target.canonicalize().ok();
    match real {
        Some(p) if p.parent() == Some(st.cfg.output.as_path()) && p.is_file() => match std::fs::remove_file(&p) {
            Ok(()) => Json(json!({"status": "deleted"})).into_response(),
            Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
        },
        _ => err(StatusCode::NOT_FOUND, "File not found").into_response(),
    }
}

pub async fn audio_library(State(st): State<Arc<AppState>>) -> Response {
    let exts = &["mp3", "wav", "aac", "flac", "ogg", "m4a", "opus", "webm"];
    let items: Vec<Value> = newest_first(&st.cfg.uploads)
        .into_iter()
        .filter(|(p, m)| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            m.is_file() && ext_in(p, exts) && (name.starts_with("audio_") || name.starts_with("music_"))
        })
        .take(200)
        .map(|(p, m)| {
            json!({
                "path": p.to_string_lossy(),
                "name": p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                "size_bytes": m.len(),
                "url": stream_url(&p),
            })
        })
        .collect();
    Json(items).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_kinds_match_python() {
        assert_eq!(kind_of("clip.MOV", "video/quicktime"), Some(("video", ".mov".into())));
        assert_eq!(kind_of("voice.webm", "audio/webm"), Some(("audio", ".webm".into())));
        assert_eq!(kind_of("screen.webm", "video/webm"), Some(("video", ".webm".into())));
        assert_eq!(kind_of("blob", "audio/ogg;codecs=opus"), Some(("audio", ".ogg".into())));
        assert_eq!(kind_of("photo", "image/heic"), Some(("image", ".png".into())));
        assert_eq!(kind_of("song.flac", ""), Some(("audio", ".flac".into())));
        assert_eq!(kind_of("notes.txt", "text/plain"), None);
        assert_eq!(kind_of("../../evil.mp4", "video/mp4"), Some(("video", ".mp4".into())), "only the extension is used");
        assert_eq!(suffix(".hidden"), "", "a dot file has no suffix in Python either");
    }
}
