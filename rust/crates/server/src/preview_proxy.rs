//! Preview copies: why a cut-up video stutters in the editor, and the fix (a port of `/api/media/proxy` in api.py).
//!
//! A phone video usually has one full picture (keyframe) every 2 to 8 seconds. After a cut the player jumps into the
//! middle of such a stretch, and the browser must decode everything from the last keyframe up to that frame first:
//! 0.3 to 1 s of frozen picture at every cut. A small copy (960 px on the long side) with a keyframe every 8 frames
//! makes those jumps instant. It is only for the preview: exports always read the original file.
//!
//! `POST /api/media/proxy {path}` answers `{state}` at once: `native` (the browser plays this file as it is: a picture
//! codec it can decode, with keyframes already less than a second apart), `building` (ask again in a moment), `ready`
//! with `path` and `url`, or `failed`. The copy lives at `cache/proxies/<key>.mp4`, where the key changes when the file
//! does (path, change time in ns, size).
//!
//! A phone that records HEVC, a camera that records ProRes or any 10-bit file imports and exports fine, but the preview
//! element paints nothing for them: the copy is made for those even when the file seeks fast, because it is the only way
//! to see the picture while editing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use sha1::{Digest, Sha1};

use crate::AppState;
use crate::config::Config;
use crate::media::{ApiError, is_guest, resolve_media_path_as, stream_url};
use crate::tools;
use crate::util::err;

/// Copies being made, or found not needed / failed, by key. Like Python's, it lives as long as the server.
fn states() -> &'static Mutex<HashMap<String, &'static str>> {
    static S: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    S.get_or_init(Default::default)
}

fn set_state(key: &str, state: Option<&'static str>) {
    let mut m = states().lock().unwrap_or_else(|e| e.into_inner());
    match state {
        Some(s) => m.insert(key.to_owned(), s),
        None => m.remove(key),
    };
}

/// sha1 of `"<path>|<mtime ns>|<size>"`, first 16 hex characters (api._proxy_key).
fn proxy_key(path: &Path) -> std::io::Result<String> {
    let m = std::fs::metadata(path)?;
    // The nanosecond stamp keeps the key stable across reloads but changes when the file changes. Unix gives the exact
    // Python value; on Windows and macOS the modified() timestamp is the same instant at a slightly lower resolution.
    let ns = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    let digest = Sha1::digest(format!("{}|{ns}|{}", path.display(), m.len()).as_bytes());
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect::<String>()[..16].to_owned())
}

/// The picture codecs and pixel formats the preview element can show as they are. Anything else (HEVC, ProRes, 10-bit)
/// is played from a copy, or the preview stays black.
const PREVIEW_CODECS: [&str; 4] = ["h264", "vp8", "vp9", "av1"];
const PREVIEW_PIX: [&str; 2] = ["yuv420p", "yuvj420p"];

/// True when the browser can paint this file without a copy. A probe that fails says nothing about the browser, so the
/// original is kept rather than spending a minute on a copy that may not be needed.
async fn browser_playable(cfg: &Config, path: &Path) -> bool {
    match crate::quality::probe_metadata(cfg, path).await {
        Ok(m) => {
            let codec = m.vcodec.to_lowercase();
            let pix = m.pix_fmt.to_lowercase();
            PREVIEW_CODECS.contains(&codec.as_str()) && PREVIEW_PIX.contains(&pix.as_str())
        }
        Err(_) => true,
    }
}

/// Average seconds between keyframes of the first video stream; 99 when it cannot be told.
async fn keyframe_gap(cfg: &Config, path: &Path) -> f64 {
    let p = path.to_string_lossy().into_owned();
    let out = tools::run_unlimited(
        &cfg.root,
        "ffprobe",
        &["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=flags", "-of", "csv=p=0", &p],
        Duration::from_secs(60),
    )
    .await;
    if out.stderr.contains("took longer than") {
        return 99.0;
    }
    let keys = String::from_utf8_lossy(&out.stdout).lines().filter(|l| l.contains('K')).count();
    match crate::quality::probe_metadata(cfg, path).await {
        Ok(m) => m.duration / keys.max(1) as f64,
        Err(_) => 99.0,
    }
}

/// Makes the copy; the state is cleared when it is done, so the next ask finds the file.
async fn build(cfg: Config, src: PathBuf, key: String, out: PathBuf) {
    if keyframe_gap(&cfg, &src).await <= 1.0 && browser_playable(&cfg, &src).await {
        return set_state(&key, Some("native"));
    }
    let tmp = out.with_extension("part.mp4");
    let result = async {
        std::fs::create_dir_all(out.parent().unwrap_or(Path::new("."))).map_err(|e| e.to_string())?;
        let (s, t) = (src.to_string_lossy().into_owned(), tmp.to_string_lossy().into_owned());
        let args = [
            "-v",
            "error",
            "-y",
            "-i",
            &s,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-vf",
            "scale='if(gt(iw,ih),960,-2)':'if(gt(iw,ih),-2,960)'",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "27",
            "-g",
            "8",
            "-keyint_min",
            "8",
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            &t,
        ];
        let res = tools::run_unlimited(&cfg.root, "ffmpeg", &args, Duration::from_secs(3600)).await;
        if !res.ok || !tmp.is_file() {
            let n = res.stderr.chars().count();
            return Err(res.stderr.chars().skip(n.saturating_sub(300)).collect::<String>());
        }
        std::fs::rename(&tmp, &out).map_err(|e| e.to_string())
    }
    .await;
    match result {
        Ok(()) => set_state(&key, None),
        Err(e) => {
            eprintln!("videostudio.proxy: proxy of {} failed: {e}", src.file_name().map(|n| n.to_string_lossy()).unwrap_or_default());
            let _ = std::fs::remove_file(&tmp);
            set_state(&key, Some("failed"));
        }
    }
}

pub async fn route(State(st): State<Arc<AppState>>, request: Request) -> Response {
    let guest = is_guest(&request);
    let run = async {
        let body = axum::body::to_bytes(request.into_body(), 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
        let v = crate::model::check(&crate::util::body_json(&body)?, &[crate::model::req("path", crate::model::Kind::Str)])?;
        let src = resolve_media_path_as(&st.cfg, v.get("path").and_then(Value::as_str), guest)?;
        let ext = src.extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase())).unwrap_or_default();
        if ![".mp4", ".mov", ".mkv", ".webm", ".m4v"].contains(&ext.as_str()) {
            return Ok(Json(json!({"state": "native"})).into_response());
        }
        let key = proxy_key(&src).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let out = st.cfg.cache.join("proxies").join(format!("{key}.mp4"));
        if out.is_file() {
            return Ok(Json(json!({"state": "ready", "path": out.to_string_lossy(), "url": stream_url(&out)})).into_response());
        }
        {
            let mut m = states().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = m.get(&key) {
                return Ok(Json(json!({"state": state})).into_response());
            }
            m.insert(key.clone(), "building");
        }
        tokio::spawn(build(st.cfg.clone(), src, key, out));
        Ok::<_, ApiError>(Json(json!({"state": "building"})).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}
