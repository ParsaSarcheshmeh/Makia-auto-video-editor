//! Media routes answered natively: streaming, single frames, filmstrips, media info, and the static folders.
//!
//! These are the requests the editor sends most (every scrub, every timeline redraw), so they gain most from not going
//! through Python. Each one keeps the Python route's contract: same URL, same parameters, same JSON and error shape
//! (`{"detail": "..."}`), same cache file names (so caches made by either server are shared).
//!
//! Access rule (`resolve_media_path`, a port of the Python function of the same name): a path must exist, be a media
//! file by extension, have no hidden (dot) folder in it, and lie inside uploads/, output/, cache/ or the owner's home.
//! Only the owner (a request from this computer) is ever served here; guests on the home network are sent to Python,
//! whose sharing gate decides for them (see `lib.rs`).

use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Query, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use serde::Serialize;
use tower::ServiceExt;
use tower_http::services::ServeFile;

use crate::AppState;
use crate::config::Config;
use crate::tools;

/// Extensions the studio streams (images, sound and video), as in api.py.
pub const MEDIA_EXTENSIONS: &[&str] = &[
    "mp4", "mov", "mkv", "webm", "m4v", "avi", "ts", "mp3", "wav", "aac", "flac", "ogg", "m4a", "opus", "png", "jpg", "jpeg", "webp", "gif",
];

/// The Content-Type for a file. Mostly what Python's `mimetypes` says, except where that is wrong for a browser:
/// `.ts` is MPEG transport stream video (Python: a Qt translation file), `.ass` is subtitle text (Python: AAC audio).
pub fn mime_for(path: &Path) -> &'static str {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "mp4" | "m4v" => "video/mp4",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "webm" => "video/webm",
        "avi" => "video/x-msvideo",
        "ts" => "video/mp2t",
        "mp3" => "audio/mpeg",
        "wav" => "audio/x-wav",
        "aac" => "audio/aac",
        "flac" => "audio/x-flac",
        "ogg" | "opus" => "audio/ogg",
        "m4a" => "audio/mp4",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        "ico" => "image/vnd.microsoft.icon",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "html" => "text/html; charset=utf-8",
        "json" => "application/json",
        "wasm" => "application/wasm",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "ass" | "ssa" | "srt" | "vtt" | "txt" | "log" | "jsonl" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// An error the way FastAPI writes it: the status and `{"detail": ...}`, where detail is a message or, for a bad request,
/// FastAPI's list of field problems (`[{"type": "missing", "loc": ["query", "path"], "msg": "Field required", ...}]`).
#[derive(Debug)]
pub struct ApiError(pub StatusCode, pub serde_json::Value);

impl ApiError {
    pub fn new(code: StatusCode, msg: impl Into<String>) -> Self {
        Self(code, serde_json::Value::String(msg.into()))
    }

    /// FastAPI's 422 for request fields that failed validation (all of them at once, as FastAPI reports them).
    pub fn invalid(problems: Vec<serde_json::Value>) -> Self {
        Self(StatusCode::UNPROCESSABLE_ENTITY, serde_json::Value::Array(problems))
    }
}

/// FastAPI's 422 for a required query parameter that was not given.
pub fn query_missing(key: &str) -> ApiError {
    ApiError::invalid(vec![problem("missing", serde_json::json!(["query", key]), "Field required", serde_json::Value::Null)])
}

/// One FastAPI field problem: `kind` like "missing", `loc` like ["query", "path"].
pub fn problem(kind: &str, loc: serde_json::Value, msg: &str, input: serde_json::Value) -> serde_json::Value {
    serde_json::json!({ "type": kind, "loc": loc, "msg": msg, "input": input })
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(serde_json::json!({ "detail": self.1 }))).into_response()
    }
}

/// `path` resolved the way Python's `Path.resolve()` (non-strict) does: symbolic links are followed for the part that
/// exists, the rest is appended as written. Relative paths are taken from the current folder, `~` is the home folder.
fn resolve_loose(raw: &str, home: &Path) -> PathBuf {
    let p = if raw == "~" {
        home.to_path_buf()
    } else if let Some(rest) = raw.strip_prefix("~/") {
        home.join(rest)
    } else {
        PathBuf::from(raw)
    };
    let abs = if p.is_absolute() { p } else { std::env::current_dir().unwrap_or_default().join(p) };
    if let Ok(real) = abs.canonicalize() {
        return real;
    }
    // Walk up to the longest part that exists, resolve that, and put the missing tail back (dropping "." and
    // resolving ".." against what is already resolved, as realpath does).
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut base = abs.as_path();
    while let Some(parent) = base.parent() {
        if let Some(name) = base.file_name() {
            tail.push(name.to_os_string());
        }
        base = parent;
        if let Ok(real) = base.canonicalize() {
            let mut out = real;
            for part in tail.iter().rev() {
                match Path::new(part).components().next() {
                    Some(Component::ParentDir) => {
                        out.pop();
                    }
                    Some(Component::CurDir) | None => {}
                    _ => out.push(part),
                }
            }
            return out;
        }
    }
    abs
}

/// True when `resolved` may be opened: no hidden part, and inside uploads/, output/ or cache/, or, for the owner only,
/// anywhere in their home folder (a guest on the Wi-Fi never sees the rest of the owner's files).
pub fn within_allowed_roots(cfg: &Config, resolved: &Path, guest: bool) -> bool {
    let hidden = resolved.components().any(|c| matches!(c, Component::Normal(s) if s.to_string_lossy().starts_with('.')));
    if hidden {
        return false;
    }
    let studio = [&cfg.uploads, &cfg.output, &cfg.cache].iter().any(|root| resolved.starts_with(root));
    studio || (!guest && resolved.starts_with(&cfg.home))
}

/// The Python `resolve_media_path` for the owner.
pub fn resolve_media_path(cfg: &Config, raw: Option<&str>) -> Result<PathBuf, ApiError> {
    resolve_media_path_as(cfg, raw, false)
}

/// The Python `resolve_media_path`: the real path of an existing, allowed media file, or the same errors it gives.
/// `guest` narrows the allowed folders (see `within_allowed_roots`).
pub fn resolve_media_path_as(cfg: &Config, raw: Option<&str>, guest: bool) -> Result<PathBuf, ApiError> {
    let raw = raw.filter(|s| !s.is_empty()).ok_or_else(|| ApiError::new(StatusCode::BAD_REQUEST, "Invalid media path parameter"))?;
    let p = resolve_loose(raw, &cfg.home);
    if !within_allowed_roots(cfg, &p, guest) {
        return Err(ApiError::new(StatusCode::FORBIDDEN, "Access denied: path is outside allowed media directories"));
    }
    if !p.is_file() {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        return Err(ApiError::new(StatusCode::NOT_FOUND, format!("Media file not found: {name}")));
    }
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if !MEDIA_EXTENSIONS.contains(&ext.as_str()) {
        return Err(ApiError::new(StatusCode::FORBIDDEN, "Access denied: file extension not allowed"));
    }
    Ok(p)
}

/// Python's `urllib.parse.quote(text, safe="")`: everything but letters, digits and `_.-~` is %-escaped.
pub const QUOTE: &AsciiSet = &NON_ALPHANUMERIC.remove(b'_').remove(b'.').remove(b'-').remove(b'~');

pub fn stream_url(path: &Path) -> String {
    format!("/api/media/stream?path={}", utf8_percent_encode(&path.to_string_lossy(), QUOTE))
}

type Params = Query<HashMap<String, String>>;

/// Query parameters read the way FastAPI validates them: every problem is collected first and reported together, before
/// the route does anything (so a bad `height` is a 422 even when the file does not exist).
struct Fields<'a> {
    q: &'a HashMap<String, String>,
    problems: Vec<serde_json::Value>,
}

impl<'a> Fields<'a> {
    fn new(q: &'a HashMap<String, String>) -> Self {
        Self { q, problems: Vec::new() }
    }

    /// A required text parameter (`path`).
    fn text(&mut self, key: &str) -> &'a str {
        match self.q.get(key) {
            Some(v) => v.as_str(),
            None => {
                self.problems.push(problem("missing", serde_json::json!(["query", key]), "Field required", serde_json::Value::Null));
                ""
            }
        }
    }

    /// An optional whole number. Like pydantic, "96" and "96.0" are accepted, "96.5" or "abc" are not.
    fn int(&mut self, key: &str, default: i64) -> i64 {
        let Some(v) = self.q.get(key) else { return default };
        let parsed =
            v.parse::<i64>().ok().or_else(|| v.parse::<f64>().ok().filter(|f| f.fract() == 0.0 && f.is_finite()).map(|f| f as i64));
        parsed.unwrap_or_else(|| {
            let msg = "Input should be a valid integer, unable to parse string as an integer";
            self.problems.push(problem("int_parsing", serde_json::json!(["query", key]), msg, serde_json::json!(v)));
            default
        })
    }

    /// An optional number.
    fn float(&mut self, key: &str, default: f64) -> f64 {
        let Some(v) = self.q.get(key) else { return default };
        v.trim().parse::<f64>().unwrap_or_else(|_| {
            let msg = "Input should be a valid number, unable to parse string as a number";
            self.problems.push(problem("float_parsing", serde_json::json!(["query", key]), msg, serde_json::json!(v)));
            default
        })
    }

    fn done(self) -> Result<(), ApiError> {
        if self.problems.is_empty() { Ok(()) } else { Err(ApiError::invalid(self.problems)) }
    }
}

/// Serves a file on disk with ranges, HEAD and If-Modified-Since handled by tower-http, plus extra headers.
pub async fn send_file_as(path: &Path, mime: &str, req: Request) -> Response {
    send_file(path, mime, req, None).await
}

async fn send_file(path: &Path, mime: &str, req: Request, cache_control: Option<&'static str>) -> Response {
    let mut res = match ServeFile::new(path).oneshot(req).await {
        Ok(r) => r.into_response(),
        Err(e) => return ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    // tower-http guesses the type from the extension; ours is the studio's own table (see `mime_for`).
    if res.status().is_success()
        && let Ok(v) = HeaderValue::from_str(mime)
    {
        res.headers_mut().insert(header::CONTENT_TYPE, v);
    }
    if res.status() == StatusCode::RANGE_NOT_SATISFIABLE {
        // As Starlette answers it: an empty text reply that only says how long the file is.
        let range = res.headers().get(header::CONTENT_RANGE).cloned();
        res = (StatusCode::RANGE_NOT_SATISFIABLE, [(header::CONTENT_TYPE, "text/plain; charset=utf-8")]).into_response();
        if let Some(r) = range {
            res.headers_mut().insert(header::CONTENT_RANGE, r);
        }
    }
    if let Some(cc) = cache_control {
        res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static(cc));
    }
    res
}

/// GET/HEAD /api/media/stream?path=  — the whole file with HTTP range support, for instant scrubbing.
/// True when the request came from a guest on the home network (set by `sharing::gate`).
pub fn is_guest(req: &Request) -> bool {
    req.extensions().get::<crate::sharing::Guest>().is_none_or(|g| g.0)
}

pub async fn stream(State(st): State<Arc<AppState>>, Query(q): Params, req: Request) -> Response {
    let mut f = Fields::new(&q);
    let path = f.text("path");
    let guest = is_guest(&req);
    match f.done().and_then(|_| resolve_media_path_as(&st.cfg, Some(path), guest)) {
        Ok(p) => send_file(&p, mime_for(&p), req, None).await,
        Err(e) => e.into_response(),
    }
}

/// Seconds since 1970 of the file's last change, cut to whole seconds (Python's `int(stat().st_mtime)`).
fn mtime_secs(p: &Path) -> u64 {
    std::fs::metadata(p).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs())
}

fn stem(p: &Path) -> String {
    p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// One lock per output file, so twenty requests for the same thumbnail start one ffmpeg and nineteen wait for it.
fn file_lock(st: &AppState, out: &Path) -> Arc<tokio::sync::Mutex<()>> {
    let mut map = st.making.lock().unwrap_or_else(|e| e.into_inner());
    if map.len() > 4096 {
        map.retain(|_, m| Arc::strong_count(m) > 1); // forget finished ones now and then
    }
    map.entry(out.to_path_buf()).or_default().clone()
}

/// How many ffmpeg runs for pictures (thumbnails, filmstrips) go at once. A page that asks for a hundred of them (the
/// Share tab lists every finished video) must not start a hundred programs: the rest wait their turn here.
fn picture_slots() -> &'static tokio::sync::Semaphore {
    static SLOTS: std::sync::OnceLock<tokio::sync::Semaphore> = std::sync::OnceLock::new();
    SLOTS.get_or_init(|| tokio::sync::Semaphore::new(4))
}

/// Makes `out` with ffmpeg unless it exists. ffmpeg writes to a temporary name next to it, renamed when complete, so a
/// half-written picture is never served (also not to a request that arrives while ffmpeg is still writing).
async fn make_once(st: &AppState, out: &Path, args: impl Fn(&str) -> Vec<String>, timeout: Duration) -> bool {
    if out.is_file() {
        return true;
    }
    let lock = file_lock(st, out);
    let _held = lock.lock().await;
    if out.is_file() {
        return true;
    }
    let _slot = picture_slots().acquire().await.ok();
    if let Some(dir) = out.parent() {
        let _ = tokio::fs::create_dir_all(dir).await;
    }
    let tmp = out.with_extension(format!("{}.part.jpg", std::process::id()));
    let tmp_s = tmp.to_string_lossy().into_owned();
    let argv = args(&tmp_s);
    let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
    let done = tools::run(&st.cfg.root, "ffmpeg", &argv, timeout).await;
    let ok = done.ok && tmp.is_file() && tokio::fs::rename(&tmp, out).await.is_ok();
    if !ok {
        let _ = tokio::fs::remove_file(&tmp).await;
    }
    ok
}

/// GET /api/media/thumb?path=&t=&height=  — one small JPEG at second `t`, cached per file and tenth of a second.
pub async fn thumb(State(st): State<Arc<AppState>>, Query(q): Params, req: Request) -> Response {
    let guest = is_guest(&req);
    let run = async {
        let mut f = Fields::new(&q);
        let (path, at, height) = (f.text("path"), f.float("t", 0.0), f.int("height", 96));
        f.done()?;
        let src = resolve_media_path_as(&st.cfg, Some(path), guest)?;
        let (height, at) = (height.clamp(24, 360), at.max(0.0));
        let out = st.cfg.cache.join("thumbs").join(format!("{}_{}_{}_{}.jpg", stem(&src), mtime_secs(&src), (at * 10.0) as i64, height));
        let src_s = src.to_string_lossy().into_owned();
        let made = make_once(
            &st,
            &out,
            |tmp| {
                [
                    "-v",
                    "error",
                    "-y",
                    "-ss",
                    &format!("{at:.3}"),
                    "-i",
                    &src_s,
                    "-frames:v",
                    "1",
                    "-vf",
                    &format!("scale=-2:{height}"),
                    "-q:v",
                    "5",
                    tmp,
                ]
                .map(String::from)
                .to_vec()
            },
            Duration::from_secs(60),
        )
        .await;
        if made { Ok(out) } else { Err(ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "Could not read a frame from this file")) }
    };
    match run.await {
        Ok(out) => send_file(&out, "image/jpeg", req, Some("public, max-age=86400")).await,
        Err(e) => e.into_response(),
    }
}

/// GET /api/media/filmstrip?path=&count=&height=  — `count` evenly spaced frames side by side in one JPEG.
pub async fn filmstrip(State(st): State<Arc<AppState>>, Query(q): Params, req: Request) -> Response {
    let guest = is_guest(&req);
    let run = async {
        let mut f = Fields::new(&q);
        let (path, count, height) = (f.text("path"), f.int("count", 24), f.int("height", 56));
        f.done()?;
        let src = resolve_media_path_as(&st.cfg, Some(path), guest)?;
        let (count, height) = (count.clamp(4, 60), height.clamp(24, 160));
        let out = st.cfg.cache.join("filmstrips").join(format!("{}_{}_{count}x{height}.jpg", stem(&src), mtime_secs(&src)));
        if !out.is_file() {
            let seconds = probe(&st.cfg, &src).await.map(|i| i.duration).unwrap_or(0.0);
            let seconds = if seconds > 0.0 { seconds.max(0.5) } else { 0.5 };
            let src_s = src.to_string_lossy().into_owned();
            let vf = format!("fps={:.5},scale=-2:{height},tile={count}x1", count as f64 / seconds);
            let made = make_once(
                &st,
                &out,
                |tmp| ["-v", "error", "-y", "-i", &src_s, "-an", "-vf", &vf, "-frames:v", "1", "-q:v", "5", tmp].map(String::from).to_vec(),
                Duration::from_secs(300),
            )
            .await;
            if !made {
                return Err(ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, "Could not read frames from this video"));
            }
        }
        Ok(out)
    };
    match run.await {
        Ok(out) => send_file(&out, "image/jpeg", req, Some("public, max-age=86400")).await,
        Err(e) => e.into_response(),
    }
}

/// Width, height, fps, duration and sound of a media file, in the field order of Python's `probe_media`.
#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct MediaInfo {
    pub width: i64,
    pub height: i64,
    pub fps: f64,
    pub has_audio: bool,
    pub has_video: bool,
    pub duration: f64,
    /// Seconds between the start of the file and its first picture frame (0 for most files). Only the export code
    /// needs it, so it is not part of what `/api/media/info` answers. See [`Opening`].
    #[serde(skip)]
    pub lead: f64,
}

/// A first picture frame later than this (seconds after the start of the file) counts as "the picture comes in late".
/// A phone video's single-frame start (0.03 s) does not.
pub const LEAD_MIN: f64 = 0.05;
/// A "late" picture beyond this is a broken timestamp (a stream cut out of a long broadcast, say), not a recording: no
/// frame is held that long, and the input is seeked as usual.
pub const LEAD_MAX: f64 = 30.0;

/// How to open an input so that it plays from `start` seconds of the file with nothing lost.
///
/// How this works: `-ss` before `-i` finds its place through the picture track. When `start` lies before the first
/// picture frame (a screen or camera recording whose picture comes in a second after its sound), ffmpeg moves the seek
/// onto that frame and every bit of sound before it is dropped: the first second of the video silently disappears.
/// For that case the input is read from its very beginning (`seek` is None) and the part before `start` is cut off in
/// the filter graph (`skip`), while the empty picture before the first frame is filled by holding that frame (`pad`).
///
/// ```text
/// Opening::new(0.0, 1.0)  -> seek None,      skip 0.0, pad 1.0   (sound plays over the held first frame)
/// Opening::new(0.4, 1.0)  -> seek None,      skip 0.4, pad 0.6
/// Opening::new(2.3, 1.0)  -> seek Some(2.3), skip 0.0, pad 0.0   (the seek lands inside the picture: safe)
/// Opening::new(0.0, 0.03) -> seek None,      skip 0.0, pad 0.0   (nothing to fill, and no `-ss 0`)
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Opening {
    pub seek: Option<f64>,
    pub skip: f64,
    pub pad: f64,
}

impl Opening {
    pub fn new(start: f64, lead: f64) -> Opening {
        let start = start.max(0.0);
        if (LEAD_MIN..=LEAD_MAX).contains(&lead) && start < lead {
            Opening { seek: None, skip: start, pad: lead - start }
        } else {
            Opening { seek: (start > 0.0005).then_some(start), skip: 0.0, pad: 0.0 }
        }
    }

    /// Seconds to read (`-t`) to get `length` seconds from the start point.
    pub fn read(&self, length: f64) -> f64 {
        self.skip + length
    }

    /// Filters for the picture, before anything else: back to zero, then the held first frame when the picture comes late.
    pub fn video_head(&self) -> Option<String> {
        (self.pad > 0.0).then(|| format!("setpts=PTS-STARTPTS,tpad=start_mode=clone:start_duration={:.4}", self.pad))
    }

    /// Filters for the sound, before anything else: the part before the start point is cut off.
    pub fn audio_head(&self) -> Option<String> {
        (self.skip > 0.0005).then(|| format!("atrim=start={:.4},asetpts=PTS-STARTPTS", self.skip))
    }
}

/// Degrees the player turns a stream by (0/90/180/270), from its display matrix or its `rotate` tag
/// (media_geometry.display_rotation).
pub fn display_rotation(stream: &serde_json::Value) -> i64 {
    let mut degrees: Option<f64> = None;
    for side in stream.get("side_data_list").and_then(|v| v.as_array()).into_iter().flatten() {
        if let Some(r) = side.get("rotation") {
            degrees = as_f64(r);
        }
    }
    if degrees.is_none() {
        degrees = stream.get("tags").and_then(|t| t.get("rotate")).and_then(as_f64);
    }
    degrees.map_or(0, |d| (d.round() as i64).rem_euclid(360))
}

fn as_f64(v: &serde_json::Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

/// Parses ffprobe's JSON the way `editor.probe_media` does.
pub fn parse_probe(data: &serde_json::Value) -> MediaInfo {
    let duration = data.get("format").and_then(|f| f.get("duration")).and_then(as_f64).unwrap_or(0.0);
    let file_start = data.get("format").and_then(|f| f.get("start_time")).and_then(as_f64).unwrap_or(0.0);
    let mut info = MediaInfo { width: 0, height: 0, fps: 30.0, has_audio: false, has_video: false, duration, lead: 0.0 };
    for s in data.get("streams").and_then(|v| v.as_array()).into_iter().flatten() {
        match s.get("codec_type").and_then(|v| v.as_str()) {
            Some("video") if !info.has_video => {
                info.has_video = true;
                info.lead = (s.get("start_time").and_then(as_f64).unwrap_or(file_start) - file_start).max(0.0);
                let w = s.get("width").and_then(|v| v.as_i64()).unwrap_or(0);
                let h = s.get("height").and_then(|v| v.as_i64()).unwrap_or(0);
                (info.width, info.height) = if matches!(display_rotation(s), 90 | 270) { (h, w) } else { (w, h) };
                let rate = s.get("r_frame_rate").and_then(|v| v.as_str()).unwrap_or("30/1");
                if let Some((n, d)) = rate.split_once('/')
                    && let (Ok(n), Ok(d)) = (n.parse::<f64>(), d.parse::<f64>())
                {
                    let fps = n / d;
                    if d != 0.0 && (1.0..=240.0).contains(&fps) {
                        info.fps = fps;
                    }
                }
            }
            Some("audio") => info.has_audio = true,
            _ => {}
        }
    }
    info
}

/// Runs ffprobe on `path`. Err carries ffprobe's complaint.
pub async fn probe(cfg: &Config, path: &Path) -> Result<MediaInfo, String> {
    let p = path.to_string_lossy();
    let entries = "stream=codec_type,width,height,r_frame_rate,start_time:stream_side_data=rotation:stream_tags=rotate:format=duration,start_time";
    let out =
        tools::run(&cfg.root, "ffprobe", &["-v", "error", "-show_entries", entries, "-of", "json", &p], Duration::from_secs(60)).await;
    if !out.ok {
        return Err(format!("ffprobe failed: {}", out.stderr.trim()));
    }
    let data: serde_json::Value = serde_json::from_slice(&out.stdout).map_err(|e| format!("ffprobe gave unreadable output: {e}"))?;
    Ok(parse_probe(&data))
}

/// The `{"path": "..."}` body of /api/media/info, checked as FastAPI checks its `MediaInfoRequest` model.
fn info_path(body: &[u8]) -> Result<String, ApiError> {
    let body_loc = |field: Option<&str>| match field {
        Some(f) => serde_json::json!(["body", f]),
        None => serde_json::json!(["body"]),
    };
    if body.iter().all(u8::is_ascii_whitespace) {
        return Err(ApiError::invalid(vec![problem("missing", body_loc(None), "Field required", serde_json::Value::Null)]));
    }
    let value: serde_json::Value = serde_json::from_slice(body).map_err(|e| {
        let mut p = problem("json_invalid", serde_json::json!(["body", e.column()]), "JSON decode error", serde_json::json!({}));
        p["ctx"] = serde_json::json!({ "error": e.to_string() });
        ApiError::invalid(vec![p])
    })?;
    match value.get("path") {
        Some(serde_json::Value::String(s)) => Ok(s.clone()),
        Some(other) => {
            Err(ApiError::invalid(vec![problem("string_type", body_loc(Some("path")), "Input should be a valid string", other.clone())]))
        }
        None => Err(ApiError::invalid(vec![problem("missing", body_loc(Some("path")), "Field required", value)])),
    }
}

#[derive(Serialize)]
struct InfoReply {
    #[serde(flatten)]
    info: MediaInfo,
    path: String,
    name: String,
    url: String,
}

/// POST /api/media/info {path}  — probe_media plus the file's real path, name and stream URL.
pub async fn info(State(st): State<Arc<AppState>>, guest: Option<axum::Extension<crate::sharing::Guest>>, body: bytes::Bytes) -> Response {
    let guest = guest.is_none_or(|g| g.0.0);
    let p = match info_path(&body).and_then(|raw| resolve_media_path_as(&st.cfg, Some(&raw), guest)) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    match probe(&st.cfg, &p).await {
        Ok(info) => Json(InfoReply {
            info,
            name: p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            url: stream_url(&p),
            path: p.to_string_lossy().into_owned(),
        })
        .into_response(),
        Err(e) => ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, format!("Cannot read media: {e}")).into_response(),
    }
}

/// A file from one of the folders Python mounted as static (`/api/output`, `/api/cache`, `/api/fonts`) or the built web
/// page. `rel` is the decoded path below `dir`. None when there is no such file (the caller then asks Python, which
/// answers the same 404 it always did). Hidden parts and `..` are refused, and the real path must stay inside `dir`.
pub fn static_file(dir: &Path, rel: &str) -> Option<PathBuf> {
    let rel = rel.trim_start_matches('/');
    let mut p = dir.to_path_buf();
    for part in rel.split('/').filter(|s| !s.is_empty()) {
        if part == ".." || part.starts_with('.') {
            return None;
        }
        p.push(part);
    }
    if p.is_dir() {
        p.push("index.html");
    }
    let real = p.canonicalize().ok()?;
    let base = dir.canonicalize().ok()?;
    (real.starts_with(&base) && real.is_file()).then_some(real)
}

/// Serves a static file found by `static_file`. Built page assets (`/assets/<name>-<hash>.js`) never change under the
/// same name, so browsers may keep them for a year; index.html is always re-checked so a new build shows at once.
pub async fn send_static(path: &Path, req: Request) -> Response {
    let immutable = req.uri().path().starts_with("/assets/");
    let cc = if immutable {
        Some("public, max-age=31536000, immutable")
    } else if path.ends_with("index.html") {
        Some("no-cache")
    } else {
        None
    };
    send_file(path, mime_for(path), req, cc).await
}

/// The per-file "being made" locks shared by thumbnails and filmstrips.
pub type Making = Mutex<HashMap<PathBuf, Arc<tokio::sync::Mutex<()>>>>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn cfg(root: &Path) -> Config {
        let a: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let mut c = Config::at(root.to_path_buf(), a, None).prepare().unwrap();
        c.home = root.join("home");
        std::fs::create_dir_all(&c.home).unwrap();
        c.home = c.home.canonicalize().unwrap();
        c
    }

    #[test]
    fn access_rule_matches_python() {
        let dir = tempfile::Builder::new().prefix("vs-test").tempdir().unwrap();
        let c = cfg(dir.path());
        std::fs::write(c.uploads.join("a.mp4"), b"x").unwrap();
        std::fs::write(c.uploads.join("notes.txt"), b"x").unwrap();
        std::fs::create_dir_all(c.home.join(".ssh")).unwrap();
        std::fs::write(c.home.join(".ssh/key.mp4"), b"x").unwrap();
        std::fs::write(c.home.join("clip.mov"), b"x").unwrap();
        std::fs::write(dir.path().join("outside.mp4"), b"x").unwrap();

        let ok = |p: &Path| resolve_media_path(&c, Some(p.to_str().unwrap())).map(|_| ()).map_err(|e| e.0);
        assert_eq!(ok(&c.uploads.join("a.mp4")), Ok(()));
        assert_eq!(ok(&c.home.join("clip.mov")), Ok(()), "the owner may open videos in their home");
        assert_eq!(ok(&c.uploads.join("notes.txt")), Err(StatusCode::FORBIDDEN), "not a media file");
        assert_eq!(ok(&c.home.join(".ssh/key.mp4")), Err(StatusCode::FORBIDDEN), "hidden folders are never served");
        assert_eq!(ok(&dir.path().join("outside.mp4")), Err(StatusCode::FORBIDDEN));
        assert_eq!(ok(&c.uploads.join("missing.mp4")), Err(StatusCode::NOT_FOUND));
        assert_eq!(ok(&c.uploads.join("../outside.mp4")), Err(StatusCode::FORBIDDEN), ".. cannot climb out");
        assert_eq!(resolve_media_path(&c, Some("")).unwrap_err().0, StatusCode::BAD_REQUEST);
        assert_eq!(resolve_media_path(&c, None).unwrap_err().0, StatusCode::BAD_REQUEST);

        // A symbolic link inside an allowed folder is judged by where it points. Windows needs a privilege for
        // symlinks, so the rule is checked where they can always be made.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.path().join("outside.mp4"), c.output.join("link.mp4")).unwrap();
            assert_eq!(ok(&c.output.join("link.mp4")), Err(StatusCode::FORBIDDEN));
        }
    }

    #[test]
    fn static_files_stay_inside() {
        let dir = tempfile::Builder::new().prefix("vs-test").tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("site/assets")).unwrap();
        std::fs::write(dir.path().join("site/index.html"), b"i").unwrap();
        std::fs::write(dir.path().join("site/assets/a.js"), b"a").unwrap();
        std::fs::write(dir.path().join("secret.txt"), b"s").unwrap();
        let site = dir.path().join("site");
        assert!(static_file(&site, "/").unwrap().ends_with("index.html"));
        assert!(static_file(&site, "/assets/a.js").is_some());
        assert!(static_file(&site, "/../secret.txt").is_none());
        assert!(static_file(&site, "/assets/missing.js").is_none());
        assert!(static_file(&site, "/.env").is_none());
    }

    #[test]
    fn probe_rules() {
        let data = serde_json::json!({
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080, "r_frame_rate": "30000/1001",
                 "side_data_list": [{"rotation": -90}]},
                {"codec_type": "audio"}
            ],
            "format": {"duration": "94.793271"}
        });
        let i = parse_probe(&data);
        assert_eq!((i.width, i.height), (1080, 1920), "a phone video turned a quarter is shown upright");
        assert!((i.fps - 29.97002997).abs() < 1e-6 && i.has_audio && i.has_video && i.duration == 94.793271);
        let odd = parse_probe(&serde_json::json!({"streams": [{"codec_type": "video", "r_frame_rate": "0/0", "tags": {"rotate": "180"}}]}));
        assert_eq!((odd.fps, odd.duration, odd.width), (30.0, 0.0, 0));
    }

    #[test]
    fn picture_lead_is_read_from_the_stream_starts() {
        let late = parse_probe(&serde_json::json!({
            "streams": [{"codec_type": "video", "start_time": "1.000000"}, {"codec_type": "audio", "start_time": "0.000000"}],
            "format": {"duration": "13.0", "start_time": "0.000000"}
        }));
        assert_eq!(late.lead, 1.0, "the sound plays a second before the first picture frame");
        let shifted = parse_probe(&serde_json::json!({
            "streams": [{"codec_type": "video", "start_time": "1.000000"}, {"codec_type": "audio", "start_time": "1.000000"}],
            "format": {"start_time": "1.000000"}
        }));
        assert_eq!(shifted.lead, 0.0, "a file that starts at 1 s as a whole has no late picture");
        let phone = parse_probe(&serde_json::json!({"streams": [{"codec_type": "video", "start_time": "0.033333"}], "format": {}}));
        assert!((phone.lead - 0.033333).abs() < 1e-9 && phone.lead < LEAD_MIN);
        assert_eq!(parse_probe(&serde_json::json!({"streams": [{"codec_type": "audio", "start_time": "2.0"}]})).lead, 0.0, "no picture, no lead");
        assert_eq!(parse_probe(&serde_json::json!({"streams": [{"codec_type": "video"}]})).lead, 0.0, "an unreadable start is no lead");
    }

    #[test]
    fn a_start_before_the_first_picture_frame_is_never_a_seek() {
        assert_eq!(Opening::new(0.0, 1.0), Opening { seek: None, skip: 0.0, pad: 1.0 });
        let part = Opening::new(0.4, 1.0);
        assert!(part.seek.is_none() && (part.skip - 0.4).abs() < 1e-9 && (part.pad - 0.6).abs() < 1e-9);
        assert_eq!(Opening::new(2.3, 1.0), Opening { seek: Some(2.3), skip: 0.0, pad: 0.0 }, "a seek inside the picture is safe");
        assert_eq!(Opening::new(1.0, 1.0).seek, Some(1.0));
        assert_eq!(Opening::new(0.0, 0.03), Opening { seek: None, skip: 0.0, pad: 0.0 }, "a one-frame lead needs no held frame and no -ss 0");
        assert_eq!(Opening::new(-3.0, 0.0), Opening { seek: None, skip: 0.0, pad: 0.0 });
        assert_eq!(Opening::new(5.0, 3600.0), Opening { seek: Some(5.0), skip: 0.0, pad: 0.0 }, "a lead of an hour is a timestamp glitch, not held");
        assert_eq!(part.read(5.0), 5.4, "reading from the top: the skipped part counts toward -t");
        assert_eq!(Opening::new(0.0, 0.0).read(5.0), 5.0);
        assert_eq!(part.audio_head().as_deref(), Some("atrim=start=0.4000,asetpts=PTS-STARTPTS"));
        assert_eq!(Opening::new(0.0, 1.0).audio_head(), None);
        assert_eq!(Opening::new(0.0, 1.0).video_head().as_deref(), Some("setpts=PTS-STARTPTS,tpad=start_mode=clone:start_duration=1.0000"));
        assert_eq!(Opening::new(2.3, 1.0).video_head(), None);
    }

    #[test]
    fn urls_and_types() {
        assert_eq!(stream_url(Path::new("/a b/ü.mp4")), "/api/media/stream?path=%2Fa%20b%2F%C3%BC.mp4");
        assert_eq!(mime_for(Path::new("x.TS")), "video/mp2t");
        assert_eq!(mime_for(Path::new("x.m4a")), "audio/mp4");
    }
}
