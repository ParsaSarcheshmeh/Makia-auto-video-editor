//! Dedicated, opt-in HTTPS-proxied Android editing API. Never expose the desktop owner port.
use std::collections::HashMap;
use std::io::{self, Read};
use std::net::{Ipv4Addr, SocketAddr};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::{DefaultBodyLimit, Multipart, Path as RoutePath, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::Semaphore;
use tower::ServiceExt;
use tower_http::services::ServeFile;

use crate::remote_compression::CompressionPreset;
use crate::remote_control::{ChatRequest, Control};

#[path = "remote_auto.rs"]
mod auto;

const MAX_UPLOAD: u64 = 1024 * 1024 * 1024;
const MAX_OUTPUT: u64 = 1024 * 1024 * 1024;
const WORKSPACE_QUOTA: u64 = 8 * 1024 * 1024 * 1024;
const MIN_DISK_FREE: u64 = 512 * 1024 * 1024;
const MAX_FILES: usize = 512;
const MAX_SECONDS: f64 = 7200.0;
const MAX_JOBS: usize = 128;

type Shared = Arc<Remote>;
type Failure = (StatusCode, Json<Value>);
type Answer<T> = Result<T, Failure>;
fn fail(code: StatusCode, text: &'static str) -> Failure {
    (code, Json(json!({"detail": text})))
}

pub(crate) struct Settings {
    pub(crate) listen: SocketAddr,
    token: String,
    control: bool,
    model_install: bool,
    auto_edit: bool,
}

impl Settings {
    pub(crate) fn from_env(owner: SocketAddr) -> io::Result<Option<Self>> {
        let port = std::env::var_os("VIDEOSTUDIO_REMOTE_PORT");
        let file = std::env::var_os("VIDEOSTUDIO_REMOTE_TOKEN_FILE");
        let invalid = |m: &'static str| io::Error::new(io::ErrorKind::InvalidInput, m);
        let (port, file) = match (port, file) {
            (None, None) => return Ok(None),
            (Some(p), Some(f)) => (p, f),
            _ => return Err(invalid("set both VIDEOSTUDIO_REMOTE_PORT and VIDEOSTUDIO_REMOTE_TOKEN_FILE")),
        };
        let port = port
            .to_str()
            .and_then(|p| p.parse::<u16>().ok())
            .filter(|p| *p != 0 && *p != owner.port())
            .ok_or_else(|| invalid("remote port must be nonzero and distinct from the desktop owner port"))?;
        if !owner.ip().is_loopback() {
            return Err(invalid("set HOST to a loopback address when enabling remote edit access"));
        }
        let file = std::fs::File::open(file).map_err(|_| invalid("cannot read remote token file"))?;
        let info = file.metadata()?;
        if !info.is_file() || info.permissions().mode() & 0o077 != 0 {
            return Err(invalid("remote token file must be a private regular file (0600 or 0400)"));
        }
        let mut token = String::new();
        file.take(256).read_to_string(&mut token).map_err(|_| invalid("cannot read remote token file"))?;
        let token = token.trim();
        if token.len() != 64 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid("remote token must be 64 hexadecimal characters generated from 32 random bytes"));
        }
        let control = std::env::var("VIDEOSTUDIO_REMOTE_CONTROL").is_ok_and(|v| v == "1");
        let model_install = std::env::var("VIDEOSTUDIO_REMOTE_MODEL_INSTALL").is_ok_and(|v| v == "1");
        let auto_edit = std::env::var("VIDEOSTUDIO_REMOTE_AUTO_EDIT").is_ok_and(|v| v == "1");
        if auto_edit && !control { return Err(invalid("Auto Edit requires VIDEOSTUDIO_REMOTE_CONTROL=1")); }
        if model_install && !control { return Err(invalid("model installation requires VIDEOSTUDIO_REMOTE_CONTROL=1")); }
        Ok(Some(Self { listen: SocketAddr::new(Ipv4Addr::LOCALHOST.into(), port), token: token.to_owned(), control, model_install, auto_edit }))
    }
}

struct Remote {
    token: String,
    control: Option<Control>,
    auto: Option<auto::Auto>,
    uploads: PathBuf,
    outputs: PathBuf,
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    uploading: Semaphore,
    probing: Semaphore,
    rendering: Arc<Semaphore>,
    reserved: Arc<Mutex<u64>>,
    jobs: Mutex<HashMap<String, (Instant, Value)>>,
}

struct Reservation {
    already: Arc<Mutex<u64>>,
    bytes: u64,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let mut already = self.already.lock().unwrap_or_else(|e| e.into_inner());
        *already = already.saturating_sub(self.bytes);
    }
}
impl Remote {
    fn reserve(&self, bytes: u64) -> Answer<Reservation> {
        let mut already = self.reserved.lock().unwrap_or_else(|e| e.into_inner());
        let full = || fail(StatusCode::INSUFFICIENT_STORAGE, "Mobile workspace storage is full");
        let mut used = 0_u64;
        let mut files = 0;
        for dir in [&self.uploads, &self.outputs] {
            for entry in std::fs::read_dir(dir).map_err(|_| storage_error())? {
                files += 1;
                if files >= MAX_FILES {
                    return Err(full());
                }
                let entry = entry.map_err(|_| storage_error())?;
                let meta = entry.metadata().map_err(|_| storage_error())?;
                if meta.is_file() {
                    used = used.saturating_add(meta.len());
                }
            }
        }
        if let Some(auto) = &self.auto {
            used = used.saturating_add(auto.disk_usage().map_err(|_| storage_error())?);
        }
        let pending = already.saturating_add(bytes);
        if used.saturating_add(pending) > WORKSPACE_QUOTA {
            return Err(full());
        }
        let dir = std::fs::File::open(&self.uploads).map_err(|_| storage_error())?;
        let mut stats = std::mem::MaybeUninit::<libc::statvfs>::uninit();
        // SAFETY: the descriptor is live and fstatvfs initializes stats on success.
        let ok = unsafe { libc::fstatvfs(dir.as_raw_fd(), stats.as_mut_ptr()) };
        if ok != 0 {
            return Err(storage_error());
        }
        let stats = unsafe { stats.assume_init() };
        let free = (stats.f_bavail as u128).saturating_mul(stats.f_frsize as u128);
        if free < (pending.saturating_add(MIN_DISK_FREE)) as u128 {
            return Err(full());
        }
        *already = pending;
        Ok(Reservation { already: self.reserved.clone(), bytes })
    }
}

fn private_dir(parent: &Path, name: &str) -> io::Result<PathBuf> {
    let dir = parent.join(name);
    match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
        Err(e) => return Err(e),
    }
    let meta = std::fs::symlink_metadata(&dir)?;
    if !meta.file_type().is_dir() || meta.permissions().mode() & 0o077 != 0 {
        return Err(io::Error::new(io::ErrorKind::PermissionDenied, "remote storage must be a private directory, not a symlink"));
    }
    Ok(dir)
}

pub(crate) fn router(settings: Settings, cfg: &crate::config::Config, worker: crate::worker::Worker, ffmpeg: PathBuf, ffprobe: PathBuf) -> io::Result<Router> {
    let base = private_dir(&cfg.root.canonicalize()?, "remote-edit")?;
    let auto = if settings.auto_edit { Some(auto::Auto::new(private_dir(&base, "auto")?, worker.clone())) } else { None };
    let control = settings.control.then(|| Control::new(cfg.clone(), worker, settings.model_install));
    let shared = Arc::new(Remote {
        token: settings.token,
        control,
        auto,
        uploads: private_dir(&base, "uploads")?,
        outputs: private_dir(&base, "outputs")?,
        ffmpeg,
        ffprobe,
        uploading: Semaphore::new(2),
        probing: Semaphore::new(2),
        rendering: Arc::new(Semaphore::new(1)),
        reserved: Arc::new(Mutex::new(0)),
        jobs: Mutex::new(HashMap::new()),
    });
    Ok(auto::routes(Router::new())
        .route("/api/health", get(health))
        .route("/api/mobile/v1/models", get(models))
        .route("/api/mobile/v1/models/{id}/install", post(install_model))
        .route("/api/mobile/v1/chat", post(assistant_chat))
        .route("/api/upload", post(upload).layer(DefaultBodyLimit::max(MAX_UPLOAD as usize + 65_536)))
        .route("/api/media/info", post(info))
        .route("/api/media/stream", get(download).head(download))
        .route("/api/edit/export", post(export))
        .route("/api/tasks/{id}", get(status))
        .layer(DefaultBodyLimit::max(8192))
        .layer(middleware::from_fn_with_state(shared.clone(), gate))
        .with_state(shared))
}

fn singleton(headers: &HeaderMap, name: header::HeaderName) -> Option<&HeaderValue> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?;
    values.next().is_none().then_some(value)
}

async fn gate(State(st): State<Shared>, req: Request, next: Next) -> Response {
    // The socket binds IPv4 loopback. The local TLS proxy must overwrite (not append) this header.
    let secure = singleton(req.headers(), header::HeaderName::from_static("x-forwarded-proto")).is_some_and(|v| v.as_bytes() == b"https");
    let authorized = singleton(req.headers(), header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split_once(' '))
        .is_some_and(|(scheme, token)| scheme.eq_ignore_ascii_case("Bearer") && crate::same_secret(token.as_bytes(), st.token.as_bytes()));
    let mut response = if !secure {
        fail(StatusCode::FORBIDDEN, "Remote editing requires a same-host HTTPS proxy").into_response()
    } else if !authorized {
        let mut r = fail(StatusCode::UNAUTHORIZED, "A valid remote editing token is required").into_response();
        r.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer realm=\"MakiaAutoVideo\""));
        r
    } else if req.method() == axum::http::Method::POST && matches!(req.uri().path(), "/api/upload" | "/api/edit/export") {
        match &st.control {
            Some(control) => match control.require_ready().await {
                Ok(()) => next.run(req).await,
                Err(error) => error.into_response(),
            },
            None => next.run(req).await,
        }
    } else {
        next.run(req).await
    };
    response.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response.headers_mut().insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    response
}

async fn health(State(st): State<Shared>) -> Json<Value> {
    let mut result = json!({"status":"ok", "service":"videostudio-ai", "remote_editing":true, "remote_api_version":1, "max_upload_bytes":MAX_UPLOAD});
    if let Some(control) = &st.control {
        result["control_api_version"] = json!(1);
        result["capabilities"] = json!(control.capabilities());
        let (ready, detail) = control.readiness().await;
        result["assistant_ready"] = json!(ready);
        result["assistant_detail"] = json!(detail);
        if let Some(auto) = &st.auto {
            if let Some(caps) = result["capabilities"].as_array_mut() { caps.push(json!("auto_edit")); }
            let sandbox = ready && auto.available().await;
            result["auto_edit_ready"] = json!(ready && sandbox);
            result["auto_edit_detail"] = json!(if !ready { detail } else if !sandbox {
                "The host needs an available isolated Auto Edit worker."
            } else { "The isolated Auto Edit worker is available; individual options may require additional local models." });
        }
    }
    Json(result)
}

fn control(st: &Remote) -> Answer<&Control> {
    st.control.as_ref().ok_or_else(|| fail(StatusCode::NOT_FOUND, "Mobile controls are disabled"))
}

async fn models(State(st): State<Shared>) -> Answer<Json<Value>> {
    Ok(Json(control(&st)?.models()))
}

async fn install_model(State(st): State<Shared>, RoutePath(id): RoutePath<String>) -> Answer<Json<Value>> {
    Ok(Json(control(&st)?.install(&id).await?))
}

async fn assistant_chat(State(st): State<Shared>, payload: Result<Json<ChatRequest>, axum::extract::rejection::JsonRejection>) -> Answer<Json<Value>> {
    let control = control(&st)?;
    let Json(payload) = payload.map_err(|_| fail(StatusCode::UNPROCESSABLE_ENTITY, "Invalid message or clip edit state"))?;
    Ok(Json(control.chat(payload).await?))
}

#[derive(Copy, Clone)]
enum Format {
    Mp4,
    Matroska,
}

fn format(ext: &str) -> Option<Format> {
    match ext.to_ascii_lowercase().as_str() {
        "mp4" | "mov" | "m4v" => Some(Format::Mp4),
        "mkv" | "webm" => Some(Format::Matroska),
        _ => None,
    }
}

impl Format {
    fn matches(self, bytes: &[u8]) -> bool {
        match self {
            Self::Mp4 => bytes.get(4..8) == Some(b"ftyp"),
            Self::Matroska => bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]),
        }
    }

    fn input(self, cmd: &mut Command) {
        cmd.args(["-protocol_whitelist", "file,pipe", "-max_streams", "32"]);
        match self {
            Self::Mp4 => {
                cmd.args(["-f", "mov", "-enable_drefs", "0"]);
            }
            Self::Matroska => {
                cmd.args(["-f", "matroska"]);
            }
        }
    }
}

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn storage_error() -> Failure {
    fail(StatusCode::INTERNAL_SERVER_ERROR, "Remote media storage is unavailable")
}
fn new_id() -> Answer<String> {
    crate::random_hex(16).map_err(|_| storage_error())
}

async fn upload(State(st): State<Shared>, mut form: Multipart) -> Answer<Json<Value>> {
    let _slot = st.uploading.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, "Another upload is in progress"))?;
    let mut field = form
        .next_field()
        .await
        .map_err(|_| fail(StatusCode::BAD_REQUEST, "Invalid upload"))?
        .filter(|f| f.name() == Some("file"))
        .ok_or_else(|| fail(StatusCode::BAD_REQUEST, "Expected multipart field file"))?;
    let ext = field.file_name().and_then(|n| Path::new(n).extension()?.to_str()).unwrap_or_default().to_ascii_lowercase();
    let kind = format(&ext).ok_or_else(|| fail(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Use an MP4, MOV, M4V, MKV or WebM video"))?;
    let _space = st.reserve(MAX_UPLOAD)?;
    let id = new_id()?;
    let temp = Temporary(st.uploads.join(format!(".{id}.part")));
    let path = st.uploads.join(format!("{id}.{ext}"));
    let mut file = tokio::fs::OpenOptions::new().create_new(true).write(true).open(&temp.0).await.map_err(|_| storage_error())?;
    let (mut size, mut sniff) = (0_u64, Vec::with_capacity(8));
    while let Some(chunk) = field.chunk().await.map_err(|_| fail(StatusCode::BAD_REQUEST, "Upload ended early or exceeded the limit"))? {
        size += chunk.len() as u64;
        if size > MAX_UPLOAD {
            return Err(fail(StatusCode::PAYLOAD_TOO_LARGE, "Video exceeds the 1 GiB upload limit"));
        }
        if sniff.len() < 8 {
            sniff.extend_from_slice(&chunk[..chunk.len().min(8 - sniff.len())]);
            if sniff.len() == 8 && !kind.matches(&sniff) {
                return Err(fail(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Video contents do not match the file extension"));
            }
        }
        file.write_all(&chunk).await.map_err(|_| storage_error())?;
    }
    if sniff.len() < 8 || !kind.matches(&sniff) {
        return Err(fail(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Invalid video header"));
    }
    file.flush().await.map_err(|_| storage_error())?;
    drop(file);
    tokio::fs::rename(&temp.0, &path).await.map_err(|_| storage_error())?;
    Ok(Json(
        json!({"status":"success","file_path":path.file_name().and_then(|name| name.to_str()).unwrap_or_default(),"file_name":path.file_name().and_then(|name| name.to_str()).unwrap_or_default(),"size_bytes":size}),
    ))
}

#[derive(Deserialize)]
struct MediaPath {
    path: String,
}

fn safe_path(root: &Path, reference: &str) -> Answer<(PathBuf, Format)> {
    let path = Path::new(reference);
    let rejected = || fail(StatusCode::FORBIDDEN, "Only media in this server's mobile workspace is allowed");
    let basename = path.file_stem().and_then(|x| x.to_str()).ok_or_else(rejected)?;
    let ext = path.extension().and_then(|x| x.to_str()).and_then(format).ok_or_else(rejected)?;
    if path.parent() != Some(Path::new("")) || basename.len() != 32 || !basename.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(rejected());
    }
    let path = root.join(path);
    let real = path.canonicalize().map_err(|_| fail(StatusCode::NOT_FOUND, "Media file not found"))?;
    if real != path || !real.is_file() {
        return Err(rejected());
    }
    Ok((real, ext))
}

struct Video {
    duration: f64,
    width: u64,
    height: u64,
    has_audio: bool,
}

async fn probe(st: &Remote, path: &Path, kind: Format) -> Answer<Video> {
    let _slot = st.probing.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, "The server is checking another video"))?;
    probe_file(st, path, kind).await
}

async fn probe_file(st: &Remote, path: &Path, kind: Format) -> Answer<Video> {
    let problem = || fail(StatusCode::UNPROCESSABLE_ENTITY, "Could not read a supported video under two hours");
    let mut command = Command::new(&st.ffprobe);
    command.args(["-v", "error"]);
    kind.input(&mut command);
    let output = tokio::time::timeout(
        Duration::from_secs(12),
        command
            .args(["-show_entries", "format=duration:stream=codec_type,width,height", "-of", "json"])
            .arg(path)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| problem())?
    .map_err(|_| problem())?;
    if !output.status.success() || output.stdout.len() > 65_536 {
        return Err(problem());
    }
    let data: Value = serde_json::from_slice(&output.stdout).map_err(|_| problem())?;
    let duration = data
        .pointer("/format/duration")
        .and_then(Value::as_str)
        .and_then(|d| d.parse::<f64>().ok())
        .filter(|d| d.is_finite() && *d >= 0.05 && *d <= MAX_SECONDS)
        .ok_or_else(problem)?;
    let streams = data.get("streams").and_then(Value::as_array).ok_or_else(problem)?;
    let first = streams.iter().find(|x| x["codec_type"] == "video").ok_or_else(problem)?;
    let width = first["width"].as_u64().filter(|w| (1..=8192).contains(w)).ok_or_else(problem)?;
    let height = first["height"].as_u64().filter(|h| (1..=8192).contains(h)).ok_or_else(problem)?;
    if width * height > 33_554_432 {
        return Err(problem());
    }
    Ok(Video { duration, width, height, has_audio: streams.iter().any(|x| x["codec_type"] == "audio") })
}

async fn info(State(st): State<Shared>, Json(q): Json<MediaPath>) -> Answer<Json<Value>> {
    let (path, kind) = safe_path(&st.uploads, &q.path)?;
    let v = probe(&st, &path, kind).await?;
    Ok(Json(json!({"path":q.path,"duration":v.duration,"width":v.width,"height":v.height,"has_audio":v.has_audio})))
}

async fn download(State(st): State<Shared>, Query(q): Query<MediaPath>, req: Request) -> Answer<Response> {
    let (path, _) = safe_path(&st.outputs, &q.path)?;
    let result = ServeFile::new(path).oneshot(req).await;
    match result {
        Ok(r) => Ok(r.into_response()),
        Err(e) => match e {},
    }
}

fn normal_speed() -> f64 {
    1.0
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    video_path: String,
    #[serde(default)]
    trim_start: f64,
    #[serde(default)]
    trim_end: f64,
    #[serde(default)]
    mute: bool,
    #[serde(default = "normal_speed")]
    speed: f64,
    #[serde(default)]
    rotate: u16,
    #[serde(default)]
    compression: Option<CompressionPreset>,
}

fn publish(st: &Remote, id: &str, data: Value) {
    let mut jobs = st.jobs.lock().unwrap_or_else(|e| e.into_inner());
    jobs.insert(id.to_owned(), (Instant::now(), data));
}

async fn status(State(st): State<Shared>, RoutePath(id): RoutePath<String>) -> Answer<Json<Value>> {
    let jobs = st.jobs.lock().unwrap_or_else(|e| e.into_inner());
    jobs.get(&id).map(|(_, v)| Json(v.clone())).ok_or_else(|| fail(StatusCode::NOT_FOUND, "No such remote editing job"))
}

async fn export(State(st): State<Shared>, Json(edit): Json<Edit>) -> Answer<Json<Value>> {
    let usage = || fail(StatusCode::UNPROCESSABLE_ENTITY, "Invalid trim, speed or rotation");
    if !edit.trim_start.is_finite()
        || edit.trim_start < 0.0
        || !edit.trim_end.is_finite()
        || edit.trim_end < 0.0
        || !(0.5..=2.0).contains(&edit.speed)
        || !matches!(edit.rotate, 0 | 90 | 180 | 270)
    {
        return Err(usage());
    }
    let (input, kind) = safe_path(&st.uploads, &edit.video_path)?;
    let slot = st
        .rendering
        .clone()
        .try_acquire_owned()
        .map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, "One remote export is already running"))?;
    let meta = probe(&st, &input, kind).await?;
    let end = if edit.trim_end == 0.0 { meta.duration } else { edit.trim_end.min(meta.duration) };
    let duration = end - edit.trim_start;
    if duration + 1e-6 < 0.05 || duration / edit.speed > MAX_SECONDS {
        return Err(usage());
    }
    let space = st.reserve(MAX_OUTPUT + 16 * 1024 * 1024)?;
    let id = new_id()?;
    {
        let mut jobs = st.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if jobs.len() >= MAX_JOBS
            && let Some(oldest) = jobs.iter().min_by_key(|(_, (t, _))| *t).map(|(id, _)| id.clone())
        {
            jobs.remove(&oldest);
        }
    }
    let output = st.outputs.join(format!("{id}.mp4"));
    let reference = format!("{id}.mp4");
    let reply = Json(json!({"task_id":id,"output_path":reference}));
    publish(&st, &id, json!({"task_id":id,"stage":"queued","percent":0,"done":false}));
    tokio::spawn(async move {
        let (_slot, _space) = (slot, space);
        let temp = Temporary(st.outputs.join(format!(".{id}.part")));
        let expected = duration / edit.speed;
        let result = render(&st, &id, &input, kind, &temp.0, edit, &meta, duration).await
            && std::fs::metadata(&temp.0).is_ok_and(|m| m.len() > 0 && m.len() < MAX_OUTPUT)
            && probe_file(&st, &temp.0, Format::Mp4).await.is_ok_and(|m| m.duration + 0.15 >= expected);
        let published = if result { tokio::fs::rename(&temp.0, &output).await.ok() } else { None };
        match published.and_then(|_| std::fs::metadata(&output).ok()).filter(|m| m.len() > 0) {
            Some(meta) => publish(
                &st,
                &id,
                json!({"task_id":id,"stage":"completed","percent":100,"done":true,"output_path":reference,"output_name":reference,"size_bytes":meta.len()}),
            ),
            None => publish(&st, &id, json!({"task_id":id,"stage":"error","done":true,"error":"Export failed or timed out on the host."})),
        }
    });
    Ok(reply)
}

#[allow(clippy::too_many_arguments)]
async fn render(st: &Remote, id: &str, input: &Path, kind: Format, temp: &Path, edit: Edit, meta: &Video, duration: f64) -> bool {
    let expected = duration / edit.speed;
    let rotate = match edit.rotate {
        90 => "transpose=clock,",
        180 => "hflip,vflip,",
        270 => "transpose=cclock,",
        _ => "",
    };
    let scale = edit.compression.map_or(String::new(), |preset| format!("{},", preset.video_filter()));
    let vf = format!("{rotate}pad=ceil(iw/2)*2:ceil(ih/2)*2,{scale}setpts=PTS/{}", edit.speed);
    let mut cmd = Command::new(&st.ffmpeg);
    cmd.args([
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
        "-filter_threads",
        "2",
        "-ss",
        &edit.trim_start.to_string(),
    ]);
    kind.input(&mut cmd);
    cmd.arg("-i").arg(input).args([
        "-map",
        "0:v:0",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-t",
        &expected.to_string(),
        "-vf",
        &vf,
        "-c:v",
        "libx264",
        "-threads:v",
        "4",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
    ]);
    if let Some(preset) = edit.compression {
        cmd.args(["-crf", preset.crf()]);
    }
    if edit.mute || !meta.has_audio {
        cmd.arg("-an");
    } else {
        cmd.args(["-map", "0:a:0", "-af", &format!("atempo={},apad", edit.speed), "-c:a", "aac"]);
        if let Some(preset) = edit.compression {
            cmd.args(["-b:a", preset.audio_bitrate()]);
        }
    }
    let Ok(mut child) = cmd
        .args(["-f", "mp4", "-movflags", "+faststart", "-fs", &MAX_OUTPUT.to_string(), "-n"])
        .arg(temp)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
    else {
        return false;
    };
    publish(st, id, json!({"task_id":id,"stage":"rendering","percent":0,"done":false}));
    let Some(out) = child.stdout.take() else {
        return false;
    };
    tokio::time::timeout(Duration::from_secs(45 * 60), async {
        let mut lines = BufReader::new(out).lines();
        let mut last = 0_u64;
        while let Ok(Some(line)) = lines.next_line().await {
            if let Some(us) = line.strip_prefix("out_time_us=").and_then(|s| s.parse::<u64>().ok()) {
                let p = ((us as f64 / 1_000_000.0 / expected) * 100.0).clamp(0.0, 99.0) as u64;
                if p > last {
                    last = p;
                    publish(st, id, json!({"task_id":id,"stage":"rendering","percent":p,"done":false}));
                }
            }
        }
        child.wait().await.is_ok_and(|s| s.success())
    })
    .await
    .unwrap_or(false)
}
