//! Mobile-owned Auto Edit jobs. Voice, model execution and the desktop pipeline live behind private worker IPC.
use super::*;
use serde::{Serialize, de::{self, MapAccess, Visitor}};
use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

const JOBS_MAX: usize = 8;
const AUTO_SECONDS: f64 = 600.0;
const SOURCE_MAX: u64 = 512 * 1024 * 1024;
const RESULT_MAX: u64 = 1024 * 1024 * 1024;
const TREE_ENTRIES: usize = 4096;
const REQUEST: &str = ".mobile-request.json";
const STARTED: &str = ".mobile-started";
const SUBMITTING: &str = ".mobile-submitting";
const EXPORTED: &str = ".mobile-exported";
const RESULT: &str = "result.mp4";
const BUSY: &str = "The Auto Edit server is busy";

pub(super) struct Auto {
    dir: PathBuf,
    worker: crate::worker::Worker,
    mutations: Semaphore,
    reads: Semaphore,
}

impl Auto {
    pub(super) fn new(dir: PathBuf, worker: crate::worker::Worker) -> Self {
        Self { dir, worker, mutations: Semaphore::new(1), reads: Semaphore::new(4) }
    }
    pub(super) fn disk_usage(&self) -> io::Result<u64> {
        fn visit(dir: &Path, depth: usize, count: &mut usize) -> io::Result<u64> {
            if depth > 12 { return Err(io::Error::other("Auto Edit workspace is too deeply nested")); }
            let mut size = 0_u64;
            for entry in std::fs::read_dir(dir)? {
                *count += 1;
                if *count > TREE_ENTRIES { return Err(io::Error::other("Auto Edit file count exceeds the limit")); }
                let entry = entry?;
                let meta = std::fs::symlink_metadata(entry.path())?;
                if meta.is_dir() { size = size.saturating_add(visit(&entry.path(), depth + 1, count)?); }
                else if meta.is_file() { size = size.saturating_add(meta.len()); }
            }
            Ok(size)
        }
        visit(&self.dir, 0, &mut 0)
    }

    pub(super) async fn available(&self) -> bool {
        let Ok(_guard) = self.reads.try_acquire() else { return false; };
        self.call(Action::Prepare, &json!({})).await.is_ok_and(|v| v["ready"] == true)
    }
    async fn call(&self, action: Action, payload: &Value) -> Answer<Value> {
        let route = match action {
            Action::Prepare => "/internal/mobile/auto/prepare",
            Action::Options => "/internal/mobile/auto/options",
            Action::Start => "/internal/mobile/auto/start",
            Action::Status => "/internal/mobile/auto/status",
            Action::Cancel => "/internal/mobile/auto/cancel",
            Action::Retry => "/internal/mobile/auto/retry",
            Action::Review => "/internal/mobile/auto/review",
            Action::Export => "/internal/mobile/auto/export",
        };
        let Some((status, body)) = self.worker.call_json(route, payload, Duration::from_secs(12)).await else {
            return Err(fail(StatusCode::SERVICE_UNAVAILABLE, "The isolated Auto Edit worker is not responding"));
        };
        match status {
            200..=299 => serde_json::from_slice(&body).map_err(|_| fail(StatusCode::BAD_GATEWAY, "The isolated Auto Edit worker returned an invalid response")),
            404 => Err(fail(StatusCode::NOT_FOUND, "No such Auto Edit result")),
            409 => Err(fail(StatusCode::CONFLICT, "The Auto Edit job is not in the required state")),
            422 => Err(fail(StatusCode::UNPROCESSABLE_ENTITY, "The host cannot prepare this clip or preset")),
            429 => Err(fail(StatusCode::TOO_MANY_REQUESTS, BUSY)),
            507 => Err(fail(StatusCode::INSUFFICIENT_STORAGE, "The Auto Edit workspace is full")),
            503 => Err(fail(StatusCode::SERVICE_UNAVAILABLE, "The selected pipeline requires a ready isolated host and all selected local models")),
            _ => Err(fail(StatusCode::BAD_GATEWAY, "The isolated Auto Edit worker could not complete that request")),
        }
    }
}

#[derive(Clone, Copy)]
enum Action { Prepare, Options, Start, Status, Cancel, Retry, Review, Export }

// Python is authoritative for the exact values and translation into desktop Options.
// The front door independently rejects nested/unknown fields and duplicate keys.
fn known_option(key: &str) -> bool {
    matches!(key,
        "language" | "language_auto" | "denoise" | "target_lufs" | "voice_focus"
        | "two_pass" | "ai_correct" | "listen_check" | "emphasis_density" | "images"
        | "image_min_gap" | "image_max_gap" | "director" | "director_think" | "image_max_hold"
        | "image_seconds" | "image_style" | "image_quality" | "image_retries" | "image_flavor"
        | "image_motion" | "lettering" | "zooms" | "framing" | "framing_style"
        | "fade_out" | "chapters" | "trim_dead_air" | "watch" | "tighten"
        | "sfx" | "kit" | "relight" | "light.exposure" | "light.warmth"
        | "light.shadows" | "light.key" | "light.azimuth" | "light.height" | "light.rim"
        | "light.background" | "light.key_colour" | "light.rim_colour" | "music" | "music_style"
        | "music_volume" | "quality" | "draft" | "fresh"
    )
}

fn safe_scalar(value: &Value) -> bool {
    if value.is_boolean() || value.as_f64().is_some_and(f64::is_finite) { return true; }
    value.as_str().is_some_and(|s| !s.is_empty() && s.len() <= 48
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'#')))
}

#[derive(Default, Serialize)]
#[serde(transparent)]
struct Options(BTreeMap<String, Value>);

impl<'de> Deserialize<'de> for Options {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct OptionsVisitor;
        impl<'de> Visitor<'de> for OptionsVisitor {
            type Value = Options;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "approved scalar Auto Edit settings") }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Options, A::Error> {
                let mut options = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, Value>()? {
                    if !known_option(&key) || !safe_scalar(&value) || options.insert(key, value).is_some() {
                        return Err(de::Error::custom("invalid or duplicated Auto Edit setting"));
                    }
                }
                if options.get("language").is_some_and(|v| v == "auto") {
                    options.remove("language");
                    options.insert("language_auto".into(), json!(true));
                }
                Ok(Options(options))
            }
        }
        d.deserialize_map(OptionsVisitor)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Prepared {
    video_path: String,
    #[serde(default)]
    options: Options,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Empty {}

fn auto(st: &Remote) -> Answer<&Auto> {
    st.auto.as_ref().ok_or_else(|| fail(StatusCode::NOT_FOUND, "Mobile Auto Edit is disabled"))
}
fn not_found() -> Failure { fail(StatusCode::NOT_FOUND, "No such mobile Auto Edit job") }
fn invalid() -> Failure { fail(StatusCode::UNPROCESSABLE_ENTITY, "Invalid mobile Auto Edit request") }
fn conflict() -> Failure { fail(StatusCode::CONFLICT, "The Auto Edit job is not in the required state") }

fn safe_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn clip_ref(name: &str) -> bool {
    name.split_once('.').is_some_and(|(stem, suffix)| safe_id(stem) && matches!(suffix, "mp4" | "mov" | "m4v" | "mkv" | "webm"))
}

fn job_path(a: &Auto, id: &str) -> Answer<PathBuf> {
    if !safe_id(id) { return Err(not_found()); }
    let path = a.dir.join(id);
    let meta = std::fs::symlink_metadata(&path).map_err(|_| not_found())?;
    #[cfg(unix)]
    let too_open = meta.permissions().mode() & 0o077 != 0;
    #[cfg(not(unix))]
    let too_open = meta.file_type().is_symlink();
    if !meta.is_dir() || too_open || path.canonicalize().ok().as_ref() != Some(&path) {
        return Err(not_found());
    }
    let registry = path.join(REQUEST);
    if !std::fs::symlink_metadata(registry).is_ok_and(|m| m.is_file() && m.len() > 0 && m.len() <= 4096) { return Err(not_found()); }
    Ok(path)
}

fn marker(path: &Path, name: &str) -> bool {
    std::fs::symlink_metadata(path.join(name)).is_ok_and(|m| m.is_file() && m.len() == 0)
}

fn set_marker(path: &Path, name: &str) -> Answer<()> {
    if marker(path, name) { return Ok(()); }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    // Unix keeps the marker readable only by this user; Windows inherits the folder's ACLs instead.
    #[cfg(unix)]
    options.mode(0o600);
    options.open(path.join(name)).map_err(|_| storage_error())?;
    Ok(())
}

fn get_prepared(path: &Path) -> Answer<Prepared> {
    let bytes = std::fs::read(path.join(REQUEST)).map_err(|_| not_found())?;
    if bytes.len() > 4096 { return Err(not_found()); }
    serde_json::from_slice(&bytes).map_err(|_| not_found())
}

async fn require_ready(st: &Remote, a: &Auto) -> Answer<()> {
    control(st)?.require_ready().await?;
    if !a.available().await {
        return Err(fail(StatusCode::SERVICE_UNAVAILABLE, "The isolated Auto Edit worker is not ready"));
    }
    Ok(())
}

pub(super) fn routes(router: Router<Shared>) -> Router<Shared> {
    router.route("/api/mobile/v1/auto/prepare", post(prepare))
        .route("/api/mobile/v1/auto/options", get(options))
        .route("/api/mobile/v1/auto/{id}", get(status).delete(discard))
        .route("/api/mobile/v1/auto/{id}/start", post(start))
        .route("/api/mobile/v1/auto/{id}/cancel", post(cancel))
        .route("/api/mobile/v1/auto/{id}/retry", post(retry))
        .route("/api/mobile/v1/auto/{id}/review", get(review))
        .route("/api/mobile/v1/auto/{id}/export", post(export))
        .route("/api/mobile/v1/auto/{id}/assets/{asset}", get(asset).head(asset))
}

type Payload<T> = Result<Json<T>, axum::extract::rejection::JsonRejection>;

fn schema_fields(value: &Value) -> Answer<Value> {
    let unavailable_schema = || fail(StatusCode::BAD_GATEWAY, "The Auto Edit settings schema is unavailable");
    if value["schema"] != 1 { return Err(unavailable_schema()); }
    let controls: Vec<Value> = value["controls"].as_array().into_iter().flatten().take(64).filter_map(|entry| {
        let key = entry["key"].as_str()?;
        if !known_option(key) || !safe_scalar(&entry["default"]) { return None; }
        let label = limited_text(&entry["label"], 120)?;
        let group = limited_text(&entry["group"], 48)?;
        let kind = entry["kind"].as_str()?;
        if !matches!(kind, "boolean" | "enum" | "integer" | "number" | "color") { return None; }
        let mut row = json!({"key":key,"label":label,"group":group,"kind":kind,"default":entry["default"]});
        for shape in ["min", "max", "step"] {
            if let Some(n) = entry[shape].as_f64().filter(|n| n.is_finite()) { row[shape] = json!(n); }
        }
        if let Some(help) = limited_text(&entry["help"], 240) { row["help"] = json!(help); }
        if let Some(values) = entry["choices"].as_array() {
            let choices: Vec<Value> = values.iter().take(32).filter_map(|v| {
                let label = limited_text(&v["label"], 100)?;
                safe_scalar(&v["value"]).then(|| json!({"value":v["value"],"label":label}))
            }).collect();
            row["choices"] = json!(choices);
        }
        if let Some(dep) = entry["requires"]["key"].as_str().filter(|key| known_option(key)) {
            let v = &entry["requires"]["value"];
            if safe_scalar(v) { row["requires"] = json!({"key":dep,"value":v}); }
        }
        Some(row)
    }).collect();
    if controls.is_empty() { return Err(unavailable_schema()); }
    let unavailable: Vec<Value> = value["unavailable"].as_array().into_iter().flatten().take(12).filter_map(|entry| {
        let key = entry["key"].as_str()?;
        if !matches!(key, "preset_id" | "bg_replace" | "backdrop" | "backdrop_blur") { return None; }
        Some(json!({"key":key,"label":limited_text(&entry["label"],120)?,"reason":limited_text(&entry["reason"],230)?}))
    }).collect();
    Ok(json!({"schema":1,"controls":controls,"unavailable":unavailable}))
}

fn limited_text(value: &Value, limit: usize) -> Option<String> {
    let text: String = value.as_str()?.chars().filter(|c| !c.is_control()).take(limit).collect();
    (!text.trim().is_empty()).then_some(text)
}

async fn options(State(st): State<Shared>) -> Answer<Json<Value>> {
    let a = auto(&st)?;
    let _read = a.reads.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, BUSY))?;
    Ok(Json(schema_fields(&a.call(Action::Options, &json!({})).await?)?))
}

async fn prepare(State(st): State<Shared>, payload: Payload<Prepared>) -> Answer<Json<Value>> {
    let a = auto(&st)?;
    let Json(input) = payload.map_err(|_| invalid())?;
    if !clip_ref(&input.video_path) { return Err(invalid()); }
    let _lock = a.mutations.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, BUSY))?;
    let result = a.call(Action::Prepare, &json!({"options":&input.options})).await?;
    control(&st)?.require_ready().await?;
    if result["ready"] != true { return Err(fail(StatusCode::SERVICE_UNAVAILABLE, "The isolated Auto Edit worker is not ready")); }
    validate_source(&st, &input.video_path).await?;
    st.reserve(RESULT_MAX)?;
    if std::fs::read_dir(&a.dir).map_err(|_| storage_error())?.take(JOBS_MAX).count() >= JOBS_MAX {
        return Err(fail(StatusCode::INSUFFICIENT_STORAGE, "The Auto Edit workspace already has eight jobs; ask the host operator to clean it"));
    }
    let id = crate::random_hex(16).map_err(|_| storage_error())?;
    let path = private_dir(&a.dir, &id).map_err(|_| storage_error())?;
    let saved = (|| -> io::Result<()> {
        let bytes = serde_json::to_vec(&input).map_err(io::Error::other)?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);
        let mut file = options.open(path.join(REQUEST))?;
        file.write_all(&bytes)?;
        file.sync_all()
    })();
    if saved.is_err() {
        let _ = std::fs::remove_file(path.join(REQUEST));
        let _ = std::fs::remove_dir(&path);
        return Err(storage_error());
    }
    Ok(Json(shape(&id, "prepared", "", 0.0, false, false)))
}

async fn validate_source(st: &Remote, reference: &str) -> Answer<()> {
    if !clip_ref(reference) { return Err(invalid()); }
    let (source, kind) = safe_path(&st.uploads, reference)?;
    let info = std::fs::metadata(&source).map_err(|_| invalid())?;
    let video = probe(st, &source, kind).await?;
    if info.len() > SOURCE_MAX || video.duration > AUTO_SECONDS || video.width.max(video.height) > 3840
        || video.width.min(video.height) > 2160 {
        return Err(fail(StatusCode::UNPROCESSABLE_ENTITY, "Auto Edit clips must be at most 10 minutes, 4K and 512 MiB"));
    }
    Ok(())
}

fn shape(id: &str, stage_status: &str, stage: &str, percent: f64, can_review: bool, exported: bool) -> Value {
    let message = match stage_status {
        "prepared" => "Clip verified. Start Auto Edit when ready.",
        "queued" => "Waiting for the isolated Auto Edit worker.",
        "running" => "Auto Edit is processing the clip on the studio host.",
        "cancelled" => "Auto Edit was stopped.",
        "failed" => "Auto Edit could not finish. Check the host or retry.",
        "review_ready" => "Review the generated edit before saving.",
        "completed" => "The reviewed edit is available to save.",
        _ => "Waiting for the Auto Edit worker.",
    };
    let mut out = json!({"job_id":id,"status":stage_status,"stage":stage,"message":message,"progress":percent,"percent":percent,
        "done":matches!(stage_status,"failed"|"cancelled"|"review_ready"|"completed"),
        "can_retry": matches!(stage_status,"failed"|"cancelled"),"can_review":can_review,
        "can_discard":matches!(stage_status,"prepared"|"failed"|"cancelled"|"review_ready"|"completed"),
        "can_export":can_review && !exported});
    if exported { out["output_asset"] = json!("output"); }
    out
}

fn normalized(id: &str, worker: &Value, exported: bool) -> Answer<Value> {
    if worker["job_id"] != id { return Err(fail(StatusCode::BAD_GATEWAY, "The Auto Edit worker returned the wrong job")); }
    let status = match worker["status"].as_str().unwrap_or_default() {
        "queued" => "queued", "running" => "running", "cancelled" => "cancelled", "error" | "failed" => "failed",
        "done" | "review_ready" | "completed" if exported => "completed",
        "done" | "review_ready" | "completed" => "review_ready",
        _ => return Err(fail(StatusCode::BAD_GATEWAY, "The Auto Edit worker returned an unknown state")),
    };
    let stage = worker["stage"].as_str().filter(|s| s.len() <= 32 && s.bytes().all(|b| b.is_ascii_lowercase() || b == b'_' || b.is_ascii_digit())).unwrap_or("");
    let progress = worker["percent"].as_f64().filter(|x| x.is_finite()).unwrap_or(0.0).clamp(0.0, 100.0);
    let review = status == "review_ready" || status == "completed";
    Ok(shape(id, status, stage, progress, review && worker["can_review"] == true, exported && status == "completed"))
}

async fn status(State(st): State<Shared>, RoutePath(id): RoutePath<String>) -> Answer<Json<Value>> {
    let a = auto(&st)?;
    let path = job_path(a, &id)?;
    let _read = a.reads.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, BUSY))?;
    match a.call(Action::Status, &json!({"job_id":id})).await {
        Ok(value) => Ok(Json(normalized(&id, &value, marker(&path, EXPORTED))?)),
        Err((StatusCode::NOT_FOUND, _)) if !marker(&path, STARTED) => {
            let mut prepared = shape(&id, "prepared", "", 0.0, false, false);
            if marker(&path, SUBMITTING) { prepared["can_discard"] = json!(false); }
            Ok(Json(prepared))
        },
        Err(e) => Err(e),
    }
}

fn terminal_worker_job(id: &str, value: &Value) -> bool {
    value["job_id"] == id && value["done"] == true
        && matches!(value["status"].as_str(), Some("done" | "error" | "cancelled"))
}

async fn discard(State(st): State<Shared>, RoutePath(id): RoutePath<String>) -> Answer<StatusCode> {
    let a = auto(&st)?;
    let path = job_path(a, &id)?;
    let _lock = a.mutations.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, BUSY))?;
    match a.call(Action::Status, &json!({"job_id":&id})).await {
        Ok(v) if terminal_worker_job(&id, &v) => (),
        Err((StatusCode::NOT_FOUND, _)) if !marker(&path, STARTED) && !marker(&path, SUBMITTING) => (),
        Ok(_) | Err((StatusCode::NOT_FOUND, _)) => return Err(conflict()),
        Err(err) => return Err(err),
    }
    // Unix remove_dir_all doesn't follow symlinks. Only the verified owned job directory
    // is deleted, never the source from the sibling uploads tree or any active job.
    std::fs::remove_dir_all(&path).map_err(|_| storage_error())?;
    Ok(StatusCode::NO_CONTENT)
}

async fn process(st: &Remote, id: &str, action: Action, payload: Payload<Empty>) -> Answer<Json<Value>> {
    let a = auto(st)?;
    let Json(_empty) = payload.map_err(|_| invalid())?;
    let path = job_path(a, id)?;
    let _lock = a.mutations.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, BUSY))?;
    let exported = marker(&path, EXPORTED);
    if matches!(action, Action::Start | Action::Retry) {
        require_ready(st, a).await?;
        if exported || (matches!(action, Action::Start) && marker(&path, STARTED)) { return Err(conflict()); }
        let req = get_prepared(&path)?;
        validate_source(st, &req.video_path).await?;
        st.reserve(RESULT_MAX)?;
        let data = if matches!(action, Action::Start) { json!({"job_id":id,"clip_id":req.video_path,"options":req.options}) } else { json!({"job_id":id}) };
        let previously_pending = marker(&path, SUBMITTING);
        set_marker(&path, SUBMITTING)?;
        let response = match a.call(action, &data).await {
            Ok(value) => value,
            Err(err) => {
                // A transport error may occur after acceptance. Keep the marker so discard
                // cannot race an in-flight or ambiguous submission.
                if !previously_pending && matches!(err.0, StatusCode::NOT_FOUND | StatusCode::CONFLICT | StatusCode::UNPROCESSABLE_ENTITY
                          | StatusCode::TOO_MANY_REQUESTS | StatusCode::INSUFFICIENT_STORAGE) {
                    let _ = std::fs::remove_file(path.join(SUBMITTING));
                }
                return Err(err);
            }
        };
        let result = normalized(id, &response, false)?;
        set_marker(&path, STARTED)?;
        let _ = std::fs::remove_file(path.join(SUBMITTING));
        return Ok(Json(result));
    }
    if matches!(action, Action::Export) {
        let value = a.call(action, &json!({"job_id":id})).await?;
        if value["job_id"] != id || value["ready"] != true { return Err(conflict()); }
        let output = result_path(&path)?;
        let reported = std::fs::metadata(output).map_err(|_| not_found())?.len();
        if value["size_bytes"].as_u64() != Some(reported) { return Err(conflict()); }
        set_marker(&path, EXPORTED)?;
        return Ok(Json(shape(id, "completed", "done", 100.0, true, true)));
    }
    let value = a.call(action, &json!({"job_id":id})).await?;
    Ok(Json(normalized(id, &value, exported)?))
}

async fn start(State(st): State<Shared>, RoutePath(id): RoutePath<String>, payload: Payload<Empty>) -> Answer<Json<Value>> { process(&st, &id, Action::Start, payload).await }
async fn cancel(State(st): State<Shared>, RoutePath(id): RoutePath<String>, payload: Payload<Empty>) -> Answer<Json<Value>> { process(&st, &id, Action::Cancel, payload).await }
async fn retry(State(st): State<Shared>, RoutePath(id): RoutePath<String>, payload: Payload<Empty>) -> Answer<Json<Value>> { process(&st, &id, Action::Retry, payload).await }
async fn export(State(st): State<Shared>, RoutePath(id): RoutePath<String>, payload: Payload<Empty>) -> Answer<Json<Value>> { process(&st, &id, Action::Export, payload).await }

fn result_path(dir: &Path) -> Answer<PathBuf> {
    let result = dir.join(RESULT);
    let meta = std::fs::symlink_metadata(&result).map_err(|_| not_found())?;
    if !meta.is_file() || meta.len() == 0 || meta.len() > RESULT_MAX || result.canonicalize().ok().as_ref() != Some(&result) {
        return Err(not_found());
    }
    Ok(result)
}

fn safe_review_text(v: &Value, limit: usize) -> Option<String> {
    let text: String = v.as_str()?.chars().filter(|&c| !c.is_control()
        && !matches!(c as u32, 0x061c | 0x200b | 0x200e..=0x200f | 0x202a..=0x202e
                      | 0x2060..=0x206f | 0xfeff)).take(limit).collect();
    (!text.trim().is_empty()).then_some(text)
}

fn review_second(v: &Value) -> Option<f64> {
    v.as_f64().filter(|t| t.is_finite() && (0.0..=AUTO_SECONDS).contains(t))
}

fn review_span(v: &Value) -> Option<(f64, f64)> {
    let (a, b) = (review_second(&v["start"])?, review_second(&v["end"])?);
    (a < b).then_some((a, b))
}

fn review_fields(id: &str, value: &Value) -> Answer<Value> {
    if value["job_id"] != id { return Err(not_found()); }
    if value["time_base"] != "source" {
        return Err(fail(StatusCode::BAD_GATEWAY, "The review timeline could not be verified"));
    }
    // The spans refer to source time, not the possibly shorter rendered clip.
    let captions: Vec<Value> = value["captions"].as_array().into_iter().flatten().take(30).filter_map(|row| {
        let (start, end) = review_span(row)?;
        Some(json!({"start":start,"end":end,"text":safe_review_text(&row["text"],140)?}))
    }).collect();
    let cuts: Vec<Value> = value["cuts"].as_array().into_iter().flatten().take(30).filter_map(|row| {
        let (start, end) = review_span(row)?;
        let kind = row["kind"].as_str().filter(|k| matches!(*k, "cut" | "mixed" | "pause" | "restart"
            | "stutter" | "filler" | "stretch" | "retake")).unwrap_or("cut");
        Some(json!({"start":start,"end":end,"kind":kind}))
    }).collect();
    let overlays: Vec<Value> = value["overlays"].as_array().into_iter().flatten().take(20).filter_map(|row| {
        let (start, end) = review_span(row)?;
        if row["kind"] != "image" { return None; }
        let mut item = json!({"start":start,"end":end,"kind":"image"});
        if let Some(label) = safe_review_text(&row["label"],64).filter(|s| !s.bytes().any(|b| matches!(b, 47 | 92))) {
            item["label"] = json!(label);
        }
        Some(item)
    }).collect();
    let flags: Vec<Value> = value["flags"].as_array().into_iter().flatten().take(16).filter_map(|row| {
        let kind = row["kind"].as_str().filter(|k| matches!(*k, "audio" | "subtitle" | "retake" | "image"
            | "music" | "render" | "backdrop"))?;
        let mut item = json!({"kind":kind});
        if let Some(t) = review_second(&row["t"]) { item["t"] = json!(t); }
        Some(item)
    }).collect();
    let total = |name: &str, seen: usize| value[name].as_u64().filter(|n| (seen as u64..=100_000).contains(n)).unwrap_or(seen as u64);
    let mut out = json!({"job_id":id,"time_base":"source",
        "captions":captions,"captions_total":total("captions_total",captions.len()),
        "cuts":cuts,"cuts_total":total("cuts_total",cuts.len()),
        "overlays":overlays,"overlays_total":total("overlays_total",overlays.len()),
        "flags":flags,"flags_total":total("flags_total",flags.len())});
    if let Some(title) = safe_review_text(&value["title"],100) { out["title"] = json!(title); }
    if let Some(duration) = value["duration"].as_f64().filter(|v| v.is_finite() && (0.05..=AUTO_SECONDS + 60.0).contains(v)) {
        out["duration"] = json!(duration);
    }
    Ok(out)
}

async fn review(State(st): State<Shared>, RoutePath(id): RoutePath<String>) -> Answer<Json<Value>> {
    let a = auto(&st)?;
    let path = job_path(a, &id)?;
    let _read = a.reads.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, BUSY))?;
    let mut value = review_fields(&id, &a.call(Action::Review, &json!({"job_id":id})).await?)?;
    if result_path(&path).is_ok() { value["preview_asset"] = json!("preview"); }
    Ok(Json(value))
}

async fn asset(State(st): State<Shared>, RoutePath((id, asset)): RoutePath<(String, String)>, req: Request) -> Answer<Response> {
    let a = auto(&st)?;
    let path = job_path(a, &id)?;
    let _read = a.reads.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, BUSY))?;
    match asset.as_str() {
        "output" if marker(&path, EXPORTED) => (),
        "preview" => {
            let state = a.call(Action::Status, &json!({"job_id":id})).await?;
            if normalized(&id, &state, marker(&path, EXPORTED))?["can_review"] != true { return Err(not_found()); }
        }
        _ => return Err(not_found()),
    }
    let file = result_path(&path)?;
    match ServeFile::new(file).oneshot(req).await { Ok(r) => Ok(r.into_response()), Err(e) => match e {} }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: &str = "0123456789abcdef0123456789abcdef";

    #[test]
    fn untrusted_paths_and_options_are_not_forwarded() {
        assert!(clip_ref(&format!("{ID}.mp4")));
        for path in ["../video.mp4", "/tmp/video.mp4", "https://example.com/clip.mp4", "video.m3u8", "0123456789abcdef0123456789abcdef.mp4/"] {
            assert!(!clip_ref(path));
        }
        assert!(serde_json::from_value::<Prepared>(json!({"video_path":format!("{ID}.mp4"),"options":{"language":"fa","music":true}})).is_ok());
        for bad in [json!({"provider":"owner"}), json!({"language":"https://x"}),json!({"music":{"enabled":true}}),json!({"backdrop":"/tmp/file"})] {
            assert!(serde_json::from_value::<Prepared>(json!({"video_path":format!("{ID}.mp4"),"options":bad})).is_err());
        }
    }

    #[test]
    fn worker_payloads_are_projected_to_public_fields() {
        let sample = json!({"job_id":ID,"status":"done","stage":"/home/owner","percent":400, "can_review":true, "error":"owner secret"});
        let public = normalized(ID, &sample, false).unwrap();
        assert_eq!(public["status"], "review_ready");
        assert_eq!(public["stage"], "");
        assert_eq!(public["percent"], 100.0);
        assert!(public.get("error").is_none() && public.get("output_asset").is_none());
        assert_eq!(normalized(ID, &sample, true).unwrap()["output_asset"], "output");
        assert!(normalized("another", &sample, false).is_err());
        assert!(review_fields(ID, &json!({"job_id":ID,"time_base":"output"})).is_err());
        let r = review_fields(ID, &json!({"job_id":ID,"time_base":"source","duration":2,"captions":[
            {"start":0,"end":1,"text":"hello","path":"/secret"},{"start":1,"end":3,"text":"later source"},
            {"start":0,"end":900,"text":"out of bounds"}],
            "cuts":[{"start":1,"end":3,"kind":"pause","path":"/secret"},{"start":3,"end":4,"kind":"/secret"}],
            "cuts_total":6,"overlays":[{"start":4,"end":5,"kind":"image","label":"/secret","src":"/secret"}],
            "flags":[{"kind":"audio","t":2,"provider":"secret"},{"kind":"secret","t":4}],
            "output":"owner"})).unwrap();
        assert_eq!(r["captions"][1]["text"], "later source");
        assert_eq!(r["captions"].as_array().unwrap().len(), 2);
        assert_eq!(r["time_base"], "source");
        assert_eq!(r["cuts"], json!([{"start":1.0,"end":3.0,"kind":"pause"},{"start":3.0,"end":4.0,"kind":"cut"}]));
        assert_eq!(r["cuts_total"], 6);
        assert_eq!(r["overlays"],json!([{"start":4.0,"end":5.0,"kind":"image"}]));
        assert_eq!(r["flags"],json!([{"kind":"audio","t":2.0}]));
        assert!(!r.to_string().contains("secret"));
        assert!(r.get("output").is_none());
    }

    #[test]
    fn only_verified_terminal_worker_jobs_are_discardable() {
        assert!(terminal_worker_job(ID, &json!({"job_id":ID,"done":true,"status":"done"})));
        assert!(!terminal_worker_job(ID, &json!({"job_id":ID,"done":true,"status":"running"})));
        assert!(!terminal_worker_job(ID, &json!({"job_id":ID,"done":false,"status":"cancelled"})));
        assert!(!terminal_worker_job(ID, &json!({"job_id":"other","done":true,"status":"done"})));
        let preparing = shape(ID, "prepared", "", 0., false, false);
        assert_eq!(preparing["can_discard"], true);
        let running = shape(ID, "running", "", 0., false, false);
        assert_eq!(running["can_discard"], false);
    }

    #[test]
    fn a_symlink_or_unapproved_name_cannot_be_a_result() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().canonicalize().unwrap();
        std::fs::write(dir.join("other.mp4"), b"video").unwrap();
        assert!(result_path(&dir).is_err());
        // Windows needs a privilege for symlinks, so the rule is checked where they can always be made.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(dir.join("other.mp4"), dir.join(RESULT)).unwrap();
            assert!(result_path(&dir).is_err());
        }
    }
}
