//! Drafts: named saves of a project, one JSON file each in `drafts/` (a port of `backend/drafts.py`).
//!
//! ```text
//! GET    /api/drafts              the drafts, newest first (no project data)
//! POST   /api/drafts              {name, video_path, project, duration}            -> the new draft
//! GET    /api/drafts/{id}         the draft with its project, and which files it needs that are gone
//! PUT    /api/drafts/{id}         {name?, project?, video_path?, duration?}        -> the updated draft
//! DELETE /api/drafts/{id}
//! ```
//!
//! Ids look like `d_` + 10 hex characters; anything else is "No such draft", so an id can never point outside the
//! folder. Files are written to a temporary name and renamed, so a crash never leaves half a draft. The project is
//! stored as given (only its size is limited, 30 MB). Changing drafts is for the owner only.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Json;
use axum::extract::{Path as UrlPath, Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::media::{ApiError, is_guest};
use crate::util::{self, err, py_float};

const MAX_BYTES: usize = 30 * 1024 * 1024;

fn valid_id(id: &str) -> bool {
    id.len() == 12 && id.starts_with("d_") && id[2..].bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn file_of(st: &AppState, id: &str) -> Result<PathBuf, ApiError> {
    if !valid_id(id) {
        return Err(err(StatusCode::NOT_FOUND, "No such draft"));
    }
    Ok(st.cfg.root.join("drafts").join(format!("{id}.json")))
}

fn read(st: &AppState, id: &str) -> Result<Map<String, Value>, ApiError> {
    let path = file_of(st, id)?;
    if !path.is_file() {
        return Err(err(StatusCode::NOT_FOUND, "No such draft"));
    }
    std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| v.as_object().cloned())
        .ok_or_else(|| err(StatusCode::UNPROCESSABLE_ENTITY, "This draft is damaged"))
}

fn write(st: &AppState, data: &Map<String, Value>) -> Result<(), ApiError> {
    let text = serde_json::to_vec(data).unwrap_or_default();
    if text.len() > MAX_BYTES {
        return Err(err(StatusCode::PAYLOAD_TOO_LARGE, "This project is too big to save as a draft"));
    }
    let id = data.get("id").and_then(Value::as_str).unwrap_or_default();
    util::write_atomic(&file_of(st, id)?, &text)
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, format!("Could not save the draft: {e}")))
}

/// The listing fields, in Python's order.
fn meta(data: &Map<String, Value>) -> Value {
    let mut out = Map::new();
    for k in ["id", "name", "video_path", "created", "updated", "duration", "summary"] {
        out.insert(k.into(), data.get(k).cloned().unwrap_or(Value::Null));
    }
    Value::Object(out)
}

fn count(v: Option<&Value>) -> usize {
    v.and_then(Value::as_array).map_or(0, Vec::len)
}

fn summary(project: &Value) -> Value {
    let edit = project.get("edit");
    json!({
        "clips": count(edit.and_then(|e| e.get("clips"))),
        "subtitles": count(project.get("captions")),
        "pictures": count(project.get("overlays")),
        "titles": count(project.get("texts")),
        "sounds": count(project.get("tracks")),
    })
}

/// Every file a project points to (the video, clips, pictures, sounds, media bin), sorted.
fn paths_in(project: &Value, video_path: &str) -> Vec<String> {
    let mut found = BTreeSet::new();
    if !video_path.is_empty() {
        found.insert(video_path.to_owned());
    }
    let groups = [project.get("edit").and_then(|e| e.get("clips")), project.get("overlays"), project.get("tracks"), project.get("media")];
    for item in groups.into_iter().flatten().filter_map(Value::as_array).flatten() {
        if let Some(p) = item.get("path").and_then(Value::as_str).filter(|p| !p.is_empty()) {
            found.insert(p.to_owned());
        }
    }
    found.into_iter().collect()
}

/// " ".join(name.split())[:80], or `fallback` when that is empty.
fn clean_name(raw: Option<&Value>, fallback: &str) -> String {
    let text = raw.map(util::py_str).filter(|_| raw.is_some_and(|v| !v.is_null())).unwrap_or_default();
    let name: String = text.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(80).collect();
    if name.is_empty() { fallback.to_owned() } else { name }
}

/// Python's `time.strftime("Draft %d %b %H:%M", time.localtime(now))` in the C locale ("Draft 16 Oct 18:24").
fn default_name(now: f64) -> String {
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let t = now as libc::time_t;
    // SAFETY: localtime_r only reads `t` and writes the struct we own.
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
        return "Draft".into();
    }
    format!("Draft {:02} {} {:02}:{:02}", tm.tm_mday, MONTHS[tm.tm_mon.clamp(0, 11) as usize], tm.tm_hour, tm.tm_min)
}

fn owner_only(req: &Request) -> Result<(), ApiError> {
    if is_guest(req) { Err(err(StatusCode::FORBIDDEN, "Only the laptop owner can change this")) } else { Ok(()) }
}

async fn body_of(req: Request) -> Result<Value, ApiError> {
    let bytes = axum::body::to_bytes(req.into_body(), MAX_BYTES + 1024 * 1024)
        .await
        .map_err(|_| err(StatusCode::PAYLOAD_TOO_LARGE, "This project is too big to save as a draft"))?;
    let v = util::body_json(&bytes)?;
    if !v.is_object() {
        return Err(ApiError::invalid(vec![crate::media::problem(
            "model_attributes_type",
            json!(["body"]),
            "Input should be a valid dictionary or object to extract fields from",
            v,
        )]));
    }
    // The model's own type checks, as FastAPI makes them.
    let mut problems = Vec::new();
    if let Some(p) = v.get("project").filter(|p| !p.is_null() && !p.is_object()) {
        problems.push(crate::media::problem("dict_type", json!(["body", "project"]), "Input should be a valid dictionary", p.clone()));
    }
    if let Some(d) = v.get("duration").filter(|d| !d.is_null() && py_float(d).is_none()) {
        problems.push(crate::media::problem(
            "float_parsing",
            json!(["body", "duration"]),
            "Input should be a valid number, unable to parse string as a number",
            d.clone(),
        ));
    }
    if problems.is_empty() { Ok(v) } else { Err(ApiError::invalid(problems)) }
}

pub async fn list(State(st): State<Arc<AppState>>) -> Response {
    let dir = st.cfg.root.join("drafts");
    let mut out: Vec<Value> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("d_") && n.ends_with(".json")))
        .filter_map(|p| serde_json::from_slice::<Value>(&std::fs::read(p).ok()?).ok()?.as_object().map(meta))
        .collect();
    let updated = |v: &Value| v.get("updated").and_then(Value::as_f64).unwrap_or(0.0);
    out.sort_by(|a, b| updated(b).total_cmp(&updated(a)));
    Json(out).into_response()
}

pub async fn create(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let run = async {
        owner_only(&req)?;
        let body = body_of(req).await?;
        let Some(project) = body.get("project").filter(|p| p.is_object()) else {
            return Err(err(StatusCode::UNPROCESSABLE_ENTITY, "Nothing to save"));
        };
        let now = util::now();
        let mut data = Map::new();
        data.insert("id".into(), json!(format!("d_{}", util::random_id(10))));
        data.insert("name".into(), json!(clean_name(body.get("name"), &default_name(now))));
        data.insert("video_path".into(), json!(body.get("video_path").and_then(Value::as_str).unwrap_or("")));
        data.insert("created".into(), json!(now));
        data.insert("updated".into(), json!(now));
        data.insert("duration".into(), json!(body.get("duration").and_then(py_float).unwrap_or(0.0)));
        data.insert("summary".into(), summary(project));
        data.insert("project".into(), project.clone());
        write(&st, &data)?;
        Ok::<_, ApiError>(Json(meta(&data)).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

pub async fn get(State(st): State<Arc<AppState>>, UrlPath(id): UrlPath<String>) -> Response {
    match read(&st, &id) {
        Ok(mut data) => {
            let project = data.get("project").cloned().unwrap_or(json!({}));
            let video = data.get("video_path").and_then(Value::as_str).unwrap_or("").to_owned();
            let missing: Vec<String> = paths_in(&project, &video).into_iter().filter(|p| !Path::new(p).exists()).collect();
            data.insert("missing".into(), json!(missing));
            Json(Value::Object(data)).into_response()
        }
        Err(e) => e.into_response(),
    }
}

pub async fn update(State(st): State<Arc<AppState>>, UrlPath(id): UrlPath<String>, req: Request) -> Response {
    let run = async {
        owner_only(&req)?;
        let mut data = read(&st, &id)?;
        let body = body_of(req).await?;
        if body.get("name").is_some_and(|v| !v.is_null()) {
            let old = data.get("name").and_then(Value::as_str).unwrap_or("").to_owned();
            data.insert("name".into(), json!(clean_name(body.get("name"), &old)));
        }
        if let Some(project) = body.get("project").filter(|p| p.is_object()) {
            data.insert("summary".into(), summary(project));
            data.insert("project".into(), project.clone());
        }
        if let Some(v) = body.get("video_path").and_then(Value::as_str) {
            data.insert("video_path".into(), json!(v));
        }
        if let Some(d) = body.get("duration").filter(|d| !d.is_null()).and_then(py_float) {
            data.insert("duration".into(), json!(d));
        }
        data.insert("updated".into(), json!(util::now()));
        write(&st, &data)?;
        Ok::<_, ApiError>(Json(meta(&data)).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

pub async fn delete(State(st): State<Arc<AppState>>, UrlPath(id): UrlPath<String>, req: Request) -> Response {
    let guest = is_guest(&req);
    drop(req);
    let run = || -> Result<Response, ApiError> {
        if guest {
            return Err(err(StatusCode::FORBIDDEN, "Only the laptop owner can change this"));
        }
        let path = file_of(&st, &id)?;
        if !path.is_file() {
            return Err(err(StatusCode::NOT_FOUND, "No such draft"));
        }
        std::fs::remove_file(&path).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        Ok(Json(json!({"ok": true})).into_response())
    };
    run().unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_names_and_paths() {
        assert!(valid_id("d_0123456789") && valid_id("d_abcdefabcd"));
        assert!(!valid_id("d_../../etc") && !valid_id("d_ABCDEFABCD") && !valid_id("x_0123456789"));
        assert_eq!(clean_name(Some(&json!("  my   draft \n")), "fb"), "my draft");
        assert_eq!(clean_name(Some(&json!("   ")), "fb"), "fb");
        assert_eq!(clean_name(None, "fb"), "fb");
        assert!(default_name(1_792_152_284.0).starts_with("Draft 16 Oct"));
        let project = json!({"edit": {"clips": [{"path": "/b.mp4"}, {"path": ""}]}, "overlays": [{"path": "/a.png"}], "media": [{"x": 1}]});
        assert_eq!(paths_in(&project, "/v.mp4"), vec!["/a.png", "/b.mp4", "/v.mp4"]);
        assert_eq!(summary(&project), json!({"clips": 2, "subtitles": 0, "pictures": 1, "titles": 0, "sounds": 0}));
    }
}
