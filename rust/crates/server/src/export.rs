//! `POST /api/edit/export`: the whole edit rendered in the background, progress on `/ws/progress/<task_id>` (a port of
//! the route in backend/api.py).
//!
//! The body is the editor's state (EditExportRequest, checked like pydantic). When the main track is more than one
//! untouched clip, the clips are first put together (`compose`, 40 % of the progress), then the edit is applied to that
//! file (`editor::export_edit`, the other 60 %). The answer comes at once: `{task_id, output_path}`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::media::{ApiError, is_guest, resolve_media_path_as};
use crate::model::{Kind, f, req};
use crate::util::{err, py_float, py_str, py_truthy};

/// A task id as Python's _safe_task_id: the given one when it is 1-64 of [A-Za-z0-9_-], else `<prefix>_<8 hex>`.
pub fn safe_task_id(given: Option<&Value>, prefix: &str) -> String {
    match given.and_then(Value::as_str) {
        Some(t) if crate::progress::valid_id(t) => t.to_owned(),
        _ => format!("{prefix}_{}", crate::util::random_id(8)),
    }
}

fn fields() -> Vec<crate::model::Field> {
    vec![
        req("video_path", Kind::Str),
        f("trim_start", Kind::Float, json!(0.0)),
        f("trim_end", Kind::Float, json!(0.0)),
        f("volume", Kind::Float, json!(1.0)),
        f("mute", Kind::Bool, json!(false)),
        f("fade_in", Kind::Float, json!(0.0)),
        f("fade_out", Kind::Float, json!(0.0)),
        f("speed", Kind::Float, json!(1.0)),
        f("cuts", Kind::ListListFloat, json!([])),
        f("crop", Kind::OptDictFloat, Value::Null),
        f("rotate", Kind::Int, json!(0)),
        f("hflip", Kind::Bool, json!(false)),
        f("vflip", Kind::Bool, json!(false)),
        f("filters", Kind::OptDictFloat, Value::Null),
        f("overlays", Kind::ListDictAny, json!([])),
        f("texts", Kind::ListDictAny, json!([])),
        f("look", Kind::OptStr, Value::Null),
        f("look_strength", Kind::Float, json!(1.0)),
        f("adjust", Kind::OptDictFloat, Value::Null),
        f("effects", Kind::OptDictFloat, Value::Null),
        f("custom_fx", Kind::ListDictAny, json!([])),
        f("stabilize", Kind::Bool, json!(false)),
        f("canvas", Kind::OptDictAny, Value::Null),
        f("transition", Kind::OptStr, Value::Null),
        f("vfade_in", Kind::Float, json!(0.0)),
        f("vfade_out", Kind::Float, json!(0.0)),
        f("playback", Kind::Str, json!("normal")),
        f("freezes", Kind::ListDictFloat, json!([])),
        f("zooms", Kind::ListDictAny, json!([])),
        f("fx_ranges", Kind::ListDictAny, json!([])),
        f("clips", Kind::ListDictAny, json!([])),
        f("audio_fx", Kind::OptDictAny, Value::Null),
        f("tracks", Kind::ListDictAny, json!([])),
        f("output", Kind::OptDictAny, Value::Null),
        f("subtitles", Kind::OptDictAny, Value::Null),
        f("task_id", Kind::OptStr, Value::Null),
    ]
}

/// A media path from the request, checked like any media path; a bad one is a 422 naming what it was for.
fn checked_path(st: &AppState, raw: Option<&Value>, what: &str, guest: bool) -> Result<String, ApiError> {
    let text = raw.filter(|v| py_truthy(v)).map(py_str).unwrap_or_default();
    resolve_media_path_as(&st.cfg, Some(&text), guest)
        .map(|p| p.to_string_lossy().into_owned())
        .map_err(|e| err(StatusCode::UNPROCESSABLE_ENTITY, format!("Invalid {what} path '{}': {}", raw.map(py_str).unwrap_or_else(|| "None".into()), crate::util::py_str(&e.1))))
}

fn objs(v: &Map<String, Value>, k: &str) -> Vec<Map<String, Value>> {
    v.get(k).and_then(Value::as_array).into_iter().flatten().filter_map(|x| x.as_object().cloned()).collect()
}

/// One line per export in `cache/export-log.jsonl`: what the editor asked for (the trim, how many clips, the length of the timeline
/// and where its first clips take their picture from), so an export that is not the timeline on screen can be checked against what
/// it was given. The file is kept under 512 KB (the older half goes to `export-log.old.jsonl`). It never fails an export.
fn note_request(cfg: &crate::config::Config, task: &str, v: &Map<String, Value>, clips: &[Map<String, Value>]) {
    use std::io::Write;
    let num = |k: &str| v.get(k).and_then(py_float).unwrap_or(0.0);
    let round = |x: f64| (x * 100.0).round() / 100.0;
    let first: Vec<Value> = crate::compose::normalize(clips)
        .iter()
        .take(6)
        .map(|c| {
            let at = |k: &str| round(c.get(k).and_then(py_float).unwrap_or(0.0));
            json!([c.get("kind").and_then(Value::as_str).unwrap_or("video"), at("src_in"), at("src_out"), at("start")])
        })
        .collect();
    let len = |k: &str| v.get(k).and_then(Value::as_array).map_or(0, Vec::len);
    let line = json!({
        "at": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()), "task": task,
        "trim": [round(num("trim_start")), round(num("trim_end"))], "cuts": len("cuts"), "speed": num("speed"), "clips": clips.len(),
        "main_seconds": round(crate::compose::total_seconds(clips)), "first_clips": first, "overlays": len("overlays"), "tracks": len("tracks"),
        "texts": len("texts"), "captions": v.get("subtitles").and_then(|s| s.get("captions")).and_then(Value::as_array).map_or(0, Vec::len),
    });
    let file = cfg.cache.join("export-log.jsonl");
    if std::fs::metadata(&file).is_ok_and(|m| m.len() > 512 * 1024) {
        let _ = std::fs::rename(&file, cfg.cache.join("export-log.old.jsonl"));
    }
    if let Ok(mut out) = std::fs::OpenOptions::new().create(true).append(true).open(&file) {
        let _ = writeln!(out, "{line}");
    }
}

pub async fn export(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let guest = is_guest(&req);
    let run = async {
        let body = axum::body::to_bytes(req.into_body(), 256 * 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
        let v = crate::model::check(&crate::util::body_json(&body)?, &fields())?;
        let first_path = resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        let meta = crate::quality::probe_metadata(&st.cfg, &first_path).await.map_err(|e| err(StatusCode::UNPROCESSABLE_ENTITY, format!("Cannot probe video: {e}")))?;
        let mut clips = Vec::new();
        for c in objs(&v, "clips") {
            let mut c = c;
            let p = checked_path(&st, c.get("path"), "clip", guest)?;
            c.insert("path".into(), json!(p));
            clips.push(c);
        }
        let compose_first = !clips.is_empty() && !crate::compose::is_plain(&clips);
        let mut video_path: PathBuf = first_path.clone();
        let mut source_duration = meta.duration;
        if !clips.is_empty() && !compose_first {
            video_path = PathBuf::from(clips[0].get("path").map(py_str).unwrap_or_default());
            let same = video_path.canonicalize().ok() == first_path.canonicalize().ok();
            if !same {
                source_duration = crate::quality::probe_metadata(&st.cfg, &video_path).await.map_err(|e| err(StatusCode::UNPROCESSABLE_ENTITY, format!("Cannot probe video: {e}")))?.duration;
            }
        }
        let task_id = safe_task_id(v.get("task_id"), "task_edit");
        note_request(&st.cfg, &task_id, &v, &clips);
        let mut overlays = Vec::new();
        let mut tracks = Vec::new();
        for item in objs(&v, "overlays") {
            let mut layer = item.clone();
            layer.insert("path".into(), json!(checked_path(&st, item.get("path"), "layer", guest)?));
            if layer.get("kind").and_then(Value::as_str) == Some("video") && layer.get("volume").filter(|x| py_truthy(x)).and_then(py_float).unwrap_or(0.0) > 0.001 {
                let start = layer.get("start").and_then(py_float).unwrap_or(0.0);
                let end = layer.get("end").and_then(py_float).unwrap_or(0.0);
                tracks.push(
                    json!({
                        "path": layer["path"], "start": layer.get("start").cloned().unwrap_or(json!(0)), "trim_in": layer.get("trim_in").cloned().unwrap_or(json!(0)),
                        "duration": (end - start).max(0.05), "volume": layer.get("volume").cloned().unwrap_or(json!(1.0)),
                    })
                    .as_object()
                    .cloned()
                    .unwrap_or_default(),
                );
            }
            overlays.push(layer);
        }
        for item in objs(&v, "tracks") {
            let mut t = item.clone();
            t.insert("path".into(), json!(checked_path(&st, item.get("path"), "audio track", guest)?));
            tracks.push(t);
        }
        let mut edit = Map::new();
        let copy = |edit: &mut Map<String, Value>, k: &str| {
            edit.insert(k.into(), v.get(k).cloned().unwrap_or(Value::Null));
        };
        copy(&mut edit, "trim_start");
        copy(&mut edit, "trim_end");
        let muted = v.get("mute").and_then(Value::as_bool).unwrap_or(false);
        edit.insert("volume".into(), if muted { json!(0.0) } else { v.get("volume").cloned().unwrap_or(json!(1.0)) });
        for k in [
            "fade_in", "fade_out", "speed", "cuts", "crop", "rotate", "hflip", "vflip", "filters", "texts", "look", "look_strength", "adjust", "effects", "custom_fx",
            "stabilize", "canvas", "transition", "vfade_in", "vfade_out", "playback", "freezes", "zooms", "fx_ranges", "audio_fx", "output", "subtitles",
        ] {
            copy(&mut edit, k);
        }
        if !clips.is_empty() && !compose_first {
            let end = clips[0].get("src_out").filter(|x| py_truthy(x)).and_then(py_float).unwrap_or(0.0);
            if 0.0 < end && end < source_duration - 0.05 {
                let te = edit.get("trim_end").and_then(Value::as_f64).unwrap_or(0.0);
                edit.insert("trim_end".into(), json!(if te > 0.0 { te.min(end) } else { end }));
            }
        }
        let stem = video_path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let out_path = st.cfg.output.join(format!("{stem}_edit{}", crate::editor::output_suffix(&edit)));
        let reply = json!({"task_id": task_id, "output_path": out_path.to_string_lossy()});
        let st2 = st.clone();
        tokio::spawn(async move { work(st2, task_id, compose_first, clips, video_path, out_path, edit, overlays, tracks, source_duration).await });
        Ok::<_, ApiError>(Json(reply).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[allow(clippy::too_many_arguments)]
async fn work(
    st: Arc<AppState>,
    task_id: String,
    compose_first: bool,
    clips: Vec<Map<String, Value>>,
    video: PathBuf,
    out_path: PathBuf,
    edit: Map<String, Value>,
    overlays: Vec<Map<String, Value>>,
    tracks: Vec<Map<String, Value>>,
    source_duration: f64,
) {
    let send = |data: Value| st.progress.publish(&task_id, data);
    let main_tmp = st.cfg.cache.join("compose").join(format!("{task_id}_main.mkv"));
    let result: Result<(), String> = async {
        let mut main: PathBuf = video;
        let mut length = source_duration;
        if compose_first {
            length = crate::compose::compose_main(&st.cfg, &clips, &main_tmp, |mut data| {
                let pct = data.get("percent").and_then(Value::as_f64).unwrap_or(0.0) * 0.4;
                data["percent"] = json!(pct);
                send(data);
            })
            .await?;
            main = main_tmp.clone();
        }
        crate::editor::export_edit(&st.cfg, Path::new(&main), &out_path, &edit, &overlays, length, &tracks, |mut data| {
            if compose_first {
                let pct = 40.0 + data.get("percent").and_then(Value::as_f64).unwrap_or(0.0) * 0.6;
                data["percent"] = json!(pct);
            }
            send(data);
        })
        .await?;
        let size = std::fs::metadata(&out_path).map_err(|e| format!("[Errno {}] {}: '{}'", e.raw_os_error().unwrap_or(0), e, out_path.display()))?.len();
        send(json!({
            "stage": "completed", "percent": 100.0, "done": true, "output_path": out_path.to_string_lossy(),
            "output_name": out_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), "size_bytes": size,
        }));
        Ok(())
    }
    .await;
    if let Err(e) = result {
        send(json!({"stage": "error", "error": e, "done": true}));
    }
    if compose_first {
        let _ = std::fs::remove_file(&main_tmp);
    }
}
