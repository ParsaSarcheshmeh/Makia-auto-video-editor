//! Subtitle presets: the ~200 built-in looks plus the ones people save (a port of `backend/preset_manager.py`).
//!
//! Files (shared with Python while both run): `presets/default_presets.json` (built in; written from the copy compiled
//! into this program when missing) and `presets/user_presets.json` (custom ones, newest first).
//!
//! ```text
//! GET    /api/presets            custom presets, then the built-in ones
//! GET    /api/presets/{id}       one of them, or 404
//! POST   /api/presets            {preset: {...}} or the preset itself  -> the stored preset
//! DELETE /api/presets/{id}       a custom preset
//! ```
//!
//! Saving fills every missing field from the template (`data/preset_template.json`, the Python dataclass defaults) and
//! converts each value to its field's type the way Python did, so a partial or sloppy preset is stored complete.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;

use axum::Json;
use axum::extract::{Path as UrlPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::util::{self, err, py_float, py_str};

const BUILT_IN: &str = include_str!("../data/default_presets.json");
const TEMPLATE: &str = include_str!("../data/preset_template.json");

/// (size, modified time in ns) of the built-in file, and its parsed list.
type Cached = ((u64, u128), Arc<Vec<Value>>);

/// Built-in presets parsed once per file version (the file is 270 KB; the editor asks for it on every load).
#[derive(Default)]
pub struct Presets {
    built_in: Mutex<Option<Cached>>,
    write: Mutex<()>,
}

fn dir(st: &AppState) -> PathBuf {
    st.cfg.root.join("presets")
}

fn read_list(path: &Path) -> Option<Vec<Value>> {
    serde_json::from_slice::<Value>(&std::fs::read(path).ok()?).ok()?.as_array().cloned()
}

impl Presets {
    fn built_in(&self, st: &AppState) -> Arc<Vec<Value>> {
        let file = dir(st).join("default_presets.json");
        if !file.exists() {
            let _ = util::write_atomic(&file, BUILT_IN.as_bytes());
        }
        let stamp = std::fs::metadata(&file)
            .ok()
            .map(|m| (m.len(), m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos())));
        let mut cache = self.built_in.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(s), Some((cs, list))) = (stamp, cache.as_ref())
            && s == *cs
        {
            return list.clone();
        }
        let list = Arc::new(read_list(&file).unwrap_or_else(|| serde_json::from_str::<Vec<Value>>(BUILT_IN).unwrap_or_default()));
        if let Some(s) = stamp {
            *cache = Some((s, list.clone()));
        }
        list
    }

    fn custom(st: &AppState) -> Vec<Value> {
        let file = dir(st).join("user_presets.json");
        if !file.exists() {
            let _ = util::write_atomic(&file, b"[]");
        }
        read_list(&file).unwrap_or_default()
    }

    /// Custom presets first, then the built-in ones (preset_manager.get_all_presets).
    pub fn all(&self, st: &AppState) -> Vec<Value> {
        let mut out = Self::custom(st);
        out.extend(self.built_in(st).iter().cloned());
        out
    }
}

fn id_of(p: &Value) -> String {
    p.get("id").map(py_str).unwrap_or_else(|| "None".into())
}

/// Converts `value` to the type of the template's `default` (preset_manager._coerce_preset_value).
fn coerce(value: &Value, default: &Value) -> Value {
    match default {
        Value::Bool(_) => match value {
            Value::String(s) => json!(matches!(s.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on")),
            v => json!(util::py_truthy(v)),
        },
        Value::Number(n) if n.is_i64() || n.is_u64() => match py_float(value).filter(|f| f.is_finite()) {
            Some(f) => json!(f.trunc() as i64),
            None => default.clone(),
        },
        Value::Number(_) => match py_float(value) {
            Some(f) if f.is_finite() => json!(f),
            _ => default.clone(),
        },
        // Text fields, also the ones whose default is None (glow_color).
        _ => match value {
            Value::Null => default.clone(),
            v => json!(py_str(v)),
        },
    }
}

/// The preset as stored: every template field (typed), then any extra fields as given, `id` and `is_custom` set.
pub fn complete(given: &Map<String, Value>, now_ms: u128) -> Value {
    let template: Map<String, Value> = serde_json::from_str(TEMPLATE).expect("the template is valid JSON");
    let mut out = Map::new();
    for (key, default) in &template {
        out.insert(key.clone(), coerce(given.get(key).unwrap_or(default), default));
    }
    for (key, value) in given {
        if !out.contains_key(key) {
            out.insert(key.clone(), value.clone());
        }
    }
    let id =
        given.get("id").filter(|v| util::py_truthy(v)).map(|v| py_str(v).trim().to_owned()).unwrap_or_else(|| format!("custom_{now_ms}"));
    out.insert("id".into(), json!(id));
    out.insert("is_custom".into(), json!(true));
    Value::Object(out)
}

pub async fn list(State(st): State<Arc<AppState>>) -> Response {
    Json(st.presets.all(&st)).into_response()
}

pub async fn get(State(st): State<Arc<AppState>>, UrlPath(id): UrlPath<String>) -> Response {
    let id = id.trim();
    match st.presets.all(&st).into_iter().find(|p| id_of(p) == id) {
        Some(p) => Json(p).into_response(),
        None => err(StatusCode::NOT_FOUND, "Preset not found").into_response(),
    }
}

pub async fn save(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Ok(body) = serde_json::from_slice::<Value>(&body) else {
        return err(StatusCode::BAD_REQUEST, "Invalid JSON in request body").into_response();
    };
    let Some(obj) = body.as_object() else {
        return err(StatusCode::BAD_REQUEST, "Preset body must be an object").into_response();
    };
    let given = obj.get("preset").and_then(Value::as_object).unwrap_or(obj);
    let now_ms = std::time::SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let merged = complete(given, now_ms);
    let _held = st.presets.write.lock().unwrap_or_else(|e| e.into_inner());
    let mut custom = Presets::custom(&st);
    let id = id_of(&merged);
    match custom.iter().position(|p| id_of(p) == id) {
        Some(i) => custom[i] = merged.clone(),
        None => custom.insert(0, merged.clone()),
    }
    if let Err(e) = util::write_atomic(&dir(&st).join("user_presets.json"), &util::pretty(&Value::Array(custom))) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, format!("Could not save the preset: {e}")).into_response();
    }
    Json(merged).into_response()
}

pub async fn delete(State(st): State<Arc<AppState>>, UrlPath(id): UrlPath<String>) -> Response {
    let id = id.trim().to_owned();
    let _held = st.presets.write.lock().unwrap_or_else(|e| e.into_inner());
    let file = dir(&st).join("user_presets.json");
    let custom = if file.exists() { read_list(&file) } else { None };
    if let Some(custom) = custom {
        let kept: Vec<Value> = custom.iter().filter(|p| id_of(p) != id).cloned().collect();
        if kept.len() < custom.len() && util::write_atomic(&file, &util::pretty(&Value::Array(kept))).is_ok() {
            return Json(json!({"status": "deleted"})).into_response();
        }
    }
    err(StatusCode::NOT_FOUND, "Custom preset not found or cannot delete built-in").into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saving_fills_and_types_every_field() {
        let given =
            json!({"name": "Mine", "font_size": "61", "max_words_per_line": "3.9", "box_enabled": "yes", "glow_color": null, "extra": [1]});
        let p = complete(given.as_object().unwrap(), 1234);
        assert_eq!(p["id"], "custom_1234");
        assert_eq!(p["font_size"], json!(61.0));
        assert_eq!(p["max_words_per_line"], json!(3));
        assert_eq!(p["box_enabled"], json!(true));
        assert_eq!(p["glow_color"], Value::Null);
        assert_eq!(p["extra"], json!([1]));
        assert_eq!(p["is_custom"], json!(true));
        assert_eq!(p["primary_color"], "#FFFFFF", "missing fields come from the template");
        let keys: Vec<&String> = p.as_object().unwrap().keys().collect();
        assert_eq!(keys.first().map(|k| k.as_str()), Some("id"), "template order first");
        assert_eq!(keys.last().map(|k| k.as_str()), Some("extra"), "extra fields last");
    }

    #[test]
    fn built_in_copy_is_valid() {
        let list: Vec<Value> = serde_json::from_str(BUILT_IN).unwrap();
        assert!(list.len() > 150 && list.iter().all(|p| p.get("id").is_some()));
    }
}
