//! Who answers a task (a port of the routing half of `backend/ai/router.py`).
//!
//! A task's saved route says: `provider` (the provider the user picked), `local` (the local model the user picked) or
//! `auto` (the best installed local model for the task, preferring one that officially speaks the content's language,
//! so Persian proofreading does not land on a model that never saw Persian; else the fallback provider, if one is set).
//! `describe` is what the AI overview shows, without starting anything. Starting engines stays in Python for now.

use serde_json::{Map, Value, json};

use super::{catalog, store};
use crate::config::Config;
use crate::util::py_str;

/// What would answer: a provider or a local model, with a label and an optional warning.
pub struct Target {
    pub kind: &'static str,
    pub label: String,
    pub model: String,
    pub warning: String,
    pub entry: Option<Value>,
}

impl Target {
    fn meta(&self) -> Value {
        json!({"kind": self.kind, "label": self.label, "model": self.model, "warning": self.warning})
    }
}

fn provider_target(cfg: &Config, task: &str, provider_id: &str, model: &str) -> Result<Target, String> {
    let prov = store::get_provider(cfg, provider_id).filter(|p| p.get("enabled").is_none_or(crate::util::py_truthy));
    let Some(prov) = prov else {
        return Err("The provider chosen for this task was removed or switched off. Pick another in AI Models.".into());
    };
    let name = prov.get("name").map(py_str).unwrap_or_default();
    if !store::protocol_tasks(&prov.get("protocol").map(py_str).unwrap_or_default()).iter().any(|t| t == task) {
        return Err(format!("'{name}' cannot do the {task} task."));
    }
    let label = if model.is_empty() { name } else { format!("{name} · {model}") };
    Ok(Target { kind: "provider", label, model: model.into(), warning: String::new(), entry: None })
}

fn local_target(entry: Value, language: Option<&str>) -> Target {
    let name = py_str(&entry["name"]);
    let mut warning = String::new();
    if let Some(lang) = language.filter(|l| !l.is_empty())
        && !catalog::speaks(&entry, lang)
    {
        warning = if catalog::has(&entry["weak_languages"], lang.split('-').next().unwrap_or("")) {
            format!("{name} is weak at '{lang}' (small model); a stronger model or provider will do better.")
        } else {
            format!("{name} does not officially support '{lang}'; results may be weak.")
        };
    }
    Target { kind: "local", label: name, model: py_str(&entry["id"]), warning, entry: Some(entry) }
}

/// The best installed local model for a task, language-aware (router.pick_local).
pub fn pick_local(cfg: &Config, task: &str, language: Option<&str>) -> Option<Target> {
    // A dict keyed by id, as Python's: a repeated id keeps its first place and its last value.
    let mut installed = Map::new();
    for e in catalog::for_task(cfg, task, true) {
        installed.insert(py_str(&e["id"]), e);
    }
    let prefs: Vec<String> = super::tables()["preference"][task].as_array().into_iter().flatten().map(py_str).collect();
    let mut ordered: Vec<Value> = prefs.iter().filter_map(|id| installed.get(id).cloned()).collect();
    let mut unlisted: Vec<Value> = installed.iter().filter(|(id, _)| !prefs.contains(id)).map(|(_, e)| e.clone()).collect();
    if task == "agent" {
        let size = |e: &Value| e["size_gb"].as_f64().filter(|size| *size > 0.0).unwrap_or(f64::INFINITY);
        unlisted.sort_by(|a, b| size(a).total_cmp(&size(b)));
    }
    ordered.extend(unlisted);
    let lang = language.unwrap_or("");
    let chosen = ordered.iter().find(|e| catalog::speaks(e, lang)).cloned().or_else(|| ordered.first().cloned())?;
    Some(local_target(chosen, language))
}

/// The target of a task, or the message saying how to set one up (router.resolve).
pub fn resolve(cfg: &Config, task: &str, language: Option<&str>) -> Result<Target, String> {
    let routes = store::get_routes(cfg);
    let empty = Map::new();
    let route = routes.get(task).and_then(Value::as_object).unwrap_or(&empty);
    let get = |k: &str| route.get(k).map(py_str).unwrap_or_default();
    match get("source").as_str() {
        "provider" => return provider_target(cfg, task, &get("provider_id"), &get("model")),
        "local" => {
            return match catalog::get(cfg, &get("local_model")).filter(|e| catalog::is_installed(cfg, e)) {
                Some(entry) => Ok(local_target(entry, language)),
                None => Err("The local model chosen for this task is not installed. Pick another in AI Models.".into()),
            };
        }
        _ => {}
    }
    if let Some(local) = pick_local(cfg, task, language) {
        return Ok(local);
    }
    let fallback = get("fallback");
    if !fallback.is_empty() {
        return provider_target(cfg, task, &fallback, &get("model"));
    }
    Err(format!("No model is set up for '{task}'. Open AI Models and download one, or add a provider."))
}

/// What would answer right now, for the UI (router.describe).
pub fn describe(cfg: &Config, task: &str, language: Option<&str>) -> Value {
    match resolve(cfg, task, language) {
        Ok(t) => {
            let mut v = json!({"ok": true});
            if let (Some(o), Some(m)) = (v.as_object_mut(), t.meta().as_object()) {
                o.extend(m.clone());
            }
            v
        }
        Err(message) => json!({"ok": false, "message": message}),
    }
}
