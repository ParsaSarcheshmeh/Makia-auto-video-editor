//! Opt-in mobile control plane: fixed curated local model, scoped capabilities and validated edit proposals.
use std::time::Duration;

use axum::Json;
use axum::http::StatusCode;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Semaphore;

use crate::ai::{catalog, download};
use crate::remote_model::Install;
use crate::config::Config;
use crate::worker::Worker;

pub(crate) type Failure = (StatusCode, Json<Value>);
pub(crate) fn fail(code: StatusCode, detail: &'static str) -> Failure {
    (code, Json(json!({"detail": detail})))
}

const MODEL_ID: &str = "gemma-4-e2b-qat";
const MODEL_LABEL: &str = "Gemma 4 E2B QAT";
const NOT_READY: &str = "A ready local assistant model is required";
const MAX_DURATION_SECONDS: f64 = 7200.0;

pub(crate) struct Control {
    cfg: Config,
    worker: Worker,
    allow_install: bool,
    chat_slot: Semaphore,
    install: Install,
}

impl Control {
    pub(crate) fn new(cfg: Config, worker: Worker, allow_install: bool) -> Self {
        Self { cfg, worker, allow_install, chat_slot: Semaphore::new(1), install: Default::default() }
    }

    pub(crate) fn capabilities(&self) -> Vec<&'static str> {
        let mut caps = vec!["assistant", "model_catalog", "compression_presets"];
        if self.allow_install { caps.push("model_install"); }
        caps
    }

    fn model() -> Option<Value> {
        let entry = catalog::curated().into_iter().find(|e| e["id"] == MODEL_ID)?;
        // The public mobile install path is for data only. A curated entry becoming an engine/build
        // must not silently promote the phone token to command execution.
        if ["build", "place_to", "extract_to", "check"].iter().any(|k| crate::util::py_truthy(&entry[*k])) { return None; }
        let files = entry["files"].as_array()?;
        if files.is_empty() || files.iter().any(|f| {
            let role = f["role"].as_str().unwrap_or_default();
            let url = f["url"].as_str().unwrap_or_default();
            let path = f["path"].as_str().unwrap_or_default();
            !matches!(role, "model" | "mmproj") || !url.starts_with("https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF/resolve/")
                || !path.starts_with("llm/") || path.split('/').count() != 2 || !path.ends_with(".gguf")
                || path.contains('\\') || path.contains("..")
        }) { return None; }
        Some(entry)
    }

    fn catalog_installed(&self) -> bool {
        Self::model().is_some_and(|entry| catalog::is_installed(&self.cfg, &entry))
    }

    pub(crate) async fn readiness(&self) -> (bool, &'static str) {
        let (detail, verified) = self.install.verified(&self.cfg.root);
        if !verified { return (false, detail); }
        let reply = self.worker.call_json("/internal/mobile/assistant-ready", &json!({"model_id": MODEL_ID}), Duration::from_secs(4)).await;
        if matches!(reply, Some((200, body)) if serde_json::from_slice::<Value>(&body).is_ok_and(|v| v["ready"] == json!(true))) {
            (true, "Local assistant is ready.")
        } else {
            (false, "Verified model is installed, but the local llama.cpp engine or studio helper is not ready.")
        }
    }

    pub(crate) async fn require_ready(&self) -> Result<(), Failure> {
        if self.readiness().await.0 { Ok(()) }
        else { Err(fail(StatusCode::SERVICE_UNAVAILABLE, NOT_READY)) }
    }

    fn status(&self) -> (&'static str, &'static str) {
        let (local, _, _) = self.install.snapshot();
        if local == "downloading" { return ("downloading", "The studio host is downloading and verifying the pinned model."); }
        if local == "error" { return ("error", "The pinned download could not be completed; check the host or install through desktop."); }
        if self.catalog_installed() {
            let (detail, verified) = self.install.verified(&self.cfg.root);
            return (if verified { "ready" } else if detail.starts_with("Verifying") { "downloading" } else { "error" }, detail);
        }
        match download::get(MODEL_ID).as_ref().and_then(|v| v["state"].as_str()) {
            Some("queued" | "running" | "installing") => ("downloading", "The studio host is downloading the model."),
            Some("error" | "cancelled" | "done") => ("error", "The download did not finish; check the desktop AI Models tab."),
            _ => ("missing", "Install the model on the studio host."),
        }
    }

    pub(crate) fn models(&self) -> Value {
        let (status, detail) = self.status();
        let mut model = json!({"id":MODEL_ID,"label":MODEL_LABEL,"status":status,"detail":detail});
        if status == "downloading" {
            let (local, done, total) = self.install.snapshot();
            if local == "downloading" {
                model["done_bytes"] = json!(done);
                model["total_bytes"] = json!(total);
            } else if let Some(job) = download::get(MODEL_ID) {
                if let (Some(done), Some(total)) = (job["done_bytes"].as_u64(), job["total_bytes"].as_u64()) {
                    model["done_bytes"] = json!(done.min(total));
                    model["total_bytes"] = json!(total);
                }
            }
        }
        json!({"models":[model]})
    }

    pub(crate) async fn install(&self, id: &str) -> Result<Value, Failure> {
        if !self.allow_install || id != MODEL_ID {
            return Err(fail(StatusCode::NOT_FOUND, "Mobile model installation is not available for this model"));
        }
        if Self::model().is_none() { return Err(fail(StatusCode::SERVICE_UNAVAILABLE, "Model catalog is unavailable")); }
        if self.catalog_installed() {
            let (detail, verified) = self.install.verified(&self.cfg.root);
            if verified { return Ok(json!({"id":MODEL_ID,"status":"ready"})); }
            if detail.starts_with("Verifying") { return Ok(json!({"id":MODEL_ID,"status":"downloading"})); }
            return Err(fail(StatusCode::CONFLICT, "Existing model files do not match the pinned revision; manage them on the desktop host"));
        }
        if download::get(MODEL_ID).is_some_and(|v| matches!(v["state"].as_str(), Some("queued" | "running" | "installing"))) {
            return Ok(json!({"id":MODEL_ID,"status":"downloading"}));
        }
        self.install.start(&self.cfg.root, MODEL_ID)
    }

    pub(crate) async fn chat(&self, req: ChatRequest) -> Result<Value, Failure> {
        if !req.valid() {
            return Err(fail(StatusCode::UNPROCESSABLE_ENTITY, "Invalid message or clip edit state"));
        }
        let _slot = self.chat_slot.try_acquire().map_err(|_| fail(StatusCode::TOO_MANY_REQUESTS, "The mobile assistant is answering another message"))?;
        self.require_ready().await?;
        let body = json!({"model_id":MODEL_ID, "message":req.message.trim(), "duration_seconds":req.duration_seconds,
            "trim_start":req.edit.trim_start, "trim_end":req.edit.trim_end, "speed":req.edit.speed,
            "rotate":req.edit.rotate, "mute":req.edit.mute});
        match self.worker.call_json("/internal/mobile/assistant-chat", &body, Duration::from_secs(160)).await {
            Some((200, bytes)) => {
                let value = serde_json::from_slice::<Value>(&bytes).unwrap_or_default();
                checked_reply(value, req.duration_seconds).ok_or_else(|| fail(StatusCode::BAD_GATEWAY, "The mobile assistant did not return a usable answer"))
            }
            Some((429, _)) => Err(fail(StatusCode::TOO_MANY_REQUESTS, "The mobile assistant is answering another message")),
            Some((503, _)) => Err(fail(StatusCode::SERVICE_UNAVAILABLE, NOT_READY)),
            _ => Err(fail(StatusCode::BAD_GATEWAY, "The local assistant could not answer; check the studio runtime")),
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct ChatRequest {
    message: String,
    duration_seconds: f64,
    #[serde(flatten)]
    edit: EditState,
}

#[derive(Deserialize)]
struct EditState {
    trim_start: f64,
    trim_end: f64,
    speed: f64,
    rotate: u16,
    mute: bool,
}

impl EditState {
    fn valid(&self, duration: f64) -> bool {
        if !matches!(self.speed, 0.5 | 1.0 | 1.5 | 2.0) || !matches!(self.rotate, 0 | 90 | 180 | 270) { return false; }
        if duration == 0.0 { return self.trim_start == 0.0 && self.trim_end == 0.0; }
        self.trim_start.is_finite() && self.trim_end.is_finite() && self.trim_start >= 0.0
            && self.trim_end <= duration && self.trim_end - self.trim_start >= 0.05 - 1e-9
    }
}

impl ChatRequest {
    fn valid(&self) -> bool {
        let count = self.message.trim().chars().count();
        (1..=1000).contains(&count) && (0.0..=MAX_DURATION_SECONDS).contains(&self.duration_seconds)
            && self.edit.valid(self.duration_seconds)
    }
}

fn checked_reply(value: Value, duration: f64) -> Option<Value> {
    let reply = value["reply"].as_str()?.trim();
    if reply.is_empty() || reply.chars().count() > 1500 { return None; }
    let action = &value["action"];
    let proposal = if duration > 0.0 && action["type"] == "edit" {
        serde_json::from_value::<EditState>(action.clone()).ok().filter(|e| e.valid(duration)).map(|e| {
            json!({"type":"edit", "trim_start":e.trim_start, "trim_end":e.trim_end, "speed":e.speed, "rotate":e.rotate, "mute":e.mute})
        })
    } else { None };
    Some(json!({"reply":reply, "action":proposal}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_vetted_data_model_is_installable() {
        let m = Control::model().expect("fixed curated data entry");
        assert_eq!(m["id"], MODEL_ID);
        assert_eq!(m["files"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn proposed_commands_are_reduced_to_reviewable_edit_fields() {
        let edit = json!({"type":"edit","trim_start":0.5,"trim_end":2.0,"speed":1.5,"rotate":90,"mute":true,"path":"/ignore","export":true});
        let response = json!({"reply":"Review this change","action": edit});
        let output = checked_reply(response.clone(), 3.0).unwrap();
        assert_eq!(output["action"]["speed"], 1.5);
        assert!(output["action"].get("path").is_none());
        assert!(output["action"].get("export").is_none());
        assert!(checked_reply(response.clone(), 0.0).unwrap()["action"].is_null());
        assert!(checked_reply(response, 1.0).unwrap()["action"].is_null());
    }

    #[test]
    fn duration_and_edit_preset_are_checked() {
        let shape = |duration: f64, end: f64, speed: f64| json!({
            "message":"hello","duration_seconds":duration,"trim_start":0,"trim_end":end,"speed":speed,"rotate":0,"mute":false
        });
        assert!(serde_json::from_value::<ChatRequest>(shape(0.0, 0.0, 1.0)).unwrap().valid());
        for invalid in [shape(1.0, 1.0, 1.2), shape(1.0, 1.1, 1.0), shape(0.0, 0.5, 1.0), shape(7201.0, 1.0, 1.0)] {
            assert!(!serde_json::from_value::<ChatRequest>(invalid).unwrap().valid());
        }
    }
}
