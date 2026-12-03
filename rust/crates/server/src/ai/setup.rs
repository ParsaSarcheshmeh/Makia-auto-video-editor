//! What a new computer still needs, and getting all of it with one press (a port of `backend/ai/setup.py`, the "Set
//! up the studio" card).
//!
//! `plan(language)` looks at this computer (graphics card, video memory, the system's ffmpeg) and the language of the
//! user's videos and returns `essentials` (what subtitles, Auto Edit and sound cleaning cannot work without) and
//! `extras` (everything else worth having), each item with whether it is there, what is left to download and any
//! running download. `install(ids)` fetches the chosen ones one after another in the background (several big
//! downloads at once only share the same connection); a failure is recorded and the queue goes on.

use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Map, Value, json};

use super::{catalog, download, machine, tools};
use crate::config::Config;
use crate::util::{py_round, py_str, py_sum, py_truthy};

#[derive(Default)]
struct Queue {
    ids: Vec<String>,
    failed: Map<String, Value>,
    working: bool,
}

fn queue() -> &'static Mutex<Queue> {
    static Q: OnceLock<Mutex<Queue>> = OnceLock::new();
    Q.get_or_init(Default::default)
}

/// Does the ffmpeg in use draw subtitles (libass) and encode H.264 (x264)? Asked once.
fn system_ffmpeg_ok(cfg: &Config) -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let bin = crate::tools::binary(&cfg.root, "ffmpeg");
        if !bin.is_absolute() && tools::which("ffmpeg").is_none() {
            return false;
        }
        let run = |arg: &str| std::process::Command::new(&bin).args(["-hide_banner", arg]).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        run("-filters").contains(" subtitles ") && run("-encoders").contains("libx264")
    })
}

fn installed_entry(cfg: &Config, id: &str) -> bool {
    catalog::get(cfg, id).is_some_and(|e| catalog::is_installed(cfg, &e))
}

/// The Auto Edit model for this card: the one already installed, else NVFP4 E4B on Blackwell, E4B with 6 GB of video
/// memory or more, E2B below that.
fn brain_model(cfg: &Config) -> String {
    for id in ["gemma-4-e4b-qat-nvfp4", "gemma-4-e4b-qat", "gemma-4-e2b-qat"] {
        if installed_entry(cfg, id) {
            return id.into();
        }
    }
    let vram = machine::profile(None).get("vram_total_mb").and_then(Value::as_i64).unwrap_or(0);
    if machine::blackwell() && vram >= 7500 {
        "gemma-4-e4b-qat-nvfp4".into()
    } else if vram >= 6000 {
        "gemma-4-e4b-qat".into()
    } else {
        "gemma-4-e2b-qat".into()
    }
}

fn picture_model(cfg: &Config) -> String {
    for id in ["qwen-image-2.1-turbo", "z-image-turbo"] {
        if installed_entry(cfg, id) {
            return id.into();
        }
    }
    if machine::profile(None).get("vram_total_mb").and_then(Value::as_i64).unwrap_or(0) >= 7500 { "qwen-image-2.1-turbo".into() } else { "z-image-turbo".into() }
}

fn ids(cfg: &Config, language: &str) -> (Vec<String>, Vec<String>) {
    let gpu = machine::profile(None).get("vram_total_mb").and_then(Value::as_i64).unwrap_or(0) > 0;
    let mut essentials: Vec<String> = if system_ffmpeg_ok(cfg) { vec![] } else { vec!["ffmpeg-static".into()] };
    essentials.extend(["llama-engine".to_owned(), brain_model(cfg), (if gpu { "whisper-large-v3-turbo" } else { "whisper-small" }).to_owned()]);
    if language.split('-').next() == Some("fa") {
        essentials.push("shenava-koochik".into());
    }
    essentials.push("deepfilternet3".into());
    let mut extras = vec!["sd-engine".to_owned(), picture_model(cfg)];
    extras.extend(["subject-models", "voice-models", "realesrgan-ncnn", "rife-ncnn", "timelens2-2b", "speaker-engine", "filler-detector", "music-engine",
                   if machine::profile(None).get("vram_total_mb").and_then(Value::as_i64).unwrap_or(0) >= 7500 { "acestep-turbo" } else { "acestep-turbo-lite" }]
        .into_iter().map(str::to_owned));
    (essentials, extras)
}

fn is_there(cfg: &Config, entry: &Value) -> bool {
    match entry["id"].as_str() {
        Some("llama-engine") if super::engines::llama_server_bin(cfg).is_some() => true,
        Some("ffmpeg-static") if system_ffmpeg_ok(cfg) => true,
        _ => catalog::is_installed(cfg, entry),
    }
}

fn item(cfg: &Config, id: &str, jobs: &Map<String, Value>, q: &Queue) -> Option<Value> {
    let entry = catalog::get(cfg, id)?;
    let installed = is_there(cfg, &entry);
    let missing = if installed {
        json!(0.0)
    } else {
        let sum = py_sum(entry["files"].as_array().into_iter().flatten().filter(|s| s["role"] == json!("archive") || !catalog::complete(cfg, s)).map(|s| s["size_gb"].as_f64().unwrap_or(0.0)));
        // `round(sum(...) or entry["size_gb"], 3)`: nothing measurable left falls back to the whole size, and a whole
        // number stays one (Python's round keeps an int an int).
        match &entry["size_gb"] {
            Value::Number(n) if sum == 0.0 && n.is_i64() => entry["size_gb"].clone(),
            size => json!(py_round(if sum != 0.0 { sum } else { size.as_f64().unwrap_or(0.0) }, 3)),
        }
    };
    let why = super::tables()["setup_why"].get(id).cloned().unwrap_or_else(|| json!(py_str(&entry["note"]).chars().take(140).collect::<String>()));
    Some(json!({
        "id": id, "name": entry["name"], "why": why, "installed": installed, "missing_gb": missing,
        "build": py_truthy(&entry["build"]), "needs": if py_truthy(&entry["build"]) { tools::missing_needs(&cfg.root, &entry) } else { vec![] },
        "license": entry.get("license").cloned().unwrap_or(json!("")), "download": jobs.get(id).cloned().unwrap_or(Value::Null),
        "queued": q.ids.iter().any(|x| x == id), "failed": q.failed.get(id).cloned().unwrap_or(json!("")),
    }))
}

/// The setup card's contents (setup.plan).
pub fn plan(cfg: &Config, language: &str) -> Value {
    let jobs: Map<String, Value> = download::active().into_iter().map(|j| (py_str(&j["id"]), j)).collect();
    let (essentials, extras) = ids(cfg, language);
    let q = queue().lock().unwrap_or_else(|e| e.into_inner());
    let list = |v: &[String]| -> Vec<Value> { v.iter().filter_map(|id| item(cfg, id, &jobs, &q)).collect() };
    let (ess, ext) = (list(&essentials), list(&extras));
    let prof = machine::profile(None);
    let models = catalog::models_dir(cfg);
    let _ = std::fs::create_dir_all(&models);
    let ready = ess.iter().all(|i| i["installed"] == json!(true));
    let busy = !q.ids.is_empty() || jobs.values().any(|j| matches!(j["state"].as_str(), Some("queued" | "running" | "installing")));
    json!({
        "essentials": ess,
        "extras": ext,
        "machine": {
            "gpu": prof.get("gpu_name").cloned().unwrap_or(json!("")),
            "vram_gb": py_round(prof.get("vram_total_mb").and_then(Value::as_f64).unwrap_or(0.0) / 1024.0, 1),
            "disk_free_gb": machine::disk_free_gb(&models),
            "system_ffmpeg": system_ffmpeg_ok(cfg),
        },
        "ready": ready,
        "busy": busy,
    })
}

/// Waits for the download or build of `id` to end: "" when it worked, else the error.
async fn wait(id: &str) -> String {
    loop {
        match download::get(id) {
            None => return String::new(),
            Some(j) if j["state"] == json!("done") => return String::new(),
            Some(j) if matches!(j["state"].as_str(), Some("error" | "cancelled")) => {
                return j["error"].as_str().filter(|e| !e.is_empty()).map_or_else(|| py_str(&j["state"]), str::to_owned);
            }
            _ => tokio::time::sleep(Duration::from_secs(1)).await,
        }
    }
}

async fn work(cfg: Config) {
    loop {
        let id = {
            let mut q = queue().lock().unwrap_or_else(|e| e.into_inner());
            match q.ids.first() {
                Some(id) => id.clone(),
                None => {
                    q.working = false;
                    return;
                }
            }
        };
        let error = match catalog::get(&cfg, &id) {
            Some(entry) if !is_there(&cfg, &entry) => match catalog::install(&cfg, &id) {
                Ok(_) => wait(&id).await,
                Err(catalog::InstallError::Needs(text)) => text,
                Err(catalog::InstallError::Unknown) => "Unknown model".into(),
            },
            _ => String::new(),
        };
        let mut q = queue().lock().unwrap_or_else(|e| e.into_inner());
        if error.is_empty() {
            q.failed.remove(&id);
        } else {
            q.failed.insert(id.clone(), json!(error.chars().take(400).collect::<String>()));
        }
        if q.ids.first() == Some(&id) {
            q.ids.remove(0);
        }
    }
}

/// Adds catalog ids to the queue, in that order, and starts working through it (setup.install).
pub fn install(cfg: &Config, wanted: &[String]) -> Value {
    let known: std::collections::HashSet<String> = catalog::all_entries(cfg).iter().map(|e| py_str(&e["id"])).collect();
    let mut q = queue().lock().unwrap_or_else(|e| e.into_inner());
    for id in wanted {
        if known.contains(id) && !q.ids.contains(id) {
            q.ids.push(id.clone());
            q.failed.remove(id);
        }
    }
    if !q.ids.is_empty() && !q.working {
        q.working = true;
        tokio::spawn(work(cfg.clone()));
    }
    json!({"queue": q.ids})
}

/// Empties the queue and stops what is downloading or building now.
pub fn stop() {
    let current = std::mem::take(&mut queue().lock().unwrap_or_else(|e| e.into_inner()).ids);
    for id in current {
        download::cancel(&id);
    }
}
