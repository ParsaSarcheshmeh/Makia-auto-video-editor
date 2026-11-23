//! The AI engines as far as this server needs them: finding `llama-server`, and talking to the Python helper, which
//! starts and stops the engines (backend/ai/runtimes.py).
//!
//! * `llama_server_bin`: LLAMA_SERVER_BIN, a build in ~/llama.cpp, the one the AI Models tab downloaded, one on PATH,
//!   ~/.local/bin; the first that sees a graphics card wins (`--list-devices`), a processor-only build is the last
//!   resort. Worked out once and remembered until an engine is installed (`forget_llama_bin`).
//! * `runtime_status`: what the helper's engines are doing, for the AI overview (`GET /internal/ai/runtime`).
//! * `tell_python_engines_changed`: after unpacking llama.cpp or ffmpeg here, the helper looks for its programs again.
//!
//! Both are `/internal/...` calls over the helper's pipe, carrying the key this server gave it (see worker.rs).

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Value, json};

use crate::config::Config;
use crate::worker::Worker;

static WORKER: OnceLock<Worker> = OnceLock::new();

/// Remembers the Python helper (called once at start).
pub fn set_worker(worker: Worker) {
    let _ = WORKER.set(worker);
}

fn llama_cache() -> &'static Mutex<Option<Option<PathBuf>>> {
    static C: OnceLock<Mutex<Option<Option<PathBuf>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(None))
}

/// Does this llama-server build see a graphics card? (A processor-only build lists none.)
fn has_gpu_device(binary: &std::path::Path) -> bool {
    let out = std::process::Command::new(binary).arg("--list-devices").env_remove("LD_LIBRARY_PATH").stdin(std::process::Stdio::null()).output();
    match out {
        Ok(o) => {
            let text = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
            text.contains("CUDA") || text.contains("Vulkan") || text.contains("ROCm")
        }
        Err(_) => false,
    }
}

/// The llama-server to use (runtimes.llama_server_bin).
pub fn llama_server_bin(cfg: &Config) -> Option<PathBuf> {
    if let Some(found) = llama_cache().lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return found;
    }
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut add = |p: Option<PathBuf>| {
        if let Some(p) = p.filter(|p| p.is_file())
            && !candidates.contains(&p)
        {
            candidates.push(p);
        }
    };
    add(std::env::var_os("LLAMA_SERVER_BIN").filter(|v| !v.is_empty()).map(PathBuf::from));
    add(Some(home.join("llama.cpp/build/bin/llama-server")));
    for p in super::catalog::glob(&cfg.root.join("engines"), "llama/*/llama-server") {
        add(Some(p));
    }
    add(super::tools::which("llama-server"));
    add(Some(home.join(".local/bin/llama-server")));
    let chosen = candidates.iter().find(|c| has_gpu_device(c)).cloned().or_else(|| candidates.first().cloned());
    *llama_cache().lock().unwrap_or_else(|e| e.into_inner()) = Some(chosen.clone());
    chosen
}

/// Look for llama-server again on the next use (after the engine was downloaded).
pub fn forget_llama_bin() {
    *llama_cache().lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// One `/internal/...` call to the helper; the reply body on a 200, or None.
async fn ask_python(method: &str, path: &str) -> Option<Vec<u8>> {
    let (status, body) = WORKER.get()?.call(method, path, Duration::from_secs(20)).await?;
    (status == 200).then_some(body)
}

/// What the helper's engines are doing, and which video improvers exist: `{runtime, improve}` (both empty when the
/// helper cannot be asked).
pub async fn runtime_status() -> Value {
    let reply = ask_python("GET", "/internal/ai/runtime").await;
    reply.and_then(|b| serde_json::from_slice::<Value>(&b).ok()).unwrap_or_else(|| json!({"runtime": {}, "improve": {}}))
}

/// After an engine was unpacked here, the helper looks for llama-server and ffmpeg again (in the background: the
/// caller does not wait for it).
pub fn tell_python_engines_changed(_cfg: &Config) {
    if let Ok(rt) = tokio::runtime::Handle::try_current() {
        rt.spawn(async {
            let _ = ask_python("POST", "/internal/ai/engines-changed").await;
        });
    }
}
