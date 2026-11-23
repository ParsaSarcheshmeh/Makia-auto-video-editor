//! Models installed from the Hugging Face browser (a port of `backend/ai/install.py`).
//!
//! Each install is recorded in `models/ai/installed_hf.json` as a catalog entry (`id` "hf:<author>/<name>", its files
//! under models/ai/<author>--<name>/<quant>/), so it survives a restart; the catalog reads them back through
//! `entries()`, each with its running download (or null once finished, which the browser's progress bar relies on).
//!
//! `build` turns a picked repository and quantization into an entry: the browser sends only the repository name and the
//! label it was shown ("UD-Q4_K_XL"), which expands to every shard of that level plus what the section cannot do
//! without (a vision projector, an image model's VAE). `upgrades` lists installed models whose family has moved on.

use serde_json::{Value, json};

use super::download;
use crate::config::Config;
use crate::util::py_str;

fn registry(cfg: &Config) -> std::path::PathBuf {
    super::catalog::models_dir(cfg).join("installed_hf.json")
}

/// 'unsloth/Qwen3.5-4B-GGUF' -> 'unsloth--Qwen3.5-4B-GGUF' (one folder each).
pub fn slug(repo: &str) -> String {
    repo.replace('/', "--").chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '-' }).collect()
}

pub fn load(cfg: &Config) -> Vec<Value> {
    std::fs::read(registry(cfg)).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v.as_array().cloned()).unwrap_or_default()
}

fn save(cfg: &Config, entries: &[Value]) -> std::io::Result<()> {
    let path = registry(cfg);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, crate::util::pretty_ascii(&Value::Array(entries.to_vec())))?;
    std::fs::rename(&tmp, &path)
}

/// Older installs of a chat or vision model can plan too (install._with_plan).
fn with_plan(tasks: &Value) -> Value {
    let list: Vec<String> = tasks.as_array().into_iter().flatten().map(py_str).collect();
    let can = list.iter().any(|t| t == "verify" || t == "vision" || t == "ideas");
    if list.iter().any(|t| t == "plan") || !can {
        return tasks.clone();
    }
    let mut out = tasks.as_array().cloned().unwrap_or_default();
    out.push(json!("plan"));
    Value::Array(out)
}

/// Every installed Hugging Face model as a catalog entry, with its download (install.entries).
pub fn entries(cfg: &Config) -> Vec<Value> {
    load(cfg)
        .into_iter()
        .filter_map(|mut e| {
            let obj = e.as_object_mut()?;
            let tasks = with_plan(obj.get("tasks").unwrap_or(&json!([])));
            obj.insert("tasks".into(), tasks);
            let id = obj.get("id").map(py_str).unwrap_or_default();
            obj.insert("download".into(), download::get(&id).unwrap_or(Value::Null));
            Some(e)
        })
        .collect()
}

/// The model asked to be removed is not installed.
#[derive(Debug)]
pub struct NotInstalled;

/// Forgets an installed model and deletes its files (install.remove). Err when it is not installed.
pub fn remove(cfg: &Config, repo_or_id: &str) -> Result<u64, NotInstalled> {
    let id = if repo_or_id.starts_with("hf:") { repo_or_id.to_owned() } else { format!("hf:{repo_or_id}") };
    let all = load(cfg);
    let Some(gone) = all.iter().find(|e| e["id"] == json!(id)).cloned() else { return Err(NotInstalled) };
    let kept: Vec<Value> = all.into_iter().filter(|e| e["id"] != json!(id)).collect();
    save(cfg, &kept).map_err(|_| NotInstalled)?;
    let mut freed = 0;
    let models = super::catalog::models_dir(cfg);
    for spec in gone["files"].as_array().into_iter().flatten() {
        let p = models.join(py_str(&spec["path"]));
        if p.exists() {
            freed += std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            let _ = std::fs::remove_file(&p);
        }
        let _ = std::fs::remove_file(p.with_file_name(format!("{}.part", p.file_name().map(|n| n.to_string_lossy()).unwrap_or_default())));
    }
    let folder = models.join("hf").join(slug(&gone.get("source").map(py_str).unwrap_or_default()));
    if folder.is_dir() && std::fs::read_dir(&folder).is_ok_and(|mut d| d.next().is_none()) {
        let _ = std::fs::remove_dir(&folder);
    }
    Ok(freed)
}

// ── installing a picked repository ─────────────────────────────────────────────────────────────────────────────

const CTX_CAP: i64 = 32768;
const DEFAULT_CTX: i64 = 8192;

/// A repository that cannot be installed; the text says why.
pub struct InstallError(pub String);

/// The model's own context window from its config.json, capped (install._ctx_for).
async fn ctx_for(repo: &str) -> i64 {
    let url = format!("{}/{repo}/raw/main/config.json", super::hf::HF);
    let Ok(resp) = super::hf::client().get(&url).send().await else { return DEFAULT_CTX };
    if resp.status().as_u16() != 200 {
        return DEFAULT_CTX;
    }
    let Ok(cfg) = resp.json::<Value>().await else { return DEFAULT_CTX };
    let positive = |v: &Value| v.as_i64().filter(|i| *i > 0 && !v.is_boolean());
    for key in ["max_position_embeddings", "n_positions", "seq_length", "sliding_window"] {
        if let Some(v) = positive(&cfg[key]) {
            return v.min(CTX_CAP);
        }
    }
    for sub in ["text_config", "llm_config"] {
        if let Some(v) = positive(&cfg[sub]["max_position_embeddings"]) {
            return v.min(CTX_CAP);
        }
    }
    DEFAULT_CTX
}

/// Reasoning models answer better with thinking on (install._thinking_model).
fn thinking_model(repo: &str) -> bool {
    let hay = format!("{repo} ").to_lowercase();
    ["reasoning", "thinking", "-r1", "deepseek-r", "magistral", "qwen3"].iter().any(|k| hay.contains(k))
}

/// The VAE of image families whose GGUF repository does not carry one (the official Comfy-Org copies).
fn fallback_vae(repo: &str) -> Option<Value> {
    let fam = super::hf::family_of(repo)?;
    let (src, name, size) = match fam["key"].as_str()? {
        "zimage" => ("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", 0.34),
        "flux2" => ("Comfy-Org/flux2-dev", "split_files/vae/flux2-vae.safetensors", 0.34),
        "qwenimage" => ("Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors", 0.68),
        _ => return None,
    };
    Some(json!({
        "role": "vae", "path": format!("_shared/{}", name.rsplit('/').next().unwrap_or(name)),
        "url": format!("{}/{src}/resolve/main/{name}", super::hf::HF), "size_gb": size, "alt": "", "_required": true, "_source": name,
    }))
}

/// The quantization the user picked, by label, or by the name of one of its files (install._find_choice).
fn find_choice(choices: &[Value], wanted: &str) -> Option<Value> {
    if wanted.is_empty() {
        return choices.first().cloned();
    }
    let files_of = |c: &Value| c["files"].as_array().cloned().unwrap_or_default();
    choices
        .iter()
        .find(|c| c["label"] == json!(wanted))
        .or_else(|| choices.iter().find(|c| files_of(c).iter().any(|f| f["name"] == json!(wanted) || py_str(&f["name"]).ends_with(&format!("/{wanted}")))))
        .or_else(|| choices.iter().find(|c| py_str(&c["label"]).to_lowercase() == wanted.to_lowercase()))
        .cloned()
}

/// A repository plus the user's choice as a catalog entry, every file the section needs included (install.build).
pub async fn build(cfg: &Config, repo: &str, choice: &str, section: &str, context: i64, thinking: Option<bool>, disk_free_gb: f64) -> Result<Value, InstallError> {
    let info = super::hf::model_info(repo, disk_free_gb, 0.0).await;
    if info["ok"] != json!(true) {
        return Err(InstallError(info.get("error").filter(|e| crate::util::py_truthy(e)).map_or_else(|| format!("Could not read {repo} from Hugging Face."), py_str)));
    }
    if !info["files"].as_array().is_some_and(|f| !f.is_empty()) {
        return Err(InstallError("This repository has no files listed on Hugging Face.".into()));
    }
    let sec = if section.is_empty() { py_str(&info["section"]) } else { section.to_owned() };
    if !matches!(sec.as_str(), "chat" | "translate" | "vision" | "image" | "speech") {
        let why = ["needs", "reason"].iter().find_map(|k| info.get(*k).filter(|v| crate::util::py_truthy(v)).map(py_str));
        return Err(InstallError(why.unwrap_or_else(|| "The studio has no engine that can run this model.".into())));
    }
    let choices = info["choices"].as_array().cloned().unwrap_or_default();
    let Some(picked) = find_choice(&choices, choice) else {
        if !choices.is_empty() {
            let labels: Vec<String> = choices.iter().take(6).map(|c| py_str(&c["label"])).collect();
            return Err(InstallError(format!("Pick one of the quantizations this repository offers: {}.", labels.join(", "))));
        }
        return Err(InstallError("This repository has no usable weight file in a format the studio can load.".into()));
    };
    let slug = slug(repo);
    let runtime = match sec.as_str() {
        "image" => "sd",
        "speech" => "whisper",
        _ => "llama",
    };
    let folder = format!("{slug}/{}", py_str(&picked["label"]));
    let tail = |f: &Value| py_str(&f["name"]).rsplit('/').next().unwrap_or("").to_owned();
    let spec = |f: &Value, role: &str| {
        json!({
            "role": role, "path": format!("{folder}/{}", tail(f)), "url": format!("{}/{repo}/resolve/main/{}", super::hf::HF, py_str(&f["name"])),
            "size_gb": crate::util::py_round(f["size"].as_i64().unwrap_or(0) as f64 / 1e9, 3), "alt": "",
        })
    };
    let with_path = |mut v: Value, path: String| {
        v["path"] = json!(path);
        v
    };
    let parts = picked["files"].as_array().cloned().unwrap_or_default();
    let required = info["required"].as_array().cloned().unwrap_or_default();
    let mut specs: Vec<Value> = Vec::new();
    match runtime {
        "llama" => {
            let first = super::gguf::first_shard(&parts);
            specs.push(spec(&first, "model"));
            specs.extend(parts.iter().filter(|f| **f != first).map(|f| spec(f, "model")));
            for f in &required {
                if f["role"] == json!("mmproj") {
                    specs.push(with_path(spec(f, "mmproj"), format!("{slug}/{}", tail(f))));
                } else {
                    specs.push(spec(f, &py_str(&f["role"])));
                }
            }
            if sec == "vision" && !specs.iter().any(|s| s["role"] == json!("mmproj")) {
                return Err(InstallError("This repository has no vision projector (mmproj), so it cannot read images.".into()));
            }
        }
        "whisper" => {
            for f in &required {
                specs.push(with_path(spec(f, &py_str(&f["role"])), format!("{slug}/{}", py_str(&f["name"]))));
            }
            if !specs.iter().any(|s| s["role"] == json!("model")) {
                return Err(InstallError("A faster-whisper model needs a model.bin file; this repository has none.".into()));
            }
        }
        _ => {
            let first = super::gguf::first_shard(&parts);
            specs.push(spec(&first, "diffusion"));
            specs.extend(parts.iter().filter(|f| **f != first).map(|f| spec(f, "diffusion")));
            let vaes: Vec<&Value> = required.iter().filter(|f| f["role"] == json!("vae")).collect();
            if !vaes.is_empty() {
                for v in vaes {
                    specs.push(with_path(spec(v, "vae"), format!("{slug}/{}", tail(v))));
                }
            } else {
                let Some(fb) = fallback_vae(repo) else {
                    return Err(InstallError("This repository has no VAE and no known VAE is mapped for this model family, so the picture cannot be decoded. Install a repository that ships its VAE.".into()));
                };
                specs.push(fb);
                if let Some(encoder) = super::catalog::get(cfg, "qwen3-4b-instruct") {
                    for s in encoder["files"].as_array().into_iter().flatten() {
                        let mut s = s.clone();
                        s["role"] = json!("llm");
                        specs.push(s);
                    }
                }
            }
        }
    }
    if specs.is_empty() {
        return Err(InstallError("Nothing to download: this repository has no file the studio can use.".into()));
    }
    let mut tasks: Vec<String> = super::hf::section_tasks(&sec).iter().map(|t| t.to_string()).collect();
    let abilities = info.get("abilities").filter(|a| crate::util::py_truthy(a)).cloned().unwrap_or(json!({}));
    if runtime == "llama" && specs.iter().any(|s| s["role"] == json!("mmproj")) {
        tasks.extend(super::hf::section_tasks("vision").iter().map(|t| t.to_string()));
        tasks.sort();
        tasks.dedup();
    }
    let size = crate::util::py_round(crate::util::py_sum(specs.iter().map(|s| s["size_gb"].as_f64().unwrap_or(0.0))), 2);
    let note: String = ["summary", "reason"].iter().find_map(|k| info.get(*k).filter(|v| crate::util::py_truthy(v)).map(py_str)).unwrap_or_default().chars().take(300).collect();
    let languages = info.get("languages").filter(|v| crate::util::py_truthy(v)).cloned().unwrap_or(json!(["*"]));
    let mut entry = json!({
        "id": format!("hf:{repo}"), "name": repo.rsplit('/').next().unwrap_or(repo), "runtime": runtime, "tasks": tasks, "section": sec,
        "size_gb": size, "languages": languages, "recommended": false, "license": info.get("license").cloned().unwrap_or(json!("")),
        "family": info.get("family").cloned().unwrap_or(json!("")), "note": note, "files": specs, "source": repo,
        "installed_from": "huggingface", "quant": picked["label"], "hf_section": sec,
    });
    if let Some(ab) = abilities.as_object().filter(|a| !a.is_empty()) {
        let kept: serde_json::Map<String, Value> = ab.iter().filter(|(k, _)| *k != "list").map(|(k, v)| (k.clone(), v.clone())).collect();
        entry["abilities"] = Value::Object(kept);
        entry["moe"] = json!(ab.get("moe").is_some_and(crate::util::py_truthy));
        if let Some(a) = ab.get("active_b").filter(|v| crate::util::py_truthy(v)) {
            entry["active_b"] = a.clone();
        }
    }
    if runtime == "llama" {
        let ctx = if context != 0 { context } else { ctx_for(repo).await };
        entry["llama"] = json!({"ctx": ctx, "think": thinking.unwrap_or_else(|| thinking_model(repo))});
    }
    Ok(entry)
}

/// The entry as the browser sees it: file paths, roles and sizes only (install._public).
fn public(entry: &Value) -> Value {
    let mut out: serde_json::Map<String, Value> = entry.as_object().map(|o| o.iter().filter(|(k, _)| *k != "files").map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
    let files: Vec<Value> = entry["files"].as_array().into_iter().flatten().map(|s| json!({"path": s["path"], "role": s["role"], "size_gb": s["size_gb"]})).collect();
    out.insert("files".into(), json!(files));
    Value::Object(out)
}

/// Checks, records and starts downloading a repository (install.add).
pub async fn add(cfg: &Config, repo: &str, choice: &str, section: &str, context: i64, thinking: Option<bool>, disk_free_gb: f64) -> Result<Value, InstallError> {
    let entry = build(cfg, repo, choice, section, context, thinking, disk_free_gb).await?;
    let mut kept: Vec<Value> = load(cfg).into_iter().filter(|e| e["id"] != entry["id"]).collect();
    kept.push(entry.clone());
    save(cfg, &kept).map_err(|e| InstallError(e.to_string()))?;
    let models = super::catalog::models_dir(cfg);
    let files: Vec<(String, std::path::PathBuf)> = entry["files"].as_array().into_iter().flatten().map(|s| (py_str(&s["url"]), models.join(py_str(&s["path"])))).collect();
    let job = download::start(&py_str(&entry["id"]), files, None);
    Ok(json!({"entry": public(&entry), "download": job}))
}

// ── upgrades ───────────────────────────────────────────────────────────────────────────────────────────────────

/// A concrete GGUF repository for the newer generation (install._suggest): the official build of the same model one
/// generation on first, else the best search hit of the newer line (same size, then any, then another size).
async fn suggest(entry: &Value, status: &Value) -> Value {
    let family = py_str(&status["family"]);
    if family.is_empty() {
        return json!({});
    }
    let src = entry.get("source").filter(|s| crate::util::py_truthy(s)).or_else(|| entry.get("id")).map(py_str).unwrap_or_default();
    let newer: Vec<String> = status["newer"].as_array().into_iter().flatten().map(py_str).collect();
    for generation in newer.iter().rev() {
        if let Some(mut found) = super::hf::upgrade_repo(&src, generation).await {
            if found.get("source").is_none() {
                found["source"] = json!("official");
            }
            return found;
        }
    }
    let fam = if src.is_empty() { None } else { super::hf::family_of(&src) };
    let mut size = fam.as_ref().map(|f| py_str(&f["size"])).unwrap_or_default();
    if !size.is_empty() && size == py_str(&status["generation"]) {
        size.clear();
    }
    let targets: Vec<String> = if newer.is_empty() { vec![py_str(&status["latest"])] } else { newer.iter().rev().cloned().collect() };
    let mut jobs: Vec<(String, String)> = Vec::new();
    for g in &targets {
        jobs.push((g.clone(), size.clone()));
        if !size.is_empty() {
            jobs.push((g.clone(), String::new()));
        }
    }
    jobs.truncate(6);
    // Four searches at a time, as Python's pool: the hub refuses bursts, and a refused search looks like no result.
    let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(4));
    let mut set = tokio::task::JoinSet::new();
    for (generation, want) in jobs {
        let (family, size, gate) = (family.clone(), size.clone(), gate.clone());
        set.spawn(async move {
            let _turn = gate.acquire_owned().await;
            let query = [family.as_str(), generation.as_str(), want.as_str(), "GGUF"].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join(" ");
            let mut hits = Vec::new();
            for m in super::hf::search_api(&query, 15, "", "downloads").await {
                let r = super::hf::row(&m);
                let id = py_str(&r["id"]);
                if r["gguf"] != json!(true) || r["section"] == json!("other") || super::hf::is_finetune(&id) {
                    continue;
                }
                let Some(other) = super::hf::family_of(&id) else { continue };
                if other["generation"] != json!(generation) {
                    continue;
                }
                let (exact, tier, how) = if !want.is_empty() {
                    let exact = py_str(&other["size"]) == size;
                    (exact, if exact { 0 } else { 2 }, if exact { "same" } else { "different" })
                } else {
                    (false, 1, "any")
                };
                hits.push((tier, generation.clone(), super::hf::publish_rank(&id), json!({
                    "repo": id, "downloads": r["downloads"], "generation": generation, "size": other.get("size").cloned().unwrap_or(json!("")),
                    "size_match": how, "same_size": exact, "source": "search",
                })));
            }
            hits
        });
    }
    let mut found: Vec<(i32, usize, i32, Value)> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    while let Some(Ok(hits)) = set.join_next().await {
        for (tier, generation, rank, v) in hits {
            let id = py_str(&v["repo"]);
            if seen.contains(&id) {
                continue;
            }
            seen.push(id);
            let idx = targets.iter().position(|t| *t == generation).unwrap_or(0);
            found.push((tier, idx, rank, v));
        }
    }
    found.sort_by(|a, b| (a.0, a.1, a.2).cmp(&(b.0, b.1, b.2)).then(b.3["downloads"].as_i64().unwrap_or(0).cmp(&a.3["downloads"].as_i64().unwrap_or(0))));
    found.into_iter().next().map_or(json!({}), |f| f.3)
}

/// Installed models whose family has moved on, each with a suggested repository (install.upgrades).
pub async fn upgrades(cfg: &Config) -> Vec<Value> {
    super::hf::refresh_ladders(None).await;
    let installed = entries(cfg);
    let ids: Vec<Value> = installed.iter().map(|e| e["id"].clone()).collect();
    let mut all = installed.clone();
    all.extend(super::catalog::curated().into_iter().filter(|e| !ids.contains(&e["id"])));
    let mut pending: Vec<(Value, Value, Value)> = Vec::new();
    for entry in all {
        let src = super::hf::curated_repo(&entry);
        let status = super::hf::version_status(&src, false).await;
        if status["known"] != json!(true) || status["is_latest"] == json!(true) {
            continue;
        }
        let section = entry.get("section").filter(|s| crate::util::py_truthy(s)).cloned().unwrap_or_else(|| entry["tasks"].as_array().and_then(|t| t.first()).cloned().unwrap_or(json!("")));
        let row = json!({
            "id": entry["id"], "name": entry["name"], "section": section, "have": status.get("generation").cloned().unwrap_or(json!("")),
            "latest": status.get("latest").cloned().unwrap_or(json!("")), "family": status.get("family").cloned().unwrap_or(json!("")),
            "note": status.get("note").cloned().unwrap_or(json!("")), "newer": status.get("newer").cloned().unwrap_or(json!([])),
        });
        pending.push((row, status, entry));
    }
    // Six models at a time (Python's pool), each with its own four searches.
    let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(6));
    let mut set = tokio::task::JoinSet::new();
    for (i, (_, status, entry)) in pending.iter().enumerate() {
        let (status, entry, gate) = (status.clone(), entry.clone(), gate.clone());
        set.spawn(async move {
            let _turn = gate.acquire_owned().await;
            (i, suggest(&entry, &status).await)
        });
    }
    let mut rows: Vec<Value> = pending.into_iter().map(|(r, _, _)| r).collect();
    while let Some(Ok((i, s))) = set.join_next().await {
        rows[i]["suggestion"] = s;
    }
    rows.sort_by_key(|r| (py_str(&r["family"]), py_str(&r["have"])));
    rows
}
