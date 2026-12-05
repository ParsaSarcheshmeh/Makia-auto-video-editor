//! The local AI models the studio knows, and which of them this computer has (a port of `backend/ai/catalog.py`).
//!
//! Each entry says what the model is for (`tasks`), which engine runs it (`runtime`), exactly which files to fetch and
//! their sizes, and a short honest note. Five sources, in this order:
//! * the curated list (`data/ai_catalog.json`, exported from catalog.py by `rust/scripts/export_ai_catalog.py`);
//! * the engines, chosen for this machine (`tools::entries`);
//! * any extra `.gguf` the user dropped into models/ai/llm ("custom" text models);
//! * models installed from the Hugging Face browser (`models/ai/installed_hf.json`);
//! * models other programs keep on this computer (`discover`, `models/ai/external_models.json`).
//!
//! Whatever the source, a chat model may be used for every task its abilities allow (`widen_tasks`).
//!
//! `status()` adds the live facts the UI shows: installed (every file complete on disk, or an engine's program found),
//! what is still to download, whether it fits this machine, and any running download.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::{Map, Value, json};

use super::{download, machine, tools};
use crate::config::Config;
use crate::util::{py_round, py_str, py_sum, py_truthy};

const DATA: &str = include_str!("../../data/ai_catalog.json");

/// Written into a folder this studio unpacked an engine into: only such a folder is deleted by `remove`.
pub const OWN_MARK: &str = ".unpacked-by-videostudio";

fn data() -> &'static Value {
    static D: OnceLock<Value> = OnceLock::new();
    D.get_or_init(|| serde_json::from_str(DATA).expect("ai_catalog.json is valid"))
}

pub fn models_dir(cfg: &Config) -> PathBuf {
    cfg.root.join("models").join("ai")
}

/// The curated entries plus the engines (catalog.CATALOG after `CATALOG += tools.entries()`).
pub fn curated() -> Vec<Value> {
    let home = std::env::var("HOME").unwrap_or_default();
    let mut out: Vec<Value> = data()["catalog"].as_array().cloned().unwrap_or_default();
    for e in &mut out {
        for spec in e["files"].as_array_mut().into_iter().flatten() {
            if let Some(alt) = spec["alt"].as_str().and_then(|a| a.strip_prefix("~/")) {
                spec["alt"] = json!(format!("{home}/{alt}"));
            }
        }
    }
    out.extend(tools::entries());
    out
}

/// Where a file lives: the project folder, or its `alt` place when only that exists (catalog.file_path).
pub fn file_path(cfg: &Config, spec: &Value) -> PathBuf {
    let primary = models_dir(cfg).join(spec["path"].as_str().unwrap_or(""));
    let alt = spec["alt"].as_str().unwrap_or("");
    if primary.exists() || alt.is_empty() {
        return primary;
    }
    let alt = PathBuf::from(alt);
    if alt.exists() { alt } else { primary }
}

/// Role -> path, the first file of a role winning (catalog.paths).
pub fn paths(cfg: &Config, entry: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    for spec in entry["files"].as_array().into_iter().flatten() {
        let role = spec["role"].as_str().unwrap_or("").to_owned();
        out.entry(role).or_insert_with(|| json!(file_path(cfg, spec).to_string_lossy()));
    }
    out
}

/// Is this file completely on disk (catalog._complete)? Present is not enough: a download cut off by another tool
/// leaves a file under its final name, so the size must be at least 97 % of the (rounded) catalog size; tiny helper
/// files listed as 0 GB only need to exist.
pub fn complete(cfg: &Config, spec: &Value) -> bool {
    let p = file_path(cfg, spec);
    let part = p.with_file_name(format!("{}.part", p.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()));
    if !p.exists() || part.exists() {
        return false;
    }
    let want = spec["size_gb"].as_f64().unwrap_or(0.0) * 1e9;
    want < 1e7 || std::fs::metadata(&p).is_ok_and(|m| m.len() as f64 >= want * 0.97)
}

/// fnmatch of one name against a pattern with `*` and `?`.
fn name_matches(pat: &[u8], name: &[u8]) -> bool {
    match (pat.first(), name.first()) {
        (None, None) => true,
        (Some(b'*'), _) => name_matches(&pat[1..], name) || (!name.is_empty() && name_matches(pat, &name[1..])),
        (Some(b'?'), Some(_)) => name_matches(&pat[1..], &name[1..]),
        (Some(a), Some(b)) if a == b => name_matches(&pat[1..], &name[1..]),
        _ => false,
    }
}

/// Paths under `base` matching a relative glob (pathlib's `Path.glob`: `*` within a name, `**` any number of folders,
/// hidden names included, symbolic links to folders not followed by `**`).
pub fn glob(base: &Path, pattern: &str) -> Vec<PathBuf> {
    fn walk(dir: &Path, parts: &[&str], out: &mut Vec<PathBuf>) {
        let Some((first, rest)) = parts.split_first() else {
            out.push(dir.to_path_buf());
            return;
        };
        if *first == "**" {
            walk(dir, rest, out);
            for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    walk(&e.path(), parts, out);
                }
            }
            return;
        }
        if !first.contains(['*', '?']) {
            let p = dir.join(first);
            if p.exists() || p.is_symlink() {
                walk(&p, rest, out);
            }
            return;
        }
        let mut names: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().collect();
        names.sort_by_key(|e| e.file_name());
        for e in names {
            if name_matches(first.as_bytes(), e.file_name().to_string_lossy().as_bytes()) {
                walk(&e.path(), rest, out);
            }
        }
    }
    let parts: Vec<&str> = pattern.split('/').filter(|p| !p.is_empty()).collect();
    let mut out = Vec::new();
    walk(base, &parts, &mut out);
    out.sort();
    out.dedup();
    out
}

/// Is everything of this entry here (catalog.is_installed)? Engines: their program (every `check` glob matches a
/// file); models: every file complete.
pub fn is_installed(cfg: &Config, entry: &Value) -> bool {
    let checks: Vec<&str> = match &entry["check"] {
        Value::String(s) if !s.is_empty() => vec![s.as_str()],
        Value::Array(a) if !a.is_empty() => a.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if !checks.is_empty() {
        return checks.iter().all(|g| glob(&cfg.root, g).iter().any(|p| p.is_file()));
    }
    entry["files"].as_array().into_iter().flatten().all(|s| complete(cfg, s))
}

/// Text GGUFs the user dropped into models/ai/llm that the catalog does not know (catalog.custom_models).
pub fn custom_models(cfg: &Config, curated: &[Value]) -> Vec<Value> {
    let known: std::collections::HashSet<String> = curated
        .iter()
        .flat_map(|e| e["files"].as_array().cloned().unwrap_or_default())
        .filter_map(|s| s["path"].as_str().and_then(|p| Path::new(p).file_name()).map(|n| n.to_string_lossy().into_owned()))
        .collect();
    let folder = models_dir(cfg).join("llm");
    if !folder.is_dir() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for gguf in glob(&folder, "*.gguf") {
        let name = gguf.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if known.contains(&name) || name.starts_with("mmproj") {
            continue;
        }
        let stem = gguf.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let mm = super::discover::projector_for(&gguf);
        let size = py_round(std::fs::metadata(&gguf).map(|m| m.len()).unwrap_or(0) as f64 / 1e9, 2);
        let mut files = vec![json!({"role": "model", "path": format!("llm/{name}"), "url": "", "size_gb": size, "alt": ""})];
        if let Some(mm) = mm {
            files.push(json!({"role": "mmproj", "path": format!("llm/{}", mm.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()), "url": "", "size_gb": 0.0, "alt": ""}));
        }
        out.push(json!({
            "id": format!("custom:{name}"), "name": stem, "runtime": "llama", "tasks": ["verify", "emphasis", "ideas", "effects"],
            "size_gb": size, "languages": ["*"], "recommended": false, "license": "", "family": "custom",
            "note": "Your own GGUF file from models/ai/llm.", "files": files, "llama": {"ctx": 8192, "think": false}, "custom": true,
        }));
    }
    out
}

/// What a chat model can be used for, from what it is rather than from what its installer guessed. Any chat model can
/// read and write text, so it may serve every text task (check subtitles, pick highlights, ideas, effects, translate,
/// plan the edit); one with a vision projector can also look at pictures, which Auto Edit and the vision tasks need.
/// Specialists keep their job only: a translator is not a proofreader, the video model answers in seconds of film.
const TEXT_TASKS: [&str; 8] = ["verify", "emphasis", "ideas", "effects", "translate", "plan", "thumbtext", "agent"];
const SEEING_TASKS: [&str; 2] = ["vision", "autoedit"];

fn widen_tasks(entry: &mut Value) {
    if entry["runtime"] != json!("llama") {
        return;
    }
    let declared: Vec<String> = entry["tasks"].as_array().into_iter().flatten().map(py_str).collect();
    if declared.iter().all(|t| t == "translate") || declared.iter().all(|t| t == "watch") {
        return;
    }
    let sees = entry["files"].as_array().into_iter().flatten().any(|f| f["role"] == json!("mmproj"));
    let mut tasks = declared;
    for t in TEXT_TASKS.iter().chain(if sees { SEEING_TASKS.iter() } else { [].iter() }) {
        if !tasks.iter().any(|x| x == t) {
            tasks.push((*t).to_owned());
        }
    }
    entry["tasks"] = json!(tasks);
}

/// A dense chat model of 9-14 billion parameters that is split between the card and RAM answers four questions at once: the
/// Gemma 4 12B measured here judges 24 words in 13.2 s one at a time, 9.9 s two at a time and 8.2 s four at a time, with the
/// same memory (the slots share one context pool). An entry that names its own `slots` keeps them. Same rule as
/// `tune_llama` in ai/catalog.py.
fn tune_llama(entry: &mut Value) {
    if entry["runtime"] != json!("llama") || entry["llama"].get("slots").is_some() {
        return;
    }
    let facts = &entry["abilities"];
    let params = facts["params_b"].as_f64().unwrap_or(0.0);
    if facts["moe"] != json!(true) && entry["moe"] != json!(true) && (9.0..=14.0).contains(&params) {
        entry["llama"]["slots"] = json!(4);
    }
}

/// Every entry: curated, engines, the user's own files, Hugging Face installs, models found on the computer from other
/// programs (catalog.all_entries).
pub fn all_entries(cfg: &Config) -> Vec<Value> {
    let mut all = curated();
    let custom = custom_models(cfg, &all);
    all.extend(custom);
    all.extend(super::install::entries(cfg));
    all.extend(super::discover::entries(cfg));
    all.iter_mut().for_each(widen_tasks);
    all.iter_mut().for_each(tune_llama);
    all
}

pub fn get(cfg: &Config, id: &str) -> Option<Value> {
    all_entries(cfg).into_iter().find(|e| e["id"] == json!(id))
}

/// Entries for a task, installed ones only unless asked otherwise (catalog.for_task).
pub fn for_task(cfg: &Config, task: &str, installed_only: bool) -> Vec<Value> {
    all_entries(cfg).into_iter().filter(|e| has(&e["tasks"], task) && (!installed_only || is_installed(cfg, e))).collect()
}

pub fn has(list: &Value, item: &str) -> bool {
    list.as_array().is_some_and(|a| a.iter().any(|x| x == &json!(item)))
}

/// Can this model be trusted with `language` (catalog.speaks)? Not for unlisted languages, nor ones tested as weak.
pub fn speaks(entry: &Value, language: &str) -> bool {
    let code = language.split('-').next().unwrap_or("");
    if !code.is_empty() && has(&entry["weak_languages"], code) {
        return false;
    }
    let langs = if entry["languages"].is_array() { entry["languages"].clone() } else { json!(["*"]) };
    has(&langs, "*") || language.is_empty() || language == "auto" || has(&langs, code)
}

/// Where a chat model's weights would go on this computer: from its own file header once downloaded, from its size
/// before. None for anything that is not a llama model.
pub fn placement_of(cfg: &Config, e: &Value, installed: bool, budget: super::placement::Budget) -> Option<(super::placement::Plan, bool)> {
    use super::{gguf_meta, placement};
    if e["runtime"] != json!("llama") {
        return None;
    }
    let ctx = e["llama"]["ctx"].as_u64().unwrap_or(8192);
    let files = paths(cfg, e);
    let size_of = |role: &str| {
        files.get(role).and_then(Value::as_str).and_then(|p| std::fs::metadata(p).ok()).map_or(0.0, |m| m.len() as f64 / 1_048_576.0)
    };
    let mmproj_mb = size_of("mmproj");
    if installed
        && let Some(info) = files.get("model").and_then(Value::as_str).and_then(|p| gguf_meta::cached_all(Path::new(p)))
        && info.is_chat_model()
    {
        return Some((placement::plan(&info, mmproj_mb, ctx, budget), false));
    }
    let projector_gb = e["files"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|f| f["role"] == json!("mmproj"))
        .map(|f| f["size_gb"].as_f64().unwrap_or(0.0))
        .sum::<f64>();
    let weights = (e["size_gb"].as_f64().unwrap_or(0.0) - projector_gb).max(0.1);
    Some((placement::estimate(weights, py_truthy(&e["moe"]), projector_gb * 1024.0, ctx, budget), true))
}

/// What the AI Models tab shows (catalog.status).
pub fn status(cfg: &Config) -> Value {
    let prof = machine::profile(Some(&models_dir(cfg)));
    let (engine_vram, engine_ram) = machine::engine_memory_mb();
    let budget = super::placement::Budget::from_profile(&prof).reclaiming(engine_vram, engine_ram);
    let jobs: Map<String, Value> = download::active().into_iter().map(|j| (py_str(&j["id"]), j)).collect();
    let mut items = Vec::new();
    for e in all_entries(cfg) {
        let mut installed = is_installed(cfg, &e);
        // A llama.cpp built or installed some other way does the same job: shown as there, never deleted.
        let external = e["id"] == json!("llama-engine") && !installed && super::engines::llama_server_bin(cfg).is_some();
        installed = installed || external;
        let missing_gb = if installed {
            json!(0.0)
        } else {
            let check = py_truthy(&e["check"]);
            let sizes: Vec<f64> = e["files"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|s| check || !complete(cfg, s))
                .map(|s| s["size_gb"].as_f64().unwrap_or(0.0))
                .collect();
            // Python's sum() of nothing is the integer 0, and round() keeps it one.
            if sizes.is_empty() { json!(0) } else { json!(py_round(py_sum(sizes.into_iter()), 2)) }
        };
        let runtime = py_str(&e["runtime"]);
        let mut item = Map::new();
        for k in ["id", "name", "runtime", "tasks", "size_gb", "languages", "recommended", "license", "note"] {
            item.insert(k.into(), e.get(k).cloned().unwrap_or(Value::Null));
        }
        item.insert("moe".into(), json!(py_truthy(&e["moe"])));
        item.insert("active_b".into(), e.get("active_b").cloned().unwrap_or(Value::Null));
        item.insert("custom".into(), json!(py_truthy(&e["custom"])));
        item.insert("build".into(), json!(py_truthy(&e["build"])));
        item.insert("external".into(), json!(external));
        item.insert("installed".into(), json!(installed));
        item.insert("missing_gb".into(), missing_gb);
        let plan = placement_of(cfg, &e, installed, budget);
        let fit = if runtime == "llama" || runtime == "sd" { machine::fit(e["size_gb"].as_f64().unwrap_or(0.0), &prof) } else { "gpu" };
        item.insert("fit".into(), json!(fit));
        if let Some((p, estimated)) = &plan {
            let mut v = p.to_json();
            v["estimated"] = json!(estimated);
            item.insert("placement".into(), v);
        }
        if py_truthy(&e["external"]) {
            item.insert("external_app".into(), e["external_app"].clone());
            item.insert("external".into(), json!(true));
        }
        item.insert("download".into(), jobs.get(&py_str(&e["id"])).cloned().unwrap_or(Value::Null));
        items.push(Value::Object(item));
    }
    json!({"machine": prof, "models": items})
}

/// A finished job reply for a model with nothing left to fetch.
fn done(id: &str) -> Value {
    json!({"id": id, "state": "done", "percent": 100.0, "files": [], "total_bytes": 0, "done_bytes": 0, "speed": 0, "error": ""})
}

/// Why a model cannot be installed (catalog.install's KeyError / ValueError).
pub enum InstallError {
    Unknown,
    Needs(String),
}

/// How to get the programs a build needs, in the words of this computer's package manager.
fn install_hint(missing: &[String]) -> String {
    let names = |m: &str| match m {
        "c++" => "a C++ compiler".to_owned(),
        "uv" => "uv (https://docs.astral.sh/uv)".to_owned(),
        other => other.to_owned(),
    };
    for (pm, cmd, cxx) in [
        ("apt", "sudo apt install", "build-essential"),
        ("dnf", "sudo dnf install", "gcc-c++"),
        ("pacman", "sudo pacman -S", "base-devel"),
        ("zypper", "sudo zypper install", "gcc-c++"),
    ] {
        if tools::which(pm).is_some() || (pm == "apt" && tools::which("apt-get").is_some()) {
            let wanted: Vec<String> =
                missing.iter().filter(|m| *m != "uv").map(|m| if m == "c++" { cxx.to_owned() } else { m.clone() }).collect();
            let extra = if missing.iter().any(|m| m == "uv") { " and uv (https://docs.astral.sh/uv)" } else { "" };
            let first = if wanted.is_empty() { "install".to_owned() } else { format!("install them with: {cmd} {}", wanted.join(" ")) };
            return format!("{first}{extra}, then press the button again.");
        }
    }
    format!("install {}, then press the button again.", missing.iter().map(|m| names(m)).collect::<Vec<_>>().join(", "))
}

/// Marks a downloaded engine program executable. On Windows the extension decides how it runs, so only Unix needs the
/// bit, and a failure there is not fatal for an archive that already carries the right mode.
fn make_runnable(path: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

/// Starts fetching (or building) whatever is missing for one model (catalog.install).
pub fn install(cfg: &Config, id: &str) -> Result<Value, InstallError> {
    let entry = get(cfg, id).filter(|e| !py_truthy(&e["custom"])).ok_or(InstallError::Unknown)?;
    let root = cfg.root.clone();
    if let Some(place) = entry["place_to"].as_str().filter(|s| !s.is_empty()) {
        if is_installed(cfg, &entry) {
            return Ok(done(id));
        }
        let dest = root.join(place);
        let url = py_str(&entry["files"][0]["url"]);
        let d2 = dest.clone();
        return Ok(download::start(id, vec![(url, dest)], Some(Box::new(move || make_runnable(&d2).map_err(|e| e.to_string())))));
    }
    if let Some(script) = entry["build"].as_str().filter(|s| !s.is_empty()) {
        if is_installed(cfg, &entry) {
            return Ok(done(id));
        }
        let missing = tools::missing_needs(&root, &entry);
        if !missing.is_empty() {
            return Err(InstallError::Needs(format!(
                "{} has to be built on this computer and needs {}: {}",
                py_str(&entry["name"]),
                missing.join(", "),
                install_hint(&missing)
            )));
        }
        let uv = tools::uv_bin(&root).map_or_else(|| "uv".to_owned(), |p| p.to_string_lossy().into_owned());
        let (cfg2, e2) = (cfg.clone(), entry.clone());
        return Ok(download::start_command(
            id,
            script,
            &root,
            vec![("UV".into(), uv)],
            Some(Box::new(move || {
                if is_installed(&cfg2, &e2) {
                    Ok(())
                } else {
                    Err("The build finished but its result was not found; the log above says why".into())
                }
            })),
        ));
    }
    let files = entry["files"].as_array().cloned().unwrap_or_default();
    let todo: Vec<(String, PathBuf)> = if py_truthy(&entry["check"]) && is_installed(cfg, &entry) {
        Vec::new()
    } else if py_truthy(&entry["check"]) {
        // Archives are deleted once unpacked, so they are always fetched; plain files only when missing.
        files
            .iter()
            .filter(|s| s["role"] == json!("archive") || !complete(cfg, s))
            .map(|s| (py_str(&s["url"]), models_dir(cfg).join(py_str(&s["path"]))))
            .collect()
    } else {
        files.iter().filter(|s| !complete(cfg, s)).map(|s| (py_str(&s["url"]), models_dir(cfg).join(py_str(&s["path"])))).collect()
    };
    if todo.is_empty() {
        return Ok(done(id));
    }
    let after: Option<download::After> = if py_truthy(&entry["extract_to"]) {
        let (cfg2, e2) = (cfg.clone(), entry.clone());
        Some(Box::new(move || unpack(&cfg2, &e2)))
    } else {
        None
    };
    Ok(download::start(id, todo, after))
}

/// Unpacks an engine's archives (zip, tar.gz, tar.xz) into its folder, refusing paths that leave it, moves the CUDA
/// libraries next to the program when asked, makes the programs runnable and marks the folder as ours (catalog._unpack).
/// The archives are unpacked by `bsdtar`/`tar` and `unzip` after every member name was checked.
pub fn unpack(cfg: &Config, entry: &Value) -> Result<(), String> {
    let target = cfg.root.join(py_str(&entry["extract_to"]));
    std::fs::create_dir_all(&target).map_err(|e| e.to_string())?;
    let target = target.canonicalize().map_err(|e| e.to_string())?;
    for spec in entry["files"].as_array().into_iter().flatten().filter(|s| s["role"] == json!("archive")) {
        let archive = models_dir(cfg).join(py_str(&spec["path"]));
        super::unpack::extract(&archive, &target)?;
        let _ = std::fs::remove_file(&archive);
    }
    if let Some(beside) = entry["libs_beside"].as_str().filter(|s| !s.is_empty())
        && let Some(home) = glob(&target, &format!("**/{beside}")).into_iter().next().and_then(|p| p.parent().map(Path::to_path_buf))
    {
        let folders: Vec<PathBuf> = std::fs::read_dir(&target)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && *p != home && !home.starts_with(p) && !p.starts_with(&home))
            .collect();
        for folder in folders {
            for lib in glob(&folder, "**/*") {
                if (lib.is_file() || lib.is_symlink())
                    && let Some(name) = lib.file_name()
                {
                    let _ = std::fs::rename(&lib, home.join(name));
                }
            }
            let _ = std::fs::remove_dir_all(&folder);
        }
    }
    for name in entry["binaries"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        for program in glob(&target, &format!("**/{name}")) {
            let _ = make_runnable(&program);
        }
    }
    std::fs::write(target.join(OWN_MARK), py_str(&entry["id"])).map_err(|e| e.to_string())?;
    if !is_installed(cfg, entry) {
        return Err("The engine was unpacked but its program was not found".into());
    }
    match entry["id"].as_str() {
        Some("llama-engine") => super::engines::forget_llama_bin(),
        Some("ffmpeg-static") => {}
        _ => return Ok(()),
    }
    // Python keeps its own copy of these facts: tell it to look again.
    super::engines::tell_python_engines_changed(cfg);
    Ok(())
}

/// Deletes a model's files, except ones another installed model still needs (catalog.remove). The bytes freed.
pub fn remove(cfg: &Config, id: &str) -> Result<u64, InstallError> {
    let entry = get(cfg, id).filter(|e| !py_truthy(&e["custom"])).ok_or(InstallError::Unknown)?;
    if entry["installed_from"] == json!("huggingface") {
        return super::install::remove(cfg, id).map_err(|_| InstallError::Unknown);
    }
    if let Some(place) = entry["place_to"].as_str().filter(|s| !s.is_empty()) {
        let target = cfg.root.join(place);
        let size = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
        let _ = std::fs::remove_file(&target);
        return Ok(size);
    }
    let mut freed = 0u64;
    if let Some(dir) = entry["extract_to"].as_str().filter(|s| !s.is_empty())
        && let Ok(folder) = cfg.root.join(dir).canonicalize()
        && let Ok(engines) = cfg.root.join("engines").canonicalize()
        && folder.join(OWN_MARK).is_file()
        && folder.starts_with(&engines)
        && folder != engines
    {
        freed += glob(&folder, "**/*")
            .iter()
            .filter(|p| p.is_file() && !p.is_symlink())
            .map(|p| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0))
            .sum::<u64>();
        let _ = std::fs::remove_dir_all(&folder);
    }
    let all = all_entries(cfg);
    let in_use: std::collections::HashSet<String> = all
        .iter()
        .filter(|e| e["id"] != json!(id) && is_installed(cfg, e))
        .flat_map(|e| e["files"].as_array().cloned().unwrap_or_default())
        .map(|s| py_str(&s["path"]))
        .collect();
    for spec in entry["files"].as_array().into_iter().flatten() {
        let path = py_str(&spec["path"]);
        let target = models_dir(cfg).join(&path);
        if in_use.contains(&path) || !target.exists() {
            continue;
        }
        freed += std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
        let _ = std::fs::remove_file(&target);
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globbing() {
        let dir = tempfile::Builder::new().prefix("vs-test").tempdir().unwrap();
        let p = dir.path();
        std::fs::create_dir_all(p.join("engines/llama/llama-b1/bin")).unwrap();
        std::fs::write(p.join("engines/llama/llama-b1/bin/llama-server"), b"x").unwrap();
        std::fs::create_dir_all(p.join("engines/ffmpeg/v8/bin")).unwrap();
        std::fs::write(p.join("engines/ffmpeg/v8/bin/ffmpeg"), b"x").unwrap();
        assert_eq!(glob(p, "engines/llama/**/llama-server").len(), 1);
        assert_eq!(glob(p, "engines/ffmpeg/*/bin/ffmpeg").len(), 1);
        assert!(glob(p, "engines/ffmpeg/*/ffmpeg").is_empty());
        assert!(name_matches(b"mmproj*Qwen*.gguf", b"mmproj-Qwen3-F16.gguf"));
    }
}
