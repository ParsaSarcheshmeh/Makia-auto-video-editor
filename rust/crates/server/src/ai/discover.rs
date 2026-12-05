//! Models the user already has from other programs, found without being told where.
//!
//! Two kinds of finds:
//! * **Files**: GGUF models that LM Studio, Ollama, llama.cpp, Jan, GPT4All, the Hugging Face cache or the user's own
//!   folders keep on disk. Each file's header is read (`gguf_meta`) to tell a chat model from a projector, a voice, a
//!   music or a picture model; a vision projector in the same folder whose size matches the model is attached to it.
//!   The studio's llama.cpp runs them directly, with the same memory planning as its own models (`placement`).
//! * **Servers**: programs listening on their usual local port with an OpenAI-style API (Ollama, LM Studio,
//!   llama-server, KoboldCpp, Jan ...). One click turns one into a provider.
//!
//! Finds become catalog entries (`ext:<name>-<hash>`, `external: true`) stored in `models/ai/external_models.json`.
//! The Python helper reads that file, so both halves of the studio see the same list without scanning twice. Files are
//! only ever read: nothing is copied, moved or deleted, and `custom` keeps the Delete button away from them.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use super::gguf_meta::{self, Info};
use crate::config::Config;
use crate::util::{py_round, py_str};

/// Smaller files are never a chat model worth listing (and tiny projectors are not worth opening twice).
const MIN_BYTES: u64 = 20 << 20;
/// Entries visited per folder tree, so a home folder full of other things stays quick.
const VISIT_CAP: usize = 40_000;
/// A scan older than this is repeated in the background when the list is asked for.
const STALE_SECS: u64 = 600;

fn home() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_default())
}

fn registry(cfg: &Config) -> PathBuf {
    super::catalog::models_dir(cfg).join("external_models.json")
}

/// Where one program keeps its models and how deep to look under it.
struct Place {
    app: &'static str,
    dir: PathBuf,
    depth: usize,
}

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// The folders to search, the programs' own first. `user` are folders the person added.
fn places(user: &[String]) -> Vec<Place> {
    let h = home();
    let mut out = vec![
        Place { app: "LM Studio", dir: h.join(".lmstudio/models"), depth: 5 },
        Place { app: "LM Studio", dir: h.join(".cache/lm-studio/models"), depth: 5 },
        Place { app: "llama.cpp", dir: env_dir("LLAMA_CACHE").unwrap_or_else(|| h.join(".cache/llama.cpp")), depth: 3 },
        Place {
            app: "Hugging Face cache",
            dir: env_dir("HF_HUB_CACHE")
                .or_else(|| env_dir("HF_HOME").map(|d| d.join("hub")))
                .unwrap_or_else(|| h.join(".cache/huggingface/hub")),
            depth: 6,
        },
        Place { app: "Jan", dir: h.join("jan/models"), depth: 4 },
        Place { app: "Jan", dir: h.join(".local/share/Jan/data/models"), depth: 4 },
        Place { app: "Jan", dir: h.join(".config/Jan/data/models"), depth: 4 },
        Place { app: "GPT4All", dir: h.join(".local/share/nomic.ai/GPT4All"), depth: 2 },
        Place { app: "KoboldCpp", dir: h.join("koboldcpp"), depth: 2 },
        Place { app: "text-generation-webui", dir: h.join("text-generation-webui/models"), depth: 3 },
        Place { app: "your models folder", dir: h.join("models"), depth: 4 },
        Place { app: "your models folder", dir: h.join("Models"), depth: 4 },
        Place { app: "your models folder", dir: h.join("ai-models"), depth: 4 },
        Place { app: "Downloads", dir: h.join("Downloads"), depth: 3 },
        Place { app: "your home folder", dir: h.clone(), depth: 1 },
    ];
    out.extend(user.iter().filter(|d| Path::new(d).is_absolute()).map(|d| Place {
        app: "a folder you added",
        dir: PathBuf::from(d),
        depth: 8,
    }));
    out
}

/// Folders skipped whatever their depth: they hold code and environments, not models, or are huge.
fn skipped(name: &str) -> bool {
    matches!(name, "node_modules" | "target" | "__pycache__" | "venv" | ".venv" | ".git" | "site-packages" | "proc" | "sys")
}

/// Every `.gguf` below `dir` down to `depth`, in a stable order. Symbolic links to folders are not followed (no loops);
/// links to files are (the Hugging Face cache stores its files that way).
fn gguf_files(dir: &Path, depth: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![(dir.to_path_buf(), 0usize)];
    let mut visited = 0usize;
    while let Some((d, level)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        let mut items: Vec<_> = entries.flatten().collect();
        items.sort_by_key(|e| e.file_name());
        for e in items {
            visited += 1;
            if visited > VISIT_CAP {
                return out;
            }
            let name = e.file_name().to_string_lossy().into_owned();
            let Ok(ty) = e.file_type() else { continue };
            let path = e.path();
            if ty.is_dir() {
                if level + 1 < depth && !skipped(&name) && !(name.starts_with('.') && level > 0) {
                    stack.push((path, level + 1));
                }
            } else if name.to_lowercase().ends_with(".gguf") && std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() >= MIN_BYTES)
            {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// One model found on disk.
struct Find {
    app: String,
    /// Shown name; empty means "use the file name".
    name: String,
    first: PathBuf,
    projector: Option<PathBuf>,
    info: Info,
}

fn normalized(s: &str) -> String {
    s.chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_lowercase()
}

/// How alike two file names are: the share of the shorter one's letters-and-digits words that the other contains.
fn name_overlap(a: &str, b: &str) -> f64 {
    let words = |s: &str| -> Vec<String> {
        s.to_lowercase().split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| w.len() > 1).map(str::to_owned).collect()
    };
    let (wa, wb) = (words(a), words(b));
    if wa.is_empty() || wb.is_empty() {
        return 0.0;
    }
    let hits = wa.iter().filter(|w| wb.contains(w)).count() as f64;
    hits / wa.len().min(wb.len()) as f64
}

/// The projector for a model among the projectors beside it: the one whose output size is the model's embedding size
/// (a wrong one cannot work), and among those the most similarly named, or the model-family name written in the
/// projector's own type (`minicpmv4_7` for `minicpmV4-7.gguf`). `rivals` is how many models in the folder share this
/// model's embedding size: a lone projector goes to a model only when no other model could use it as well.
fn pick_projector(model: &Path, info: &Info, beside: &[Header], rivals: usize) -> Option<PathBuf> {
    let fits: Vec<&Header> =
        beside.iter().filter(|(_, p)| p.vision && (p.projection_dim == 0 || info.embd == 0 || p.projection_dim == info.embd)).collect();
    let stem = model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let score = |(path, p): &&Header| {
        let file = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let family = normalized(&p.projector);
        let by_type = !family.is_empty() && normalized(&stem).contains(&family);
        (u8::from(by_type), (name_overlap(&stem, &file) * 100.0) as i64, -(p.file_bytes as i64))
    };
    // A projector alone beside a model whose sizes agree belongs to it; with several, only a similar name decides.
    let best = fits.iter().max_by_key(|f| score(f))?;
    (score(best).0 == 1 || score(best).1 > 0 || (fits.len() == 1 && rivals <= 1)).then(|| best.0.clone())
}

/// The projector beside a model file (same folder) that fits it, or None. For the folders the studio itself manages.
pub fn projector_for(model: &Path) -> Option<PathBuf> {
    let info = gguf_meta::cached(model)?;
    let beside: Vec<Header> = gguf_files(model.parent()?, 1)
        .into_iter()
        .filter_map(|p| gguf_meta::cached(&p).filter(Info::is_projector).map(|i| (p, i)))
        .collect();
    pick_projector(model, &info, &beside, 1)
}

/// A file and what its header says.
type Header = (PathBuf, Info);

/// Reads every `.gguf` in `files` and sorts them into chat models and projectors per folder.
fn classify(app: &str, files: &[PathBuf], seen: &mut HashSet<PathBuf>, skip_under: &[PathBuf]) -> Vec<Find> {
    let mut by_dir: std::collections::BTreeMap<PathBuf, (Vec<Header>, Vec<Header>)> = Default::default();
    for f in files {
        let Ok(real) = f.canonicalize() else { continue };
        if skip_under.iter().any(|s| real.starts_with(s)) || !seen.insert(real.clone()) {
            continue;
        }
        let Some(info) = gguf_meta::cached(&real) else { continue };
        let slot = by_dir.entry(f.parent().map(Path::to_path_buf).unwrap_or_default()).or_default();
        if info.is_projector() {
            slot.1.push((real, info));
        } else if info.is_chat_model() && !info.truncated && info.split_no <= 1 {
            slot.0.push((real, info));
        }
    }
    let mut out = Vec::new();
    for (_, (models, projectors)) in by_dir {
        for (path, info) in &models {
            let rivals = models.iter().filter(|(_, other)| other.embd == info.embd).count();
            let projector = pick_projector(path, info, &projectors, rivals);
            out.push(Find { app: app.to_owned(), name: String::new(), first: path.clone(), projector, info: info.clone() });
        }
    }
    out
}

/// Ollama keeps `manifests/<registry>/<namespace>/<model>/<tag>` (JSON naming the layers) and `blobs/sha256-<digest>`.
fn ollama_finds(skip_under: &[PathBuf], seen: &mut HashSet<PathBuf>) -> Vec<Find> {
    let h = home();
    let roots: Vec<PathBuf> = [
        env_dir("OLLAMA_MODELS"),
        Some(h.join(".ollama/models")),
        Some(PathBuf::from("/usr/share/ollama/.ollama/models")),
        Some(PathBuf::from("/var/lib/ollama/.ollama/models")),
    ]
    .into_iter()
    .flatten()
    .filter(|d| d.join("manifests").is_dir())
    .collect();
    let mut out = Vec::new();
    for root in roots {
        let mut stack = vec![root.join("manifests")];
        let mut tags: Vec<PathBuf> = Vec::new();
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                match e.file_type() {
                    Ok(t) if t.is_dir() => stack.push(e.path()),
                    Ok(t) if t.is_file() => tags.push(e.path()),
                    _ => {}
                }
            }
        }
        tags.sort();
        for tag in tags {
            let Some(manifest) = std::fs::read(&tag).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { continue };
            let blob = |kind: &str| {
                manifest["layers"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find(|l| l["mediaType"] == json!(format!("application/vnd.ollama.image.{kind}")))
                    .and_then(|l| l["digest"].as_str())
                    .map(|d| root.join("blobs").join(d.replace(':', "-")))
            };
            let Some(model) = blob("model").filter(|p| p.is_file()) else { continue };
            let Ok(real) = model.canonicalize() else { continue };
            if skip_under.iter().any(|s| real.starts_with(s)) || !seen.insert(real.clone()) {
                continue;
            }
            let Some(info) = gguf_meta::cached(&real).filter(|i| i.is_chat_model() && !i.truncated) else { continue };
            let projector = blob("projector").filter(|p| p.is_file());
            // "registry.ollama.ai/library/qwen3/8b" -> "qwen3:8b"
            let parts: Vec<String> = tag
                .strip_prefix(root.join("manifests"))
                .ok()
                .map(|r| r.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect())
                .unwrap_or_default();
            let name = match parts.as_slice() {
                [_, ns, model, tag] if ns == "library" => format!("{model}:{tag}"),
                [_, ns, model, tag] => format!("{ns}/{model}:{tag}"),
                _ => String::new(),
            };
            out.push(Find { app: "Ollama".into(), name, first: real, projector, info });
        }
    }
    out
}

/// A short stable text from a path: the same file always gets the same id, whatever else is found.
fn short_hash(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(path.to_string_lossy().as_bytes());
    digest.iter().take(3).map(|b| format!("{b:02x}")).collect()
}

fn slug(text: &str) -> String {
    let s: String = text.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    s.split('-').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("-").chars().take(48).collect()
}

fn thinking_hint(name: &str) -> bool {
    let low = name.to_lowercase();
    ["qwen3", "thinking", "reasoning", "-r1", "deepseek-r", "magistral"].iter().any(|k| low.contains(k))
}

/// The catalog entry for one find.
fn entry(find: &Find) -> Value {
    let info = &find.info;
    let file_name = find.first.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = super::gguf::stem_of(&file_name);
    // The file name says more than `general.name` does (converters leave "Global_Step_300" or a build tag there), unless
    // the file is called something every download is called ("model.gguf", "ggml-model-q4_0", a digest).
    let generic = stem.len() < 5 || stem.starts_with("ggml-model") || stem.starts_with("sha256") || stem.eq_ignore_ascii_case("model");
    let title = if !find.name.is_empty() {
        find.name.clone()
    } else if generic && !info.name.is_empty() && info.name.len() < 60 {
        info.name.clone()
    } else {
        stem.clone()
    };
    let quant = super::gguf::quant_label(&file_name);
    let name = if quant.is_empty() || title.to_lowercase().contains(&quant.to_lowercase()) { title } else { format!("{title} · {quant}") };
    let mut files = vec![];
    let mut total = 0u64;
    for part in gguf_meta::shards(&find.first) {
        let bytes = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        total += bytes;
        files.push(
            json!({"role": "model", "path": part.to_string_lossy(), "url": "", "size_gb": py_round(bytes as f64 / 1e9, 3), "alt": ""}),
        );
    }
    let mut projector_gb = 0.0;
    if let Some(p) = &find.projector {
        let bytes = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        projector_gb = bytes as f64 / 1e9;
        files.push(json!({"role": "mmproj", "path": p.to_string_lossy(), "url": "", "size_gb": py_round(projector_gb, 3), "alt": ""}));
    }
    let proj_info = find.projector.as_ref().and_then(|p| gguf_meta::cached(p));
    let ctx = if info.ctx_train == 0 { 8192 } else { info.ctx_train.min(12288) };
    let experts = f64::from(info.experts);
    let active_b = if info.is_moe() && info.experts_used > 0 {
        // Parameters touched per word: everything but the experts, plus the used share of the experts (at ~4.5 bits a weight).
        let exps: u64 = info.tensors.iter().filter(|t| t.name.contains("_exps")).map(|t| t.bytes).sum();
        let rest = total.saturating_sub(exps);
        Some(py_round((rest as f64 + exps as f64 * f64::from(info.experts_used) / experts.max(1.0)) * 8.0 / 4.5 / 1e9, 1))
    } else {
        None
    };
    let mut e = json!({
        "id": format!("ext:{}-{}", slug(&stem), short_hash(&find.first)), "name": name, "runtime": "llama", "tasks": ["verify", "emphasis", "ideas", "effects"],
        "size_gb": py_round((total as f64 / 1e9) + projector_gb, 2), "languages": ["*"], "recommended": false, "license": "", "family": info.arch,
        "note": format!("Found in {}: {}", find.app, find.first.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()),
        "files": files, "llama": {"ctx": ctx, "think": if thinking_hint(&format!("{stem} {}", info.arch)) { json!("request") } else { json!(false) }},
        "custom": true, "external": true, "external_app": find.app,
        "moe": info.is_moe(),
        "abilities": {
            "vision": find.projector.is_some() && proj_info.as_ref().is_none_or(|p| p.vision), "audio": proj_info.as_ref().is_some_and(|p| p.audio),
            "moe": info.is_moe(), "experts": info.experts, "experts_per_token": info.experts_used, "context": info.ctx_train, "arch": info.arch,
        },
    });
    if let Some(a) = active_b {
        e["active_b"] = json!(a);
    }
    e
}

/// Scans the disk for models; returns the entries, best-known programs first.
pub fn scan_files(cfg: &Config, user_folders: &[String]) -> Vec<Value> {
    let own: Vec<PathBuf> = [cfg.root.join("models"), cfg.root.join("engines")].iter().filter_map(|p| p.canonicalize().ok()).collect();
    let mut seen = HashSet::new();
    let mut finds = ollama_finds(&own, &mut seen);
    for place in places(user_folders) {
        if !place.dir.is_dir() {
            continue;
        }
        let files = gguf_files(&place.dir, place.depth);
        finds.extend(classify(place.app, &files, &mut seen, &own));
    }
    let mut entries: Vec<Value> = finds.iter().map(entry).collect();
    let mut ids = HashSet::new();
    entries.retain(|e| ids.insert(py_str(&e["id"])));
    entries
}

// ── the registry file ──────────────────────────────────────────────────────────────────────────────────────────

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn load_file(cfg: &Config) -> Value {
    std::fs::read(registry(cfg))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({"scanned_at": 0, "models": []}))
}

/// The models found by the last scan whose files are still there. The file is parsed again only when it changes.
pub fn entries(cfg: &Config) -> Vec<Value> {
    use std::sync::{Mutex, OnceLock};
    type Last = Option<(SystemTime, Vec<Value>)>;
    static LAST: OnceLock<Mutex<Last>> = OnceLock::new();
    let stamp = std::fs::metadata(registry(cfg)).and_then(|m| m.modified()).ok();
    let cache = LAST.get_or_init(Default::default);
    let cached = cache.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|(at, _)| Some(*at) == stamp).map(|(_, v)| v.clone());
    let models = cached.unwrap_or_else(|| {
        let fresh = load_file(cfg)["models"].as_array().cloned().unwrap_or_default();
        if let Some(at) = stamp {
            *cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, fresh.clone()));
        }
        fresh
    });
    models.into_iter().filter(|e| e["files"].as_array().into_iter().flatten().all(|f| Path::new(&py_str(&f["path"])).is_file())).collect()
}

pub fn scanned_at(cfg: &Config) -> u64 {
    load_file(cfg)["scanned_at"].as_u64().unwrap_or(0)
}

pub fn is_stale(cfg: &Config) -> bool {
    now().saturating_sub(scanned_at(cfg)) > STALE_SECS
}

/// Scans and saves the result; returns the entries. One scan at a time: the one at start and a press of "Search again" would
/// otherwise write the same temporary file together.
pub fn rescan(cfg: &Config) -> std::io::Result<Vec<Value>> {
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _turn = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let folders: Vec<String> =
        super::store::get_prefs(cfg).get("model_folders").and_then(Value::as_array).into_iter().flatten().map(py_str).collect();
    let models = scan_files(cfg, &folders);
    let path = registry(cfg);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, crate::util::pretty_ascii(&json!({"scanned_at": now(), "models": models})))?;
    std::fs::rename(&tmp, &path)?;
    Ok(models)
}

// ── servers ────────────────────────────────────────────────────────────────────────────────────────────────────

/// Programs that serve an OpenAI-style API on a well-known local port. The studio's own port is not among them.
const SERVERS: &[(&str, u16)] = &[
    ("Ollama", 11434),
    ("LM Studio", 1234),
    ("llama.cpp server", 8080),
    ("KoboldCpp", 5001),
    ("Jan", 1337),
    ("GPT4All", 4891),
    ("text-generation-webui", 5000),
];

/// The model names a server lists at `/v1/models`, or None when nothing (or something else) answers.
async fn probe_server(client: &reqwest::Client, port: u16) -> Option<Vec<String>> {
    let resp = client.get(format!("http://127.0.0.1:{port}/v1/models")).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body: Value = resp.json().await.ok()?;
    let data = body["data"].as_array()?;
    Some(data.iter().filter_map(|m| m["id"].as_str().map(str::to_owned)).take(200).collect())
}

/// Which of the usual servers answer right now, with the providers already saved for them marked.
pub async fn servers(cfg: &Config) -> Vec<Value> {
    let Ok(client) = reqwest::Client::builder().timeout(Duration::from_millis(900)).no_proxy().build() else { return Vec::new() };
    let probes = SERVERS.iter().map(|(app, port)| {
        let client = client.clone();
        async move { probe_server(&client, *port).await.map(|models| (*app, *port, models)) }
    });
    let found: Vec<(&str, u16, Vec<String>)> = futures_join(probes).await;
    let providers = super::store::list_providers(cfg);
    found
        .into_iter()
        .map(|(app, port, models)| {
            let base = format!("http://127.0.0.1:{port}/v1");
            let saved = providers.iter().find(|p| py_str(&p["base_url"]).trim_end_matches('/') == base);
            json!({"app": app, "port": port, "base_url": base, "models": models, "added": saved.is_some(), "provider_id": saved.map(|p| p["id"].clone()).unwrap_or(json!(""))})
        })
        .collect()
}

/// Awaits every future of an iterator at once and returns the results that are Some, in the order given.
async fn futures_join<T, F: std::future::Future<Output = Option<T>> + Send + 'static>(items: impl Iterator<Item = F>) -> Vec<T>
where
    T: Send + 'static,
{
    let handles: Vec<_> = items.map(tokio::spawn).collect();
    let mut out = Vec::new();
    for h in handles {
        if let Ok(Some(v)) = h.await {
            out.push(v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::gguf_meta::tests::{build, s, u32v};
    use super::*;

    fn write(dir: &Path, name: &str, keys: &[(&str, u32, Vec<u8>)]) -> PathBuf {
        let path = dir.join(name);
        // Padded past MIN_BYTES with weights the header does not describe: only the header matters here.
        let mut bytes = build(keys, &[("blk.0.attn_q.weight", 64)]);
        bytes.resize(MIN_BYTES as usize + 64, 0);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn chat(arch: &str, embd: u32) -> Vec<(&'static str, u32, Vec<u8>)> {
        let k = |s: &str| -> &'static str { Box::leak(format!("{arch}.{s}").into_boxed_str()) };
        vec![("general.architecture", 8, s(arch)), (k("block_count"), 4, u32v(2)), (k("embedding_length"), 4, u32v(embd))]
    }

    fn projector(dim: u32, ty: &str) -> Vec<(&'static str, u32, Vec<u8>)> {
        vec![
            ("general.architecture", 8, s("clip")),
            ("clip.has_vision_encoder", 7, vec![1]),
            ("clip.vision.projection_dim", 4, u32v(dim)),
            ("clip.projector_type", 8, s(ty)),
        ]
    }

    #[test]
    fn finds_chat_models_and_pairs_the_projector_that_fits() {
        let dir = tempfile::tempdir().unwrap();
        let d = dir.path();
        let model = write(d, "mymodel-Q4_K_M.gguf", &chat("qwen3", 2048));
        write(d, "mmproj-wrong-F16.gguf", &projector(4096, "mlp"));
        let right = write(d, "mmproj-mymodel-F16.gguf", &projector(2048, "mlp"));
        write(d, "voice.gguf", &[("general.architecture", 8, s("omnivoice-lm")), ("omnivoice-lm.block_count", 4, u32v(2))]);
        std::fs::write(d.join("notes.txt"), b"x").unwrap();
        let files = gguf_files(d, 2);
        assert_eq!(files.len(), 4);
        let finds = classify("test", &files, &mut HashSet::new(), &[]);
        assert_eq!(finds.len(), 1, "only the chat model is a find");
        assert_eq!(finds[0].first, model.canonicalize().unwrap());
        assert_eq!(finds[0].projector.as_deref(), Some(right.canonicalize().unwrap().as_path()));
        let e = entry(&finds[0]);
        assert!(e["id"].as_str().unwrap().starts_with("ext:mymodel-q4-k-m-"));
        assert_eq!((e["custom"].clone(), e["external"].clone(), e["abilities"]["vision"].clone()), (json!(true), json!(true), json!(true)));
        assert_eq!(e["files"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn a_lone_projector_of_another_size_is_not_attached() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "plain-Q8_0.gguf", &chat("llama", 3072));
        write(dir.path(), "mmproj-other-F16.gguf", &projector(1024, "mlp"));
        let finds = classify("test", &gguf_files(dir.path(), 1), &mut HashSet::new(), &[]);
        assert_eq!(finds.len(), 1);
        assert!(finds[0].projector.is_none());
    }

    #[test]
    fn the_projector_type_names_its_family() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "minicpmV4-7.gguf", &chat("qwen35moe", 2048));
        write(dir.path(), "something-else.gguf", &chat("llama", 2048));
        write(dir.path(), "mmproj-model-f16-4x.gguf", &projector(2048, "minicpmv4_7"));
        let finds = classify("test", &gguf_files(dir.path(), 1), &mut HashSet::new(), &[]);
        let with: Vec<_> =
            finds.iter().filter(|f| f.projector.is_some()).map(|f| f.first.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(with, ["minicpmV4-7.gguf"]);
    }

    #[cfg(unix)]
    #[test]
    fn the_studios_own_folder_and_duplicates_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        let own = dir.path().join("own");
        std::fs::create_dir_all(&own).unwrap();
        let a = write(&own, "a-Q4_K_M.gguf", &chat("llama", 1024));
        let b = write(dir.path(), "b-Q4_K_M.gguf", &chat("llama", 1024));
        std::os::unix::fs::symlink(&b, dir.path().join("link-Q4_K_M.gguf")).unwrap();
        let own_real = own.canonicalize().unwrap();
        let files = vec![a, b.clone(), dir.path().join("link-Q4_K_M.gguf")];
        let finds = classify("t", &files, &mut HashSet::new(), &[own_real]);
        assert_eq!(finds.len(), 1, "own folder skipped, the link is the same file as b");
    }

    #[test]
    fn name_overlap_counts_shared_words() {
        assert!(name_overlap("Qwen3-VL-8B-Instruct-Q4_K_M", "mmproj-Qwen3VL-8B-Instruct-F16") >= 0.4);
        assert_eq!(name_overlap("alpha", "beta"), 0.0);
    }
}
