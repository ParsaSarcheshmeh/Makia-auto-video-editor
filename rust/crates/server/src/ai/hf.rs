//! Browsing Hugging Face: search, classification, version checks and benchmarks (a port of `backend/ai/hf.py`).
//!
//! The curated catalog covers the models the studio knows well; this is the other half. It searches the whole hub,
//! says what each model is for (`classify`), whether a newer generation of the same family exists (`family_of`,
//! `version_status`, the release ladders), what a model can really do (`abilities`, read from its own config.json),
//! which quantizations it offers and which fits this machine (`model_info`), and what its card's benchmark tables say
//! (`benchmarks`). Everything is read-only and cached for 15 minutes: model cards are big and the hub is slow.
//!
//! The regular expressions are Python's, run with `fancy_regex` for the look-arounds; the comments in hf.py explain
//! why each one is shaped as it is (a "2512" that is a date, a "5Hz" that is a rate, a "1.8B" that is a size).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use fancy_regex::Regex;
use serde_json::{Map, Value, json};

use super::gguf;
use crate::util::{py_float, py_round, py_str, py_truthy};

pub const HF: &str = "https://huggingface.co";
const API: &str = "https://huggingface.co/api";
const CACHE_TTL: Duration = Duration::from_secs(900);

fn re(pat: &str) -> Regex {
    Regex::new(pat).expect("a valid pattern")
}

/// Compiled patterns, by their source text (each is compiled once).
fn pattern(pat: &str) -> Regex {
    static CACHE: OnceLock<Mutex<HashMap<String, Regex>>> = OnceLock::new();
    let mut m = CACHE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    m.entry(pat.to_owned()).or_insert_with(|| re(pat)).clone()
}

/// Python's `re.search(pat, text, re.I)`: the spans of every group of the first match (group 0 is the match).
fn search_ci(pat: &str, text: &str) -> Option<Vec<Option<(usize, usize)>>> {
    let r = pattern(&format!("(?i){pat}"));
    let c = r.captures(text).ok().flatten()?;
    Some((0..c.len()).map(|i| c.get(i).map(|m| (m.start(), m.end()))).collect())
}

/// The text of group `i` of a `search_ci` result.
fn group<'a>(text: &'a str, spans: &[Option<(usize, usize)>], i: usize) -> Option<&'a str> {
    spans.get(i).copied().flatten().map(|(a, b)| &text[a..b])
}

fn found(pat: &str, text: &str) -> bool {
    pattern(pat).is_match(text).unwrap_or(false)
}

// ── the shared client and cache ─────────────────────────────────────────────────────────────────────────────────

pub fn client() -> &'static reqwest::Client {
    static C: OnceLock<reqwest::Client> = OnceLock::new();
    C.get_or_init(|| reqwest::Client::builder().connect_timeout(Duration::from_secs(20)).read_timeout(Duration::from_secs(60)).build().expect("a client"))
}

fn cache() -> &'static Mutex<HashMap<String, (Instant, Value)>> {
    static C: OnceLock<Mutex<HashMap<String, (Instant, Value)>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

fn cached_get(key: &str) -> Option<Value> {
    let c = cache().lock().unwrap_or_else(|e| e.into_inner());
    c.get(key).filter(|(at, _)| at.elapsed() < CACHE_TTL).map(|(_, v)| v.clone())
}

fn cached_put(key: &str, at: Instant, v: &Value) {
    cache().lock().unwrap_or_else(|e| e.into_inner()).insert(key.to_owned(), (at, v.clone()));
}

/// `_cached(key, fetch)`: the remembered value, else fetch it and remember it.
macro_rules! cached {
    ($key:expr, $fetch:expr) => {{
        let key: String = $key;
        match cached_get(&key) {
            Some(v) => v,
            None => {
                let at = Instant::now();
                let v: Value = $fetch;
                cached_put(&key, at, &v);
                v
            }
        }
    }};
}

/// GET with query parameters; (status, final address after redirects, body).
async fn get(url: &str, params: &[(&str, String)]) -> Result<(u16, String, String), String> {
    let address = if params.is_empty() { reqwest::Url::parse(url) } else { reqwest::Url::parse_with_params(url, params.iter().map(|(k, v)| (*k, v.as_str()))) };
    let address = address.map_err(|_| "InvalidURL".to_owned())?;
    let resp = client().get(address).send().await.map_err(kind_of)?;
    let (status, final_url) = (resp.status().as_u16(), resp.url().to_string());
    let body = resp.text().await.map_err(kind_of)?;
    Ok((status, final_url, body))
}

/// The httpx exception class name Python reported for a failure like this one.
fn kind_of(e: reqwest::Error) -> String {
    if e.is_timeout() {
        if e.is_connect() { "ConnectTimeout".into() } else { "ReadTimeout".into() }
    } else if e.is_connect() {
        "ConnectError".into()
    } else if e.is_decode() || e.is_body() {
        "RemoteProtocolError".into()
    } else {
        "HTTPError".into()
    }
}

async fn get_json(url: &str, params: &[(&str, String)]) -> Option<(u16, Value)> {
    let (status, _, body) = get(url, params).await.ok()?;
    Some((status, serde_json::from_str(&body).unwrap_or(Value::Null)))
}

// ── sections: what a model is FOR ───────────────────────────────────────────────────────────────────────────────

pub fn section_tasks(section: &str) -> Vec<&'static str> {
    match section {
        "chat" => vec!["verify", "emphasis", "ideas", "effects", "plan"],
        "translate" => vec!["translate"],
        "vision" => vec!["vision", "ideas", "effects", "plan"],
        "image" => vec!["image"],
        "music" => vec!["music"],
        "speech" => vec!["transcribe"],
        _ => vec![],
    }
}

fn pipeline_of(tags: &[String], pipeline_tag: &str) -> String {
    tags.iter().find_map(|t| t.strip_prefix("pipeline:").map(str::to_owned)).unwrap_or_else(|| pipeline_tag.to_owned())
}

/// Which studio section a model belongs to, and why (hf.classify). `files` is None for search results (the hub sends
/// no file list there), and then the name and tags are the evidence.
pub fn classify(repo: &str, tags: &[String], pipeline_tag: &str, files: Option<&[String]>, base_model: &str) -> Value {
    let name = repo.to_lowercase();
    let tail = name.rsplit('/').next().unwrap_or("").to_owned();
    let tags_l: Vec<String> = tags.iter().map(|t| t.to_lowercase()).collect();
    let pipe = pipeline_of(&tags_l, pipeline_tag).to_lowercase();
    let names: Vec<String> = files.unwrap_or(&[]).iter().map(|f| f.to_lowercase()).collect();
    let hay = [tail.clone(), base_model.to_lowercase(), pipe.clone(), tags_l.join(" ")].join(" ");
    let has = |frags: &[&str]| frags.iter().any(|f| names.iter().any(|n| n.contains(f)));
    let has_files = files.is_some_and(|f| !f.is_empty());
    let is_gguf = if has_files { has(&[".gguf"]) } else { tags_l.iter().any(|t| t == "gguf") || tail.ends_with("-gguf") };
    let is_moe = is_moe(&tail);
    let out = |section: &str, reason: &str, runtime: &str, needs: &str| {
        json!({"section": section, "reason": reason, "runtime": runtime, "needs": needs, "tasks": section_tasks(section), "moe": is_moe})
    };
    let any = |keys: &[&str]| keys.iter().any(|k| hay.contains(k));
    let p = pipe.as_str();
    // speech to text
    if hay.contains("whisper") || hay.contains("faster-whisper") || p == "automatic-speech-recognition" {
        if p == "automatic-speech-recognition" && has_files && !has(&["model.bin"]) {
            return out("speech", "Speech-to-text model, but not in the CTranslate2 layout the studio loads.", "", "Use a whisper-*-ct2 repository, or convert this one to CTranslate2.");
        }
        if hay.contains("ct2") || hay.contains("faster-whisper") || !has_files {
            return out("speech", "Speech-to-text model.", "whisper", "");
        }
        return out("speech", "Speech-to-text model.", "whisper", "The studio loads CTranslate2 whisper folders; this one may need converting.");
    }
    // music
    if hay.contains("ace-step") || hay.contains("acestep") {
        return out("music", "ACE-Step music model.", "acestep", "");
    }
    if any(&["stable-audio", "musicgen", "audioldm", "diffusion-transformer-audio"]) {
        return out("other", "A music model, but the studio only runs ACE-Step.", "", "Pick an ACE-Step repository, or add a music provider in AI Models.");
    }
    // translation
    if any(&["hy-mt", "hymt", "translategemma", "hunyuan-mt", "tower-plus", "nllb", "opus-mt", "madlad"]) {
        if is_gguf || !has_files || matches!(p, "text-generation" | "text2text-generation" | "translation" | "") {
            return out("translate", "Translation model.", "llama", "");
        }
        return out("translate", "Translation model, but this repository has no GGUF build.", "", "Look for a -GGUF repository of the same model.");
    }
    // images
    if any(&["qwen-image", "flux", "z-image", "stable-diffusion", "sdxl", "sd3", "sd-turbo", "kolors", "hunyuanimage"]) {
        if is_gguf {
            return out("image", "Image model in GGUF form.", "sd", "");
        }
        if matches!(p, "text-to-image" | "image-to-image" | "") || hay.contains("diffusion") {
            return out("other", "An image model, but this repository has no GGUF build.", "", "stable-diffusion.cpp reads GGUF; look for a -GGUF repository of the same model.");
        }
        return out("other", "Not a kind of model the studio can run.", "", "");
    }
    // vision: only by name, or a projector in the repository (the image-text-to-text tag alone is not enough)
    let vision_by_name = found(r"[-_.]vl[-_.]?|\bvl\b|vision|llava|moondream|pixtral|internvl|minicpm-v", &tail);
    if is_gguf {
        if vision_by_name {
            return out("vision", "Reads images and video frames.", "llama", "");
        }
        if has(&["mmproj"]) {
            let mut tasks: Vec<&str> = section_tasks("chat").into_iter().chain(section_tasks("vision")).collect();
            tasks.sort_unstable();
            tasks.dedup();
            return json!({"section": "chat", "reason": "Text model that can also read images.", "runtime": "llama", "needs": "", "moe": is_moe, "tasks": tasks});
        }
        return out("chat", "Text model in GGUF form.", "llama", "");
    }
    if vision_by_name || matches!(p, "visual-question-answering" | "video-text-to-text" | "image-text-to-text") {
        return out("other", "A vision model, but this repository has no GGUF build.", "", "Look for a -GGUF repository of the same model.");
    }
    if matches!(p, "text-generation" | "text2text-generation" | "fill-mask" | "conversational") {
        return out("other", "A text model, but this repository has no GGUF build.", "", "llama.cpp reads GGUF; look for a -GGUF repository of the same model.");
    }
    if matches!(p, "feature-extraction" | "sentence-similarity") {
        return out("other", "An embedding model; the studio has no use for one yet.", "", "");
    }
    if matches!(p, "text-to-speech" | "text-to-audio") {
        return out("other", "A speech-synthesis model; the studio has no engine for it yet.", "", "");
    }
    out("other", "Not a kind of model the studio can run.", "", "")
}

// ── families and versions ───────────────────────────────────────────────────────────────────────────────────────

pub struct Family {
    pub key: &'static str,
    pattern: String,
    pub generations: Vec<&'static str>,
    pub note: &'static str,
    pub sizes: Vec<&'static str>,
    version_re: String,
    size_re: String,
    publisher: &'static str,
}

const NOT_SIZE: &str = r"(?!\d*[._-]?[bm])";
const VER_STRICT: &str = r"(\d+(?:\.\d+)?)(?![a-z0-9])";
const VER_SHORT: &str = r"(\d(?:\.\d)?)(?![0-9])";
const SIZE: &str = r"(?<![A-Za-z0-9.])(e?)(\d+(?:[._]\d+)?)([BMbm])(?![A-Za-z0-9])";
const ACTIVE: &str = r"(?i)(?:^|[-_.])a(\d+(?:\.\d+)?)b(?![a-z0-9])";

fn ver() -> String {
    format!(r"(\d+(?:\.\d+)?){NOT_SIZE}")
}

pub fn families() -> &'static Vec<Family> {
    static F: OnceLock<Vec<Family>> = OnceLock::new();
    F.get_or_init(|| {
        let f = |key, pattern: &str, generations: &[&'static str], note, sizes: &[&'static str], version_re: String, size_re: &str, publisher| Family {
            key,
            pattern: pattern.to_owned(),
            generations: generations.to_vec(),
            note,
            sizes: sizes.to_vec(),
            version_re,
            size_re: size_re.to_owned(),
            publisher,
        };
        vec![
            f("qwen", r"\bqwen(?![-_.]?image)", &["2.5", "3", "3.5", "3.6", "3.8"], "Qwen is on its fourth generation: 3.5, then 3.6, then 3.8. There is no open 3.7.",
              &["0.8b", "2b", "4b", "9b", "27b", "35b-a3b", "122b-a10b", "397b-a17b"], format!(r"(?<![a-z0-9])qwen[._]?{}", ver()), SIZE, "Qwen"),
            f("lfm", r"\blfm[._-]?\d", &["2", "2.5", "3"], "Liquid AI LFM3 is the current LFM (LFM2.5 is the one before it).", &["230m", "350m", "700m", "1.2b", "1.7b", "2b", "2.6b", "8b-a1b"],
              format!(r"\blfm[._-]?{}", ver()), SIZE, ""),
            f("gemma", r"\bgemma[._-]?\d", &["1", "2", "3", "4"], "Gemma 4 is the current Gemma line, and every size in it reads images.",
              &["270m", "1b", "2b", "e2b", "e4b", "4b", "12b", "26b", "31b"], format!(r"(?<![a-z0-9])gemma[._-]?{}", ver()), SIZE, ""),
            f("hymt", r"\bhy[._-]?mt\d?", &["1", "2"], "Hy-MT2 is Tencent's current translation model.", &["0.6b", "1.8b", "7b", "30b-a3b"],
              format!(r"\bhy[._-]?mt{}", ver()), SIZE, ""),
            f("whisper", r"\bwhisper", &[], "OpenAI Whisper: the sizes are the generations, newest last.", &[], r"\bwhisper".into(), "", ""),
            f("acestep", r"\bace[._-]?step", &["1.5"], "ACE-Step 1.5 is the newest ACE-Step.", &[], format!(r"\bace[._-]?step[._-]?{VER_STRICT}"), "", ""),
            f("qwenimage", r"\bqwen[._-]?image", &["1", "2", "2.1"], "Qwen-Image.", &[], format!(r"\bqwen[._-]?image[._-]?{VER_SHORT}"), "", ""),
            f("flux2", r"\bflux[._-]?2", &["2"], "FLUX.2 image models.", &[], format!(r"\bflux[._-]?{VER_SHORT}"), "", ""),
            f("zimage", r"\bz[._-]?image", &["1"], "Z-Image.", &[], format!(r"\bz[._-]?image[._-]?{VER_SHORT}"), "", ""),
            f("granite", r"\bgranite", &["3.0", "3.1", "3.2", "3.3", "4.0", "4.1", "4.2"], "IBM Granite. Enterprise-safe licence and very strong at structured output.",
              &["258m", "350m", "1b", "2b", "3b", "7b", "8b", "30b"], format!(r"(?<![a-z0-9])granite(?:-vision)?[._-]?{}", ver()), SIZE, ""),
            f("smollm", r"\bsmollm", &["1", "2", "3"], "Hugging Face SmolLM: tiny English-first models.", &["135m", "360m", "1.7b", "3b"],
              format!(r"(?<![a-z0-9])smollm[._-]?{}", ver()), SIZE, ""),
        ]
    })
}

fn by_key(key: &str) -> Option<&'static Family> {
    families().iter().find(|f| f.key == key)
}

const WHISPER_LADDER: &[&str] = &["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"];

/// A specialist branch of a family (speech, embeddings, OCR ...), never superseded by a newer chat generation.
pub fn is_specialist(repo: &str) -> bool {
    found(r"(?i)(?<![a-z])(asr|tts|forcedaligner|aligner|embedding|embed|rerank|ocr|guard|vpr|omni)(?![a-z])", repo.rsplit('/').next().unwrap_or(""))
}

fn num(text: &str) -> f64 {
    py_float(&json!(text.trim_start_matches(['v', 'V']))).unwrap_or(-1.0)
}

/// Oldest first, "4" and "4.0" counted once (hf._sort_versions).
fn sort_versions(values: &[String]) -> Vec<String> {
    let mut sorted: Vec<&String> = values.iter().collect();
    sorted.sort_by(|a, b| num(a).total_cmp(&num(b)));
    let (mut seen_num, mut seen_text, mut out): (Vec<f64>, Vec<String>, Vec<String>) = (vec![], vec![], vec![]);
    for v in sorted {
        let key = num(v);
        if key >= 0.0 {
            if seen_num.contains(&key) {
                continue;
            }
            seen_num.push(key);
        } else if seen_text.contains(v) {
            continue;
        } else {
            seen_text.push(v.clone());
        }
        out.push(v.clone());
    }
    out
}

fn learned() -> &'static Mutex<HashMap<String, Vec<String>>> {
    static L: OnceLock<Mutex<HashMap<String, Vec<String>>>> = OnceLock::new();
    L.get_or_init(Default::default)
}

fn plausible_version(v: &str) -> bool {
    found(r"^\d{1,3}(\.\d{1,2})?$", v) && v.parse::<f64>().is_ok_and(|x| x <= 99.0)
}

/// Records a generation the hub has but the ladder did not (never overwriting the known ladder).
fn learn(family: &str, version: &str) {
    let Some(fam) = by_key(family) else { return };
    if version.is_empty() || fam.generations.contains(&version) || !plausible_version(version) {
        return;
    }
    let mut all: Vec<String> = fam.generations.iter().map(|s| s.to_string()).collect();
    all.push(version.to_owned());
    learned().lock().unwrap_or_else(|e| e.into_inner()).insert(fam.key.to_owned(), sort_versions(&all));
}

/// A family's release ladder, oldest first, with anything learned live.
pub fn ladder(family: &str) -> Vec<String> {
    let Some(fam) = by_key(family) else { return vec![] };
    let mut known: Vec<String> = if family == "whisper" { WHISPER_LADDER.iter().map(|s| s.to_string()).collect() } else { fam.generations.iter().map(|s| s.to_string()).collect() };
    known.extend(learned().lock().unwrap_or_else(|e| e.into_inner()).get(family).cloned().unwrap_or_default());
    sort_versions(&known)
}

fn size_key(text: &str) -> f64 {
    let t = text.trim().to_lowercase();
    match pattern(r"^(\d+\.?\d*)\s*([bm])").captures(t.as_str()).ok().flatten() {
        Some(c) => {
            let g = |i| c.get(i).map_or("", |m| m.as_str());
            g(1).parse::<f64>().unwrap_or(1e9) * if g(2) == "m" { 0.001 } else { 1.0 }
        }
        None => 1e9,
    }
}

fn active_b(tail: &str) -> f64 {
    pattern(ACTIVE).captures(tail).ok().flatten().and_then(|c| c.get(1)?.as_str().replace('_', ".").parse().ok()).unwrap_or(0.0)
}

fn is_moe(text: &str) -> bool {
    found(ACTIVE, text)
}

/// Family, generation and size of a repository name, or None (hf.family_of).
pub fn family_of(repo: &str) -> Option<Value> {
    let tail = repo.rsplit('/').next().unwrap_or("").to_lowercase();
    for fam in families() {
        if !found(&fam.pattern, &tail) {
            continue;
        }
        if fam.key == "whisper" {
            return Some(whisper(fam, &tail));
        }
        let mut version = String::new();
        if let Some(spans) = search_ci(&fam.version_re, &tail)
            && let Some(m) = group(&tail, &spans, 1)
        {
            version = m.to_lowercase().trim_start_matches('v').to_owned();
        }
        if version.is_empty() {
            version = fam.generations.last().map(|s| s.to_string()).unwrap_or_default();
        }
        let mut size = String::new();
        if !fam.size_re.is_empty()
            && let Some(spans) = search_ci(&fam.size_re, &tail)
        {
            let g = |i| group(&tail, &spans, i).unwrap_or("");
            size = format!("{}{}{}", g(1).to_lowercase(), g(2).replace('_', "."), g(3).to_lowercase());
        }
        let active = active_b(&tail);
        return Some(json!({
            "key": fam.key, "generation": version, "size": size, "active_b": active, "moe": active > 0.0,
            "ladder": ladder(fam.key), "sizes": fam.sizes, "note": fam.note,
        }));
    }
    None
}

fn whisper(fam: &Family, tail: &str) -> Value {
    let mut size = if tail.contains("turbo") { "large-v3-turbo".to_owned() } else { String::new() };
    if size.is_empty() {
        for name in WHISPER_LADDER {
            if found(&format!("(?<![a-z0-9]){}(?![a-z0-9])", name.replace('-', "[._-]?")), tail) {
                size = (*name).to_owned();
                break;
            }
        }
    }
    if size.is_empty() {
        size = WHISPER_LADDER[WHISPER_LADDER.len() - 1].to_owned();
    }
    json!({"key": fam.key, "generation": size, "size": size, "active_b": 0.0, "moe": false, "ladder": WHISPER_LADDER, "sizes": WHISPER_LADDER, "note": fam.note})
}

/// Is this the newest generation of its family, and what came after it (hf.version_status)?
pub async fn version_status(repo: &str, live: bool) -> Value {
    if is_specialist(repo) {
        return json!({"known": false, "specialist": true});
    }
    if live {
        refresh_ladders(None).await;
    }
    status_now(repo)
}

fn status_now(repo: &str) -> Value {
    if is_specialist(repo) {
        return json!({"known": false, "specialist": true});
    }
    let Some(fam) = family_of(repo) else { return json!({"known": false}) };
    let gens: Vec<String> = fam["ladder"].as_array().into_iter().flatten().map(py_str).collect();
    let here = py_str(&fam["generation"]);
    let idx = gens.iter().position(|g| *g == here).unwrap_or(gens.len().saturating_sub(1));
    let newer: Vec<String> = gens.get(idx + 1..).map(<[String]>::to_vec).unwrap_or_default();
    json!({
        "known": true, "family": fam["key"], "generation": here, "note": fam["note"],
        "latest": gens.last().cloned().unwrap_or_else(|| here.clone()), "is_latest": newer.is_empty(), "newer": newer,
        "unlisted": !gens.contains(&here),
    })
}

// ── the hub API ─────────────────────────────────────────────────────────────────────────────────────────────────

fn tags_of(m: &Value) -> Vec<String> {
    m["tags"].as_array().into_iter().flatten().map(py_str).collect()
}

fn is_gguf(m: &Value) -> bool {
    tags_of(m).iter().any(|t| t == "gguf") || py_str(&m["id"]).to_lowercase().ends_with("-gguf")
}

/// One model as the browser list shows it (hf._row).
pub fn row(m: &Value) -> Value {
    let repo = py_str(&m["id"]);
    let files: Vec<String> = m["siblings_names"].as_array().into_iter().flatten().map(py_str).collect();
    let cls = classify(&repo, &tags_of(m), &m.get("pipeline_tag").map(py_str).unwrap_or_default(), Some(&files), "");
    let fam = family_of(&repo).unwrap_or(json!({}));
    let get = |k: &str, d: Value| m.get(k).cloned().unwrap_or(d);
    json!({
        "id": repo, "name": repo.rsplit('/').next().unwrap_or(""), "author": repo.split('/').next().unwrap_or(""),
        "downloads": get("downloads", json!(0)), "likes": get("likes", json!(0)),
        "updated": m.get("lastModified").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default().chars().take(10).collect::<String>(),
        "section": cls["section"], "reason": cls["reason"], "runtime": cls["runtime"], "tasks": cls["tasks"], "gguf": is_gguf(m),
        "family": fam.get("key").cloned().unwrap_or(json!("")), "generation": fam.get("generation").cloned().unwrap_or(json!("")),
        "size": fam.get("size").cloned().unwrap_or(json!("")), "moe": fam.get("moe").is_some_and(py_truthy),
        "active_b": fam.get("active_b").filter(|v| py_truthy(v)).cloned().unwrap_or(json!(0.0)),
        "gated": py_truthy(&get("gated", Value::Null)), "exists": true,
    })
}

/// The hub's model search (hf._search_api); [] on any failure.
pub async fn search_api(query: &str, limit: i64, author: &str, sort: &str) -> Vec<Value> {
    let mut params = vec![("limit", limit.to_string()), ("sort", sort.to_owned()), ("direction", "-1".into()), ("blobs", "true".into())];
    if !query.is_empty() {
        params.push(("search", query.to_owned()));
    }
    if !author.is_empty() {
        params.push(("author", author.to_owned()));
    }
    match get_json(&format!("{API}/models"), &params).await {
        Some((s, Value::Array(a))) if s < 400 => a,
        _ => vec![],
    }
}

/// The repository's real name after the hub's case redirect, or "" when it does not exist (hf.canonical_repo).
pub async fn canonical_repo(repo: &str) -> String {
    let v = cached!(format!("exists:{repo}"), {
        match get(&format!("{API}/models/{repo}"), &[]).await {
            Ok((200, url, _)) => {
                let path = reqwest::Url::parse(&url).map(|u| u.path().to_owned()).unwrap_or_default();
                let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
                json!(if parts.len() >= 2 { parts[parts.len() - 2..].join("/") } else { repo.to_owned() })
            }
            _ => json!(""),
        }
    });
    py_str(&v)
}

/// Marks the search rows whose repository the hub no longer serves (`exists: false`) and gives the rest the hub's
/// own spelling (hf._verify_rows). The search shows them all: Python never used the filtered list it returned.
async fn verify_rows(rows: &mut [Value], limit: usize) {
    // Eight at a time, as Python's pool (the hub refuses bursts).
    let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(8));
    let mut set = tokio::task::JoinSet::new();
    for (i, r) in rows.iter().take(limit).enumerate() {
        let (id, gate) = (py_str(&r["id"]), gate.clone());
        set.spawn(async move {
            let _turn = gate.acquire_owned().await;
            (i, canonical_repo(&id).await)
        });
    }
    while let Some(Ok((i, real))) = set.join_next().await {
        rows[i]["exists"] = json!(!real.is_empty());
        if !real.is_empty() && real != py_str(&rows[i]["id"]) {
            rows[i]["id"] = json!(real);
        }
    }
}

/// Search the hub and describe every hit (hf.search); cached per query.
pub async fn search(query: &str, limit: i64, section: &str, author: &str, gguf_only: bool, sort: &str) -> Value {
    let key = format!("search:{query}:{limit}:{section}:{author}:{}:{sort}", if gguf_only { "True" } else { "False" });
    cached!(key, {
        let mut q = query.trim().to_owned();
        if q.is_empty() && author.is_empty() {
            q = if section.is_empty() || section == "chat" { "GGUF".into() } else { String::new() };
        }
        let rows = search_api(&q, (limit * 2).max(40), author, sort).await;
        let mut out: Vec<Value> = rows.iter().map(row).collect();
        if !section.is_empty() {
            out.retain(|r| r["section"] == json!(section));
        }
        if gguf_only {
            out.retain(|r| r["gguf"] == json!(true));
        }
        out.sort_by_key(|r| (r["section"] == json!("other"), -r["downloads"].as_i64().unwrap_or(0)));
        let total = out.len();
        let mut shown: Vec<Value> = out.into_iter().take(limit.max(0) as usize).collect();
        verify_rows(&mut shown, 24).await;
        json!({"models": shown, "sections": super::tables()["hf_sections"], "total": total})
    })
}

/// Other models of the same family and generation, by size, MoE separately (hf.siblings).
pub async fn siblings(repo: &str) -> Value {
    let Some(fam) = family_of(repo) else { return json!({"family": "", "generation": "", "sizes": [], "moe": []}) };
    let (key, gen_) = (py_str(&fam["key"]), py_str(&fam["generation"]));
    let mut seen: Map<String, Value> = Map::new();
    for query in [format!("{key} {gen_}"), key.clone()] {
        for m in search_api(&query, 40, "", "downloads").await {
            let id = py_str(&m["id"]);
            let Some(other) = family_of(&id) else { continue };
            if other["key"] != json!(key) || other["generation"] != json!(gen_) || !is_gguf(&m) {
                continue;
            }
            if !seen.contains_key(&id) {
                let mut r = row(&m);
                r["size"] = other["size"].clone();
                r["moe"] = other["moe"].clone();
                seen.insert(id, r);
            }
        }
    }
    let official = |r: &Value| i32::from(is_finetune(&py_str(&r["id"])) || publish_rank(&py_str(&r["id"])) != 0);
    let (mut sizes, mut moe): (Vec<Value>, Vec<Value>) = (vec![], vec![]);
    for (_, mut r) in seen {
        let is_moe = r.as_object_mut().and_then(|o| o.remove("moe")).is_some_and(|v| py_truthy(&v));
        if is_moe { moe.push(r) } else { sizes.push(r) }
    }
    let order = |a: &Value, b: &Value| {
        size_key(&py_str(&a["size"]))
            .total_cmp(&size_key(&py_str(&b["size"])))
            .then(official(a).cmp(&official(b)))
            .then(b["downloads"].as_i64().unwrap_or(0).cmp(&a["downloads"].as_i64().unwrap_or(0)))
    };
    sizes.sort_by(order);
    moe.sort_by(order);
    json!({"family": key, "generation": gen_, "sizes": sizes, "moe": moe})
}

async fn refresh_one(key: String) -> Vec<String> {
    let Some(fam) = by_key(&key) else { return ladder(&key) };
    let mut seen: Vec<String> = Vec::new();
    for r in search_api(&key, 60, "", "downloads").await {
        let tail = py_str(&r["id"]).rsplit('/').next().unwrap_or("").to_lowercase();
        if let Some(spans) = search_ci(&fam.version_re, &tail)
            && let Some(m) = group(&tail, &spans, 1)
            && !m.is_empty()
        {
            let v = m.to_lowercase().trim_start_matches('v').to_owned();
            if !seen.contains(&v) {
                seen.push(v);
            }
        }
    }
    let known = ladder(&key);
    for v in seen.iter().filter(|v| !known.contains(v)) {
        learn(&key, v);
    }
    ladder(&key)
}

/// Every family's generations as the hub serves them now, new ones learned (hf.refresh_ladders); cached.
pub async fn refresh_ladders(wanted: Option<Vec<String>>) -> Value {
    let mut keys: Vec<String> = wanted.unwrap_or_else(|| families().iter().filter(|f| !f.generations.is_empty()).map(|f| f.key.to_owned()).collect());
    let mut sorted = keys.clone();
    sorted.sort();
    let cache_key = format!("ladders:{}", sorted.join(","));
    cached!(cache_key, {
        let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(8));
        let mut set = tokio::task::JoinSet::new();
        for (i, k) in keys.drain(..).enumerate() {
            let gate = gate.clone();
            set.spawn(async move {
                let _turn = gate.acquire_owned().await;
                (i, k.clone(), refresh_one(k).await)
            });
        }
        let mut got: Vec<(usize, String, Vec<String>)> = Vec::new();
        while let Some(Ok(x)) = set.join_next().await {
            got.push(x);
        }
        got.sort_by_key(|x| x.0);
        Value::Object(got.into_iter().map(|(_, k, v)| (k, json!(v))).collect())
    })
}

// ── abilities, from the model's own config ──────────────────────────────────────────────────────────────────────

/// Repositories to read a config from: this one, then the model its card says it was made from.
async fn config_sources(repo: &str) -> Vec<String> {
    let mut out = vec![repo.to_owned()];
    if let Some((200, raw)) = get_json(&format!("{API}/models/{repo}"), &[]).await {
        let mut base = raw.get("cardData").filter(|c| py_truthy(c)).and_then(|c| c.get("base_model")).cloned().unwrap_or(Value::Null);
        if let Value::Array(a) = &base {
            base = a.first().cloned().unwrap_or(json!(""));
        }
        if let Value::String(b) = base
            && b.matches('/').count() == 1
            && b != repo
        {
            out.push(b);
        }
    }
    out
}

async fn config(repo: &str) -> Value {
    cached!(format!("config:{repo}"), {
        let mut found_cfg = json!({});
        for candidate in config_sources(repo).await {
            if let Some((200, v)) = get_json(&format!("{HF}/{candidate}/raw/main/config.json"), &[]).await
                && v.is_object()
            {
                found_cfg = v;
                break;
            }
        }
        found_cfg
    })
}

async fn has_file(repo: &str, names: &[&str]) -> bool {
    let v = cached!(format!("tree:{repo}"), {
        match get_json(&format!("{API}/models/{repo}/tree/main"), &[]).await {
            Some((200, Value::Array(items))) => {
                let present: Vec<String> = items.iter().filter(|f| f["type"] == json!("file")).map(|f| py_str(&f["path"])).collect();
                json!(names.iter().any(|n| present.iter().any(|p| p == n)))
            }
            _ => json!(false),
        }
    });
    v == json!(true)
}

async fn param_count(repo: &str) -> f64 {
    let v = cached!(format!("params:{repo}"), {
        let mut result = json!(0.0);
        for candidate in config_sources(repo).await {
            let Some((_, raw)) = get_json(&format!("{API}/models/{candidate}"), &[("blobs", "true".into())]).await else { continue };
            let total: i64 = raw["siblings"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|s| {
                    let name = s.get("rfilename").map(py_str).unwrap_or_default().to_lowercase();
                    let size = s["size"].as_i64().unwrap_or(0);
                    let weights = size != 0 && (name.ends_with(".safetensors") || name.ends_with(".bin"));
                    let skip = name.ends_with(".index.json") || name.contains("vision") || name.contains("mmproj");
                    (weights && !skip).then_some(size)
                })
                .sum();
            if total != 0 {
                result = json!(py_round(total as f64 / 2e9, 1));
                break;
            }
        }
        result
    });
    v.as_f64().unwrap_or(0.0)
}

fn int_of(v: &Value) -> i64 {
    v.as_i64().filter(|i| *i > 0 && !v.is_boolean()).unwrap_or(0)
}

/// What a model can do, read from its config.json (or its base model's) (hf.abilities).
pub async fn abilities(repo: &str, files: Option<&[String]>) -> Value {
    let cfg = config(repo).await;
    let has_cfg = cfg.as_object().is_some_and(|m| !m.is_empty());
    let source = if has_file(repo, &["config.json"]).await {
        repo.to_owned()
    } else if has_cfg {
        config_sources(repo).await.last().cloned().unwrap_or_default()
    } else {
        String::new()
    };
    let text = if cfg["text_config"].is_object() { cfg["text_config"].clone() } else { cfg.clone() };
    let arch = cfg["architectures"].as_array().and_then(|a| a.first()).filter(|v| py_truthy(v)).map(py_str).unwrap_or_default().to_lowercase();
    let model_type = cfg.get("model_type").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default().to_lowercase();
    let names: Vec<String> = files.unwrap_or(&[]).iter().map(|f| f.to_lowercase().rsplit('/').next().unwrap_or("").to_owned()).collect();
    let mut has_vision = cfg["vision_config"].is_object();
    let mut based = if source == repo { "config" } else if !source.is_empty() { "base_model" } else { "name" };
    if !has_cfg {
        based = "name";
        has_vision = ["conditionalgeneration", "vision", "vl", "omni", "llava", "minicpmv", "internvl"].iter().any(|a| arch.contains(a) || model_type.contains(a));
        if !has_vision {
            has_vision = names.iter().any(|f| f.starts_with("mmproj"));
        }
    }
    let projector = names.iter().find(|f| f.starts_with("mmproj")).cloned().unwrap_or_default();
    let mut video = names.iter().any(|f| f.contains("video"));
    if !video && !source.is_empty() {
        video = has_file(&source, &["video_preprocessor_config.json", "video_config.json"]).await;
    }
    if !video && has_cfg {
        video = py_truthy(&cfg["video_config"]);
    }
    let mut audio = ["omni", "asr", "qwen3a", "voxtral", "ultravox", "audio"].iter().any(|a| arch.contains(a) || model_type.contains(a));
    if !audio && files.is_some() {
        audio = names.iter().any(|f| f.contains("audio") || f.contains("asr"));
    }
    let pick = |k: &str| {
        let a = int_of(&text[k]);
        if a != 0 { a } else { int_of(&cfg[k]) }
    };
    let (experts, per_tok) = (pick("num_experts"), pick("num_experts_per_tok"));
    let moe = experts > 0;
    let context = ["max_position_embeddings", "n_positions", "seq_length", "max_sequence_length", "sliding_window", "max_seq_len"]
        .iter()
        .map(|k| int_of(&text[*k]))
        .find(|c| *c != 0)
        .unwrap_or(0);
    let params = param_count(if source.is_empty() { repo } else { &source }).await;
    let active = active_b(repo.rsplit('/').next().unwrap_or(""));
    let mut rows: Vec<String> = Vec::new();
    if has_vision {
        rows.push(format!("Reads images{}", if video { " and video" } else { "" }));
    }
    if audio {
        rows.push("Listens to audio".into());
    }
    if moe && per_tok != 0 {
        rows.push(format!("Mixture of experts: {per_tok} of {experts} experts run per word"));
    } else if moe {
        rows.push(format!("Mixture of experts: {experts} experts"));
    }
    if params != 0.0 {
        rows.push(format!("{params:.1}B parameters"));
    }
    if active != 0.0 && moe {
        rows.push(format!("Only {}B of them active", crate::util::py_format_g(active)));
    }
    if context >= 1000 {
        rows.push(format!("{}k token context", context / 1000));
    }
    if !projector.is_empty() {
        rows.push("Ships the projector it needs to see".into());
    }
    json!({
        "vision": has_vision, "video": video, "audio": audio, "moe": moe, "experts": experts, "experts_per_token": per_tok,
        "active_b": active, "params_b": params, "context": context,
        "arch": if has_cfg { cfg["architectures"].as_array().and_then(|a| a.first()).cloned().unwrap_or(json!("")) } else { json!("") },
        "model_type": if has_cfg { cfg.get("model_type").cloned().unwrap_or(json!("")) } else { json!("") },
        "projector": projector, "based_on": based, "source": if source.is_empty() { repo.to_owned() } else { source }, "list": rows,
    })
}

// ── trust, names and upgrades ───────────────────────────────────────────────────────────────────────────────────

const TRUSTED_PUBLISHERS: &[&str] = &["ggml-org", "unsloth", "bartowski", "lmstudio-community", "mradermacher", "TheBloke", "city96", "leejet", "Comfy-Org"];
const FINETUNE_MARKERS: &[&str] = &[
    "distill", "uncensored", "abliterated", "abliteration", "heretic", "neomax", "neo-max", "imatix", "imatrix-only", "ft-", "-ft", "mergekit", "tuned", "relay", "rp-",
    "roleplay", "abliterated",
];

pub fn is_finetune(repo: &str) -> bool {
    let tail = repo.rsplit('/').next().unwrap_or("").to_lowercase();
    FINETUNE_MARKERS.iter().any(|m| tail.contains(m))
}

/// 0 for a trusted publisher, else 1 (compared in lower case, so the two mixed-case names never match, as in Python).
pub fn publish_rank(repo: &str) -> i32 {
    let author = repo.split('/').next().unwrap_or("").to_lowercase();
    i32::from(!TRUSTED_PUBLISHERS.contains(&author.as_str()))
}

/// The repository a curated entry was downloaded from, read back out of its file addresses (hf.curated_repo).
pub fn curated_repo(entry: &Value) -> String {
    for spec in entry["files"].as_array().into_iter().flatten() {
        let url = py_str(&spec["url"]);
        if let Some(c) = pattern(r"^https://huggingface\.co/([^/]+/[^/]+)/resolve/").captures(url.as_str()).ok().flatten()
            && let Some(m) = c.get(1)
        {
            return m.as_str().to_owned();
        }
    }
    entry.get("source").filter(|s| py_truthy(s)).or_else(|| entry.get("id")).map(py_str).unwrap_or_default()
}

const GGUF_SUFFIXES: &[&str] = &["-gguf", "-mtp", "-nvfp4", "-bnb-4bit", "-fp8", "-i1", "-awq", "-gptq", "-q4_k_m", "-q5_k_m", "-q8_0", "-f16", "-bf16"];
const GGUF_PREFIXES: &[&str] = &["qwen_", "google_", "mistralai_", "ibm-granite_", "meta-llama_", "openbmb_", "opengvlab_", "microsoft_", "nvidia_", "tencent_", "liquidai_", "huggingfacetb_"];

/// The model's own name without the publisher's decorations (hf.base_name).
pub fn base_name(repo: &str) -> String {
    let mut tail = repo.rsplit('/').next().unwrap_or("").to_owned();
    loop {
        let low = tail.to_lowercase();
        match GGUF_SUFFIXES.iter().find(|s| low.ends_with(*s)) {
            Some(s) => tail.truncate(tail.len() - s.len()),
            None => break,
        }
    }
    if let Some(p) = GGUF_PREFIXES.iter().find(|p| tail.to_lowercase().starts_with(*p)) {
        tail = tail[p.len()..].to_owned();
    }
    tail.trim_matches(|c| c == '-' || c == '_').to_owned()
}

/// The same name with its generation replaced (Qwen3-4B -> Qwen3.5-4B), "" when no version is in it.
pub fn rewrite_version(name: &str, family: &str, version: &str) -> String {
    let Some(fam) = by_key(family) else { return String::new() };
    if fam.version_re.is_empty() || version.is_empty() {
        return String::new();
    }
    match search_ci(&fam.version_re, name).and_then(|spans| spans.get(1).copied().flatten()) {
        Some((a, b)) => format!("{}{version}{}", &name[..a], &name[b..]),
        None => String::new(),
    }
}

/// Where the official quantized builds of a model live, most trusted first (hf.gguf_repos).
pub fn gguf_repos(name: &str, family: &str) -> Vec<String> {
    let owner = by_key(family).filter(|f| !f.publisher.is_empty()).map_or_else(|| name.split('-').next().unwrap_or("").to_owned(), |f| f.publisher.to_owned()).to_lowercase();
    let mut out: Vec<String> = Vec::new();
    for r in [format!("unsloth/{name}-GGUF"), format!("ggml-org/{name}-GGUF"), format!("lmstudio-community/{name}-GGUF"), format!("bartowski/{owner}_{name}-GGUF"), format!("{name}-GGUF")] {
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out
}

fn strip_release_tags(name: &str) -> String {
    let mut name = name.to_owned();
    loop {
        let low = name.to_lowercase();
        match ["instruct-2507", "instruct-2512", "instruct-2410", "instruct", "thinking", "base", "vl", "it", "chat"].iter().find(|t| low.ends_with(&format!("-{t}"))) {
            Some(t) => name.truncate(name.len() - t.len() - 1),
            None => return name,
        }
    }
}

/// Every name the next generation of this model might be published under (hf._name_variants), at most six.
pub fn name_variants(base: &str, family: &str, generation: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut add = |n: String| {
        if !n.is_empty() && !out.contains(&n) && out.len() < 6 {
            out.push(n);
        }
    };
    add(rewrite_version(base, family, generation));
    let stem = strip_release_tags(base);
    // A Python set of two strings: its iteration order follows the strings' hashes, which change from run to run.
    // Both are tried either way; the order only matters when both make new names, and then the -VL- one goes first.
    let mut no_vl = vec![stem.replace("-VL-", "-")];
    let other = pattern(r"(?i)[-_.]vl[-_.]").replace_all(&stem, "-").into_owned();
    if !no_vl.contains(&other) {
        no_vl.push(other);
    }
    for without in no_vl {
        add(rewrite_version(&without, family, generation));
        for tag in ["it", "Instruct", "Instruct-2507"] {
            add(format!("{}-{tag}", rewrite_version(&without, family, generation)));
        }
    }
    let alt = pattern(r"(?<=\d)[bB](?=-|$)").replace_all(base, |c: &fancy_regex::Captures<'_, str>| c.get(0).map_or(String::new(), |m| m.as_str().to_lowercase())).into_owned();
    if alt != base {
        add(rewrite_version(&alt, family, generation));
    }
    out
}

/// The official build of this same model one generation on, if the hub has it (hf.upgrade_repo).
pub async fn upgrade_repo(repo: &str, generation: &str) -> Option<Value> {
    let fam = family_of(repo)?;
    let key = py_str(&fam["key"]);
    for name in name_variants(&base_name(repo), &key, generation) {
        for candidate in gguf_repos(&name, &key) {
            let real = canonical_repo(&candidate).await;
            if !real.is_empty() {
                let other = family_of(&real).unwrap_or(json!({}));
                let size = other.get("size").filter(|s| py_truthy(s)).cloned().unwrap_or_else(|| fam["size"].clone());
                return Some(json!({
                    "repo": real, "generation": generation, "size": size, "size_match": "same",
                    "same_size": other.get("size") == fam.get("size"), "source": "official",
                }));
            }
        }
    }
    None
}

// ── one repository in full ──────────────────────────────────────────────────────────────────────────────────────

/// How much video memory the weights may take here: two thirds of the card less 0.9 GB (0 without a card).
fn default_budget_gb() -> f64 {
    let total = super::machine::profile(None).get("vram_total_mb").and_then(Value::as_f64).unwrap_or(0.0);
    if total == 0.0 { 0.0 } else { py_round(((total * 0.66 - 900.0) / 1024.0).max(0.0), 2) }
}

fn fit_of(size: i64, budget: f64) -> &'static str {
    if budget == 0.0 {
        return "ram";
    }
    let ram = super::machine::profile(None).get("ram_free_mb").and_then(Value::as_f64).unwrap_or(0.0) / 1024.0;
    let gb = size as f64 / 1e9;
    if gb <= budget {
        "gpu"
    } else if gb <= ram * 0.85 {
        "ram"
    } else {
        "no"
    }
}

fn mark_recommended(choices: &mut [Value], budget: f64) {
    let mut usable: Vec<usize> = (0..choices.len())
        .filter(|&i| {
            let c = &choices[i];
            !py_truthy(&c["broken"]) && c.get("fits_disk").is_none_or(py_truthy) && c["fit"] != json!("no")
        })
        .collect();
    let key = |c: &Value| {
        let size = c["size"].as_i64().unwrap_or(0);
        (i32::from(c["fit"] != json!("gpu")), if budget == 0.0 { size } else { 0 }, if budget != 0.0 { -c["bits"].as_f64().unwrap_or(0.0) } else { 0.0 }, size)
    };
    usable.sort_by(|&a, &b| {
        let (ka, kb) = (key(&choices[a]), key(&choices[b]));
        ka.0.cmp(&kb.0).then(ka.1.cmp(&kb.1)).then(ka.2.total_cmp(&kb.2)).then(ka.3.cmp(&kb.3))
    });
    if let Some(&best) = usable.first() {
        choices[best]["recommended"] = json!(true);
    }
}

/// The single projector to take: F16, else BF16, else F32, smallest within a kind.
fn one_projector(files: &[Value]) -> Vec<Value> {
    let rank = |f: &Value| {
        let tail = py_str(&f["name"]).to_lowercase();
        let kind = ["f16", "bf16", "f32"].iter().position(|k| tail.contains(k)).unwrap_or(9);
        (kind, f["size"].as_i64().unwrap_or(0))
    };
    files.iter().filter(|f| gguf::is_projector(&py_str(&f["name"]))).min_by_key(|f| rank(f)).cloned().into_iter().collect()
}

/// The quantization choices and the files needed with them (hf._pick_files).
pub fn pick_files(repo: &str, files: &[Value], cls: &Value, disk_free_gb: f64, budget_gb: f64) -> Map<String, Value> {
    let names: Vec<Value> = files.iter().map(|f| f["name"].clone()).collect();
    let room = if budget_gb > 0.0 { budget_gb } else { default_budget_gb() };
    let url = |f: &Value| format!("{HF}/{repo}/resolve/main/{}", py_str(&f["name"]));
    let mut required: Vec<Value> = Vec::new();
    let mut choices: Vec<Value> = Vec::new();
    let mut add_required = |f: &Value, role: &str| {
        let mut r = f.as_object().cloned().unwrap_or_default();
        r.insert("role".into(), json!(role));
        r.insert("required".into(), json!(true));
        r.insert("url".into(), json!(url(f)));
        required.push(Value::Object(r));
    };
    let offer = |choices: &mut Vec<Value>, role: &str| {
        for g in gguf::groups(files) {
            let parts = g["files"].as_array().cloned().unwrap_or_default();
            let size = g["size"].as_i64().unwrap_or(0);
            choices.push(json!({
                "label": g["label"], "role": role, "required": false, "dynamic": g["dynamic"], "bits": g["bits"], "shards": g["shards"],
                "size": size, "size_gb": py_round(size as f64 / 1e9, 2), "warning": g["warning"], "broken": g["broken"],
                "files": parts.iter().map(|f| { let mut o = f.as_object().cloned().unwrap_or_default(); o.insert("url".into(), json!(url(f))); Value::Object(o) }).collect::<Vec<_>>(),
                "name": gguf::first_shard(&parts)["name"], "folder": g["folder"],
                "fits_disk": gguf::fits_disk(size, disk_free_gb * 1e9), "fits": room == 0.0 || size as f64 <= room * 1e9, "fit": fit_of(size, room),
            }));
        }
        mark_recommended(choices, room);
    };
    let (section, runtime) = (py_str(&cls["section"]), py_str(&cls["runtime"]));
    let ggufs: Vec<&Value> = files.iter().filter(|f| py_str(&f["name"]).to_lowercase().ends_with(".gguf")).collect();
    if runtime == "llama" || matches!(section.as_str(), "chat" | "translate" | "vision") {
        offer(&mut choices, "model");
        for f in one_projector(files) {
            add_required(&f, "mmproj");
        }
        for f in &ggufs {
            if py_str(&f["name"]).to_lowercase().contains("tokenizer") {
                add_required(f, "aux");
            }
        }
    } else if section == "image" {
        offer(&mut choices, "diffusion");
        for f in files {
            let n = py_str(&f["name"]).to_lowercase().rsplit('/').next().unwrap_or("").to_owned();
            if (n.ends_with(".safetensors") || n.ends_with(".ckpt") || n.ends_with(".gguf")) && found(r"^(vae|ae)[-_.]", &n) {
                add_required(f, "vae");
            }
        }
    } else if section == "speech" {
        for f in files {
            let tail = py_str(&f["name"]).rsplit('/').next().unwrap_or("").to_owned();
            if tail == "model.bin" || tail == "model.safetensors" {
                add_required(f, "model");
            }
        }
        for f in files {
            let n = py_str(&f["name"]).to_lowercase();
            if (n.ends_with(".json") || n.ends_with(".txt")) && !n.contains('/') {
                add_required(f, "aux");
            }
        }
    } else if section == "music" {
        let safes: Vec<&Value> = files.iter().filter(|f| py_str(&f["name"]).to_lowercase().ends_with(".safetensors")).collect();
        for f in ggufs.iter().chain(safes.iter()) {
            let n = py_str(&f["name"]).to_lowercase();
            if n.contains("tokenizer") || n.contains("imatrix") {
                continue;
            }
            add_required(f, if n.contains("vae") { "vae" } else if n.contains("embed") { "embedding" } else { "diffusion" });
        }
    }
    let mut out = Map::new();
    out.insert("choices".into(), json!(choices));
    out.insert("required".into(), json!(required));
    out.insert("drafts".into(), json!(gguf::draft_modules(files)));
    out.insert("files".into(), json!(names));
    out.insert("budget_gb".into(), json!(room));
    out
}

fn card_summary(card: &Value) -> String {
    for key in ["model_summary", "description", "short_description"] {
        if let Some(v) = card.get(key).and_then(Value::as_str).filter(|v| !v.trim().is_empty()) {
            return v.trim().chars().take(300).collect();
        }
    }
    String::new()
}

/// Everything known about one repository (hf.model_info); cached per repository and machine room.
pub async fn model_info(repo: &str, disk_free_gb: f64, budget_gb: f64) -> Value {
    let key = format!("info:{repo}:{}:{}", disk_free_gb as i64, budget_gb as i64);
    cached!(key, model_info_uncached(repo, disk_free_gb, budget_gb).await)
}

async fn model_info_uncached(repo: &str, disk_free_gb: f64, budget_gb: f64) -> Value {
    let raw = match get(&format!("{API}/models/{repo}"), &[("blobs", "true".into())]).await {
        Ok((s, _, body)) if s < 400 => match serde_json::from_str::<Value>(&body) {
            Ok(v) => v,
            Err(_) => return json!({"ok": false, "error": format!("Could not read {repo} from Hugging Face (JSONDecodeError).")}),
        },
        Ok(_) => return json!({"ok": false, "error": format!("Could not read {repo} from Hugging Face (HTTPStatusError).")}),
        Err(kind) => return json!({"ok": false, "error": format!("Could not read {repo} from Hugging Face ({kind}).")}),
    };
    let mut card = raw.get("cardData").filter(|c| py_truthy(c)).cloned().unwrap_or(json!({}));
    if let Some(Value::Array(a)) = card.get("base_model") {
        let first = a.first().cloned().unwrap_or(json!(""));
        card["base_model"] = first;
    }
    let mut files: Vec<Value> = Vec::new();
    for s in raw["siblings"].as_array().into_iter().flatten() {
        let name = s.get("rfilename").map(py_str).unwrap_or_default();
        if name.is_empty() || name.ends_with('/') {
            continue;
        }
        let size = if py_truthy(&s["size"]) { s["size"].as_i64().unwrap_or(0) } else { 0 };
        files.push(json!({"name": name, "size": size}));
    }
    let tags = tags_of(&raw);
    let names: Vec<String> = files.iter().map(|f| py_str(&f["name"])).collect();
    let pipe = raw.get("pipeline_tag").map(py_str).unwrap_or_default();
    let cls = classify(repo, &tags, &pipe, Some(&names), &card.get("base_model").map(py_str).unwrap_or_default());
    let fam = family_of(repo).unwrap_or(json!({}));
    let get = |k: &str, d: Value| raw.get(k).cloned().unwrap_or(d);
    let mut out = json!({
        "ok": true, "id": repo, "author": repo.split('/').next().unwrap_or(""), "name": repo.rsplit('/').next().unwrap_or(""),
        "downloads": get("downloads", json!(0)), "likes": get("likes", json!(0)),
        "updated": raw.get("lastModified").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default().chars().take(10).collect::<String>(),
        "gated": py_truthy(&get("gated", Value::Null)),
        "license": card.get("license").cloned().unwrap_or(json!("")), "languages": card.get("languages").cloned().unwrap_or(json!([])),
        "section": cls["section"], "reason": cls["reason"], "runtime": cls["runtime"], "tasks": cls["tasks"], "needs": cls["needs"],
        "family": fam.get("key").cloned().unwrap_or(json!("")), "generation": fam.get("generation").cloned().unwrap_or(json!("")),
        "size": fam.get("size").cloned().unwrap_or(json!("")), "moe": fam.get("moe").is_some_and(py_truthy),
        "active_b": fam.get("active_b").filter(|v| py_truthy(v)).cloned().unwrap_or(json!(0.0)),
        "version_status": status_now(repo),
        "abilities": abilities(repo, Some(&names)).await,
        "siblings": siblings(repo).await,
        "files": files,
    });
    if let Some(o) = out.as_object_mut() {
        for (k, v) in pick_files(repo, &files, &cls, disk_free_gb, budget_gb) {
            o.insert(k, v);
        }
        o.insert("benchmarks".into(), json!(benchmarks(repo).await));
        o.insert("summary".into(), json!(card_summary(&raw.get("cardData").cloned().unwrap_or(json!({})))));
    }
    out
}

// ── benchmarks from the model card ──────────────────────────────────────────────────────────────────────────────

const BENCH_HINTS: &[&str] = &[
    "mmlu", "gsm8k", "humaneval", "ifeval", "math", "arc", "hellaswag", "truthfulqa", "winogrande", "bbh", "gpqa", "mmmu", "docvqa", "chartqa", "aime", "livecodebench",
    "swe-bench", "tau", "mmlu-pro", "mt-bench", "arena", "bleu", "comet", "chrf", "wmt", "flores", "spider", "mbpp", "ruler", "longbench",
];

/// Python's `html.unescape` for what model cards use: numeric references and the common named ones.
fn unescape(text: &str) -> String {
    if !text.contains('&') {
        return text.to_owned();
    }
    const NAMED: &[(&str, &str)] = &[
        ("amp", "&"), ("lt", "<"), ("gt", ">"), ("quot", "\""), ("apos", "'"), ("nbsp", "\u{a0}"), ("times", "×"), ("minus", "−"), ("ndash", "–"), ("mdash", "—"),
        ("plusmn", "±"), ("uarr", "↑"), ("darr", "↓"), ("rarr", "→"), ("larr", "←"), ("hellip", "…"), ("middot", "·"), ("deg", "°"), ("le", "≤"), ("ge", "≥"), ("ne", "≠"),
        ("asymp", "≈"), ("copy", "©"), ("reg", "®"), ("trade", "™"), ("check", "✓"), ("cross", "✗"), ("star", "☆"), ("bull", "•"), ("laquo", "«"), ("raquo", "»"),
    ];
    pattern(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);?")
        .replace_all(text, |c: &fancy_regex::Captures<'_, str>| {
            let whole = c.get(0).map_or("", |m| m.as_str());
            let body = c.get(1).map_or("", |m| m.as_str());
            let decoded = if let Some(num) = body.strip_prefix("#x").or_else(|| body.strip_prefix("#X")) {
                u32::from_str_radix(num, 16).ok().and_then(char::from_u32).map(String::from)
            } else if let Some(num) = body.strip_prefix('#') {
                num.parse::<u32>().ok().and_then(char::from_u32).map(String::from)
            } else {
                NAMED.iter().find(|(n, _)| *n == body).map(|(_, v)| (*v).to_owned())
            };
            decoded.unwrap_or_else(|| whole.to_owned())
        })
        .into_owned()
}

fn strip_tags(text: &str) -> String {
    pattern(r"<[^>]+>").replace_all(text, "").into_owned()
}

fn cells(row_html: &str) -> Vec<String> {
    pattern(r"(?si)<t[dh][^>]*>(.*?)</t[dh]>")
        .captures_iter(row_html)
        .filter_map(Result::ok)
        .map(|c| unescape(&strip_tags(c.get(1).map_or("", |m| m.as_str()))).trim().to_owned())
        .collect()
}

fn md_rows(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if !(line.starts_with('|') && line.ends_with('|')) {
            continue;
        }
        let cells: Vec<String> = line.trim_matches('|').split('|').map(|c| c.trim().to_owned()).collect();
        if cells.iter().all(|c| c.chars().all(|ch| "-: ".contains(ch))) {
            continue;
        }
        rows.push(cells);
    }
    rows
}

fn number(text: &str) -> Option<f64> {
    let cleaned = strip_tags(&unescape(text)).trim().to_owned();
    let cleaned = pattern(r"\*\*|__|`").replace_all(&cleaned, "").trim().to_owned();
    let c = pattern(r"^(\d{1,3}(?:\.\d+)?)\s*(?:%|\\?%)?$").captures(cleaned.as_str()).ok().flatten()?;
    c.get(1)?.as_str().parse().ok()
}

fn benchmark_tables(markdown: &str) -> Vec<Vec<Vec<String>>> {
    let mut tables: Vec<Vec<Vec<String>>> = Vec::new();
    for block in pattern(r"(?si)<table.*?</table>").find_iter(markdown).filter_map(Result::ok) {
        let rows: Vec<Vec<String>> = pattern(r"(?si)<tr.*?</tr>").find_iter(block.as_str()).filter_map(Result::ok).map(|r| cells(r.as_str())).filter(|r| r.iter().any(|c| !c.is_empty())).collect();
        if rows.len() >= 3 {
            tables.push(rows);
        }
    }
    for block in pattern(r"(?m)(?:^\|.*\|\s*$\n?)+").find_iter(markdown).filter_map(Result::ok) {
        let rows = md_rows(block.as_str());
        if rows.len() >= 3 {
            tables.push(rows);
        }
    }
    tables
        .into_iter()
        .filter(|rows| {
            let joined = rows.iter().map(|r| r.join(" ")).collect::<Vec<_>>().join(" ").to_lowercase();
            BENCH_HINTS.iter().filter(|h| joined.contains(*h)).count() >= 2
        })
        .collect()
}

fn column_for(header: &[String], repo: &str) -> Option<usize> {
    let name = repo.rsplit('/').next().unwrap_or("").to_lowercase();
    let mut want: Vec<String> = vec![repo.to_lowercase(), name.clone(), name.replace("-gguf", ""), name.replace('_', "-"), name.replace("-gguf", "").replace('_', "-")];
    let dashed: Vec<String> = want.iter().map(|w| w.replace('_', "-")).collect();
    want.extend(dashed);
    want.retain(|w| !w.is_empty());
    let norm = |h: &str| h.trim().to_lowercase().replace('_', "-");
    if let Some(i) = header.iter().position(|h| {
        let h2 = norm(h);
        !h2.is_empty() && want.contains(&h2)
    }) {
        return Some(i);
    }
    header.iter().position(|h| {
        let h2 = norm(h);
        h2.chars().count() >= 4 && want.iter().any(|w| w.chars().count() > 3 && (h2.contains(w.as_str()) || w.contains(h2.as_str())))
    })
}

fn is_group_row(row: &[String]) -> bool {
    !row.is_empty() && !row[0].trim().is_empty() && row[1..].iter().all(|c| c.trim().is_empty())
}

async fn card_text(repo: &str) -> String {
    let v = cached!(format!("card:{repo}"), {
        let mut text = String::new();
        for name in ["README.md", "README_EN.md", "modelcard.md"] {
            if let Ok((200, _, body)) = get(&format!("{HF}/{repo}/raw/main/{name}"), &[]).await
                && !body.is_empty()
            {
                text = body;
                break;
            }
        }
        json!(text)
    });
    py_str(&v)
}

/// Benchmark rows for this model from its card's comparison tables (hf.benchmarks), at most 40.
pub async fn benchmarks(repo: &str) -> Vec<Value> {
    let card = card_text(repo).await;
    if card.is_empty() {
        return vec![];
    }
    benchmarks_in(&card, repo)
}

/// The benchmark rows of a card's text for `repo` (the reading half of `benchmarks`).
pub fn benchmarks_in(card: &str, repo: &str) -> Vec<Value> {
    let mut found_rows: Map<String, Value> = Map::new();
    for rows in benchmark_tables(card) {
        let header = &rows[0];
        let Some(col) = column_for(header, repo) else { continue };
        let others: Vec<usize> = (1..header.len()).filter(|&i| i != col && !header[i].trim().is_empty()).collect();
        let mut group = String::new();
        for row in &rows[1..] {
            if is_group_row(row) {
                group = row[0].trim().chars().take(40).collect();
                continue;
            }
            let label = pattern(r"\s+").replace_all(&strip_tags(row[0].trim()), " ").into_owned();
            if label.is_empty() || label.chars().count() > 60 || number(&label).is_some() {
                continue;
            }
            let Some(value) = row.get(col).and_then(|c| number(c)) else { continue };
            let key = label.to_lowercase();
            if !found_rows.contains_key(&key) {
                found_rows.insert(key.clone(), json!({"name": label, "score": value, "unit": "%", "group": group, "beat": 0, "compared": 0}));
            }
            let rivals: Vec<f64> = others.iter().filter_map(|&i| row.get(i)).filter_map(|c| number(c)).collect();
            if !rivals.is_empty() {
                let entry = &mut found_rows[&key];
                entry["compared"] = json!(entry["compared"].as_i64().unwrap_or(0) + 1);
                if value >= rivals.iter().copied().fold(f64::NEG_INFINITY, f64::max) {
                    entry["beat"] = json!(entry["beat"].as_i64().unwrap_or(0) + 1);
                }
            }
        }
    }
    let mut out: Vec<Value> = found_rows.into_iter().map(|(_, v)| v).collect();
    out.sort_by_key(|r| (py_str(&r["group"]).to_lowercase(), py_str(&r["name"]).to_lowercase()));
    out.truncate(40);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfm3_is_the_newest_liquid_generation() {
        assert_eq!(family_of("LiquidAI/LFM3-Omni-2B-GGUF").unwrap()["generation"], "3");
        assert_eq!(family_of("LiquidAI/LFM2.5-8B-A1B-GGUF").unwrap()["generation"], "2.5");
    }
}
