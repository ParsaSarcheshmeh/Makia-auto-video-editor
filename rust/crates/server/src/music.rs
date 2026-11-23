//! Free-to-use music and sound effects from the web (a port of `backend/music_library.py`).
//!
//! Sources, no key needed: Openverse (Creative Commons audio from Jamendo, Freesound and Wikimedia Commons) and ccMixter
//! (CC instrumentals). Every result keeps its licence and a ready-made credit line. Usage "any" allows CC0, public domain,
//! CC BY and BY-SA (fine for monetised videos, BY needs the credit); "personal" also allows the non-commercial ones.
//! No-derivatives tracks are never returned (music under a video adapts it).
//!
//! ```text
//! GET  /api/music/catalog                              {moods, sfx, licenses}
//! GET  /api/music/search?q=&kind=&mood=&page=&usage=   {query, kind, page, results, errors}  (cached 30 min)
//! POST /api/music/fetch {url, title}                   downloads into uploads/ -> {path, name, duration, url}
//! ```
//!
//! Downloading is the only place a URL from outside is fetched, so it must be https on one of the hosts these sources
//! serve audio from (also after redirects), at most 60 MB, and audio by its content type.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::{Value, json};
use tokio::io::AsyncWriteExt;

use crate::AppState;
use crate::media::{ApiError, stream_url};
use crate::util::{self, err, py_round};

const OPENVERSE: &str = "https://api.openverse.org/v1/audio/";
const CCMIXTER: &str = "https://ccmixter.org/api/query";
const USER_AGENT: &str = "VideoStudioAI/1.0 (local family video editor)";
const MAX_DOWNLOAD: u64 = 60 * 1024 * 1024;
const CACHE_TTL: Duration = Duration::from_secs(30 * 60);
const ALLOWED_HOSTS: &[&str] = &["jamendo.com", "freesound.org", "wikimedia.org", "ccmixter.org", "openverse.org"];

fn licenses(usage: &str) -> &'static [&'static str] {
    match usage {
        "any" => &["cc0", "pdm", "by", "by-sa"],
        _ => &["cc0", "pdm", "by", "by-sa", "by-nc", "by-nc-sa"],
    }
}

const MOODS: &[(&str, &str, &str)] = &[
    ("happy", "Happy", "happy upbeat"),
    ("chill", "Chill / Lo-fi", "lofi chill"),
    ("cinematic", "Cinematic", "cinematic epic"),
    ("emotional", "Emotional piano", "piano emotional"),
    ("acoustic", "Acoustic", "acoustic guitar"),
    ("electronic", "Electronic", "electronic dance"),
    ("hiphop", "Hip-hop beat", "hip hop beat instrumental"),
    ("ambient", "Ambient", "ambient calm"),
    ("corporate", "Vlog / Corporate", "corporate motivational"),
    ("kids", "Kids / Fun", "funny kids"),
    ("romantic", "Romantic", "romantic love"),
    ("travel", "Travel", "travel summer"),
    ("sport", "Sport / Energy", "energetic rock"),
    ("oriental", "Oriental / Persian", "oriental persian"),
    ("jazz", "Jazz", "jazz"),
    ("classical", "Classical", "classical"),
    ("suspense", "Suspense", "suspense dark"),
    ("birthday", "Celebration", "celebration party"),
];
const SFX: &[(&str, &str, &str)] = &[
    ("whoosh", "Whoosh", "whoosh"),
    ("pop", "Pop", "pop"),
    ("click", "Click", "click"),
    ("ding", "Ding", "ding bell"),
    ("applause", "Applause", "applause"),
    ("laugh", "Laugh", "laugh"),
    ("boom", "Boom", "boom explosion"),
    ("camera", "Camera shutter", "camera shutter"),
    ("typing", "Typing", "keyboard typing"),
    ("notification", "Notification", "notification"),
    ("cash", "Cash register", "cash register"),
    ("drumroll", "Drum roll", "drum roll"),
    ("swoosh", "Swoosh", "swoosh transition"),
    ("glitch", "Glitch", "glitch"),
    ("crowd", "Crowd", "crowd cheer"),
    ("nature", "Birds / Nature", "birds nature"),
    ("rain", "Rain", "rain"),
    ("heartbeat", "Heartbeat", "heartbeat"),
];

fn table_json(t: &[(&str, &str, &str)]) -> Value {
    Value::Array(t.iter().map(|(id, label, q)| json!({"id": id, "label": label, "q": q})).collect())
}

pub async fn catalog() -> Json<Value> {
    Json(json!({"moods": table_json(MOODS), "sfx": table_json(SFX), "licenses": {"any": licenses("any"), "personal": licenses("personal")}}))
}

fn client() -> &'static reqwest::Client {
    static C: OnceLock<reqwest::Client> = OnceLock::new();
    C.get_or_init(|| reqwest::Client::builder().user_agent(USER_AGENT).timeout(Duration::from_secs(20)).build().expect("a TLS client can be built"))
}

/// https on an allowed host (or a subdomain of one).
pub fn host_allowed(url: &str) -> bool {
    let Ok(u) = reqwest::Url::parse(url) else { return false };
    let host = u.host_str().unwrap_or("").to_lowercase();
    u.scheme() == "https" && ALLOWED_HOSTS.iter().any(|s| host == *s || host.ends_with(&format!(".{s}")))
}

fn license_label(code: &str, version: &str) -> String {
    let code = code.to_lowercase();
    match code.as_str() {
        "cc0" => "Public domain (CC0)".into(),
        "pdm" => "Public domain".into(),
        _ => format!("CC {} {version}", code.to_uppercase()).trim().to_owned(),
    }
}

/// GET with a few tries: Openverse is behind Cloudflare, which now and then answers 403/429/5xx or drops the connection.
async fn get(url: &str) -> Result<reqwest::Response, String> {
    let mut last = String::new();
    for attempt in 0..4u32 {
        match client().get(url).send().await {
            Ok(r) if [403, 429, 502, 503, 504].contains(&r.status().as_u16()) && attempt < 3 => {}
            Ok(r) => return Ok(r),
            Err(e) => last = e.to_string(),
        }
        tokio::time::sleep(Duration::from_millis(800 * u64::from(attempt + 1))).await;
    }
    Err(format!("network error: {last}"))
}

fn text(v: Option<&Value>, fallback: &str, max: usize) -> String {
    let s = v.filter(|x| util::py_truthy(x)).map(util::py_str).unwrap_or_else(|| fallback.to_owned());
    s.chars().take(max).collect()
}

fn or_empty(v: Option<&Value>) -> Value {
    v.filter(|x| util::py_truthy(x)).cloned().unwrap_or(json!(""))
}

/// Openverse results in the studio's shape (parsing only, so it can be tested with saved answers).
pub fn parse_openverse(data: &Value, kind: &str) -> Vec<Value> {
    let mut items = Vec::new();
    for r in data.get("results").and_then(Value::as_array).into_iter().flatten() {
        let file_url = r.get("url").filter(|x| util::py_truthy(x)).map(util::py_str).unwrap_or_default();
        if !host_allowed(&file_url) {
            continue;
        }
        let dur = r.get("duration").and_then(util::py_float).filter(|_| r.get("duration").is_some_and(util::py_truthy)).unwrap_or(0.0) / 1000.0;
        if kind == "music" && dur != 0.0 && !(20.0..=1200.0).contains(&dur) {
            continue;
        }
        let lic = r.get("license").filter(|x| util::py_truthy(x)).map(util::py_str).unwrap_or_default();
        let version = r.get("license_version").filter(|x| util::py_truthy(x)).map(util::py_str).unwrap_or_default();
        let genres: Vec<Value> = r.get("genres").and_then(Value::as_array).map(|g| g.iter().take(3).cloned().collect()).unwrap_or_default();
        items.push(json!({
            "id": format!("ov_{}", r.get("id").map(util::py_str).unwrap_or_else(|| "None".into())),
            "title": text(r.get("title"), "Untitled", 120),
            "creator": text(r.get("creator"), "Unknown", 80),
            "duration": py_round(dur, 1),
            "url": file_url,
            "page_url": or_empty(r.get("foreign_landing_url")),
            "license": lic,
            "license_label": license_label(&lic, &version),
            "license_url": or_empty(r.get("license_url")),
            "attribution": or_empty(r.get("attribution")),
            "needs_credit": lic != "cc0" && lic != "pdm",
            "commercial_ok": !lic.contains("nc"),
            "source": r.get("source").filter(|x| util::py_truthy(x)).cloned().unwrap_or(json!("openverse")),
            "genres": genres,
            "thumbnail": or_empty(r.get("thumbnail")),
        }));
    }
    items
}

/// ccMixter results in the studio's shape.
pub fn parse_ccmixter(data: &Value, usage: &str) -> Vec<Value> {
    let mut items = Vec::new();
    for r in data.as_array().into_iter().flatten() {
        let files: Vec<&Value> = r
            .get("files")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|f| f.get("download_url").map(util::py_str).unwrap_or_default().to_lowercase().ends_with(".mp3"))
            .collect();
        let Some(first) = files.first() else { continue };
        let file_url = first.get("download_url").map(util::py_str).unwrap_or_default().replacen("http://", "https://", 1);
        if !host_allowed(&file_url) {
            continue;
        }
        let lic_url = r.get("license_url").filter(|x| util::py_truthy(x)).map(util::py_str).unwrap_or_default();
        let code = if lic_url.contains("zero") {
            "cc0".to_owned()
        } else {
            lic_url
                .find("/licenses/")
                .map(|i| &lic_url[i + 10..])
                .and_then(|rest| {
                    let name: String = rest.chars().take_while(|c| c.is_ascii_lowercase() || *c == '-').collect();
                    (!name.is_empty() && rest[name.len()..].starts_with('/')).then_some(name)
                })
                .unwrap_or_else(|| "by".into())
        };
        if code.split('-').any(|p| p == "nd") || !licenses(usage).contains(&code.as_str()) {
            continue;
        }
        let title = text(r.get("upload_name"), "Untitled", usize::MAX);
        let creator = text(r.get("user_name"), "Unknown", usize::MAX);
        let ps = first.get("file_format_info").and_then(|f| f.get("ps")).filter(|x| util::py_truthy(x)).map(util::py_str).unwrap_or_default();
        let dur = parse_ps(&ps);
        let license_name = r.get("license_name").filter(|x| util::py_truthy(x)).map(util::py_str);
        items.push(json!({
            "id": format!("cc_{}", r.get("upload_id").map(util::py_str).unwrap_or_else(|| "None".into())),
            "title": title.chars().take(120).collect::<String>(),
            "creator": creator.chars().take(80).collect::<String>(),
            "duration": dur,
            "url": file_url,
            "page_url": or_empty(r.get("file_page_url")),
            "license": code,
            "license_label": license_name.clone().unwrap_or_else(|| license_label(&code, "")),
            "license_url": lic_url,
            "attribution": format!("\"{title}\" by {creator} (ccmixter.org) is licensed under {}.", license_name.unwrap_or_else(|| "CC BY".into())),
            "needs_credit": code != "cc0",
            "commercial_ok": !code.contains("nc"),
            "source": "ccmixter",
            "genres": [],
            "thumbnail": "",
        }));
    }
    items
}

/// "3:25" or "1:02:03" -> seconds (Python: re.match(r"(?:(\d+):)?(\d+):(\d+)", ps)).
fn parse_ps(ps: &str) -> f64 {
    let lead: String = ps.chars().take_while(|c| c.is_ascii_digit() || *c == ':').collect();
    let parts: Vec<&str> = lead.split(':').collect();
    let n = |s: &str| s.parse::<u64>().ok();
    let secs = match parts.as_slice() {
        [h, m, s, ..] if !h.is_empty() && !m.is_empty() && !s.is_empty() => n(h).zip(n(m)).zip(n(s)).map(|((h, m), s)| h * 3600 + m * 60 + s),
        [m, s] if !m.is_empty() && !s.is_empty() => n(m).zip(n(s)).map(|(m, s)| m * 60 + s),
        _ => None,
    };
    secs.unwrap_or(0) as f64
}

async fn openverse(q: &str, kind: &str, page: i64, usage: &str) -> Result<Vec<Value>, String> {
    let mut url = reqwest::Url::parse(OPENVERSE).expect("valid");
    {
        let mut qp = url.query_pairs_mut();
        qp.append_pair("q", q).append_pair("page", &page.to_string()).append_pair("page_size", "20").append_pair("mature", "false");
        if kind == "sfx" {
            qp.append_pair("source", "freesound").append_pair("length", "short");
        } else {
            qp.append_pair("source", "jamendo,wikimedia_audio");
        }
        qp.append_pair("license", &licenses(usage).join(","));
    }
    let resp = get(url.as_str()).await?;
    if resp.status().as_u16() == 429 {
        return Err("too many searches in a short time — wait a minute and try again".into());
    }
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let data: Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(parse_openverse(&data, kind))
}

async fn ccmixter(q: &str, page: i64, usage: &str) -> Result<Vec<Value>, String> {
    let mut url = reqwest::Url::parse(CCMIXTER).expect("valid");
    url.query_pairs_mut()
        .append_pair("f", "json")
        .append_pair("limit", "15")
        .append_pair("offset", &((page - 1) * 15).to_string())
        .append_pair("sort", "rank")
        .append_pair("tags", "instrumental")
        .append_pair("search", q)
        .append_pair("search_type", "any");
    let resp = get(url.as_str()).await?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let data: Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(parse_ccmixter(&data, usage))
}

/// Search answers kept 30 minutes per (query, kind, page, usage), as Python did.
pub type SearchCache = Mutex<HashMap<String, (Instant, Value)>>;

pub async fn search(State(st): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let kind = if q.get("kind").map(String::as_str) == Some("sfx") { "sfx" } else { "music" };
    let table = if kind == "sfx" { SFX } else { MOODS };
    let mut query: String = q.get("q").map(|s| s.trim().chars().take(100).collect()).unwrap_or_default();
    let mood = q.get("mood").cloned().unwrap_or_default();
    if query.is_empty() && !mood.is_empty() {
        query = table.iter().find(|m| m.0 == mood).map(|m| m.2.to_owned()).unwrap_or(mood);
    }
    if query.is_empty() {
        query = if kind == "music" { "happy upbeat" } else { "whoosh" }.into();
    }
    let page = match q.get("page") {
        None => 1,
        Some(p) => match p.trim().parse::<i64>() {
            Ok(n) => n,
            Err(_) => {
                return ApiError::invalid(vec![crate::media::problem(
                    "int_parsing",
                    json!(["query", "page"]),
                    "Input should be a valid integer, unable to parse string as an integer",
                    json!(p),
                )])
                .into_response();
            }
        },
    };
    let page = if page == 0 { 1 } else { page.clamp(1, 20) };
    let usage = match q.get("usage").map(String::as_str) {
        Some("any") => "any",
        _ => "personal",
    };
    let key = json!([query, kind, page, usage]).to_string();
    if let Some((at, hit)) = st.music_cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key)
        && at.elapsed() < CACHE_TTL
    {
        return Json(hit.clone()).into_response();
    }
    let (mut results, mut errors) = (Vec::new(), Vec::new());
    match openverse(&query, kind, page, usage).await {
        Ok(r) => results.extend(r),
        Err(e) => errors.push(format!("Openverse: {e}")),
    }
    if kind == "music" {
        match ccmixter(&query, page, usage).await {
            Ok(r) => results.extend(r),
            Err(e) => errors.push(format!("ccMixter: {e}")),
        }
    }
    let payload = json!({"query": query, "kind": kind, "page": page, "results": results, "errors": errors});
    if payload["results"].as_array().is_some_and(|r| !r.is_empty()) {
        st.music_cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, (Instant::now(), payload.clone()));
    }
    Json(payload).into_response()
}

/// `re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:40]` or "track".
fn slug(title: &str) -> String {
    let mut out = String::new();
    for c in if title.is_empty() { "track" } else { title }.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let s: String = out.trim_matches('_').chars().take(40).collect();
    if s.is_empty() { "track".into() } else { s }
}

async fn download(st: &AppState, url: &str, title: &str) -> Result<std::path::PathBuf, ApiError> {
    if !host_allowed(url) {
        return Err(err(StatusCode::BAD_REQUEST, "That audio host is not on the allowed list."));
    }
    let digest: String = {
        use sha1::{Digest, Sha1};
        Sha1::digest(url.as_bytes()).iter().map(|b| format!("{b:02x}")).collect::<String>()[..12].to_owned()
    };
    let dir = &st.cfg.uploads;
    let prefix = format!("music_{digest}_");
    let existing = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).find(|p| {
        p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&prefix)) && std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 1024)
    });
    if let Some(found) = existing {
        return Ok(found);
    }
    let tmp = dir.join(format!(".dl_{digest}.part"));
    let failed = |e: String| err(StatusCode::BAD_GATEWAY, format!("Download failed: {e}"));
    let result: Result<std::path::PathBuf, ApiError> = async {
        let mut req = client().get(url).timeout(Duration::from_secs(60));
        if reqwest::Url::parse(url).ok().and_then(|u| u.host_str().map(|h| h.contains("ccmixter.org"))).unwrap_or(false) {
            // ccMixter refuses hot-linked downloads without a Referer on its own site.
            req = req.header("Referer", "https://ccmixter.org/");
        }
        let resp = req.send().await.map_err(|e| failed(e.to_string()))?;
        if !resp.status().is_success() {
            return Err(failed(format!("HTTP {}", resp.status())));
        }
        if !host_allowed(resp.url().as_str()) {
            return Err(err(StatusCode::BAD_REQUEST, "The download redirected to a host that is not allowed."));
        }
        let ctype = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_lowercase();
        if !(ctype.starts_with("audio/") || ctype.contains("octet-stream") || ctype.contains("ogg")) {
            let shown = if ctype.is_empty() { "unknown".to_owned() } else { ctype.clone() };
            return Err(err(StatusCode::BAD_REQUEST, format!("Not an audio file (content-type {shown}).")));
        }
        let ext = if ctype.contains("ogg") {
            ".ogg"
        } else if ctype.contains("wav") {
            ".wav"
        } else if ctype.contains("flac") {
            ".flac"
        } else {
            ".mp3"
        };
        let mut file = tokio::fs::File::create(&tmp).await.map_err(|e| failed(e.to_string()))?;
        let mut size: u64 = 0;
        let mut resp = resp;
        while let Some(chunk) = resp.chunk().await.map_err(|e| failed(e.to_string()))? {
            size += chunk.len() as u64;
            if size > MAX_DOWNLOAD {
                return Err(err(StatusCode::BAD_REQUEST, "The audio file is larger than 60 MB."));
            }
            file.write_all(&chunk).await.map_err(|e| failed(e.to_string()))?;
        }
        file.flush().await.map_err(|e| failed(e.to_string()))?;
        if size < 1024 {
            return Err(err(StatusCode::BAD_REQUEST, "The download was empty."));
        }
        let final_path = dir.join(format!("music_{digest}_{}{ext}", slug(title)));
        tokio::fs::rename(&tmp, &final_path).await.map_err(|e| failed(e.to_string()))?;
        Ok(final_path)
    }
    .await;
    let _ = tokio::fs::remove_file(&tmp).await;
    result
}

pub async fn fetch(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let run = async {
        let v = util::body_json(&body)?;
        let Some(url) = v.get("url").and_then(Value::as_str) else { return Err(util::missing_field("url", &v)) };
        let title = v.get("title").and_then(Value::as_str).unwrap_or("");
        let path = download(&st, url, title).await?;
        let info = crate::media::probe(&st.cfg, &path).await.map_err(|e| err(StatusCode::BAD_GATEWAY, format!("Download failed: {e}")))?;
        Ok::<_, ApiError>(
            Json(json!({
                "path": path.to_string_lossy(),
                "name": path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                "duration": info.duration,
                "url": stream_url(&path),
            }))
            .into_response(),
        )
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsing_matches_python() {
        // Saved answers and Python's own parse of them (rust/scripts/music_fixtures.py writes this file).
        let fx: Value = serde_json::from_str(include_str!("../data/test_music_fixtures.json")).unwrap();
        for case in fx["openverse"].as_array().unwrap() {
            assert_eq!(parse_openverse(&case["answer"], case["kind"].as_str().unwrap()), case["python"].as_array().unwrap().clone());
        }
        for case in fx["ccmixter"].as_array().unwrap() {
            assert_eq!(parse_ccmixter(&case["answer"], case["usage"].as_str().unwrap()), case["python"].as_array().unwrap().clone());
        }
        for case in fx["slug"].as_array().unwrap() {
            assert_eq!(slug(case[0].as_str().unwrap()), case[1].as_str().unwrap());
        }
    }

    #[test]
    fn hosts() {
        assert!(host_allowed("https://prod-1.storage.jamendo.com/a.mp3"));
        assert!(!host_allowed("http://jamendo.com/a.mp3"), "https only");
        assert!(!host_allowed("https://evil-jamendo.com/a.mp3"));
        assert!(!host_allowed("https://jamendo.com.evil.org/a.mp3"));
        assert_eq!(parse_ps("3:25"), 205.0);
        assert_eq!(parse_ps("1:02:03"), 3723.0);
        assert_eq!(parse_ps("x"), 0.0);
    }
}
