//! Saved AI settings: the user's providers, which provider or model answers each task, and a few preferences
//! (a port of `backend/ai/store.py`; the same `ai_settings.json`, which Python still reads).
//!
//! A *provider* is any HTTP server speaking one of three protocols: `openai` (llama.cpp server, Ollama, LM Studio,
//! vLLM, OpenRouter, OpenAI ...), `acestep` (an ace-server, music) or `a1111` (Stable Diffusion WebUI / Forge,
//! pictures). Each *task* has a route: `{source: auto | local | provider, provider_id, model, local_model, fallback}`.
//!
//! The file holds API keys: it is written through a temporary file with mode 0600, and what the browser sees never
//! contains a key, only `has_key` and the last four characters. Every call reads the file again (Python reads it the
//! same way), so a change made here is seen by Python at once; one lock keeps two writes here from mixing.

use std::sync::{Mutex, OnceLock};

use serde_json::{Map, Value, json};

use crate::config::Config;
use crate::util::{py_max, py_min, py_str, py_to_float, py_truthy};

fn tables() -> &'static Value {
    super::tables()
}

/// The tasks that can be routed, in the order the UI shows them.
pub fn tasks() -> Vec<String> {
    tables()["tasks"].as_array().into_iter().flatten().filter_map(|t| t.as_str().map(str::to_owned)).collect()
}

/// The tasks a protocol can serve.
pub fn protocol_tasks(protocol: &str) -> Vec<String> {
    tables()["protocol_tasks"][protocol].as_array().into_iter().flatten().filter_map(|t| t.as_str().map(str::to_owned)).collect()
}

fn lock() -> &'static Mutex<()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(()))
}

/// A bad provider or route; the text is safe to show.
#[derive(Debug)]
pub struct ProviderError(pub String);

fn bad<T>(msg: impl Into<String>) -> Result<T, ProviderError> {
    Err(ProviderError(msg.into()))
}

fn default_route() -> Value {
    json!({"source": "auto", "provider_id": "", "model": "", "local_model": "", "fallback": ""})
}

fn empty() -> Map<String, Value> {
    let routes: Map<String, Value> = tasks().into_iter().map(|t| (t, default_route())).collect();
    json!({"version": 1, "providers": [], "routes": routes, "prefs": {"keep_alive_min": 5, "serve_enabled": false, "serve_key": ""}})
        .as_object()
        .cloned()
        .unwrap_or_default()
}

/// The settings as saved, completed with defaults (store._load).
pub fn load(cfg: &Config) -> Map<String, Value> {
    let path = cfg.root.join("ai_settings.json");
    let Some(data) = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).and_then(|v| v.as_object().cloned())
    else {
        return empty();
    };
    let mut base = empty();
    let providers: Vec<Value> = data
        .get("providers")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|p| p.is_object() && p.get("id").is_some_and(py_truthy))
        .cloned()
        .collect();
    base.insert("providers".into(), Value::Array(providers));
    for task in tasks() {
        if let Some(route) = data.get("routes").and_then(|r| r.get(&task)).and_then(Value::as_object)
            && let Some(slot) = base["routes"][&task].as_object_mut()
        {
            for (k, v) in slot.iter_mut() {
                *v = json!(route.get(k).filter(|x| py_truthy(x)).map(py_str).unwrap_or_default());
            }
        }
    }
    if let Some(prefs) = data.get("prefs").and_then(Value::as_object)
        && let Some(slot) = base["prefs"].as_object_mut()
    {
        for (k, v) in prefs {
            slot.insert(k.clone(), v.clone());
        }
    }
    base
}

/// Writes the settings through a temporary file, readable by this user only (store._save).
fn save(cfg: &Config, data: &Map<String, Value>) -> std::io::Result<()> {
    use std::io::Write;
    let path = cfg.root.join("ai_settings.json");
    let tmp = path.with_extension("tmp");
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut f = options.open(&tmp)?;
    f.write_all(&crate::util::pretty(&Value::Object(data.clone())))?;
    drop(f);
    std::fs::rename(&tmp, &path)?;
    std::fs::set_permissions(&path, crate::util::private_permissions())
}

/// Python's `urlparse` pieces the checks need: (scheme, netloc, path), with Python's scheme rule.
fn split_url(text: &str) -> (String, String, String) {
    let cleaned: String = text.chars().filter(|c| !matches!(c, '\t' | '\r' | '\n')).collect();
    let mut rest = cleaned.as_str();
    let mut scheme = String::new();
    if let Some(i) = rest.find(':') {
        let cand = &rest[..i];
        if cand.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            && cand.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
        {
            scheme = cand.to_ascii_lowercase();
            rest = &rest[i + 1..];
        }
    }
    let mut netloc = String::new();
    if let Some(after) = rest.strip_prefix("//") {
        let end = after.find(['/', '?', '#']).unwrap_or(after.len());
        netloc = after[..end].to_owned();
        rest = &after[end..];
    }
    let path_end = rest.find(['?', '#']).unwrap_or(rest.len());
    (scheme, netloc, rest[..path_end].to_owned())
}

/// A clean base address for a provider, or the reason it is refused (store.normalize_url). Only http and https;
/// a bare OpenAI-style host gets `/v1`, where every server of that family keeps its API.
pub fn normalize_url(raw: &str, protocol: &str) -> Result<String, ProviderError> {
    let mut text = raw.trim().to_owned();
    if text.is_empty() {
        return bad("Enter the provider's address, e.g. http://192.168.1.50:8080");
    }
    if !text.contains("://") {
        text = format!("http://{text}");
    }
    let (scheme, netloc, path) = split_url(&text);
    if scheme != "http" && scheme != "https" {
        return bad("The address must start with http:// or https://");
    }
    let (userinfo, hostinfo) = match netloc.rsplit_once('@') {
        Some((u, h)) => (Some(u), h),
        None => (None, netloc.as_str()),
    };
    let (host, port) = match hostinfo.split_once('[') {
        Some((_, bracketed)) => {
            let (h, tail) = bracketed.split_once(']').unwrap_or((bracketed, ""));
            (h.to_lowercase(), tail.split_once(':').map(|(_, p)| p.to_owned()).unwrap_or_default())
        }
        None => {
            let (h, p) = hostinfo.split_once(':').unwrap_or((hostinfo, ""));
            (h.to_lowercase(), p.to_owned())
        }
    };
    let host_ok = !host.is_empty()
        && (host.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
            || host.chars().all(|c| c.is_ascii_hexdigit() || ":.".contains(c)));
    if !host_ok {
        return bad("The address has no valid host name");
    }
    if !port.is_empty() && !(port.chars().all(|c| c.is_ascii_digit()) && port.parse::<u32>().is_ok_and(|p| p <= 65535)) {
        return bad("The port in the address is not valid");
    }
    if let Some(u) = userinfo {
        let (name, pass) = u.split_once(':').map_or((u, ""), |(a, b)| (a, b));
        if !name.is_empty() || !pass.is_empty() {
            return bad("Put the key in the API key field, not inside the address");
        }
    }
    let mut path = path.trim_end_matches('/').to_owned();
    if protocol == "openai" && path.is_empty() {
        path = "/v1".into();
    }
    Ok(format!("{scheme}://{netloc}{path}"))
}

fn clean_headers(raw: &Value) -> Result<Value, ProviderError> {
    if !py_truthy(raw) {
        return Ok(json!({}));
    }
    let Some(map) = raw.as_object() else { return bad("Extra headers must be name/value pairs") };
    let mut out = Map::new();
    for (key, value) in map.iter().take(12) {
        let (name, val) = (key.trim().to_owned(), py_str(value).trim().to_owned());
        if name.is_empty() {
            continue;
        }
        if !(1..=64).contains(&name.len()) || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
            return bad(format!("'{name}' is not a valid header name"));
        }
        if val.contains('\r') || val.contains('\n') || val.chars().count() > 2000 {
            return bad(format!("The value of header '{name}' is not valid"));
        }
        out.insert(name, json!(val));
    }
    Ok(Value::Object(out))
}

/// `"p_" + secrets.token_hex(4)`.
fn new_id() -> String {
    format!("p_{}", crate::util::random_id(8))
}

/// `secrets.token_urlsafe(24)`: 24 random bytes in URL-safe base64 without padding (32 characters).
fn token_urlsafe() -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let hex = crate::random_hex(24).unwrap_or_else(|_| crate::util::random_id(48));
    let bytes: Vec<u8> = (0..24).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap_or(0)).collect();
    bytes
        .chunks(3)
        .flat_map(|c| {
        let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        [18, 12, 6, 0].map(|s| ABC[((n >> s) & 63) as usize] as char)
        })
        .collect()
}

/// A provider record from form values over the saved one (store._validate).
fn validate(data: &Map<String, Value>, prev: Option<&Map<String, Value>>) -> Result<Map<String, Value>, ProviderError> {
    let empty = Map::new();
    let prev = prev.unwrap_or(&empty);
    let pick = |k: &str, d: Value| data.get(k).or_else(|| prev.get(k)).cloned().unwrap_or(d);
    let protocol = py_str(&pick("protocol", json!("openai"))).trim().to_owned();
    if !tables()["protocols"].as_array().is_some_and(|p| p.iter().any(|x| x == &json!(protocol))) {
        return bad(format!("Unknown protocol '{protocol}'"));
    }
    let name = py_str(&pick("name", json!(""))).trim().to_owned();
    if name.is_empty() || name.chars().count() > 60 {
        return bad("Give the provider a name (up to 60 characters)");
    }
    let base_url = normalize_url(&py_str(&pick("base_url", json!(""))), &protocol)?;
    let timeout = py_to_float(&pick("timeout", json!(120))).map_err(|_| ProviderError("Timeout must be a number of seconds".into()))?;
    let mut api_key = prev.get("api_key").cloned().unwrap_or(json!(""));
    if let Some(k) = data.get("api_key").filter(|k| !k.is_null()) {
        let key = py_str(k).trim().to_owned();
        if key.contains('\r') || key.contains('\n') {
            return bad("The API key contains a line break");
        }
        api_key = json!(key);
    }
    let headers = match data.get("headers") {
        Some(h) => clean_headers(h)?,
        None => prev.get("headers").cloned().unwrap_or(json!({})),
    };
    let id = prev.get("id").filter(|v| py_truthy(v)).cloned().unwrap_or_else(|| json!(new_id()));
    let notes: String = py_str(&pick("notes", json!(""))).chars().take(300).collect();
    Ok(json!({
        "id": id,
        "name": name,
        "protocol": protocol,
        "base_url": base_url,
        "api_key": api_key,
        "headers": headers,
        "verify_tls": py_truthy(&pick("verify_tls", json!(true))),
        "timeout": py_min(1800.0, py_max(5.0, timeout)),
        "enabled": py_truthy(&pick("enabled", json!(true))),
        "notes": notes,
    })
    .as_object()
    .cloned()
    .unwrap_or_default())
}

/// The provider as the browser may see it: no key, no header values (store.public_provider).
pub fn public_provider(p: &Map<String, Value>) -> Value {
    let mut out: Map<String, Value> =
        p.iter().filter(|(k, _)| *k != "api_key" && *k != "headers").map(|(k, v)| (k.clone(), v.clone())).collect();
    let key = p.get("api_key").map(py_str).unwrap_or_default();
    let n = key.chars().count();
    out.insert("has_key".into(), json!(!key.is_empty()));
    let hint = if n >= 8 {
        format!("…{}", key.chars().skip(n - 4).collect::<String>())
    } else if key.is_empty() {
        String::new()
    } else {
        "set".into()
    };
    out.insert("key_hint".into(), json!(hint));
    let mut names: Vec<String> = p.get("headers").and_then(Value::as_object).map(|h| h.keys().cloned().collect()).unwrap_or_default();
    names.sort();
    out.insert("header_names".into(), json!(names));
    out.insert("tasks".into(), json!(protocol_tasks(&p.get("protocol").map(py_str).unwrap_or_default())));
    Value::Object(out)
}

fn providers_of(state: &Map<String, Value>) -> Vec<Map<String, Value>> {
    state.get("providers").and_then(Value::as_array).into_iter().flatten().filter_map(|p| p.as_object().cloned()).collect()
}

pub fn list_providers(cfg: &Config) -> Vec<Value> {
    providers_of(&load(cfg)).iter().map(public_provider).collect()
}

/// The full record (with its key), server side only.
pub fn get_provider(cfg: &Config, id: &str) -> Option<Map<String, Value>> {
    providers_of(&load(cfg)).into_iter().find(|p| p.get("id").and_then(Value::as_str) == Some(id))
}

fn io(e: std::io::Error) -> ProviderError {
    ProviderError(e.to_string())
}

pub fn add_provider(cfg: &Config, data: &Map<String, Value>) -> Result<Value, ProviderError> {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut state = load(cfg);
    let record = validate(data, None)?;
    if let Some(list) = state.get_mut("providers").and_then(Value::as_array_mut) {
        list.push(Value::Object(record.clone()));
    }
    save(cfg, &state).map_err(io)?;
    Ok(public_provider(&record))
}

pub fn update_provider(cfg: &Config, id: &str, data: &Map<String, Value>) -> Result<Value, ProviderError> {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut state = load(cfg);
    let list =
        state.get_mut("providers").and_then(Value::as_array_mut).ok_or_else(|| ProviderError("That provider no longer exists".into()))?;
    let Some(slot) = list.iter_mut().find(|p| p.get("id").and_then(Value::as_str) == Some(id)) else {
        return bad("That provider no longer exists");
    };
    let record = validate(data, slot.as_object())?;
    *slot = Value::Object(record.clone());
    save(cfg, &state).map_err(io)?;
    Ok(public_provider(&record))
}

/// Removes a provider; every route that pointed at it goes back to auto (and loses it as fallback).
pub fn delete_provider(cfg: &Config, id: &str) -> std::io::Result<()> {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut state = load(cfg);
    if let Some(list) = state.get_mut("providers").and_then(Value::as_array_mut) {
        list.retain(|p| p.get("id").and_then(Value::as_str) != Some(id));
    }
    if let Some(routes) = state.get_mut("routes").and_then(Value::as_object_mut) {
        for route in routes.values_mut() {
            if route["provider_id"] == json!(id) {
                *route = default_route();
            }
            if route["fallback"] == json!(id) {
                route["fallback"] = json!("");
            }
        }
    }
    save(cfg, &state)
}

pub fn get_routes(cfg: &Config) -> Map<String, Value> {
    load(cfg).get("routes").and_then(Value::as_object).cloned().unwrap_or_default()
}

/// Checks and saves the route of one task (store.set_route).
pub fn set_route(cfg: &Config, task: &str, route: &Map<String, Value>) -> Result<Value, ProviderError> {
    if !tasks().iter().any(|t| t == task) {
        return bad(format!("Unknown task '{task}'"));
    }
    let text = |k: &str, d: &str| route.get(k).filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| d.to_owned());
    let source = route.get("source").map(py_str).unwrap_or_else(|| "auto".into());
    if !matches!(source.as_str(), "auto" | "local" | "provider") {
        return bad("source must be auto, local or provider");
    }
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut state = load(cfg);
    let known = providers_of(&state);
    let find = |id: &str| known.iter().find(|p| p.get("id").and_then(Value::as_str) == Some(id));
    let (provider_id, fallback) = (text("provider_id", ""), text("fallback", ""));
    if source == "provider" {
        let Some(prov) = find(&provider_id) else { return bad("Choose a provider for this task") };
        if !protocol_tasks(&prov.get("protocol").map(py_str).unwrap_or_default()).iter().any(|t| t == task) {
            return bad(format!("'{}' cannot do the {task} task", prov.get("name").map(py_str).unwrap_or_default()));
        }
    }
    if !fallback.is_empty() {
        let ok =
            find(&fallback).is_some_and(|fb| protocol_tasks(&fb.get("protocol").map(py_str).unwrap_or_default()).iter().any(|t| t == task));
        if !ok {
            return bad("The fallback provider cannot do this task");
        }
    }
    let clean = json!({
        "source": source,
        "provider_id": if source == "provider" { provider_id } else { String::new() },
        "model": text("model", "").chars().take(200).collect::<String>(),
        "local_model": text("local_model", "").chars().take(80).collect::<String>(),
        "fallback": fallback,
    });
    if let Some(routes) = state.get_mut("routes").and_then(Value::as_object_mut) {
        routes.insert(task.to_owned(), clean.clone());
    }
    save(cfg, &state).map_err(io)?;
    Ok(clean)
}

pub fn get_prefs(cfg: &Config) -> Map<String, Value> {
    load(cfg).get("prefs").and_then(Value::as_object).cloned().unwrap_or_default()
}

/// Changes the preferences given (store.set_prefs): keep-alive minutes (0..120), serving on/off (a key is made the
/// first time), a fresh key on request, the folders searched for other programs' models.
pub fn set_prefs(cfg: &Config, changes: &Map<String, Value>) -> std::io::Result<Map<String, Value>> {
    let _g = lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut state = load(cfg);
    let prefs = state.get_mut("prefs").and_then(Value::as_object_mut).expect("load always has prefs");
    if let Some(v) = changes.get("keep_alive_min").and_then(Value::as_i64) {
        prefs.insert("keep_alive_min".into(), json!(v.clamp(0, 120)));
    }
    if let Some(v) = changes.get("serve_enabled") {
        let on = py_truthy(v);
        prefs.insert("serve_enabled".into(), json!(on));
        if on && !prefs.get("serve_key").is_some_and(py_truthy) {
            prefs.insert("serve_key".into(), json!(format!("vs-{}", token_urlsafe())));
        }
    }
    if let Some(list) = changes.get("model_folders").and_then(Value::as_array) {
        // Folders to look for other programs' models in: absolute, existing, each once.
        let home = std::env::var("HOME").unwrap_or_default();
        let mut dirs: Vec<String> = Vec::new();
        for raw in list.iter().filter_map(Value::as_str).map(str::trim) {
            let full = raw.strip_prefix("~/").map_or_else(|| raw.to_owned(), |rest| format!("{home}/{rest}"));
            let path = std::path::Path::new(&full);
            if path.is_absolute() && path.is_dir() && !dirs.contains(&full) {
                dirs.push(full);
            }
        }
        dirs.truncate(20);
        prefs.insert("model_folders".into(), json!(dirs));
    }
    if changes.get("rotate_serve_key").is_some_and(py_truthy) {
        prefs.insert("serve_key".into(), json!(format!("vs-{}", token_urlsafe())));
    }
    let out = prefs.clone();
    save(cfg, &state)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses() {
        // Python: store.normalize_url on the same inputs.
        let ok = |raw: &str, proto: &str| normalize_url(raw, proto).map_err(|e| e.0);
        assert_eq!(ok("192.168.1.50:8080", "openai").as_deref(), Ok("http://192.168.1.50:8080/v1"));
        assert_eq!(ok(" HTTPS://Api.Example.com/v1/ ", "openai").as_deref(), Ok("https://Api.Example.com/v1"));
        assert_eq!(ok("http://h:8080/x?q=1#f", "acestep").as_deref(), Ok("http://h:8080/x"));
        assert_eq!(ok("ftp://h", "openai"), Err("The address must start with http:// or https://".into()));
        assert_eq!(ok("http://h:99999", "openai"), Err("The port in the address is not valid".into()));
        assert_eq!(ok("http://u:p@h", "openai"), Err("Put the key in the API key field, not inside the address".into()));
        assert_eq!(ok("http://[::1]:8080", "openai").as_deref(), Ok("http://[::1]:8080/v1"));
        assert_eq!(token_urlsafe().len(), 32);
    }
}
