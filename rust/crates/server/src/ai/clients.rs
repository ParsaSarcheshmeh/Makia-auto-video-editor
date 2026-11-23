//! Talking to AI servers over HTTP (a port of the connection half of `backend/ai/clients.py`; the chat calls
//! themselves move here with the runtimes).
//!
//! Two things exist because of real networks:
//! * local addresses skip the proxy: many machines export an HTTP proxy for the whole shell, and a request for
//!   192.168.1.50 or localhost sent through it fails, so private hosts are reached directly while hosted providers
//!   still go through the proxy settings;
//! * friendly errors: connection refused, a wrong key and a bad certificate become one sentence a person can act on.

use std::net::IpAddr;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::util::py_str;

/// Everything needed to reach one server.
pub struct Conn {
    pub base_url: String,
    pub api_key: String,
    pub headers: Vec<(String, String)>,
    pub verify_tls: bool,
    pub timeout: f64,
    pub protocol: String,
    pub label: String,
}

fn in_v4(ip: std::net::Ipv4Addr, net: [u8; 4], bits: u32) -> bool {
    let mask = if bits == 0 { 0 } else { u32::MAX << (32 - bits) };
    (u32::from(ip) & mask) == (u32::from_be_bytes(net) & mask)
}

fn in_v6(ip: std::net::Ipv6Addr, net: [u16; 8], bits: u32) -> bool {
    let (a, b) = (u128::from(ip), u128::from(std::net::Ipv6Addr::from(net)));
    let mask = if bits == 0 { 0 } else { u128::MAX << (128 - bits) };
    (a & mask) == (b & mask)
}

/// Python's `ipaddress` view of "private, loopback or link-local".
fn ip_private(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let nets: [([u8; 4], u32); 14] = [
                ([0, 0, 0, 0], 8), ([10, 0, 0, 0], 8), ([127, 0, 0, 0], 8), ([169, 254, 0, 0], 16), ([172, 16, 0, 0], 12),
                ([192, 0, 0, 0], 29), ([192, 0, 0, 170], 31), ([192, 0, 2, 0], 24), ([192, 168, 0, 0], 16), ([198, 18, 0, 0], 15),
                ([198, 51, 100, 0], 24), ([203, 0, 113, 0], 24), ([240, 0, 0, 0], 4), ([255, 255, 255, 255], 32),
            ];
            nets.iter().any(|(n, b)| in_v4(v4, *n, *b))
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                return ip_private(IpAddr::V4(v4));
            }
            let nets: [([u16; 8], u32); 8] = [
                ([0, 0, 0, 0, 0, 0, 0, 1], 128), ([0; 8], 128), ([0x64, 0xff9b, 1, 0, 0, 0, 0, 0], 48), ([0x100, 0, 0, 0, 0, 0, 0, 0], 64),
                ([0x2001, 0xdb8, 0, 0, 0, 0, 0, 0], 32), ([0x2001, 0, 0, 0, 0, 0, 0, 0], 23), ([0xfc00, 0, 0, 0, 0, 0, 0, 0], 7), ([0xfe80, 0, 0, 0, 0, 0, 0, 0], 10),
            ];
            nets.iter().any(|(n, b)| in_v6(v6, *n, *b))
        }
    }
}

/// Loopback, home network and link-local addresses, and plain local names (clients.is_private_host).
pub fn is_private_host(host: &str) -> bool {
    let host = host.trim_matches(|c| c == '[' || c == ']').to_lowercase();
    match host.parse::<IpAddr>() {
        Ok(ip) => ip_private(ip),
        Err(_) => host == "localhost" || [".local", ".lan", ".internal", ".home.arpa"].iter().any(|s| host.ends_with(s)) || !host.contains('.'),
    }
}

fn host_of(url: &str) -> (String, String) {
    let after = url.split_once("://").map_or(url, |(_, r)| r);
    let netloc = after.split(['/', '?', '#']).next().unwrap_or("").to_owned();
    let hostinfo = netloc.rsplit_once('@').map_or(netloc.as_str(), |(_, h)| h);
    let host = if let Some(rest) = hostinfo.strip_prefix('[') { rest.split(']').next().unwrap_or("").to_owned() } else { hostinfo.split(':').next().unwrap_or("").to_owned() };
    (host.to_lowercase(), netloc)
}

fn client(conn: &Conn, timeout: Option<f64>) -> Result<reqwest::Client, String> {
    let t = timeout.unwrap_or(conn.timeout).max(0.001);
    let mut b = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs_f64(t.min(15.0)))
        .read_timeout(Duration::from_secs_f64(t))
        .danger_accept_invalid_certs(!conn.verify_tls);
    if is_private_host(&host_of(&conn.base_url).0) {
        b = b.no_proxy();
    }
    b.build().map_err(|e| e.to_string())
}

fn headers(conn: &Conn) -> reqwest::header::HeaderMap {
    let mut h = reqwest::header::HeaderMap::new();
    for (k, v) in &conn.headers {
        if let (Ok(name), Ok(value)) = (reqwest::header::HeaderName::from_bytes(k.as_bytes()), reqwest::header::HeaderValue::from_str(v)) {
            h.insert(name, value);
        }
    }
    if !conn.api_key.is_empty()
        && !conn.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("authorization"))
        && let Ok(v) = reqwest::header::HeaderValue::from_str(&format!("Bearer {}", conn.api_key))
    {
        h.insert(reqwest::header::AUTHORIZATION, v);
    }
    h
}

/// The provider's own error text from a failed reply (clients._error_detail).
fn error_detail(body: &str) -> String {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    match parsed {
        Some(Value::Object(data)) => {
            let err = data.get("error").cloned().unwrap_or(Value::Object(data));
            let msg = match &err {
                Value::Object(m) => m.get("message").map(py_str).unwrap_or_else(|| "None".into()),
                other => py_str(other),
            };
            msg.chars().take(200).collect()
        }
        _ => body.chars().take(200).collect(),
    }
}

enum Failure {
    Request(reqwest::Error),
    Status(u16, String),
    Other(String),
}

/// One actionable sentence for a failed request (clients.explain).
fn explain(f: &Failure, conn: &Conn) -> String {
    let name = if conn.label.is_empty() { host_of(&conn.base_url).1 } else { conn.label.clone() };
    match f {
        Failure::Request(e) if e.is_timeout() && e.is_connect() => format!("{name} did not answer in time. Is it switched on and on the same Wi-Fi?"),
        Failure::Request(e) if e.is_timeout() => format!("{name} took too long to reply (the model may still be loading). Try again, or raise its timeout."),
        Failure::Request(e) if e.is_connect() => {
            let mut text = e.to_string();
            let mut src: Option<&dyn std::error::Error> = std::error::Error::source(e);
            while let Some(s) = src {
                text.push(' ');
                text.push_str(&s.to_string());
                src = s.source();
            }
            let up = text.to_uppercase();
            if up.contains("CERTIFICATE") || up.contains("SSL") || up.contains("TLS") {
                format!("{name} uses a certificate this computer does not trust. For a home server with a self-signed certificate, turn off 'Verify certificate' on the provider.")
            } else {
                format!("Can't reach {name}. Check the address, that the server is running, and that a firewall is not blocking it.")
            }
        }
        Failure::Status(code, body) => {
            let detail = error_detail(body);
            match code {
                401 | 403 => format!("{name} refused the API key ({code}). Check the key on the provider."),
                404 => format!("{name} does not have that endpoint or model (404). {detail}").trim().to_owned(),
                429 => format!("{name} says you are sending too many requests (429). Wait a moment."),
                _ => format!("{name} returned an error ({code}). {detail}").trim().to_owned(),
            }
        }
        Failure::Request(e) => format!("{name}: {e}"),
        Failure::Other(e) => format!("{name}: {e}"),
    }
}

/// GET `path` under the provider's address; the parsed JSON reply.
async fn get_json(conn: &Conn, path: &str, timeout: f64) -> Result<Value, Failure> {
    let c = client(conn, Some(timeout)).map_err(Failure::Other)?;
    let resp = c.get(format!("{}{path}", conn.base_url.trim_end_matches('/'))).headers(headers(conn)).send().await.map_err(Failure::Request)?;
    let status = resp.status().as_u16();
    let body = resp.text().await.map_err(Failure::Request)?;
    if status >= 400 {
        return Err(Failure::Status(status, body));
    }
    serde_json::from_str(&body).map_err(|e| Failure::Other(e.to_string()))
}

/// The model names an OpenAI-style server lists, sorted and without duplicates (clients.list_models).
pub async fn list_models(conn: &Conn) -> Result<Vec<String>, String> {
    let data = get_json(conn, "/models", 15.0).await.map_err(|f| explain(&f, conn))?;
    let items = if data.is_object() { data.get("data").cloned().unwrap_or(Value::Null) } else { data };
    let mut ids: Vec<String> = items
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| m.is_object())
        .map(|m| {
            let pick = ["id", "name", "model"].iter().find_map(|k| m.get(*k).filter(|v| crate::util::py_truthy(v)).cloned()).unwrap_or(Value::Null);
            py_str(&pick)
        })
        .filter(|i| !i.is_empty() && i != "None")
        .collect();
    ids.sort();
    ids.dedup();
    Ok(ids)
}

/// Checks a provider is reachable and reports what it offers; never fails (clients.probe).
pub async fn probe(conn: &Conn) -> Value {
    let started = Instant::now();
    let ms = |s: Instant| s.elapsed().as_millis() as u64;
    let failed = |message: String| json!({"ok": false, "ms": ms(started), "models": [], "message": message});
    match conn.protocol.as_str() {
        "openai" => match list_models(conn).await {
            Ok(models) => {
                let n = models.len();
                json!({"ok": true, "ms": ms(started), "models": models.into_iter().take(200).collect::<Vec<_>>(),
                       "message": format!("Connected, {n} model{} available", if n != 1 { "s" } else { "" })})
            }
            Err(e) => failed(e),
        },
        "acestep" => match get_json(conn, "/props", 15.0).await {
            Ok(data) => {
                let models = data.get("models").cloned().unwrap_or(json!({}));
                let list = |k: &str| models.get(k).and_then(Value::as_array).cloned().unwrap_or_default();
                let (dit, lm) = (list("dit"), list("lm"));
                let mut names: Vec<String> = dit.iter().chain(lm.iter()).map(py_str).collect();
                names.sort();
                json!({"ok": true, "ms": ms(started), "models": names, "message": format!("Connected to ACE-Step, {} music model(s)", dit.len())})
            }
            Err(f) => failed(explain(&f, conn)),
        },
        "a1111" => match get_json(conn, "/sdapi/v1/sd-models", 15.0).await {
            Ok(data) => {
                let names: Vec<String> = data
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|m| ["title", "model_name"].iter().find_map(|k| m.get(*k).filter(|v| crate::util::py_truthy(v)).map(py_str)))
                    .take(100)
                    .collect();
                json!({"ok": true, "ms": ms(started), "models": names, "message": "Connected to Stable Diffusion WebUI"})
            }
            Err(f) => failed(explain(&f, conn)),
        },
        other => json!({"ok": false, "ms": 0, "models": [], "message": format!("Unknown protocol {other}")}),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_hosts() {
        for h in ["127.0.0.1", "192.168.1.50", "10.2.3.4", "172.20.0.1", "[::1]", "fe80::1", "localhost", "nas.local", "gpubox"] {
            assert!(is_private_host(h), "{h}");
        }
        for h in ["8.8.8.8", "api.openai.com", "100.64.0.1", "2606:4700::1111"] {
            assert!(!is_private_host(h), "{h}");
        }
    }
}
