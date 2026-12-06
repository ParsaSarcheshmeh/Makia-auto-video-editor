//! Home-network sharing: who may use the studio from another device, the family PIN, and share links.
//!
//! A port of `backend/sharing.py`, working on the same `settings.json`, so turning sharing on, the PIN and the share
//! links carry over between the two, and a family member's login cookie stays valid.
//!
//! The gate (`gate`, in front of every request):
//! * a request from this computer (loopback) is the **owner** and always passes;
//! * `/ai/v1/...` passes when "serve my local models to my other devices" is on (that gateway checks its own key);
//! * anyone else is a **guest**: refused while sharing is off; with a PIN set, also refused until logged in, except for
//!   the public paths (share links, the login itself, health);
//! * a guest who passes is marked (`Guest` in the request), and every route shows guests the smaller file view (only
//!   the studio's own folders, see `media::resolve_media_path`) and refuses them the owner-only changes.
//!
//! Stored in settings.json: `secret` (random, signs login cookies), `lan_enabled`, `pin_hash` + `pin_salt` (PBKDF2-SHA256,
//! 200 000 rounds, salted), `shares` ({token: {path, name, title, created}}). The cookie is HMAC(secret, pin_hash), so
//! changing the PIN logs every device out.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{ConnectInfo, Path as UrlPath, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{Html, IntoResponse, Response};
use hmac::{Hmac, Mac};
use serde_json::{Value, json};
use sha2::Sha256;

use crate::media::{self, ApiError};
use crate::{AppState, is_owner};

pub const COOKIE: &str = "vs_family";
/// Paths a guest may open without the PIN cookie (as in sharing.py).
const PUBLIC_PREFIXES: &[&str] = &["/watch/", "/api/share/file/", "/api/share/login", "/api/health", "/health", "/login", "/pair/"];
const PIN_ROUNDS: u32 = 200_000;

/// Set on every request by `gate`: true for a device on the home network.
#[derive(Clone, Copy, Debug, Default)]
pub struct Guest(pub bool);

/// Reads and writes settings.json. Reads are cached until the file changes (one `stat` per request), because the gate
/// asks on every request and scrubbing a video sends dozens per second.
#[derive(Default)]
pub struct Settings {
    cache: Mutex<Option<(SystemTime, u64, Value)>>,
    write: Mutex<()>,
    login_tries: Mutex<HashMap<String, Vec<Instant>>>,
}

pub(crate) fn path_of(st: &AppState) -> PathBuf {
    st.cfg.root.join("settings.json")
}

impl Settings {
    fn read_file(path: &Path) -> Value {
        std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}))
    }

    /// The current settings, with `secret`, `lan_enabled` and `shares` made on first use (and saved), as Python did.
    pub fn get(&self, path: &Path) -> Value {
        let stamp = std::fs::metadata(path).ok().map(|m| (m.modified().unwrap_or(UNIX_EPOCH), m.len()));
        if let Some((t, n)) = stamp {
            let cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((ct, cn, v)) = cache.as_ref()
                && *ct == t
                && *cn == n
            {
                return v.clone();
            }
        }
        let mut data = Self::read_file(path);
        if data.get("secret").and_then(Value::as_str).is_none_or(str::is_empty) {
            data = self.update(path, |d| {
                if d.get("secret").and_then(Value::as_str).is_none_or(str::is_empty) {
                    d["secret"] = json!(crate::random_hex(32).unwrap_or_default());
                    if d.get("lan_enabled").is_none() {
                        d["lan_enabled"] = json!(false);
                    }
                    if d.get("shares").is_none() {
                        d["shares"] = json!({});
                    }
                }
            });
        }
        if let Some((t, n)) = std::fs::metadata(path).ok().map(|m| (m.modified().unwrap_or(UNIX_EPOCH), m.len())) {
            *self.cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((t, n, data.clone()));
        }
        data
    }

    /// Reads, changes and saves atomically (a temporary file renamed over the old one, readable by this user only).
    pub fn update(&self, path: &Path, change: impl FnOnce(&mut Value)) -> Value {
        let _held = self.write.lock().unwrap_or_else(|e| e.into_inner());
        let mut data = Self::read_file(path);
        change(&mut data);
        let tmp = path.with_extension("tmp");
        let text = serde_json::to_string_pretty(&data).unwrap_or_else(|_| "{}".into());
        let saved = std::fs::write(&tmp, text).and_then(|_| {
            crate::util::make_private(&tmp)?;
            std::fs::rename(&tmp, path)
        });
        if let Err(e) = saved {
            eprintln!("videostudio: could not save {}: {e}", path.display());
        }
        *self.cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
        data
    }
}

fn hex_bytes(text: &str) -> Vec<u8> {
    (0..text.len() / 2).filter_map(|i| u8::from_str_radix(text.get(2 * i..2 * i + 2)?, 16).ok()).collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// PBKDF2-HMAC-SHA256 of the PIN, as `hashlib.pbkdf2_hmac("sha256", pin, bytes.fromhex(salt), 200_000).hex()`.
pub fn hash_pin(pin: &str, salt_hex: &str) -> String {
    let mut out = [0u8; 32];
    pbkdf2::pbkdf2_hmac::<Sha256>(pin.as_bytes(), &hex_bytes(salt_hex), PIN_ROUNDS, &mut out);
    hex(&out)
}

/// The login cookie: HMAC-SHA256(secret, str(pin_hash)). Python's `str(None)` is "None", kept for equal cookies.
pub fn cookie_value(data: &Value) -> String {
    let secret = hex_bytes(data.get("secret").and_then(Value::as_str).unwrap_or(""));
    let pin = data.get("pin_hash").and_then(Value::as_str).unwrap_or("None");
    let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&secret).expect("HMAC takes keys of any length");
    mac.update(pin.as_bytes());
    hex(&mac.finalize().into_bytes())
}

fn pin_set(data: &Value) -> bool {
    data.get("pin_hash").and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

fn cookie_ok(data: &Value, headers: &HeaderMap) -> bool {
    if !pin_set(data) {
        return true;
    }
    let wanted = cookie_value(data);
    headers.get_all(header::COOKIE).iter().filter_map(|v| v.to_str().ok()).flat_map(|s| s.split(';')).any(|part| {
        let (name, value) = part.trim().split_once('=').unwrap_or((part.trim(), ""));
        name == COOKIE && crate::same_secret(value.as_bytes(), wanted.as_bytes())
    })
}

/// "Serve my local models to my other devices" (ai_settings.json → prefs.serve_enabled).
fn ai_gateway_on(st: &AppState) -> bool {
    std::fs::read(st.cfg.root.join("ai_settings.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| v.get("prefs")?.get("serve_enabled")?.as_bool())
        .unwrap_or(false)
}

/// The middleware in front of everything (see the module notes).
pub async fn gate(State(st): State<Arc<AppState>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, mut req: Request, next: Next) -> Response {
    if is_owner(&peer) {
        req.extensions_mut().insert(Guest(false));
        return next.run(req).await;
    }
    let path = req.uri().path().to_owned();
    if path.starts_with("/ai/v1/") && ai_gateway_on(&st) {
        req.extensions_mut().insert(Guest(true));
        return next.run(req).await;
    }
    let data = st.settings.get(&path_of(&st));
    let websocket = req.headers().get(header::UPGRADE).is_some();
    if !data.get("lan_enabled").and_then(Value::as_bool).unwrap_or(false) {
        return deny(&path, websocket, StatusCode::FORBIDDEN, BLOCKED_PAGE, "Home network sharing is off");
    }
    let public = PUBLIC_PREFIXES.iter().any(|p| path.starts_with(p));
    if !public && !cookie_ok(&data, req.headers()) {
        if !websocket && !path.starts_with("/api/") && !path.starts_with("/ws/") {
            return deny(&path, websocket, StatusCode::OK, LOGIN_PAGE, "");
        }
        return deny(&path, websocket, StatusCode::UNAUTHORIZED, "", "Family PIN required");
    }
    req.extensions_mut().insert(Guest(true));
    next.run(req).await
}

fn deny(path: &str, websocket: bool, code: StatusCode, page: &'static str, message: &str) -> Response {
    let no_store = [(header::CACHE_CONTROL, "no-store")];
    if websocket {
        // Starlette closes a websocket that is refused before it is accepted with a plain 403.
        return (StatusCode::FORBIDDEN, no_store).into_response();
    }
    if path.starts_with("/api/") || page.is_empty() {
        return (code, no_store, Json(json!({ "detail": message }))).into_response();
    }
    (code, no_store, Html(page)).into_response()
}

/// Private IPv4 addresses of real network cards (no Docker, VPN or bridge), as `ip -j -4 addr` lists them.
pub fn lan_addresses() -> Vec<String> {
    let out = std::process::Command::new("ip").args(["-j", "-4", "addr"]).output().ok();
    let list: Value = out.and_then(|o| serde_json::from_slice(&o.stdout).ok()).unwrap_or(json!([]));
    // A TUN/proxy adapter (sing-box, WARP, a VPN) carries a private address too, and kernels happily route via
    // it — its address must never be advertised as the studio's, because no phone can reach it. The match is a
    // substring, not a prefix: this machine's adapter is `singbox_tun`, which a `tun` prefix check sails past.
    let skip = ["docker", "br-", "veth", "virbr", "tun", "wg", "zeronet", "tailscale", "singbox", "warp", "vpn"];
    let mut found: Vec<(String, String)> = Vec::new();
    for iface in list.as_array().into_iter().flatten() {
        let name = iface.get("ifname").and_then(Value::as_str).unwrap_or("");
        if name == "lo" || skip.iter().any(|s| name.contains(s)) {
            continue;
        }
        for addr in iface.get("addr_info").and_then(Value::as_array).into_iter().flatten() {
            if let Some(ip) = addr.get("local").and_then(Value::as_str)
                && ip.parse::<std::net::Ipv4Addr>().is_ok_and(|a| a.is_private())
            {
                found.push((name.to_owned(), ip.to_owned()));
            }
        }
    }
    let mut ips = order_lan(found, default_route_iface());
    if ips.is_empty() {
        // No usable `ip` listing: the address the system would use to reach the home router.
        if let Some(ip) = default_route_ip() {
            ips.push(ip);
        }
    }
    ips
}

/// The interface the default route leaves by (`ip -4 route get 1.1.1.1` → `... dev wlp18s0 ...`). A laptop
/// carries several private addresses at once (Wi-Fi, a phone hotspot): the phone scanning a code is on the
/// Wi-Fi, and only the default route's interface is guaranteed to be that one. The UDP-connect trick in
/// `default_route_ip` cannot say which interface that is — on a proxy-TUN machine it names the TUN instead.
fn default_route_iface() -> Option<String> {
    let out = std::process::Command::new("ip").args(["-4", "route", "get", "1.1.1.1"]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut words = text.split_whitespace();
    while let Some(word) = words.next() {
        if word == "dev" {
            return words.next().map(str::to_owned);
        }
    }
    None
}

/// The preferred interface's first address goes first; every other address keeps its enumeration order.
/// When the default route leaves by an adapter that was filtered out (a TUN/proxy adapter owns this machine's
/// default route), there is no preferred interface to find — fall back to the Wi-Fi adapter, which is the
/// network a phone that just scanned the code is on.
fn order_lan(found: Vec<(String, String)>, preferred: Option<String>) -> Vec<String> {
    let mut found = found;
    let at = preferred
        .and_then(|want| found.iter().position(|(iface, _)| *iface == want))
        .or_else(|| found.iter().position(|(iface, _)| iface.starts_with("wl")));
    if let Some(at) = at {
        let front = found.remove(at);
        found.insert(0, front);
    }
    found.into_iter().map(|(_, ip)| ip).collect()
}

/// The address packets to the internet leave from: a UDP `connect` sends nothing, it only asks the kernel which route
/// (and so which card and which address) it would use.
pub fn default_route_ip() -> Option<String> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("1.1.1.1:9").ok()?;
    let ip = socket.local_addr().ok()?.ip();
    (ip.is_ipv4() && !ip.is_loopback()).then(|| ip.to_string())
}

pub(crate) fn hostname() -> String {
    // Windows and macOS have no /proc; their own APIs give the same short name.
    let name = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .or_else(|_| {
            #[cfg(windows)]
            {
                std::env::var("COMPUTERNAME")
            }
            #[cfg(not(windows))]
            {
                std::process::Command::new("hostname").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            }
        })
        .unwrap_or_default();
    let name = name.trim();
    // A device name on mDNS must be one label: drop anything after the first dot.
    let short = name.split('.').next().unwrap_or_default();
    if short.is_empty() { "localhost".into() } else { short.to_owned() }
}

/// The port the person used (from the Host header, as `request.url.port`), else the one this server listens on.
pub(crate) fn request_port(st: &AppState, headers: &HeaderMap) -> u16 {
    headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.rsplit_once(':').filter(|(host, _)| !host.ends_with(']') || h.starts_with('[')).and_then(|(_, p)| p.parse().ok()))
        .unwrap_or(st.cfg.listen.port())
}

fn status(st: &AppState, headers: &HeaderMap, owner: bool) -> Value {
    let data = st.settings.get(&path_of(st));
    let port = request_port(st, headers);
    let ip = st.cfg.listen.ip();
    json!({
        "lan_enabled": data.get("lan_enabled").and_then(Value::as_bool).unwrap_or(false),
        "pin_set": pin_set(&data),
        "is_owner": owner,
        "urls": lan_addresses().iter().map(|a| format!("http://{a}:{port}")).collect::<Vec<_>>(),
        "mdns_url": format!("http://{}.local:{port}", hostname()),
        "port": port,
        "bound_all": ip.is_unspecified(),
        "firewall_hint": format!("sudo ufw allow {port}/tcp"),
    })
}

fn owner_only(guest: Guest) -> Result<(), ApiError> {
    if guest.0 { Err(ApiError::new(StatusCode::FORBIDDEN, "Only the laptop owner can change this")) } else { Ok(()) }
}

fn guest_of(req_ext: &axum::http::Extensions) -> Guest {
    req_ext.get::<Guest>().copied().unwrap_or(Guest(true))
}

/// GET /api/share/status
pub async fn get_status(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let guest = guest_of(req.extensions());
    Json(status(&st, req.headers(), !guest.0)).into_response()
}

fn body_json(body: &[u8]) -> Result<Value, ApiError> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Err(ApiError::invalid(vec![media::problem("missing", json!(["body"]), "Field required", Value::Null)]));
    }
    serde_json::from_slice::<Value>(body).map_err(|e| {
        let mut p = media::problem("json_invalid", json!(["body", e.column()]), "JSON decode error", json!({}));
        p["ctx"] = json!({ "error": e.to_string() });
        ApiError::invalid(vec![p])
    })
}

/// POST /api/share/settings {lan_enabled?, pin?, clear_pin?}  — owner only.
pub async fn post_settings(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let guest = guest_of(req.extensions());
    let headers = req.headers().clone();
    let run = async {
        owner_only(guest)?;
        let body =
            axum::body::to_bytes(req.into_body(), 64 * 1024).await.map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
        let v = body_json(&body)?;
        let path = path_of(&st);
        st.settings.get(&path);
        if let Some(on) = v.get("lan_enabled").and_then(Value::as_bool) {
            st.settings.update(&path, |d| d["lan_enabled"] = json!(on));
            if on {
                // Open the home-network listeners now: turning this on in the Share tab must make the
                // advertised links reachable without a restart or a pairing round-trip.
                crate::pairing::open_lan(&st).await;
            }
        }
        let clear = v.get("clear_pin").and_then(Value::as_bool).unwrap_or(false);
        let pin = v.get("pin").and_then(Value::as_str).unwrap_or("");
        if clear {
            st.settings.update(&path, |d| {
                d["pin_hash"] = Value::Null;
                d["pin_salt"] = Value::Null;
            });
        } else if !pin.is_empty() {
            let pin = pin.trim();
            if !(4..=32).contains(&pin.chars().count()) {
                return Err(ApiError::new(StatusCode::BAD_REQUEST, "The PIN must be 4 to 32 characters."));
            }
            let salt = crate::random_hex(16).map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            let pin = pin.to_owned();
            let hashed = tokio::task::spawn_blocking({
                let salt = salt.clone();
                move || hash_pin(&pin, &salt)
            })
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            st.settings.update(&path, |d| {
                d["pin_hash"] = json!(hashed);
                d["pin_salt"] = json!(salt);
            });
        }
        Ok(Json(status(&st, &headers, true)).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

/// POST /api/share/login {pin}  — sets the family cookie on a right PIN; 10 wrong tries a minute per address at most.
pub async fn login(State(st): State<Arc<AppState>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, body: bytes::Bytes) -> Response {
    let run = async {
        let v = body_json(&body)?;
        let pin = v.get("pin").and_then(Value::as_str).unwrap_or("").trim().to_owned();
        let client = peer.ip().to_string();
        {
            let mut tries = st.settings.login_tries.lock().unwrap_or_else(|e| e.into_inner());
            let list = tries.entry(client.clone()).or_default();
            list.retain(|t| t.elapsed() < Duration::from_secs(60));
            if list.len() >= 10 {
                return Err(ApiError::new(StatusCode::TOO_MANY_REQUESTS, "Too many wrong PINs — wait a minute."));
            }
        }
        let data = st.settings.get(&path_of(&st));
        let right = if pin_set(&data) {
            let salt = data.get("pin_salt").and_then(Value::as_str).unwrap_or("").to_owned();
            let wanted = data.get("pin_hash").and_then(Value::as_str).unwrap_or("").to_owned();
            let given = tokio::task::spawn_blocking(move || hash_pin(&pin, &salt)).await.unwrap_or_default();
            crate::same_secret(given.as_bytes(), wanted.as_bytes())
        } else {
            true
        };
        let mut tries = st.settings.login_tries.lock().unwrap_or_else(|e| e.into_inner());
        if !right {
            tries.entry(client).or_default().push(Instant::now());
            return Err(ApiError::new(StatusCode::UNAUTHORIZED, "Wrong PIN"));
        }
        tries.remove(&client);
        let cookie = format!("{COOKIE}={}; HttpOnly; Max-Age={}; Path=/; SameSite=lax", cookie_value(&data), 180 * 24 * 3600);
        let mut res = Json(json!({"status": "ok"})).into_response();
        res.headers_mut().insert(header::SET_COOKIE, HeaderValue::from_str(&cookie).expect("hex and ASCII only"));
        Ok(res)
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Python's `secrets.token_urlsafe(9)`: 9 random bytes as 12 URL-safe base64 characters.
fn new_token() -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let bytes = hex_bytes(&crate::random_hex(9).unwrap_or_default());
    bytes
        .chunks(3)
        .flat_map(|c| {
            let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
            (0..4).rev().map(move |i| ABC[((n >> (6 * i)) & 63) as usize] as char)
        })
        .collect()
}

/// POST /api/share/create {path, title?}  — a link for an exported or uploaded file (the same link again if it exists).
pub async fn create(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let guest = guest_of(req.extensions());
    let run = async {
        let body =
            axum::body::to_bytes(req.into_body(), 64 * 1024).await.map_err(|e| ApiError::new(StatusCode::BAD_REQUEST, e.to_string()))?;
        let v = body_json(&body)?;
        let Some(raw) = v.get("path").and_then(Value::as_str) else {
            return Err(ApiError::invalid(vec![media::problem("missing", json!(["body", "path"]), "Field required", v.clone())]));
        };
        let title = v.get("title").and_then(Value::as_str).unwrap_or("").to_owned();
        let p = media::resolve_media_path_as(&st.cfg, Some(raw), guest.0)?;
        if !(p.starts_with(&st.cfg.output) && p != st.cfg.output || p.starts_with(&st.cfg.uploads) && p != st.cfg.uploads) {
            return Err(ApiError::new(StatusCode::BAD_REQUEST, "Only exported or uploaded files can be shared"));
        }
        let path_s = p.to_string_lossy().into_owned();
        let settings = path_of(&st);
        let data = st.settings.get(&settings);
        if let Some((token, item)) = data
            .get("shares")
            .and_then(Value::as_object)
            .and_then(|m| m.iter().find(|(_, i)| i.get("path").and_then(Value::as_str) == Some(&path_s)))
        {
            return Ok(Json(with_token(token, item)).into_response());
        }
        let token = new_token();
        let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let shown: String = if title.is_empty() { stem } else { title }.chars().take(120).collect();
        let item = json!({
            "path": path_s,
            "name": p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            "title": shown,
            "created": now_secs(),
        });
        st.settings.update(&settings, |d| {
            if !d.get("shares").is_some_and(Value::is_object) {
                d["shares"] = json!({});
            }
            d["shares"][&token] = item.clone();
        });
        Ok(Json(with_token(&token, &item)).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

fn with_token(token: &str, item: &Value) -> Value {
    let mut out = json!({ "token": token });
    for (k, v) in item.as_object().into_iter().flatten() {
        out[k] = v.clone();
    }
    out
}

/// Every share link, newest first, with whether its file still exists (also used by /api/outputs).
pub fn list(st: &AppState) -> Vec<Value> {
    let data = st.settings.get(&path_of(st));
    let mut items: Vec<(String, Value)> =
        data.get("shares").and_then(Value::as_object).map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()).unwrap_or_default();
    let created = |v: &Value| v.get("created").and_then(Value::as_f64).unwrap_or(0.0);
    items.sort_by(|a, b| created(&b.1).total_cmp(&created(&a.1)));
    items
        .into_iter()
        .map(|(t, v)| {
            let exists = Path::new(v.get("path").and_then(Value::as_str).unwrap_or("")).is_file();
            let mut out = with_token(&t, &v);
            out["exists"] = json!(exists);
            out
        })
        .collect()
}

/// GET /api/share/list
pub async fn get_list(State(st): State<Arc<AppState>>) -> Response {
    Json(list(&st)).into_response()
}

/// DELETE /api/share/{token}  — owner only.
pub async fn delete(State(st): State<Arc<AppState>>, UrlPath(token): UrlPath<String>, req: Request) -> Response {
    if let Err(e) = owner_only(guest_of(req.extensions())) {
        return e.into_response();
    }
    let path = path_of(&st);
    let known = st.settings.get(&path).get("shares").and_then(|s| s.get(&token)).is_some();
    if !known {
        return ApiError::new(StatusCode::NOT_FOUND, "Share link not found").into_response();
    }
    st.settings.update(&path, |d| {
        if let Some(m) = d.get_mut("shares").and_then(Value::as_object_mut) {
            m.remove(&token);
        }
    });
    Json(json!({"status": "deleted"})).into_response()
}

/// The shared item for a token, when its file still exists.
fn share(st: &AppState, token: &str) -> Option<Value> {
    let item = st.settings.get(&path_of(st)).get("shares")?.get(token)?.clone();
    Path::new(item.get("path")?.as_str()?).is_file().then_some(item)
}

/// GET/HEAD /api/share/file/{token}?download=1  — the shared file itself (the token is the permission).
pub async fn file(
    State(st): State<Arc<AppState>>,
    UrlPath(token): UrlPath<String>,
    Query(q): Query<HashMap<String, String>>,
    req: Request,
) -> Response {
    let Some(item) = share(&st, &token) else {
        return ApiError::new(StatusCode::NOT_FOUND, "This share link has expired or was removed").into_response();
    };
    let p = PathBuf::from(item.get("path").and_then(Value::as_str).unwrap_or(""));
    let download = q.get("download").and_then(|v| v.parse::<i64>().ok()).unwrap_or(0) != 0;
    let mut res = media::send_file_as(&p, media::mime_for(&p), req).await;
    if download && res.status().is_success() {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        res.headers_mut().insert(header::CONTENT_DISPOSITION, content_disposition(&name));
    }
    res
}

/// `attachment; filename="..."`, with the RFC 5987 form for names that are not plain ASCII (as Starlette writes it).
fn content_disposition(name: &str) -> HeaderValue {
    let quoted = percent_encoding::utf8_percent_encode(name, media::QUOTE).to_string();
    let text = if name.is_ascii() && !name.contains('"') {
        format!("attachment; filename=\"{name}\"")
    } else {
        format!("attachment; filename*=utf-8''{quoted}")
    };
    HeaderValue::from_str(&text).unwrap_or(HeaderValue::from_static("attachment"))
}

/// Python's `html.escape(text, quote=True)`.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#x27;")
}

/// GET /watch/{token}  — a page for one shared video that works on any phone.
pub async fn watch(State(st): State<Arc<AppState>>, UrlPath(token): UrlPath<String>) -> Response {
    let Some(item) = share(&st, &token) else {
        return (
            StatusCode::NOT_FOUND,
            Html("<h2 style='font-family:sans-serif'>This share link has expired or was removed.</h2>".to_owned()),
        )
            .into_response();
    };
    let get = |k: &str| item.get(k).and_then(Value::as_str).unwrap_or("").to_owned();
    let title = escape(&[get("title"), get("name"), "Video".into()].into_iter().find(|s| !s.is_empty()).unwrap_or_default());
    let src = format!("/api/share/file/{}", percent_encoding::utf8_percent_encode(&token, media::QUOTE));
    let name = escape(&Some(get("name")).filter(|s| !s.is_empty()).unwrap_or_else(|| "video.mp4".into()));
    let suffix = Path::new(&get("path")).extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let player = match suffix.as_str() {
        "mp3" | "wav" => format!("<audio controls autoplay src=\"{src}\"></audio>"),
        "gif" => format!("<img src=\"{src}\" alt=\"{title}\">"),
        _ => format!("<video controls playsinline autoplay src=\"{src}\"></video>"),
    };
    Html(WATCH_PAGE.replace("{title}", &title).replace("{player}", &player).replace("{src}", &src).replace("{name}", &name)).into_response()
}

const WATCH_PAGE: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<meta property="og:title" content="{title}">
<style>
:root{color-scheme:dark}
body{margin:0;min-height:100vh;background:#0c0d12;color:#f1f5f9;font-family:system-ui,'Vazirmatn',sans-serif;
display:flex;flex-direction:column;align-items:center;justify-content:center;gap:16px;padding:16px;box-sizing:border-box}
video,img{max-width:min(960px,100%);max-height:78vh;border-radius:14px;background:#000;box-shadow:0 20px 60px #0008}
audio{width:min(520px,100%)}
h1{font-size:17px;margin:0;text-align:center;font-weight:600}
a{background:#6366f1;color:#fff;text-decoration:none;padding:11px 20px;border-radius:12px;font-weight:700;font-size:14px}
p{color:#94a3b8;font-size:12px;margin:0}
</style></head><body>
<h1 dir="auto">{title}</h1>
{player}
<a href="{src}?download=1" download="{name}">Download</a>
<p>Shared from MakiaAutoVideo on the home network</p>
</body></html>"#;

pub const LOGIN_PAGE: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MakiaAutoVideo · Family login</title>
<style>
:root{color-scheme:dark}
body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0c0d12;color:#f1f5f9;
font-family:system-ui,sans-serif;padding:16px;box-sizing:border-box}
form{background:#141620;border:1px solid #262a3b;border-radius:18px;padding:28px;width:min(340px,100%);
display:flex;flex-direction:column;gap:14px;box-sizing:border-box}
h1{font-size:18px;margin:0}
p{margin:0;color:#94a3b8;font-size:13px}
input{font-size:22px;letter-spacing:6px;text-align:center;padding:12px;border-radius:12px;border:1px solid #334155;
background:#0c0d12;color:#fff}
button{padding:12px;border:0;border-radius:12px;background:#6366f1;color:#fff;font-weight:700;font-size:15px}
.err{color:#fb7185;min-height:1em}
</style></head><body>
<form id="f"><h1>MakiaAutoVideo</h1><p>Enter the family PIN to open the editor.</p>
<input id="pin" type="password" inputmode="numeric" autocomplete="current-password" autofocus required>
<button>Open</button><p class="err" id="e"></p></form>
<script>
document.getElementById('f').onsubmit=async(ev)=>{ev.preventDefault();
const r=await fetch('/api/share/login',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({pin:document.getElementById('pin').value})});
if(r.ok){location.href='/'}else{const d=await r.json().catch(()=>({}));
document.getElementById('e').textContent=d.detail||'Wrong PIN'}};
</script></body></html>"#;

pub const BLOCKED_PAGE: &str = r#"<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Sharing is off</title>
<style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0c0d12;color:#cbd5e1;
font-family:system-ui,sans-serif;text-align:center;padding:24px}</style></head>
<body><div><h2>Home network sharing is off</h2>
<p>Ask the owner to turn on "Share on home Wi-Fi" in MakiaAutoVideo's Share tab.</p></div></body></html>"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pin_hash_and_cookie_match_python() {
        // Reference values computed with Python's hashlib/hmac (see sharing.py).
        let h = hash_pin("1234", "00112233445566778899aabbccddeeff");
        assert_eq!(h, "98cd56f19733a361768b76706415776c6f3e161aef907b7e88c5ea3fe5639ab7");
        let data = json!({"secret": "aa".repeat(32), "pin_hash": h});
        assert_eq!(cookie_value(&data), "b2a633dcce463fecb4ec8c4a2661bc4deae160516cfff46f30628bdd2b666976");
        let no_pin = json!({"secret": "aa".repeat(32), "pin_hash": null});
        assert_eq!(cookie_value(&no_pin), "9b96b504e5d074ea80c5a30cfc3abcc0fba1e4e9e7a3781909bf88b8aed6efe4", "str(None) is hashed");
    }

    #[test]
    fn tokens_look_like_python_ones() {
        let t = new_token();
        assert_eq!(t.len(), 12);
        assert!(t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'));
        assert_ne!(t, new_token());
    }

    #[test]
    fn escaping_and_downloads() {
        assert_eq!(escape(r#"a<b>&"c"'"#), "a&lt;b&gt;&amp;&quot;c&quot;&#x27;");
        assert_eq!(content_disposition("lesson.mp4"), "attachment; filename=\"lesson.mp4\"");
        assert_eq!(content_disposition("درس.mp4").to_str().unwrap(), "attachment; filename*=utf-8''%D8%AF%D8%B1%D8%B3.mp4");
    }
    #[test]
    fn lan_order_prefers_default_route_adapter() {
        let found = vec![
            ("enp12s0".to_owned(), "10.42.42.1".to_owned()),
            ("wlp18s0".to_owned(), "192.168.70.189".to_owned()),
        ];
        assert_eq!(order_lan(found.clone(), Some("wlp18s0".into())), vec!["192.168.70.189".to_owned(), "10.42.42.1".to_owned()]);
        // No usable default-route interface (it leaves by the filtered TUN): the Wi-Fi adapter goes first.
        assert_eq!(order_lan(found.clone(), None), vec!["192.168.70.189".to_owned(), "10.42.42.1".to_owned()]);
        assert_eq!(order_lan(found, Some("singbox_tun".into())), vec!["192.168.70.189".to_owned(), "10.42.42.1".to_owned()]);
    }

}
