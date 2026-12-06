//! Pairing a phone: the laptop shows one QR code, the phone scans it, and it is connected.
//!
//! ```text
//! POST /api/pair/start    owner only: turns home sharing on, makes a code (10 min) -> {token, url, ...}
//! GET  /pair/{token}      what the code opens: sets the family cookie and a phone id, then sends the phone on
//! GET  /api/pair/state    owner only: the phones that are paired, whether each is on right now, the last file sent
//! GET  /api/pair/hello    the phone asks "am I still connected?" (this is also its "last seen")
//! POST /api/pair/send     the phone sends a photo or a video into uploads/
//! POST /api/pair/leave    the phone forgets this studio (clears its two cookies, leaves the laptop's list)
//! POST /api/pair/forget   owner only: signs every phone out for good (a new `secret`, so all guest cookies stop working)
//! ```
//!
//! The code is the permission, so it is 128 random bits from `/dev/urandom`, good for ten minutes and a handful of
//! opens (a scanner that opens the link twice, once to preview, still works), and it is only ever shown on the laptop's
//! own screen. Opening it sets the same cookie the family PIN login sets (`vs_family`), so from then on the phone is an
//! ordinary guest — sharing off, or a changed PIN, still locks it out. A second cookie (`vs_phone`) only names the
//! device: it is what lets the laptop say "Pixel 8 · connected now" and what the phone's own page calls itself.
//!
//! The phones live in `settings.json` (`phones`, at most 20, oldest dropped) next to the share links, so the list
//! survives a restart and "sign out every phone" can be honest about what it does.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{ConnectInfo, Multipart, Path as UrlPath, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{Html, IntoResponse, Redirect, Response};
use serde_json::{Value, json};

use crate::media::ApiError;
use crate::{AppState, files, sharing};

/// The cookie that names this phone (not a permission by itself).
pub const PHONE_COOKIE: &str = "vs_phone";
/// How long a code on the laptop's screen stays good for.
pub const CODE_TTL: Duration = Duration::from_secs(600);
/// A phone seen this recently is "connected now" on the laptop.
const ONLINE_FOR: f64 = 90.0;
const MAX_PHONES: usize = 20;
const MAX_OPENS: u8 = 5;

/// What the Android app needs to pair: the HTTPS origin, token, and optional certificate pin. A public domain uses
/// ordinary system trust (`pin = None`); a desktop LAN listener uses the SHA-256 certificate pin from its QR code.
#[derive(Clone)]
pub struct AppPair {
    pub origin: Option<String>,
    pub token: String,
    pub full_ui: bool,
    pub pin: Option<String>,
}

/// The URI the app understands, in one line small enough for a QR code:
/// `makia://pair?o=https%3A%2F%2Fstudio.example.net&t=<64 hex>&f=<64 hex when self-signed>`.
pub fn app_payload(origin: &str, token: &str, pin: Option<&str>) -> String {
    const KEEP: &percent_encoding::AsciiSet = &percent_encoding::NON_ALPHANUMERIC.remove(b'-').remove(b'.').remove(b'_').remove(b'~');
    let origin = percent_encoding::utf8_percent_encode(origin, KEEP);
    match pin {
        Some(pin) => format!("makia://pair?o={origin}&t={token}&f={pin}"),
        None => format!("makia://pair?o={origin}&t={token}"),
    }
}


/// The codes waiting to be scanned. Kept in memory: a code is good for minutes, and a restart simply means "make a new
/// one", which the Share tab does by itself.
#[derive(Default)]
pub struct Pairing {
    codes: Mutex<HashMap<String, Code>>,
    /// True once this run has opened a listener on the home network for the phones (see `open_lan`).
    lan_open: AtomicBool,
}

struct Code {
    expires: Instant,
    opens: u8,
}

impl Pairing {
    /// A fresh code: 128 random bits as 32 hex characters, good for `CODE_TTL`.
    pub fn issue(&self) -> String {
        let token = crate::random_hex(16).unwrap_or_default();
        let now = Instant::now();
        let mut codes = self.codes.lock().unwrap_or_else(|e| e.into_inner());
        codes.retain(|_, c| c.expires > now);
        codes.insert(token.clone(), Code { expires: now + CODE_TTL, opens: MAX_OPENS });
        token
    }

    /// True when `token` is a live code; each use is counted, and the last one removes it.
    pub fn redeem(&self, token: &str) -> bool {
        let now = Instant::now();
        let mut codes = self.codes.lock().unwrap_or_else(|e| e.into_inner());
        codes.retain(|_, c| c.expires > now);
        let opens = {
            let Some(code) = codes.get_mut(token) else { return false };
            if code.expires <= now || code.opens == 0 {
                return false;
            }
            code.opens -= 1;
            code.opens
        };
        if opens == 0 {
            codes.remove(token);
        }
        true
    }

    /// Forgets every code (a paired phone, or the owner signing everyone out).
    pub fn clear(&self) {
        self.codes.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// The value of cookie `name` in these request headers.
fn cookie(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|s| s.split(';'))
        .filter_map(|part| part.trim().split_once('='))
        .find(|(n, _)| *n == name)
        .map(|(_, v)| v.to_owned())
}

/// `name=value; HttpOnly; Max-Age=...; Path=/; SameSite=lax`, the shape `sharing::login` writes.
fn cookie_header(name: &str, value: &str, max_age: i64) -> HeaderValue {
    let text = format!("{name}={value}; HttpOnly; Max-Age={max_age}; Path=/; SameSite=lax");
    HeaderValue::from_str(&text).expect("hex and ASCII only")
}

/// "Pixel 8", "iPhone", "iPad"… from the User-Agent, for the laptop's list. Never a full UA string: it is long, and
/// the person reading the list only needs to recognise their own phone.
pub fn device_name(agent: &str) -> String {
    let ua = agent.to_ascii_lowercase();
    let has = |needle: &str| ua.contains(needle);
    if has("iphone") || has("ipod") {
        return "iPhone".into();
    }
    if has("ipad") {
        return "iPad".into();
    }
    if has("android") {
        // "Pixel 8", "SM-G991B", "Redmi Note 12": the model is the second field, after the version.
        let rest = ua.split("android").nth(1).unwrap_or("");
        let mut fields = rest.split([';', ')']);
        let _version = fields.next();
        let model = fields.next().unwrap_or("").trim().split(" build").next().unwrap_or("").trim();
        // Chrome sends "K" for a phone that asked not to be identified, and Firefox sends "Mobile".
        let generic = matches!(model, "" | "k" | "mobile" | "tablet" | "wv");
        if !generic && (2..32).contains(&model.len()) && model.chars().any(|c| c.is_ascii_alphabetic()) {
            return if model.contains(' ') { title_case(model) } else { model.to_ascii_uppercase() };
        }
        return if has("mobile") { "Android phone".into() } else { "Android tablet".into() };
    }
    if has("macintosh") || has("mac os") {
        return "Mac".into();
    }
    if has("windows") {
        return "Windows PC".into();
    }
    if has("linux") || has("x11") {
        return "Linux computer".into();
    }
    "Phone".into()
}

/// "pixel 8 pro" -> "Pixel 8 Pro": a model name as the phone's own settings spell it.
fn title_case(text: &str) -> String {
    text.split_whitespace()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// True for a User-Agent that is a phone or a tablet (the code leads to the phone page instead of the editor).
pub fn is_phone(agent: &str) -> bool {
    let ua = agent.to_ascii_lowercase();
    ["iphone", "ipad", "ipod", "android", "mobile"].iter().any(|n| ua.contains(n))
}

fn phones(data: &Value) -> Vec<Value> {
    data.get("phones").and_then(Value::as_array).cloned().unwrap_or_default()
}

fn ip_of(peer: &SocketAddr) -> String {
    peer.ip().to_canonical().to_string()
}

fn online(phone: &Value) -> bool {
    let seen = phone.get("seen").and_then(Value::as_f64).unwrap_or(0.0);
    now_secs() - seen < ONLINE_FOR
}

/// Puts the studio on the home network for this run, so the code it is about to show can actually be opened.
///
/// The installer starts the studio on `127.0.0.1` on purpose (nothing is reachable from another device until its owner
/// says so). A socket bound to a single local address does not conflict with one bound to loopback, so the owner pressing
/// **Pair with phone** can open the home side without restarting anything: one small listener per private address, the
/// same router, and the same gate in front of it — a guest is still refused while sharing is off. Returns true when at
/// least one of those addresses now answers (or the studio was already listening on all of them).
pub(crate) async fn open_lan(st: &Arc<AppState>) -> bool {
    let app_open = crate::app_lan::open(st).await.is_some();
    if st.cfg.listen.ip().is_unspecified() {
        return app_open; // started with --host 0.0.0.0: the home network is already covered
    }
    if st.pairing.lan_open.load(Ordering::Relaxed) {
        return app_open;
    }
    let port = st.cfg.listen.port();
    let mut opened = false;
    for ip in sharing::lan_addresses() {
        let Ok(ip) = ip.parse::<std::net::IpAddr>() else { continue };
        let addr = SocketAddr::new(ip, port);
        let Ok(listener) = tokio::net::TcpListener::bind(addr).await else { continue };
        let app = crate::router(st.clone()).into_make_service_with_connect_info::<SocketAddr>();
        tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app).await {
                eprintln!("videostudio: the phone listener on {addr} stopped: {e}");
            }
        });
        eprintln!("videostudio: pairing opened the studio on {addr} for this run");
        opened = true;
    }
    st.pairing.lan_open.store(opened, Ordering::Relaxed);
    opened
}

fn lan_url(port: u16) -> (String, bool) {
    match sharing::lan_addresses().first() {
        Some(ip) => (format!("http://{ip}:{port}"), true),
        None => (format!("http://127.0.0.1:{port}"), false),
    }
}

fn state_json(st: &AppState, headers: &HeaderMap) -> Value {
    let data = st.settings.get(&sharing::path_of(st));
    let port = sharing::request_port(st, headers);
    let urls: Vec<String> = sharing::lan_addresses().iter().map(|a| format!("http://{a}:{port}")).collect();
    let list: Vec<Value> = phones(&data)
        .into_iter()
        .map(|mut p| {
            p["online"] = json!(online(&p));
            p
        })
        .collect();
    json!({
        "lan_enabled": data.get("lan_enabled").and_then(Value::as_bool).unwrap_or(false),
        "pin_set": data.get("pin_hash").and_then(Value::as_str).is_some_and(|s| !s.is_empty()),
        "urls": urls,
        "port": port,
        "phones": list,
        "online": list.iter().any(|p| p.get("online").and_then(Value::as_bool).unwrap_or(false)),
        "last_send": data.get("last_send").cloned().unwrap_or(Value::Null),
        "code_ttl": CODE_TTL.as_secs(),
    })
}

/// POST /api/pair/start  — owner only: a fresh code and the address that goes in it.
pub async fn start(State(st): State<Arc<AppState>>, req: Request) -> Response {
    if is_guest(&req) {
        return ApiError::new(StatusCode::FORBIDDEN, "Only the laptop owner can pair a phone").into_response();
    }
    let port = sharing::request_port(&st, req.headers());
    let settings = sharing::path_of(&st);
    // A phone can only reach the studio while the studio answers the home network: this is the owner asking for exactly
    // that ("pair my phone"), so the switch goes on with the code instead of sending them to find another toggle first.
    if !st.settings.get(&settings).get("lan_enabled").and_then(Value::as_bool).unwrap_or(false) {
        st.settings.update(&settings, |d| d["lan_enabled"] = json!(true));
    }
    let token = st.pairing.issue();
    let reachable = open_lan(&st).await;
    let (base, _) = lan_url(port);
    let base = if reachable { base } else { format!("http://127.0.0.1:{port}") };
    Json(json!({
        "token": token,
        "url": format!("{base}/pair/{token}"),
        "urls": sharing::lan_addresses().iter().map(|a| format!("http://{a}:{port}")).collect::<Vec<_>>(),
        "mdns_url": format!("http://{}.local:{port}", sharing::hostname()),
        "port": port,
        "reachable": reachable,
        "expires_in": CODE_TTL.as_secs(),
        "pairing": state_json(&st, req.headers()),
    }))
    .into_response()
}

/// True when the request came from a guest on the home network (set by `sharing::gate`).
fn is_guest(req: &Request) -> bool {
    req.extensions().get::<sharing::Guest>().is_none_or(|g| g.0)
}

/// GET /api/pair/state  — owner only: the phone list, for the Share tab's "who is connected".
pub async fn get_state(State(st): State<Arc<AppState>>, req: Request) -> Response {
    if is_guest(&req) {
        return ApiError::new(StatusCode::FORBIDDEN, "Only the laptop owner can see the phone list").into_response();
    }
    Json(state_json(&st, req.headers())).into_response()
}

/// GET /api/pair/app  — owner only: the origin and token for the Android app's QR code, or why there is none yet.
///
/// The token is the app's own long-lived secret (it is typed by hand today), so it is only ever answered to this computer,
/// and only to be drawn on screen. Nothing about it is logged.
pub async fn app_code(State(st): State<Arc<AppState>>, req: Request) -> Response {
    if is_guest(&req) {
        return ApiError::new(StatusCode::FORBIDDEN, "Only the laptop owner can pair the app").into_response();
    }
    let Some(pair) = st.app_pair.as_ref() else {
        return Json(json!({"available": false, "reason": "Phone pairing is unavailable on this studio."})).into_response();
    };
    let origin = match pair.origin.clone().or_else(|| st.app_lan.origin()) {
        Some(origin) => origin,
        None => {
            return Json(json!({
                "available": false,
                "reason": "Press New code to open the secure phone listener on this computer.",
            }))
            .into_response();
        }
    };
    Json(json!({
        "available": true,
        "origin": origin,
        "token": pair.token,
        "pin": pair.pin,
        "full_ui": pair.full_ui,
        "payload": app_payload(&origin, &pair.token, pair.pin.as_deref()),
    }))
    .into_response()
}

/// GET /pair/{token}  — what the code opens. Sets the cookies, then the phone lands on its own page.
pub async fn scan(
    State(st): State<Arc<AppState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    UrlPath(token): UrlPath<String>,
    headers: HeaderMap,
) -> Response {
    if !st.pairing.redeem(&token) {
        return (StatusCode::GONE, [(header::CACHE_CONTROL, "no-store")], Html(EXPIRED_PAGE)).into_response();
    }
    let settings = sharing::path_of(&st);
    let data = st.settings.get(&settings);
    let agent = headers.get(header::USER_AGENT).and_then(|v| v.to_str().ok()).unwrap_or("").to_owned();
    let name = device_name(&agent);
    let ip = ip_of(&peer);
    let id = crate::random_hex(8).unwrap_or_default();
    let now = now_secs();
    let phone = json!({ "id": id, "name": name, "ip": ip, "paired": now, "seen": now });
    st.settings.update(&settings, |d| {
        let mut list = phones(d);
        list.retain(|p| p.get("id").and_then(Value::as_str) != Some(id.as_str()));
        list.push(phone);
        if list.len() > MAX_PHONES {
            list.drain(..list.len() - MAX_PHONES);
        }
        d["phones"] = json!(list);
    });

    let target = if is_phone(&agent) { "/phone/?pair=1" } else { "/?pair=1" };
    let mut res = Redirect::to(target).into_response();
    let family = cookie_header(sharing::COOKIE, &sharing::cookie_value(&data), 180 * 24 * 3600);
    res.headers_mut().append(header::SET_COOKIE, family);
    res.headers_mut().append(header::SET_COOKIE, cookie_header(PHONE_COOKIE, &id, 180 * 24 * 3600));
    res.headers_mut().insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    res
}

/// GET /api/pair/hello  — the phone's own "am I still connected?" (and its heartbeat).
pub async fn hello(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let settings = sharing::path_of(&st);
    let data = st.settings.get(&settings);
    let Some(id) = cookie(&headers, PHONE_COOKIE) else {
        return Json(json!({ "paired": false })).into_response();
    };
    let Some(mut phone) = phones(&data).into_iter().find(|p| p.get("id").and_then(Value::as_str) == Some(id.as_str())) else {
        return Json(json!({ "paired": false })).into_response();
    };
    let now = now_secs();
    phone["seen"] = json!(now);
    phone["online"] = json!(true);
    st.settings.update(&settings, |d| {
        let mut list = phones(d);
        for p in list.iter_mut() {
            if p.get("id").and_then(Value::as_str) == Some(id.as_str()) {
                p["seen"] = json!(now);
            }
        }
        d["phones"] = json!(list);
    });
    Json(json!({
        "paired": true,
        "phone": phone,
        "studio": {
            "lan_enabled": data.get("lan_enabled").and_then(Value::as_bool).unwrap_or(false),
            "outputs": files::output_count(&st),
        },
    }))
    .into_response()
}

/// POST /api/pair/send  — a photo or a video from the phone, straight into `uploads/`.
pub async fn send(State(st): State<Arc<AppState>>, headers: HeaderMap, form: Multipart) -> Response {
    let run = async {
        let saved = files::take(&st, form).await?;
        let stored = saved.get("file_name").and_then(Value::as_str).unwrap_or("").to_owned();
        let name = saved.get("original_name").and_then(Value::as_str).filter(|n| !n.is_empty()).unwrap_or(&stored).to_owned();
        let path = saved.get("file_path").and_then(Value::as_str).unwrap_or("").to_owned();
        let id = cookie(&headers, PHONE_COOKIE).unwrap_or_default();
        let settings = sharing::path_of(&st);
        let now = now_secs();
        let from = st
            .settings
            .get(&settings)
            .get("phones")
            .and_then(Value::as_array)
            .and_then(|l| l.iter().find(|p| p.get("id").and_then(Value::as_str) == Some(id.as_str())))
            .and_then(|p| p.get("name").and_then(Value::as_str).map(str::to_owned))
            .unwrap_or_else(|| "Phone".into());
        st.settings.update(&settings, |d| {
            d["last_send"] = json!({ "name": name, "path": path, "from": from, "at": now, "id": format!("{now}") });
            let mut list = phones(d);
            for p in list.iter_mut() {
                if p.get("id").and_then(Value::as_str) == Some(id.as_str()) {
                    p["seen"] = json!(now);
                    let files = p.get("files").and_then(Value::as_u64).unwrap_or(0) + 1;
                    p["files"] = json!(files);
                }
            }
            d["phones"] = json!(list);
        });
        Ok::<_, ApiError>(Json(saved).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

/// POST /api/pair/leave  — the phone disconnects itself.
pub async fn leave(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let settings = sharing::path_of(&st);
    let id = cookie(&headers, PHONE_COOKIE).unwrap_or_default();
    if !id.is_empty() {
        st.settings.update(&settings, |d| {
            let mut list = phones(d);
            list.retain(|p| p.get("id").and_then(Value::as_str) != Some(id.as_str()));
            d["phones"] = json!(list);
        });
    }
    let mut res = Json(json!({ "status": "left" })).into_response();
    for name in [sharing::COOKIE, PHONE_COOKIE] {
        res.headers_mut().append(header::SET_COOKIE, cookie_header(name, "", 0));
    }
    res
}

/// POST /api/pair/forget  — owner only: every phone and family device has to pair again.
pub async fn forget(State(st): State<Arc<AppState>>, req: Request) -> Response {
    if is_guest(&req) {
        return ApiError::new(StatusCode::FORBIDDEN, "Only the laptop owner can sign the phones out").into_response();
    }
    let settings = sharing::path_of(&st);
    // The family cookie is HMAC(secret, pin_hash): a new secret is what makes every cookie already handed out stop
    // working. The laptop itself is the owner by address, so it stays in.
    let secret = crate::random_hex(32).unwrap_or_default();
    st.settings.update(&settings, |d| {
        d["secret"] = json!(secret);
        d["phones"] = json!([]);
        d["last_send"] = Value::Null;
    });
    st.pairing.clear();
    Json(state_json(&st, req.headers())).into_response()
}

pub const EXPIRED_PAGE: &str = r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>MakiaAutoVideo · code expired</title>
<style>
:root{color-scheme:dark}
body{margin:0;min-height:100dvh;display:grid;place-items:center;padding:24px;box-sizing:border-box;
background:radial-gradient(120% 90% at 50% 0%,#241019 0%,#0c0d12 60%);color:#f1f5f9;
font-family:system-ui,-apple-system,'Segoe UI',sans-serif;-webkit-font-smoothing:antialiased}
.card{width:min(420px,100%);background:#141620;border:1px solid #262a3b;border-radius:22px;padding:28px;
box-shadow:0 30px 80px #0009;text-align:center}
.mark{width:64px;height:64px;margin:0 auto 18px;border-radius:18px;display:grid;place-items:center;
background:#1d1420;border:1px solid #3a2130;font-size:30px}
h1{font-size:19px;margin:0 0 8px;letter-spacing:-.01em}
p{margin:0 0 18px;color:#94a3b8;font-size:14px;line-height:1.55}
ol{margin:0;padding-left:20px;color:#cbd5e1;font-size:13px;line-height:1.8;text-align:left}
code{background:#0c0d12;border:1px solid #262a3b;border-radius:6px;padding:2px 6px;font-size:12px;color:#f4659b}
</style></head><body>
<div class="card">
<div class="mark">📷</div>
<h1>This code is no longer good</h1>
<p>Codes are good for ten minutes, and each one is replaced by the next.</p>
<ol>
<li>On the computer, open <code>Share</code>.</li>
<li>Under <b>Pair with phone</b>, look at the QR code.</li>
<li>Scan it again with the camera.</li>
</ol>
</div></body></html>"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_code_is_good_for_a_few_opens_then_ends() {
        let pairing = Pairing::default();
        let token = pairing.issue();
        assert_eq!(token.len(), 32);
        assert!(token.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(token, pairing.issue(), "every code is new");
        for _ in 0..MAX_OPENS {
            assert!(pairing.redeem(&token), "a scanner that opens the link twice still works");
        }
        assert!(!pairing.redeem(&token), "after the last open the code is spent");
        assert!(!pairing.redeem("not-a-code"));
    }

    #[test]
    fn the_phone_is_named_by_its_user_agent() {
        assert_eq!(device_name("Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) Mobile/15E148 Safari"), "iPhone");
        assert_eq!(device_name("Mozilla/5.0 (iPad; CPU OS 17_0 like Mac OS X)"), "iPad");
        assert_eq!(device_name("Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 Chrome/120 Mobile Safari/537.36"), "Pixel 8");
        assert_eq!(device_name("Mozilla/5.0 (Linux; Android 13; SM-G991B) AppleWebKit/537.36"), "SM-G991B");
        assert_eq!(device_name("Mozilla/5.0 (Linux; Android 14; K) AppleWebKit/537.36 Chrome/120 Mobile"), "Android phone");
        assert_eq!(device_name("Mozilla/5.0 (Android 14; Mobile; rv:121.0) Gecko/121.0 Firefox/121.0"), "Android phone");
        assert_eq!(device_name("Mozilla/5.0 (Linux; Android 12; Redmi Note 12) Safari/537.36"), "Redmi Note 12");
        assert_eq!(device_name("Mozilla/5.0 (Linux; Android 13; Tablet) Safari/537.36"), "Android tablet");
        assert_eq!(device_name("Mozilla/5.0 (X11; Linux x86_64) Firefox/128"), "Linux computer");
        assert_eq!(device_name(""), "Phone");
    }

    #[test]
    fn only_phones_land_on_the_phone_page() {
        assert!(is_phone("Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X)"));
        assert!(is_phone("Mozilla/5.0 (Linux; Android 14; Pixel 8) Mobile"));
        assert!(!is_phone("Mozilla/5.0 (X11; Linux x86_64) Firefox/128"));
        assert!(!is_phone(""));
    }

    #[test]
    fn cookies_are_read_by_name() {
        let mut headers = HeaderMap::new();
        headers.append(header::COOKIE, HeaderValue::from_static("vs_family=aa; vs_phone=bb"));
        assert_eq!(cookie(&headers, "vs_phone").as_deref(), Some("bb"));
        assert_eq!(cookie(&headers, "vs_family").as_deref(), Some("aa"));
        assert_eq!(cookie(&headers, "nope"), None);
        assert_eq!(cookie(&HeaderMap::new(), "vs_phone"), None);
    }

    #[test]
    fn a_cookie_is_http_only_and_lasts() {
        let h = cookie_header("vs_phone", "abc", 60);
        let text = h.to_str().unwrap();
        assert!(text.starts_with("vs_phone=abc;"));
        assert!(text.contains("HttpOnly"));
        assert!(text.contains("Path=/"));
        assert!(text.contains("Max-Age=60"));
    }

    #[test]
    fn a_phone_is_online_for_a_minute_and_a_half() {
        let now = now_secs();
        assert!(online(&json!({ "seen": now })));
        assert!(online(&json!({ "seen": now - 30.0 })));
        assert!(!online(&json!({ "seen": now - ONLINE_FOR - 1.0 })));
        assert!(!online(&json!({})));
    }
}
