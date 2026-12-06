//! The phone listener a plain desktop install opens for itself.
//!
//! A desktop user should never have to mint a token, edit an environment, or own a domain: they press
//! **Pair with phone**, and the studio answers the phone on the home network over HTTPS with a certificate it made.
//! This module is the three pieces of that:
//!
//! 1. **Long-lived material** (`prepare`): a 32-byte token and a self-signed certificate, kept in `.pairing/` under the
//!    studio root (or `VIDEOSTUDIO_PAIR_DIR`). Created once, reused on every start, so the phone's saved pairing keeps
//!    working and the QR code can be reprinted at any time. The token file and key are `0600`.
//! 2. **The listener** (`open`): the same router the `VIDEOSTUDIO_REMOTE_*` deployment uses, wrapped in rustls, bound to
//!    all addresses on a port near 8443. It is opened only when sharing is on — pressing the pairing button, or a
//!    previous run that left `lan_enabled` set — so a studio nobody asked to share never listens on the LAN.
//! 3. **Trust that needs no domain**: the phone pins the certificate. The QR code carries the SHA-256 of the DER (the
//!    `f=` parameter), and the app refuses any other certificate on that address. A domain deployment keeps
//!    `VIDEOSTUDIO_REMOTE_PUBLIC_ORIGIN` and its public certificate: no pin, ordinary system trust.
//!
//! Invariant: the token in `.pairing/app-token` is the only thing that authorizes the phone, and the pin in the QR is the
//! only certificate the app will talk to. Nothing here is reachable while sharing is off.

use std::io;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU16, Ordering};

use axum::extract::Request;
use axum::http::{HeaderValue, header};
use axum::middleware::Next;
use axum::response::Response;
use sha2::{Digest, Sha256};

use crate::{AppState, Config, remote, sharing};

/// The port the phone listener tries first; the next few are tried when it is taken.
pub const FIRST_PORT: u16 = 8443;

const TOKEN_FILE: &str = "app-token";
const CERT_FILE: &str = "app-cert.pem";
const KEY_FILE: &str = "app-key.pem";

/// What the QR code needs, made once and remembered on disk.
pub struct Material {
    pub token: String,
    /// Lowercase hex SHA-256 of the certificate's DER. The app pins exactly this.
    pub pin: String,
    pub cert_pem: String,
    pub key_pem: String,
}

/// Where the material lives: `VIDEOSTUDIO_PAIR_DIR`, else `.pairing/` under the studio folder.
pub fn dir(cfg: &Config) -> PathBuf {
    match std::env::var_os("VIDEOSTUDIO_PAIR_DIR") {
        Some(path) if !path.is_empty() => PathBuf::from(path),
        _ => cfg.root.join(".pairing"),
    }
}

/// The running listener's state: its material and the port it took (0 until opened).
#[derive(Default)]
pub struct LanState {
    material: Mutex<Option<Arc<Material>>>,
    port: AtomicU16,
}

impl LanState {
    pub fn with(material: Material) -> Self {
        Self { material: Mutex::new(Some(Arc::new(material))), port: AtomicU16::new(0) }
    }

    pub fn material(&self) -> Option<Arc<Material>> {
        self.material.lock().ok().and_then(|slot| slot.clone())
    }

    pub fn port(&self) -> u16 {
        self.port.load(Ordering::Relaxed)
    }

    /// `https://<best home-network address>:<port>`, or None while the listener is not up.
    pub fn origin(&self) -> Option<String> {
        let port = self.port();
        if port == 0 {
            return None;
        }
        let host = sharing::lan_addresses().first().cloned().unwrap_or_else(|| "127.0.0.1".into());
        Some(format!("https://{host}:{port}"))
    }
}

/// Loads the token and certificate, making them the first time.
///
/// The token is 32 random bytes as hex; the certificate is self-signed and names this machine, `localhost`, and every
/// home-network address it has right now. Its subject name barely matters — the app trusts the pinned hash, not names —
/// but a readable CN keeps `openssl s_client` output honest for anyone debugging.
pub fn prepare(cfg: &Config) -> io::Result<Material> {
    let dir = dir(cfg);
    std::fs::create_dir_all(&dir)?;
    let token = token_in(&dir)?;
    let (cert_pem, key_pem) = match (read(&dir.join(CERT_FILE)), read(&dir.join(KEY_FILE))) {
        (Some(cert), Some(key)) => (cert, key),
        _ => {
            let made = make_certificate();
            write_private(&dir.join(KEY_FILE), made.1.as_bytes())?;
            write_public(&dir.join(CERT_FILE), made.0.as_bytes())?;
            made
        }
    };
    let der = pem_body(&cert_pem).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "the pairing certificate is unreadable"))?;
    Ok(Material { token, pin: hex(&Sha256::digest(der)), cert_pem, key_pem })
}

fn token_in(dir: &Path) -> io::Result<String> {
    let path = dir.join(TOKEN_FILE);
    if let Some(text) = read(&path) {
        let token = text.trim();
        if token.len() == 64 && token.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(token.to_ascii_lowercase());
        }
    }
    let token = crate::random_hex(32)?;
    write_private(&path, token.as_bytes())?;
    Ok(token)
}

/// One self-signed certificate, RSA is not needed: P-256 keeps the handshake short and the key file tiny.
fn make_certificate() -> (String, String) {
    let mut names = vec!["localhost".to_string(), "127.0.0.1".to_string(), sharing::hostname()];
    names.push(format!("{}.local", sharing::hostname()));
    names.extend(sharing::lan_addresses());
    names.sort();
    names.dedup();
    match rcgen::generate_simple_self_signed(names) {
        Ok(made) => (made.cert.pem(), made.key_pair.serialize_pem()),
        Err(e) => {
            // rcgen only fails on unusable names; fall back to the two that cannot fail so pairing still works.
            eprintln!("videostudio: certificate names were rejected ({e}); using localhost only");
            let made = rcgen::generate_simple_self_signed(vec!["localhost".into()]).expect("a localhost certificate");
            (made.cert.pem(), made.key_pair.serialize_pem())
        }
    }
}

fn read(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().filter(|text| !text.trim().is_empty())
}

fn write_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn write_public(path: &Path, bytes: &[u8]) -> io::Result<()> {
    std::fs::write(path, bytes)
}

/// The DER bytes inside one PEM block: the first `BEGIN … CERTIFICATE` section, base64 decoded by hand because the
/// certificate is the only PEM this process ever reads.
fn pem_body(pem: &str) -> Option<Vec<u8>> {
    let body: String = pem
        .lines()
        .skip_while(|line| !line.contains("BEGIN CERTIFICATE"))
        .skip(1)
        .take_while(|line| !line.contains("END CERTIFICATE"))
        .collect();
    base64_decode(body.trim())
}

fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for byte in text.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        } as u32;
        acc = (acc << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Opens the TLS listener if sharing is on. Returns its port, or None when the material is missing or no port was free.
///
/// Idempotent: a second call returns the port already in use. The task is detached on purpose — it lives exactly as
/// long as the process, and the studio's shutdown path does not need to wait for sockets it never tracks.
pub async fn open(st: &Arc<AppState>) -> Option<u16> {
    let running = st.app_lan.port();
    if running != 0 {
        return Some(running);
    }
    let material = st.app_lan.material()?;
    let first = std::env::var("VIDEOSTUDIO_PAIR_PORT").ok().and_then(|p| p.parse::<u16>().ok()).unwrap_or(FIRST_PORT);
    for port in first..first.saturating_add(32) {
        let settings = remote::Settings::lan(port, material.token.clone());
        let router = match remote::router_for(st, settings) {
            Ok(router) => router,
            Err(e) => {
                eprintln!("videostudio: the phone app listener could not be built: {e}");
                return None;
            }
        };
        let listener = match std::net::TcpListener::bind((Ipv4Addr::UNSPECIFIED, port)) {
            Ok(listener) => listener,
            Err(_) => continue,
        };
        let _ = listener.set_nonblocking(true);
        let config = match axum_server::tls_rustls::RustlsConfig::from_pem(material.cert_pem.clone().into_bytes(), material.key_pem.clone().into_bytes()).await {
            Ok(config) => config,
            Err(e) => {
                eprintln!("videostudio: the pairing certificate was refused: {e}");
                return None;
            }
        };
        let router = router.layer(axum::middleware::from_fn(mark_https));
        st.app_lan.port.store(port, Ordering::Relaxed);
        eprintln!("videostudio: phone app pairing on https://0.0.0.0:{port} (self-signed certificate, pinned by the QR code)");
        tokio::spawn(async move {
            let server = match axum_server::from_tcp_rustls(listener, config) {
                Ok(server) => server,
                Err(e) => {
                    eprintln!("videostudio: the phone app listener stopped: {e}");
                    return;
                }
            };
            if let Err(e) = server.serve(router.into_make_service_with_connect_info::<SocketAddr>()).await {
                eprintln!("videostudio: the phone app listener stopped: {e}");
            }
        });
        return Some(port);
    }
    eprintln!("videostudio: no free port for the phone app listener near {first}");
    None
}

/// The router reads `x-forwarded-proto` to decide a request arrived over HTTPS. Behind a reverse proxy the proxy sets
/// it; this listener is TLS itself, so it asserts the same thing before handing the request on.
async fn mark_https(mut req: Request, next: Next) -> Response {
    req.headers_mut().insert(header::HeaderName::from_static("x-forwarded-proto"), HeaderValue::from_static("https"));
    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn studio(dir: &Path) -> Config {
        Config::at(dir.to_path_buf(), "127.0.0.1:8000".parse().unwrap(), None)
    }

    #[test]
    fn material_is_made_once_and_kept_private() {
        let dir = std::env::temp_dir().join(format!("makia-pair-{}", crate::random_hex(8).unwrap()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = studio(&dir);
        let first = prepare(&cfg).unwrap();
        let second = prepare(&cfg).unwrap();
        assert_eq!(first.token, second.token);
        assert_eq!(first.pin, second.pin);
        assert_eq!(first.pin.len(), 64);
        assert!(first.pin.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(de(  &first.pin).len(), 32, "a pin is the raw SHA-256, written as hex");
        assert!(first.cert_pem.contains("BEGIN CERTIFICATE"));
        assert!(first.key_pem.contains("PRIVATE KEY"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.join(".pairing").join(TOKEN_FILE)).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_broken_token_is_replaced_not_reused() {
        let dir = std::env::temp_dir().join(format!("makia-pair-{}", crate::random_hex(8).unwrap()));
        std::fs::create_dir_all(dir.join(".pairing")).unwrap();
        std::fs::write(dir.join(".pairing").join(TOKEN_FILE), "too short").unwrap();
        let cfg = studio(&dir);
        let made = prepare(&cfg).unwrap();
        assert_eq!(made.token.len(), 64);
        let saved = std::fs::read_to_string(dir.join(".pairing").join(TOKEN_FILE)).unwrap();
        assert_eq!(saved.trim(), made.token);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn pem_body_reads_the_certificate_der() {
        let (cert, _) = make_certificate();
        let der = pem_body(&cert).expect("der");
        assert!(der.starts_with(&[0x30, 0x82]), "a DER certificate starts with a SEQUENCE");
    }

    fn de(text: &str) -> Vec<u8> {
        (0..text.len()).step_by(2).filter_map(|i| u8::from_str_radix(&text[i..i + 2], 16).ok()).collect()
    }
}