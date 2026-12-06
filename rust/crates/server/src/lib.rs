//! VideoStudio's server: the only one, on port 8000. It answers the studio itself and hands the parts still written in
//! Python to a helper process it runs and talks to over pipes (no second server, no second port).
//!
//! ```text
//!  browser / desktop app ──► :8000 (this server) ──┬─ answered here: media, export, sharing, presets, drafts, the AI
//!                                                   │  hub, files, the built page
//!                                                   └─ the rest ──► pipe ──► backend/worker.py (see worker.rs)
//! ```
//!
//! Who may come in is decided once, in front of everything, by `sharing::gate`: requests from this computer are the
//! owner; a device on the home network is a guest, let in only while sharing is on (and, with a family PIN, once logged
//! in), and then shown the smaller file view. Requests handed to the helper carry the guest's real address, so its own
//! checks decide the same way.

pub mod ai;
pub mod analyzer;
pub mod ass;
pub mod audio_restorer;
pub mod beats;
pub mod check;
pub mod compose;
pub mod compressor;
pub mod config;
pub mod custom_fx;
pub mod difflib;
pub mod drafts;
pub mod editor;
pub mod effects;
pub mod emojis;
pub mod encoders;
pub mod enhancer;
pub mod export;
pub mod files;
pub mod grab;
pub mod judge;
pub mod learn;
pub mod lexicon;
pub mod masks;
pub mod media;
pub mod model;
pub mod music;
pub mod npy;
pub mod pairing;
pub mod presets;
pub mod preview_proxy;
pub mod progress;
pub mod quality;
mod app_lan;
mod remote;
mod remote_compression;
mod remote_control;
mod remote_model;
pub mod sharing;
pub mod subtitle_out;
pub mod tools;
pub mod util;
pub mod worker;

use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::extract::{ConnectInfo, Request, State};
use axum::middleware;
use axum::response::Response;
use axum::routing::{MethodRouter, delete, get, post, put};
use axum::serve::ListenerExt;
use percent_encoding::percent_decode_str;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

pub use config::Config;

pub struct AppState {
    pub cfg: Config,
    /// The Python helper, for every request not answered here.
    pub worker: worker::Worker,
    pub making: media::Making,
    pub progress: Arc<progress::Hub>,
    pub settings: sharing::Settings,
    /// The QR codes on the Share tab and the phones that scanned them.
    pub pairing: pairing::Pairing,
    /// The Android app's route in: configured deployments use the public origin; desktop sharing uses the local TLS
    /// listener and a certificate pin from `.pairing/`.
    pub app_pair: Option<pairing::AppPair>,
    /// Material and the port of the desktop-only HTTPS listener.
    pub app_lan: app_lan::LanState,
    pub presets: presets::Presets,
    pub memory: learn::Memory,
    pub music_cache: music::SearchCache,
}

/// 32 random bytes from the kernel, as hex. Used for keys, so it must not fall back to anything guessable.
pub fn random_hex(bytes: usize) -> std::io::Result<String> {
    let mut buf = vec![0u8; bytes];
    getrandom::fill(&mut buf).map_err(|e| std::io::Error::other(e.to_string()))?;
    Ok(buf.iter().map(|b| format!("{b:02x}")).collect())
}

/// Compares in constant time, so the key cannot be guessed byte by byte from response times.
pub fn same_secret(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// A request from this computer (IPv4 or IPv6 loopback, also IPv4 written as IPv6).
pub fn is_owner(peer: &SocketAddr) -> bool {
    peer.ip().to_canonical().is_loopback()
}

/// Asks `GET /api/health` at `addr` with a plain HTTP/1.0 request (no client library needed for one line). True on a
/// 200. Used to tell "another studio already serves this port" from "something else holds it".
pub async fn healthy(addr: SocketAddr) -> bool {
    let check = async {
        let mut s = tokio::net::TcpStream::connect(addr).await.ok()?;
        s.write_all(b"GET /api/health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").await.ok()?;
        let mut head = [0u8; 16];
        let n = s.read(&mut head).await.ok()?;
        Some(head[..n].starts_with(b"HTTP/1.1 200") || head[..n].starts_with(b"HTTP/1.0 200"))
    };
    tokio::time::timeout(Duration::from_secs(2), check).await.ok().flatten().unwrap_or(false)
}

/// Everything not answered here: to the Python helper.
async fn to_python(State(st): State<Arc<AppState>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request) -> Response {
    st.worker.forward(req, peer).await
}

/// The static folders (and the built page at `/`): served from disk when the file exists, otherwise the request goes
/// to the Python helper, which answers as the studio always did (its 404s, `/kids`, every API route not written here).
async fn front(State(st): State<Arc<AppState>>, ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request) -> Response {
    let readable = matches!(*req.method(), axum::http::Method::GET | axum::http::Method::HEAD);
    if readable {
        let path = percent_decode_str(req.uri().path()).decode_utf8_lossy().into_owned();
        let found = [("/api/output/", &st.cfg.output), ("/api/cache/", &st.cfg.cache), ("/api/fonts/", &st.cfg.fonts)]
            .iter()
            .find_map(|(prefix, dir)| path.strip_prefix(prefix).map(|rest| media::static_file(dir, rest)))
            .unwrap_or_else(|| {
                let api = path.starts_with("/api/") || path.starts_with("/ws/") || path.starts_with("/ai/");
                if api { None } else { media::static_file(&st.cfg.dist, &path) }
            });
        if let Some(file) = found {
            return media::send_static(&file, req).await;
        }
    }
    st.worker.forward(req, peer).await
}

/// GET /api/health  — the studio answers (the same body Python gave).
async fn health() -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({"status": "ok", "service": "videostudio-ai"}))
}

/// A native route whose other methods (OPTIONS preflights, anything new) still reach Python.
fn native(route: MethodRouter<Arc<AppState>>) -> MethodRouter<Arc<AppState>> {
    route.fallback(to_python)
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/api/health", native(get(health)))
        .route("/health", native(get(health)))
        .route("/api/media/stream", native(get(media::stream).head(media::stream)))
        .route("/api/media/thumb", native(get(media::thumb)))
        .route("/api/media/filmstrip", native(get(media::filmstrip)))
        .route("/api/media/info", native(post(media::info)))
        .route("/api/media/mask", native(get(masks::route)))
        .route("/ws/progress/{task_id}", get(progress::socket))
        .route("/api/share/status", native(get(sharing::get_status)))
        .route("/api/share/settings", native(post(sharing::post_settings)))
        .route("/api/share/login", native(post(sharing::login)))
        .route("/api/share/create", native(post(sharing::create)))
        .route("/api/share/list", native(get(sharing::get_list)))
        .route("/api/share/{token}", native(delete(sharing::delete)))
        .route("/api/share/file/{token}", native(get(sharing::file).head(sharing::file)))
        .route("/api/pair/start", native(post(pairing::start)))
        .route("/api/pair/state", native(get(pairing::get_state)))
        .route("/api/pair/hello", native(get(pairing::hello)))
        .route("/api/pair/send", native(post(pairing::send)).layer(DefaultBodyLimit::disable()))
        .route("/api/pair/leave", native(post(pairing::leave)))
        .route("/api/pair/forget", native(post(pairing::forget)))
        .route("/api/pair/app", native(get(pairing::app_code)))
        .route("/pair/{token}", native(get(pairing::scan)))
        .route("/watch/{token}", native(get(sharing::watch)))
        .route("/api/presets", native(get(presets::list).post(presets::save)))
        .route("/api/presets/{preset_id}", native(get(presets::get).delete(presets::delete)))
        .route("/api/drafts", native(get(drafts::list).post(drafts::create)))
        .route("/api/drafts/{draft_id}", native(get(drafts::get).put(drafts::update).delete(drafts::delete)))
        .route("/api/effects/catalog", native(get(effects::catalog)))
        .route("/api/ai/effects/nodes", native(get(|| async { axum::Json(custom_fx::catalog()) })))
        .route("/api/emojis/catalog", native(get(emojis::catalog)))
        .route("/api/emojis/auto", native(post(emojis::auto)))
        .route("/api/upload", native(post(files::upload)).layer(DefaultBodyLimit::disable()))
        .route("/api/load-local", native(post(files::load_local)))
        .route("/api/outputs", native(get(files::outputs)))
        .route("/api/outputs/{name}", native(delete(files::delete_output)))
        .route("/api/library/audio", native(get(files::audio_library)))
        .route("/api/system/encoders", native(get(encoders::system_encoders)))
        .route("/api/edit/export", native(post(export::export)))
        .route("/api/frame", native(post(grab::frame)))
        .route("/api/analyze", native(post(analyzer::route)))
        .route("/api/media/proxy", native(post(preview_proxy::route)))
        .route("/api/quality/analyze", native(post(quality::route)))
        .route("/api/quality/preview", native(post(enhancer::preview_route)))
        .route("/api/quality/enhance", native(post(enhancer::enhance_route)))
        .route("/api/compression/run", native(post(compressor::route)))
        .route("/api/audio/capabilities", native(get(audio_restorer::capabilities)))
        .route("/api/audio/preview", native(post(audio_restorer::preview_route)))
        .route("/api/audio/beats", native(post(beats::route)))
        .route("/api/render", native(post(subtitle_out::render)))
        .route("/api/ai/overview", native(get(ai::api::overview)))
        .route("/api/ai/providers", native(post(ai::api::provider_add)))
        .route("/api/ai/providers/test", native(post(ai::api::provider_test)))
        .route("/api/ai/providers/{provider_id}", native(put(ai::api::provider_update).delete(ai::api::provider_delete)))
        .route("/api/ai/routes/{task}", native(put(ai::api::route_set)))
        .route("/api/ai/prefs", native(put(ai::api::prefs_set)))
        .route("/api/ai/models", native(get(ai::api::models_status)))
        .route("/api/ai/models/{model_id}", native(delete(ai::api::model_remove)))
        .route("/api/ai/models/{model_id}/install", native(post(ai::api::model_install)))
        .route("/api/ai/models/{model_id}/cancel", native(post(ai::api::model_cancel)))
        .route("/api/ai/discover", native(get(ai::api::discover_list)))
        .route("/api/ai/discover/scan", native(post(ai::api::discover_scan)))
        .route("/api/ai/discover/server", native(post(ai::api::discover_add_server)))
        .route("/api/ai/models/{model_id}/placement", native(get(ai::api::model_placement)))
        .route("/internal/ai/launch-plan", post(ai::api::launch_plan))
        .route("/internal/memory/words", post(learn::words))
        .route("/api/ai/hf/installed", native(get(ai::api::hf_installed)))
        .route("/api/ai/hf/install", native(post(ai::api::hf_install).delete(ai::api::hf_uninstall)))
        .route("/api/ai/hf/sections", native(get(ai::api::hf_sections)))
        .route("/api/ai/hf/search", native(post(ai::api::hf_search)))
        .route("/api/ai/hf/model", native(get(ai::api::hf_model)))
        .route("/api/ai/hf/ladder", native(get(ai::api::hf_ladder)))
        .route("/api/ai/hf/siblings", native(get(ai::api::hf_siblings)))
        .route("/api/ai/hf/upgrades", native(get(ai::api::hf_upgrades)))
        .route("/api/setup/plan", native(get(ai::api::setup_plan)))
        .route("/api/setup/install", native(post(ai::api::setup_install)))
        .route("/api/setup/stop", native(post(ai::api::setup_stop)))
        .route("/api/ai/languages", native(get(ai::api::languages)))
        .route("/api/ai/ideas/platforms", native(get(ai::api::platforms)))
        .route("/api/ai/music/moods", native(get(ai::api::music_moods)))
        .route("/api/export", native(post(subtitle_out::export)))
        .route("/api/media/extract-audio", native(post(grab::extract_audio)))
        .route("/api/music/catalog", native(get(music::catalog)))
        .route("/api/music/search", native(get(music::search)))
        .route("/api/music/fetch", native(post(music::fetch)))
        .route("/api/memory", native(get(learn::listing)))
        .route("/api/memory/learn", native(post(learn::learn)))
        .route("/api/memory/corrections", native(post(learn::add)))
        .route("/api/memory/corrections/{entry_id}", native(put(learn::change).delete(learn::remove)))
        .route("/api/memory/apply", native(post(learn::apply)))
        .route("/api/memory/prefs", native(post(learn::prefs)))
        .fallback(front)
        // Python took request bodies of any size; captions and projects of long videos run to megabytes.
        .layer(DefaultBodyLimit::max(256 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(state.clone(), sharing::gate))
        .with_state(state)
}

/// Takes the port. When another studio already serves it (the desktop app run on its own, a second copy), waits and takes
/// over as soon as that one closes, instead of failing (under systemd a failure means a restart every 5 s, for ever).
/// Anything else on the port is an error at once. None when `shutdown` came first.
async fn bind_when_free(
    addr: SocketAddr,
    shutdown: &mut std::pin::Pin<Box<impl Future<Output = ()>>>,
) -> std::io::Result<Option<tokio::net::TcpListener>> {
    let local = SocketAddr::new(std::net::Ipv4Addr::LOCALHOST.into(), addr.port());
    let mut waiting = false;
    loop {
        match tokio::net::TcpListener::bind(addr).await {
            Ok(listener) => {
                if waiting {
                    eprintln!("videostudio: the port is free again; taking over");
                }
                return Ok(Some(listener));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && (waiting || healthy(local).await) => {
                if !waiting {
                    eprintln!("videostudio: another studio is serving port {} (the desktop app?); waiting to take over", addr.port());
                    waiting = true;
                }
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                    _ = shutdown.as_mut() => return Ok(None),
                }
            }
            Err(e) => return Err(e),
        }
    }
}

/// Runs the whole server: starts the Python helper, listens on `cfg.listen`, and when `shutdown` resolves stops taking
/// requests, gives open ones a moment, then stops the helper cleanly. Returns when everything is down.
pub async fn serve(cfg: Config, shutdown: impl Future<Output = ()> + Send + 'static) -> std::io::Result<()> {
    let cfg = cfg.prepare()?;
    let remote_settings = remote::Settings::from_env(cfg.listen)?;
    let mut shutdown = Box::pin(shutdown);
    let Some(listener) = bind_when_free(cfg.listen, &mut shutdown).await? else { return Ok(()) };
    let app_pair = remote_settings.as_ref().map(|s| pairing::AppPair {
        origin: s.origin.clone(),
        token: s.token.clone(),
        full_ui: s.full_ui,
        pin: None,
    });
    let local_material = if remote_settings.is_none() {
        match app_lan::prepare(&cfg) {
            Ok(material) => Some(material),
            Err(error) => {
                eprintln!("videostudio: phone pairing unavailable: {error}");
                None
            }
        }
    } else {
        None
    };
    let app_pair = match (app_pair, local_material.as_ref()) {
        (Some(pair), _) => Some(pair),
        (None, Some(material)) => Some(pairing::AppPair {
            origin: None,
            token: material.token.clone(),
            full_ui: true,
            pin: Some(material.pin.clone()),
        }),
        (None, None) => None,
    };
    let app_lan = local_material.map(app_lan::LanState::with).unwrap_or_default();
    // The phone listener is bound here, but its Router waits for the helper: the control room answers from it.
    let remote_socket = if let Some(settings) = remote_settings {
        let addr = settings.listen;
        Some((tokio::net::TcpListener::bind(addr).await?, settings))
    } else {
        None
    };
    // TCP_NODELAY: without it a small reply (a thumbnail, the page) waits ~40 ms for the client's delayed ACK.
    let listener = listener.tap_io(|tcp| {
        let _ = tcp.set_nodelay(true);
    });
    // A fresh key every start: the helper checks it on `/internal/...` calls, which only this server makes.
    let internal_key = random_hex(32)?;
    let env = vec![
        ("VIDEOSTUDIO_PUBLIC_HOST".into(), cfg.listen.ip().to_string()),
        ("VIDEOSTUDIO_PUBLIC_PORT".into(), cfg.listen.port().to_string()),
        ("VIDEOSTUDIO_INTERNAL_KEY".into(), internal_key.clone()),
    ];
    let hub: Arc<progress::Hub> = Default::default();
    let (worker, sup) = worker::start(cfg.python_bin.clone(), cfg.root.clone(), cfg.listen, env, internal_key, hub.clone());
    ai::engines::set_worker(worker.clone());
    let state = Arc::new(AppState {
        worker,
        cfg: cfg.clone(),
        making: Default::default(),
        progress: hub,
        settings: Default::default(),
        pairing: Default::default(),
        app_pair,
        app_lan,
        presets: Default::default(),
        memory: Default::default(),
        music_cache: Default::default(),
    });
    learn::repair(&state);
    // Sharing was left on last run: put the studio on the home network now, not only when Pair-with-phone is
    // pressed — otherwise the Share tab advertises LAN links (watch links included) that no phone can reach.
    if state.settings.get(&sharing::path_of(&state)).get("lan_enabled").and_then(serde_json::Value::as_bool).unwrap_or(false) {
        pairing::open_lan(&state).await;
    }
    // Models other programs keep on this computer: searched once at start, in the background, so the AI tab has them ready.
    let scan_cfg = state.cfg.clone();
    tokio::task::spawn_blocking(move || {
        let _ = ai::discover::rescan(&scan_cfg);
    });
    match &state.cfg.python_bin {
        Some(py) => eprintln!("videostudio: listening on http://{} (Python helper: {})", state.cfg.listen, py.display()),
        None => eprintln!("videostudio: listening on http://{} (without the Python helper)", state.cfg.listen),
    }

    // The studio page is built once and shared with the phone listener when full UI is on. That gives a paired phone the
    // very same Router the desktop uses: every tab, every API, the same permission gate.
    let remote_worker = state.worker.clone();
    let studio = router(state);
    let remote_listener = if let Some((listener, settings)) = remote_socket {
        let addr = settings.listen;
        let page = settings.full_ui.then(|| studio.clone());
        let full = settings.full_ui;
        let router = remote::router(
            settings,
            &cfg,
            remote_worker,
            tools::binary(&cfg.root, "ffmpeg"),
            tools::binary(&cfg.root, "ffprobe"),
            page,
        )?;
        eprintln!(
            "videostudio: mobile editing proxy target on http://{addr} (HTTPS and Bearer authentication required externally{})",
            if full { "; full studio UI on, session cookie required" } else { "" }
        );
        Some((listener, router))
    } else {
        None
    };

    let (stopping_tx, mut stopping) = tokio::sync::watch::channel(false);
    let remote_task = remote_listener.map(|(listener, router)| {
        let mut stopping = stopping.clone();
        tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                let _ = stopping.wait_for(|s| *s).await;
                })
                .await
        })
    });
    let app = studio.into_make_service_with_connect_info::<SocketAddr>();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        let _ = stopping.wait_for(|s| *s).await;
    });
    let server = tokio::spawn(async move { server.await });
    shutdown.await;
    let _ = stopping_tx.send(true);
    // Open streams (a video being watched, a websocket) do not end by themselves: give them two seconds.
    let _ = tokio::time::timeout(Duration::from_secs(2), server).await;
    if let Some(remote_task) = remote_task {
        let _ = tokio::time::timeout(Duration::from_secs(2), remote_task).await;
    }
    sup.shutdown().await;
    Ok(())
}
