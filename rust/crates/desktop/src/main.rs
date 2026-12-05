//! Makia-auto-video-editor as a desktop app (Tauri 2): the studio's page in a native window.
//!
//! Two ways it runs, decided at start:
//! * **Attach**: a studio already answers on the port (the systemd service, or another copy). The window just shows it,
//!   and closing the window leaves that studio running for its other users (the family on the Wi-Fi, MakiaChat).
//! * **Embedded**: nothing answers. The studio server (the `videostudio` crate, which also starts its Python helper) runs
//!   inside this app, and closing the window stops it cleanly, the Python helper and its engines included.
//!
//! The page is the same one a browser gets, loaded from `http://localhost:<port>`. What a browser does by itself and a
//! webview does not is set up here: downloads (exports) are saved to ~/Downloads, HTML drag and drop reaches the page
//! (the timeline needs it), and any link leaving the studio, or asking for a new window, opens in the normal browser.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::webview::{DownloadEvent, NewWindowResponse};
use tauri::{RunEvent, Url, WebviewUrl, WebviewWindowBuilder};
use tokio::sync::oneshot;

/// The embedded server, kept so it can be stopped when the app quits.
struct Embedded {
    stop: oneshot::Sender<()>,
    done: tauri::async_runtime::JoinHandle<std::io::Result<()>>,
}

fn port() -> u16 {
    std::env::var("PORT").ok().and_then(|p| p.trim().parse().ok()).unwrap_or(8000)
}

/// Starts the studio server inside this process and waits (up to 10 s) until it takes connections.
fn start_embedded(addr: SocketAddr) -> Result<Embedded, String> {
    let cfg = videostudio::Config::from_env()?;
    let (stop, stopped) = oneshot::channel::<()>();
    let done = tauri::async_runtime::spawn(videostudio::serve(cfg, async {
        let _ = stopped.await;
    }));
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok() {
            return Ok(Embedded { stop, done });
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Err(format!("the studio server did not start on {addr}"))
}

/// ~/Downloads/<name>, with " (2)", " (3)"... added when that name is taken, so an export never replaces another file.
fn download_target(suggested: &Path, url: &Url) -> PathBuf {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp"));
    let dir = std::env::var_os("XDG_DOWNLOAD_DIR").map(PathBuf::from).unwrap_or_else(|| home.join("Downloads"));
    let _ = std::fs::create_dir_all(&dir);
    let name = suggested
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .or_else(|| url.path_segments().and_then(|mut s| s.next_back().map(str::to_owned)).filter(|n| !n.is_empty()))
        .unwrap_or_else(|| "download".into());
    let first = dir.join(&name);
    if !first.exists() {
        return first;
    }
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() => (s.to_owned(), format!(".{e}")),
        _ => (name.clone(), String::new()),
    };
    (2..).map(|n| dir.join(format!("{stem} ({n}){ext}"))).find(|p| !p.exists()).expect("some free name exists")
}

/// Opens a link in the person's own browser.
fn open_outside(url: &Url) {
    let _ = std::process::Command::new("xdg-open").arg(url.as_str()).spawn();
}

fn is_studio(url: &Url, port: u16) -> bool {
    matches!(url.host_str(), Some("localhost" | "127.0.0.1")) && url.port_or_known_default() == Some(port)
}

/// WebKitGTK on an NVIDIA card under Wayland stops with "Error 71 (Protocol error) dispatching to Wayland display" as
/// soon as the page draws: the driver's explicit sync and WebKit's buffers disagree. Turning explicit sync off for this
/// process fixes it (tried on an RTX 5070 laptop under KDE Plasma); a value already set by the person wins.
fn nvidia_wayland_workaround() {
    let wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
    let nvidia = Path::new("/proc/driver/nvidia/version").exists();
    if wayland && nvidia && std::env::var_os("__NV_DISABLE_EXPLICIT_SYNC").is_none() {
        // SAFETY: called first thing in main, before any other thread exists.
        unsafe { std::env::set_var("__NV_DISABLE_EXPLICIT_SYNC", "1") };
    }
}

fn main() {
    nvidia_wayland_workaround();
    let port = port();
    let local = SocketAddr::new(Ipv4Addr::LOCALHOST.into(), port);
    let attached = tauri::async_runtime::block_on(videostudio::healthy(local));
    let embedded = if attached {
        None
    } else {
        match start_embedded(local) {
            Ok(e) => Some(e),
            Err(e) => {
                eprintln!("VideoStudio: {e}");
                std::process::exit(1);
            }
        }
    };
    let embedded = Mutex::new(embedded);
    let page: Url = format!("http://localhost:{port}/").parse().expect("a valid address");

    let app = tauri::Builder::default()
        .setup(move |app| {
            // Ctrl+C or SIGTERM (log-out, `kill`) closes the app the normal way, so an embedded studio is stopped too
            // instead of leaving its Python running on the port.
            let handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                use tokio::signal::unix::{SignalKind, signal};
                let (Ok(mut term), Ok(mut int)) = (signal(SignalKind::terminate()), signal(SignalKind::interrupt())) else { return };
                tokio::select! {
                    _ = term.recv() => {}
                    _ = int.recv() => {}
                }
                handle.exit(0);
            });
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(page))
                .title("Makia-auto-video-editor")
                .inner_size(1440.0, 900.0)
                .min_inner_size(960.0, 600.0)
                .maximized(true)
                .disable_drag_drop_handler()
                .on_page_load(|webview, payload| {
                    if matches!(payload.event(), tauri::webview::PageLoadEvent::Finished) {
                        eprintln!("VideoStudio: page loaded ({})", webview.url().map(|u| u.to_string()).unwrap_or_default());
                    }
                })
                .on_navigation(move |url| {
                    let inside = is_studio(url, port) || matches!(url.scheme(), "data" | "blob" | "about");
                    if !inside {
                        open_outside(url);
                    }
                    inside
                })
                .on_new_window(|url, _features| {
                    open_outside(&url);
                    NewWindowResponse::Deny
                })
                .on_download(|_webview, event| {
                    match event {
                        DownloadEvent::Requested { url, destination } => {
                            *destination = download_target(destination, &url);
                            eprintln!("VideoStudio: saving {} to {}", url, destination.display());
                        }
                        DownloadEvent::Finished { path, success, .. } => {
                            eprintln!("VideoStudio: download {} ({:?})", if success { "finished" } else { "failed" }, path);
                        }
                        _ => {}
                    }
                    true
                })
                .build()?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("the window can be created");

    app.run(move |_app, event| {
        if let RunEvent::Exit = event {
            let taken = embedded.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(Embedded { stop, done }) = taken {
                let _ = stop.send(());
                // The Python helper gets up to 15 s to stop its engines (worker::STOP_GRACE); wait a little longer than that.
                let _ = tauri::async_runtime::block_on(async { tokio::time::timeout(Duration::from_secs(20), done).await });
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downloads_never_replace_a_file() {
        let dir = std::env::temp_dir().join(format!("vs-dl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // SAFETY: tests in this binary do not read XDG_DOWNLOAD_DIR from other threads.
        unsafe { std::env::set_var("XDG_DOWNLOAD_DIR", &dir) };
        let url: Url = "http://localhost:8000/api/output/lesson.mp4".parse().unwrap();
        let first = download_target(Path::new("/tmp/lesson.mp4"), &url);
        assert_eq!(first, dir.join("lesson.mp4"));
        std::fs::write(&first, b"x").unwrap();
        assert_eq!(download_target(Path::new("/tmp/lesson.mp4"), &url), dir.join("lesson (2).mp4"));
        assert_eq!(download_target(Path::new(""), &url), dir.join("lesson (2).mp4"), "the name comes from the address when none is given");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_the_studio_stays_in_the_window() {
        assert!(is_studio(&"http://localhost:8000/x".parse().unwrap(), 8000));
        assert!(is_studio(&"http://127.0.0.1:8000/".parse().unwrap(), 8000));
        assert!(!is_studio(&"https://t.me/share/url".parse().unwrap(), 8000));
        assert!(!is_studio(&"http://localhost:5173/".parse().unwrap(), 8000));
    }
}
