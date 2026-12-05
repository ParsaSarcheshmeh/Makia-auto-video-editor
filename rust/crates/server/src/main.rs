//! `videostudio`: the studio server. Started by run.sh (and so by the systemd unit); see lib.rs for what it does.
//!
//! ```text
//! videostudio              serve on $PORT (8000) with the Python helper (backend/worker.py) behind it
//! videostudio --no-python  serve without the helper: only the parts written in Rust answer (tests)
//! ```

use videostudio::Config;

#[tokio::main]
async fn main() {
    let mut cfg = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("videostudio: {e}");
            std::process::exit(2);
        }
    };
    // `videostudio ass <job.json>`: prints the ASS file for {captions, preset, width, height} (used by the parity checks).
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("check") {
        // `videostudio check <function>`: one JSON object of arguments per line on stdin, one JSON answer per line out.
        let name = args.get(1).cloned().unwrap_or_default();
        let cfg = cfg.clone().prepare().expect("the project folders exist");
        for line in std::io::stdin().lines().map_while(Result::ok) {
            let input: serde_json::Value = serde_json::from_str(&line).unwrap_or_default();
            let out = match videostudio::check::run(&name, &input) {
                Err(e) if e.starts_with("no such function") => videostudio::check::run_async(&cfg, &name, &input).await,
                other => other,
            }
            .unwrap_or_else(|e| serde_json::json!({"error": e}));
            println!("{out}");
        }
        return;
    }
    if args.first().map(String::as_str) == Some("ass") {
        return print_ass(&cfg, args.get(1).map(String::as_str).unwrap_or("-")).await;
    }
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--no-python" => cfg.python_bin = None,
            "--version" => return println!("videostudio {}", env!("CARGO_PKG_VERSION")),
            other => {
                eprintln!("videostudio: unknown option {other}");
                std::process::exit(2);
            }
        }
    }
    if let Err(e) = videostudio::serve(cfg, stop_signal()).await {
        eprintln!("videostudio: {e}");
        std::process::exit(1);
    }
}

async fn print_ass(cfg: &Config, file: &str) {
    let text = if file == "-" {
        std::io::read_to_string(std::io::stdin()).unwrap_or_default()
    } else {
        std::fs::read_to_string(file).unwrap_or_default()
    };
    let job: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    let captions = job.get("captions").and_then(|c| c.as_array()).cloned().unwrap_or_default();
    let preset = job.get("preset").and_then(|p| p.as_object()).cloned().unwrap_or_default();
    let (w, h) = (job.get("width").and_then(|v| v.as_i64()).unwrap_or(1080), job.get("height").and_then(|v| v.as_i64()).unwrap_or(1920));
    let paths = videostudio::ass::Paths { root: &cfg.root, fonts: &cfg.root.join("fonts"), cache: &cfg.root.join("cache") };
    print!("{}", videostudio::ass::generate(&paths, &captions, &preset, w, h).await);
}

/// Resolves on Ctrl+C (SIGINT, also what the systemd unit sends) or SIGTERM.
#[cfg(unix)]
async fn stop_signal() {
    use tokio::signal::unix::{SignalKind, signal};
    let mut term = signal(SignalKind::terminate()).expect("a SIGTERM handler can be installed");
    let mut int = signal(SignalKind::interrupt()).expect("a SIGINT handler can be installed");
    tokio::select! {
        _ = term.recv() => {}
        _ = int.recv() => {}
    }
}

/// Windows has no POSIX signals: Ctrl+C is the one shutdown the console delivers.
#[cfg(not(unix))]
async fn stop_signal() {
    tokio::signal::ctrl_c().await.expect("a Ctrl+C handler can be installed");
}
