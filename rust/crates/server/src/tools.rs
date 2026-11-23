//! Running ffmpeg and ffprobe.
//!
//! Which binary: the ffmpeg downloaded in the AI Models tab (`engines/ffmpeg/<version>/bin/`) when there is one, otherwise
//! the one on PATH: the same rule as Python's `ai/tools.activate`. It is looked up on every run (one small folder read),
//! because a download can finish while the server is running.
//!
//! How many at once: picture work (thumbnails, filmstrips) can arrive in bursts of dozens when the timeline opens. Each
//! ffmpeg already uses several threads, so `LIMIT` caps how many run together; the rest wait their turn instead of
//! making every one of them slow.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;

use tokio::process::Command;
use tokio::sync::Semaphore;

/// ffmpeg processes allowed at the same time (half the cores, at least two).
fn limit() -> &'static Semaphore {
    static SEM: OnceLock<Semaphore> = OnceLock::new();
    SEM.get_or_init(|| {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        Semaphore::new((cores / 2).max(2))
    })
}

/// The path of `name` ("ffmpeg" or "ffprobe") to run.
pub fn binary(root: &Path, name: &str) -> PathBuf {
    let mut found: Vec<PathBuf> = std::fs::read_dir(root.join("engines").join("ffmpeg"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path().join("bin").join(name))
        .filter(|p| p.is_file())
        .collect();
    found.sort();
    found.into_iter().next().unwrap_or_else(|| PathBuf::from(name))
}

/// What a finished tool run gave back.
pub struct Output {
    pub ok: bool,
    /// The exit code; None when the tool never started, timed out or was killed by a signal.
    pub code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

/// Runs `name` with `args`, waits at most `timeout`, and kills it if it takes longer (a stuck decode must not hold a
/// slot for ever). Never fails: a missing binary or a timeout is an `Output` with `ok: false` and the reason in `stderr`.
pub async fn run(root: &Path, name: &str, args: &[&str], timeout: Duration) -> Output {
    let _slot = limit().acquire().await.expect("the semaphore is never closed");
    run_unlimited(root, name, args, timeout).await
}

/// `run` without waiting for a slot: for long background work (a preview copy can take minutes) that must neither wait
/// behind a burst of thumbnails nor hold a slot the thumbnails need.
pub async fn run_unlimited(root: &Path, name: &str, args: &[&str], timeout: Duration) -> Output {
    let child = Command::new(binary(root, name))
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn();
    let child = match child {
        Ok(c) => c,
        Err(e) => return Output { ok: false, code: None, stdout: Vec::new(), stderr: format!("{name} could not start: {e}") },
    };
    match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => Output { ok: out.status.success(), code: out.status.code(), stdout: out.stdout, stderr: String::from_utf8_lossy(&out.stderr).into_owned() },
        Ok(Err(e)) => Output { ok: false, code: None, stdout: Vec::new(), stderr: e.to_string() },
        Err(_) => Output { ok: false, code: None, stdout: Vec::new(), stderr: format!("{name} took longer than {} s", timeout.as_secs()) },
    }
}
