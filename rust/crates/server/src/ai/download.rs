//! Resumable model downloads with live progress, and build scripts run as jobs (a port of `backend/ai/download.py`).
//!
//! Big model files fail halfway on flaky links (proxies reset connections). Each file is written to `<name>.part`,
//! resumed with an HTTP Range request after any error (up to 60 tries, waiting a little longer each time), and renamed
//! to its final name only once its size matches what the server announced, so a cut-off model is never taken for a
//! whole one. Only https addresses on Hugging Face and GitHub are fetched, and the addresses come from the catalog,
//! never from the browser.
//!
//! A job is `{id, state, files, total_bytes, done_bytes, percent, speed, error}`; `state` goes queued -> running ->
//! (installing ->) done, or error / cancelled. Builds (`start_command`) report steps instead of bytes: the script
//! prints `@@step <n> <what>` lines, and the rest of its output is kept as a short log.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

const ALLOWED_HOSTS: &[&str] = &["huggingface.co", "github.com", "githubusercontent.com", "hf.co"];
const MAX_ATTEMPTS: u32 = 60;

/// Work to do once every file is there (unpack an archive, check a build); an Err fails the job.
pub type After = Box<dyn FnOnce() -> Result<(), String> + Send>;

struct Build {
    message: String,
    log: Vec<String>,
    steps: usize,
    step: usize,
}

struct Job {
    /// Place in the list: a job started again under the same id keeps its first place (Python dict order).
    seq: u64,
    id: String,
    state: &'static str,
    files: Vec<String>,
    total: u64,
    done: u64,
    base: u64,
    speed: f64,
    error: String,
    tick: (Instant, u64),
    build: Option<Build>,
}

type Shared = Arc<(Mutex<Job>, AtomicBool)>;

fn jobs() -> &'static Mutex<HashMap<String, Shared>> {
    static J: OnceLock<Mutex<HashMap<String, Shared>>> = OnceLock::new();
    J.get_or_init(Default::default)
}

fn public(job: &Job) -> Value {
    let percent = if job.total > 0 { crate::util::py_round((job.done as f64 / job.total as f64 * 100.0).min(100.0), 1) } else { 0.0 };
    let mut out = json!({
        "id": job.id, "state": job.state, "files": job.files, "total_bytes": job.total, "done_bytes": job.done,
        "percent": percent, "speed": job.speed as i64, "error": job.error,
    });
    if let Some(b) = &job.build {
        out["percent"] = json!(crate::util::py_round(100.0 * b.step as f64 / b.steps as f64, 1));
        out["message"] = json!(b.message);
        out["log"] = json!(b.log[b.log.len().saturating_sub(12)..]);
        out["build"] = json!(true);
    }
    out
}

fn host_ok(url: &str) -> bool {
    url.starts_with("https://")
        && reqwest::Url::parse(url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_ascii_lowercase))
            .is_some_and(|h| ALLOWED_HOSTS.iter().any(|a| h == *a || h.ends_with(&format!(".{a}"))))
}

/// The running (or last) job of this id, if there is one.
fn running(id: &str) -> Option<Value> {
    let map = jobs().lock().unwrap_or_else(|e| e.into_inner());
    let job = map.get(id)?;
    let j = job.0.lock().unwrap_or_else(|e| e.into_inner());
    matches!(j.state, "queued" | "running" | "installing").then(|| public(&j))
}

fn new_job(id: &str, files: Vec<String>, state: &'static str, build: Option<Build>) -> Shared {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut map = jobs().lock().unwrap_or_else(|e| e.into_inner());
    let seq = map.get(id).map_or_else(|| SEQ.fetch_add(1, Ordering::Relaxed), |old| old.0.lock().unwrap_or_else(|e| e.into_inner()).seq);
    let job = Arc::new((
        Mutex::new(Job {
            seq,
            id: id.into(),
            state,
            files,
            total: 0,
            done: 0,
            base: 0,
            speed: 0.0,
            error: String::new(),
            tick: (Instant::now(), 0),
            build,
        }),
        AtomicBool::new(false),
    ));
    map.insert(id.to_owned(), job.clone());
    job
}

fn set<F: FnOnce(&mut Job)>(job: &Shared, f: F) {
    f(&mut job.0.lock().unwrap_or_else(|e| e.into_inner()));
}

/// Begins (or joins) the download of `files` = [(url, destination)] (download.start).
pub fn start(id: &str, files: Vec<(String, PathBuf)>, after: Option<After>) -> Value {
    if let Some(existing) = running(id) {
        return existing;
    }
    let names = files.iter().map(|(_, d)| d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).collect();
    let job = new_job(id, names, "queued", None);
    if files.iter().any(|(u, _)| !host_ok(u)) {
        set(&job, |j| {
            j.state = "error";
            j.error = "Download address is not allowed".into();
        });
        return public(&job.0.lock().unwrap_or_else(|e| e.into_inner()));
    }
    let reply = public(&job.0.lock().unwrap_or_else(|e| e.into_inner()));
    tokio::spawn(run(job, files, after));
    reply
}

enum Stop {
    Cancelled,
    Failed(String),
}

async fn run(job: Shared, files: Vec<(String, PathBuf)>, after: Option<After>) {
    set(&job, |j| j.state = "running");
    let result: Result<(), Stop> = async {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(60))
            .build()
            .map_err(|e| Stop::Failed(e.to_string()))?;
        let mut sizes = Vec::new();
        for (url, dest) in &files {
            let whole = dest.exists() && !part_of(dest).exists();
            sizes.push(if whole {
                std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0)
            } else {
                remote_size(&client, url).await.map_err(Stop::Failed)?
            });
        }
        set(&job, |j| j.total = sizes.iter().sum());
        for ((url, dest), size) in files.iter().zip(sizes) {
            set(&job, |j| j.base = j.done);
            fetch_one(&client, url, dest, &job, size).await?;
        }
        Ok(())
    }
    .await;
    let result = match result {
        Ok(()) => match after {
            Some(f) => {
                set(&job, |j| j.state = "installing");
                tokio::task::spawn_blocking(f).await.map_err(|e| e.to_string()).and_then(|r| r).map_err(Stop::Failed)
            }
            None => Ok(()),
        },
        Err(e) => Err(e),
    };
    set(&job, |j| match result {
        Ok(()) => {
            j.state = "done";
            j.done = j.total;
        }
        Err(Stop::Cancelled) => j.state = "cancelled",
        Err(Stop::Failed(e)) => {
            j.state = "error";
            j.error = e.chars().take(300).collect();
        }
    });
}

fn part_of(dest: &Path) -> PathBuf {
    dest.with_file_name(format!("{}.part", dest.file_name().map(|n| n.to_string_lossy()).unwrap_or_default()))
}

/// The file's whole size, asked with a one-byte range (redirects followed); the body is not read.
async fn remote_size(client: &reqwest::Client, url: &str) -> Result<u64, String> {
    let resp = client.get(url).header("Range", "bytes=0-0").send().await.map_err(|e| e.to_string())?;
    if resp.status().as_u16() == 206 {
        let range = resp.headers().get("content-range").and_then(|v| v.to_str().ok()).unwrap_or("0/0");
        return Ok(range.rsplit('/').next().and_then(|t| t.trim().parse().ok()).unwrap_or(0));
    }
    let resp = resp.error_for_status().map_err(|e| e.to_string())?;
    Ok(resp.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(0))
}

async fn fetch_one(client: &reqwest::Client, url: &str, dest: &Path, job: &Shared, size: u64) -> Result<(), Stop> {
    use tokio::io::AsyncWriteExt;
    let fail = |e: &dyn std::fmt::Display| Stop::Failed(e.to_string());
    let part = part_of(dest);
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).map_err(|e| fail(&e))?;
    }
    if dest.exists() && std::fs::metadata(dest).is_ok_and(|m| m.len() == size) {
        set(job, |j| j.done += size);
        return Ok(());
    }
    if dest.exists() && !part.exists() {
        // A cut-off copy under the final name: resume it instead of starting over.
        std::fs::rename(dest, &part).map_err(|e| fail(&e))?;
    }
    let mut attempts = 0u32;
    loop {
        let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        set(job, |j| j.done = j.base + have);
        if size > 0 && have >= size {
            break;
        }
        if job.1.load(Ordering::Relaxed) {
            return Err(Stop::Cancelled);
        }
        let attempt: Result<bool, Stop> = async {
            let mut req = client.get(url);
            if have > 0 {
                req = req.header("Range", format!("bytes={have}-"));
            }
            let resp = req.send().await.map_err(|e| fail(&e))?;
            if resp.status().as_u16() == 416 {
                return Ok(true);
            }
            let mut resp = resp.error_for_status().map_err(|e| fail(&e))?;
            if have > 0 && resp.status().as_u16() != 206 {
                // The server ignored Range: start over.
                have = 0;
                set(job, |j| j.done = j.base);
            }
            let mut file = tokio::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .append(have > 0)
                .truncate(have == 0)
                .open(&part)
                .await
                .map_err(|e| fail(&e))?;
            while let Some(chunk) = resp.chunk().await.map_err(|e| fail(&e))? {
                if job.1.load(Ordering::Relaxed) {
                    return Err(Stop::Cancelled);
                }
                file.write_all(&chunk).await.map_err(|e| fail(&e))?;
                set(job, |j| {
                    j.done += chunk.len() as u64;
                    let elapsed = j.tick.0.elapsed().as_secs_f64();
                    if elapsed >= 1.0 {
                        j.speed = (j.done.saturating_sub(j.tick.1)) as f64 / elapsed;
                        j.tick = (Instant::now(), j.done);
                    }
                });
            }
            file.flush().await.map_err(|e| fail(&e))?;
            Ok(false)
        }
        .await;
        match attempt {
            Ok(true) => break,
            Ok(false) => {}
            Err(Stop::Cancelled) => return Err(Stop::Cancelled),
            Err(Stop::Failed(e)) => {
                // A network hiccup: wait a little and resume from what the .part file holds.
                attempts += 1;
                if attempts >= MAX_ATTEMPTS {
                    return Err(Stop::Failed(format!("gave up after {attempts} retries: {e}")));
                }
                tokio::time::sleep(Duration::from_secs(u64::from((1 + attempts).min(10)))).await;
                continue;
            }
        }
        if size == 0 {
            break;
        }
    }
    let got = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if size > 0 && got != size {
        let name = dest.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        return Err(Stop::Failed(format!("{name}: got {got} bytes, expected {size}")));
    }
    std::fs::rename(&part, dest).map_err(|e| fail(&e))
}

/// Runs a bash `script` in `cwd` as a job shown like a download (download.start_command): `@@step <n> <what>` lines
/// set the percent (n over the number of such lines in the script) and the message, every other line goes to a log
/// (the last 40 kept). Cancel stops the whole process group.
pub fn start_command(id: &str, script: &str, cwd: &Path, env: Vec<(String, String)>, after: Option<After>) -> Value {
    if let Some(existing) = running(id) {
        return existing;
    }
    let steps = script.lines().filter(|l| l.starts_with("echo \"@@step ")).count().max(1);
    let job = new_job(id, Vec::new(), "running", Some(Build { message: "starting".into(), log: Vec::new(), steps, step: 0 }));
    let reply = public(&job.0.lock().unwrap_or_else(|e| e.into_inner()));
    let (script, cwd) = (format!("exec 2>&1\nset -euo pipefail\n{script}"), cwd.to_path_buf());
    tokio::spawn(async move {
        let result = run_script(&job, &script, &cwd, env).await;
        let result = match result {
            Ok(()) => {
                set(&job, |j| {
                    if let Some(b) = j.build.as_mut() {
                        b.step = b.steps;
                    }
                });
                match after {
                    Some(f) => {
                        set(&job, |j| j.state = "installing");
                        tokio::task::spawn_blocking(f).await.map_err(|e| e.to_string()).and_then(|r| r).map_err(Stop::Failed)
                    }
                    None => Ok(()),
                }
            }
            Err(e) => Err(e),
        };
        set(&job, |j| match result {
            Ok(()) => {
                j.state = "done";
                if let Some(b) = j.build.as_mut() {
                    b.message = "done".into();
                }
            }
            Err(Stop::Cancelled) => j.state = "cancelled",
            Err(Stop::Failed(e)) => {
                j.state = "error";
                j.error = e.chars().take(400).collect();
            }
        });
    });
    reply
}

async fn run_script(job: &Shared, script: &str, cwd: &Path, env: Vec<(String, String)>) -> Result<(), Stop> {
    use tokio::io::AsyncBufReadExt;
    let mut command = tokio::process::Command::new("bash");
    command.arg("-c").arg(script).current_dir(cwd).envs(env).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped());
    // A build runs as its own process group so stopping it also stops what it started.
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command.spawn().map_err(|e| Stop::Failed(e.to_string()))?;
    let pid = child.id().unwrap_or(0) as i32;
    let mut lines = tokio::io::BufReader::new(child.stdout.take().expect("stdout is piped")).lines();
    let stop_group = || {
        #[cfg(unix)]
        {
        // SAFETY: signalling the process group this job started.
        unsafe { libc::killpg(pid, libc::SIGTERM) };
        }
        #[cfg(not(unix))]
        let _ = pid;
    };
    loop {
        let line = tokio::select! {
            l = lines.next_line() => l,
            _ = tokio::time::sleep(Duration::from_millis(500)) => {
                if job.1.load(Ordering::Relaxed) { stop_group(); break; }
                continue;
            }
        };
        let Ok(Some(line)) = line else { break };
        if job.1.load(Ordering::Relaxed) {
            stop_group();
            break;
        }
        let line = line.trim_end().to_owned();
        set(job, |j| {
            let Some(b) = j.build.as_mut() else { return };
            if let Some(rest) = line.strip_prefix("@@step ")
                && let Some((n, what)) = rest.split_once(' ')
                && let Ok(n) = n.parse::<usize>()
            {
                b.step = n.saturating_sub(1);
                b.message = what.to_owned();
            } else if !line.is_empty() {
                b.log.push(line.chars().take(300).collect());
                if b.log.len() > 40 {
                    b.log.remove(0);
                }
            }
        });
    }
    let status = child.wait().await.map_err(|e| Stop::Failed(e.to_string()))?;
    if job.1.load(Ordering::Relaxed) {
        return Err(Stop::Cancelled);
    }
    if !status.success() {
        let tail = {
            let j = job.0.lock().unwrap_or_else(|e| e.into_inner());
            let log = j.build.as_ref().map(|b| b.log.clone()).unwrap_or_default();
            log[log.len().saturating_sub(3)..].join(" | ")
        };
        return Err(Stop::Failed(format!("stopped with code {}: {tail}", status.code().unwrap_or(-1))));
    }
    Ok(())
}

/// Asks a job to stop (it ends as "cancelled").
pub fn cancel(id: &str) {
    if let Some(job) = jobs().lock().unwrap_or_else(|e| e.into_inner()).get(id) {
        job.1.store(true, Ordering::Relaxed);
    }
}

pub fn get(id: &str) -> Option<Value> {
    let map = jobs().lock().unwrap_or_else(|e| e.into_inner());
    map.get(id).map(|j| public(&j.0.lock().unwrap_or_else(|e| e.into_inner())))
}

/// Every job this server ran, in the order they began.
pub fn active() -> Vec<Value> {
    let map = jobs().lock().unwrap_or_else(|e| e.into_inner());
    let mut all: Vec<(u64, Value)> = map
        .values()
        .map(|j| {
            let g = j.0.lock().unwrap_or_else(|e| e.into_inner());
            (g.seq, public(&g))
        })
        .collect();
    all.sort_by_key(|(seq, _)| *seq);
    all.into_iter().map(|(_, v)| v).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts() {
        assert!(host_ok("https://huggingface.co/x/resolve/main/a.gguf"));
        assert!(host_ok("https://cdn-lfs.huggingface.co/x"));
        assert!(host_ok("https://objects.githubusercontent.com/x"));
        assert!(!host_ok("http://huggingface.co/x"));
        assert!(!host_ok("https://huggingface.co.evil.com/x"));
        assert!(!host_ok("https://evilhuggingface.co/x"));
    }
}
