//! One opt-in model installation job, pinned to official immutable model metadata.
use std::io;
use std::path::{Path, PathBuf};
use std::io::Read;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::remote_control::{Failure, fail};

// Hugging Face model Info API, repo unsloth/gemma-4-E2B-it-qat-GGUF, selected immutable revision.
const BASE: &str = "https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF/resolve/66a399f68ddd113b06dff02fca9523e55465d11d";
const ARTIFACTS: &[Artifact] = &[
    Artifact { remote: "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf", local: "gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf",
        size: 2_620_370_976, sha: "e531007218dfab990486a5de7676a6932d6ea8dea233d1f698d7c21cf8a16889" },
    Artifact { remote: "mmproj-F16.gguf", local: "mmproj-gemma-4-E2B-it-qat-F16.gguf",
        size: 985_654_080, sha: "13c8966d1635d02e6727f27402880614906fa291850c07feda18dbcddf2291b6" },
];

struct Artifact { remote: &'static str, local: &'static str, size: u64, sha: &'static str }

fn allowed_destination(url: &reqwest::Url) -> bool {
    url.scheme() == "https" && url.port_or_known_default() == Some(443) && url.username().is_empty()
        && url.password().is_none() && matches!(url.host_str(), Some(
            "huggingface.co" | "us.aws.cdn.hf.co" | "cas-bridge.xethub.hf.co" | "cdn-lfs.huggingface.co" |
            "cdn-lfs.hf.co" | "cdn-lfs-us-1.hf.co" | "cdn-lfs-eu-1.hf.co"
        ))
}

#[derive(Default)]
pub(crate) struct Install {
    job: Arc<Mutex<Option<Job>>>,
    checked: Arc<Mutex<Option<Verification>>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Identity([u64; 7]);

impl Identity {
    fn of(meta: std::fs::Metadata) -> Self {
        Self(identity_slots(&meta))
    }
}

/// Unix tells a file apart by its device, inode and change time, so a model rewritten underneath a finished check is
/// never mistaken for the one that was verified. Windows has none of those fields: the size plus the modified and
/// created stamps stand in, and the two slots left over stay zero.
#[cfg(unix)]
fn identity_slots(meta: &std::fs::Metadata) -> [u64; 7] {
    use std::os::unix::fs::MetadataExt;
    [
        meta.dev(),
        meta.ino(),
        meta.len(),
        meta.mtime() as u64,
        meta.mtime_nsec() as u64,
        meta.ctime() as u64,
        meta.ctime_nsec() as u64,
    ]
}

#[cfg(not(unix))]
fn identity_slots(meta: &std::fs::Metadata) -> [u64; 7] {
    let stamp = |time: io::Result<std::time::SystemTime>| {
        time.ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or((0, 0), |d| (d.as_secs(), u64::from(d.subsec_nanos())))
    };
    let (mtime, mtime_nanos) = stamp(meta.modified());
    let (ctime, ctime_nanos) = stamp(meta.created());
    [meta.len(), mtime, mtime_nanos, ctime, ctime_nanos, 0, 0]
}

struct Verification {
    keys: Vec<Identity>,
    valid: Option<bool>,
}

fn identity(path: &Path, artifact: &Artifact) -> Option<Identity> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    (meta.file_type().is_file() && meta.len() == artifact.size).then(|| Identity::of(meta))
}

fn verified_file(path: &Path, artifact: &Artifact, key: Identity) -> io::Result<bool> {
    let mut file = std::fs::File::open(path)?;
    if Identity::of(file.metadata()?) != key { return Ok(false); }
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 512 * 1024];
    let mut count = 0;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 { break; }
        count += n as u64;
        if count > artifact.size { return Ok(false); }
        digest.update(&buffer[..n]);
    }
    Ok(count == artifact.size && format!("{:x}", digest.finalize()) == artifact.sha && identity(path, artifact) == Some(key))
}

struct Job {
    status: &'static str,
    done: u64,
    ended: Option<Instant>,
}

fn total() -> u64 { ARTIFACTS.iter().map(|a| a.size).sum() }

impl Install {
    pub(crate) fn snapshot(&self) -> (&'static str, u64, u64) {
        let job = self.job.lock().unwrap_or_else(|e| e.into_inner());
        job.as_ref().map_or(("missing", 0, total()), |j| (j.status, j.done.min(total()), total()))
    }

    /// A previously verified immutable on-disk identity is cheap to check. Cold or changed files
    /// verify off the request thread and are not ready until every digest has passed.
    pub(crate) fn verified(&self, root: &Path) -> (&'static str, bool) {
        let dir = root.join("models/ai/llm");
        let Some(keys) = ARTIFACTS.iter().map(|a| identity(&dir.join(a.local), a)).collect::<Option<Vec<_>>>() else {
            return ("Pinned model files are missing or have the wrong size.", false);
        };
        let mut checked = self.checked.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = checked.as_ref() {
            if state.keys == keys {
                return match state.valid {
                    Some(true) => ("Pinned model files are verified.", true),
                    Some(false) => ("Local model files do not match the supported pinned revision.", false),
                    None => ("Verifying the local model files on the studio host.", false),
                };
            }
            // At most one verification task per listener, even if an owner is replacing the files.
            if state.valid.is_none() { return ("Verifying the local model files on the studio host.", false); }
        }
        *checked = Some(Verification { keys: keys.clone(), valid: None });
        let cache = self.checked.clone();
        tokio::task::spawn_blocking(move || {
            let valid = ARTIFACTS.iter().zip(&keys).all(|(file, key)|
                verified_file(&dir.join(file.local), file, *key).unwrap_or(false));
            let mut state = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = state.as_mut().filter(|state| state.keys == keys) { state.valid = Some(valid); }
        });
        ("Verifying the local model files on the studio host.", false)
    }

    pub(crate) fn start(&self, root: &Path, id: &str) -> Result<Value, Failure> {
        let mut job = self.job.lock().unwrap_or_else(|e| e.into_inner());
        if job.as_ref().is_some_and(|j| j.status == "downloading") {
            return Ok(json!({"id":id,"status":"downloading"}));
        }
        if job.as_ref().and_then(|j| j.ended).is_some_and(|t| t.elapsed() < Duration::from_secs(120)) {
            return Err(fail(StatusCode::TOO_MANY_REQUESTS, "Wait two minutes before retrying the model download"));
        }
        let dir = safe_directory(root).map_err(|_| fail(StatusCode::SERVICE_UNAVAILABLE, "The desktop model folder is not available"))?;
        // Keep enough room for the whole pinned bundle plus margin, even if some files already exist.
        if crate::ai::machine::disk_free_gb(&dir) < 6.0 {
            return Err(fail(StatusCode::INSUFFICIENT_STORAGE, "At least 6 GB free is required for the model download"));
        }
        let client = reqwest::Client::builder().no_proxy()
            .redirect(reqwest::redirect::Policy::custom(|attempt| {
                if attempt.previous().len() < 6 && allowed_destination(attempt.url()) { attempt.follow() }
                else { attempt.error("model redirect is not allowed") }
            }))
            .connect_timeout(Duration::from_secs(15)).read_timeout(Duration::from_secs(45))
            .timeout(Duration::from_secs(30 * 60)).build()
            .map_err(|_| fail(StatusCode::SERVICE_UNAVAILABLE, "Could not start the model download"))?;
        *job = Some(Job { status: "downloading", done: 0, ended: None });
        let shared = self.job.clone();
        tokio::spawn(async move {
            let mut done = 0;
            let result = async {
                for artifact in ARTIFACTS {
                    one(&client, &dir, artifact, done, &shared).await?;
                    done += artifact.size;
                }
                Ok::<(), io::Error>(())
            }.await;
            let mut job = shared.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(j) = job.as_mut() {
                j.ended = Some(Instant::now());
                j.status = if result.is_ok() { "ready" } else { "error" };
                if result.is_ok() { j.done = done; }
            }
        });
        Ok(json!({"id":id,"status":"downloading"}))
    }
}

fn safe_directory(root: &Path) -> io::Result<PathBuf> {
    let mut dir = root.canonicalize()?;
    for segment in ["models", "ai", "llm"] {
        dir.push(segment);
        match std::fs::create_dir(&dir) {
            Ok(()) => (),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
            Err(e) => return Err(e),
        }
        if !std::fs::symlink_metadata(&dir)?.file_type().is_dir() {
            return Err(io::Error::other("invalid model directory"));
        }
    }
    Ok(dir)
}

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
}

async fn one(client: &reqwest::Client, dir: &Path, artifact: &Artifact, base: u64, job: &Arc<Mutex<Option<Job>>>) -> io::Result<()> {
    let destination = dir.join(artifact.local);
    if let Ok(meta) = std::fs::symlink_metadata(&destination) {
        // An existing owner-managed file is never replaced. Accept its exact pinned contents only.
        if !meta.file_type().is_file() || meta.len() != artifact.size { return Err(io::Error::other("existing model differs")); }
        use tokio::io::AsyncReadExt;
        let mut file = tokio::fs::File::open(&destination).await?;
        let mut digest = Sha256::new();
        let mut buffer = vec![0u8; 512 * 1024];
        let mut read = 0;
        loop {
            let n = file.read(&mut buffer).await?;
            if n == 0 { break; }
            read += n as u64;
            if read > artifact.size { return Err(io::Error::other("existing model grew")); }
            digest.update(&buffer[..n]);
        }
        if read != artifact.size || format!("{:x}", digest.finalize()) != artifact.sha { return Err(io::Error::other("existing model digest differs")); }
        return Ok(());
    }
    let path = dir.join(format!(".mobile-{}.part", crate::random_hex(16)?));
    let mut options = tokio::fs::OpenOptions::new();
    options.create_new(true).write(true);
    // Unix keeps the half-written model readable only by this user; Windows inherits the folder's ACLs instead.
    #[cfg(unix)]
    options.mode(0o600);
    let mut file = options.open(&path).await?;
    let temp = Temporary(path);
    let mut response = client.get(format!("{BASE}/{}", artifact.remote)).send().await.map_err(io::Error::other)?;
    if !response.status().is_success() || response.content_length().is_some_and(|n| n != artifact.size) {
        return Err(io::Error::other("unexpected model response"));
    }
    let mut count = 0u64;
    let mut digest = Sha256::new();
    while let Some(chunk) = response.chunk().await.map_err(io::Error::other)? {
        count = count.saturating_add(chunk.len() as u64);
        if count > artifact.size { return Err(io::Error::other("model exceeds pinned size")); }
        digest.update(&chunk);
        file.write_all(&chunk).await?;
        if let Some(j) = job.lock().unwrap_or_else(|e| e.into_inner()).as_mut() { j.done = base + count; }
    }
    if count != artifact.size || format!("{:x}", digest.finalize()) != artifact.sha {
        return Err(io::Error::other("pinned model verification failed"));
    }
    file.sync_all().await?;
    drop(file);
    // Same filesystem; exposes a fully verified file atomically without clobbering a concurrent owner action.
    tokio::fs::hard_link(&temp.0, destination).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_files_require_exact_size_contents_and_identity() {
        let artifact = Artifact { remote: "test", local: "test", size: 3,
            sha: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" };
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(artifact.local);
        std::fs::write(&path, b"abc").unwrap();
        let key = identity(&path, &artifact).unwrap();
        assert!(verified_file(&path, &artifact, key).unwrap());
        let other = dir.path().join("other");
        std::fs::write(&other, b"zbc").unwrap();
        std::fs::rename(&other, &path).unwrap();
        assert!(!verified_file(&path, &artifact, key).unwrap());
        assert!(!verified_file(&path, &artifact, identity(&path, &artifact).unwrap()).unwrap());
        std::fs::write(&path, b"abcd").unwrap();
        assert!(identity(&path, &artifact).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn pinned_installer_refuses_symlinked_model_directories() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), dir.path().join("models")).unwrap();
        assert!(safe_directory(dir.path()).is_err());
        assert!(!outside.path().join("ai").exists());
    }

    #[test]
    fn mobile_model_redirect_is_pinned_to_https_and_recognized_hosts() {
        let allowed = |s| allowed_destination(&reqwest::Url::parse(s).unwrap());
        assert!(allowed("https://cas-bridge.xethub.hf.co/signed"));
        assert!(allowed("https://us.aws.cdn.hf.co/signed"));
        assert!(allowed("https://huggingface.co/model/resolve/revision/weights"));
        for url in ["http://huggingface.co/model", "https://huggingface.co.evil.invalid/", "https://127.0.0.1/",
            "https://huggingface.co:8443/", "https://u:p@huggingface.co/", "https://private.hf.co/"] {
            assert!(!allowed(url), "{url}");
        }
        assert_eq!(total(), 3_606_025_056);
    }
}
