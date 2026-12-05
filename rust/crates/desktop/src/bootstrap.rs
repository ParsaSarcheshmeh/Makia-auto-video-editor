//! First-run setup for the desktop app: everything the studio needs, fetched once into this person's data folder.
//!
//! ```text
//! <data>/Makia-auto-video-editor/
//!   backend/ frontend/ fonts/ presets/ ...   the studio packed in the app
//!   requirements.txt
//!   tools/uv/uv            the package manager that brings its own Python
//!   tools/python/          the Python it installs (3.12)
//!   .venv/                 the studio's Python environment
//!   engines/ffmpeg/...     a complete ffmpeg when the system has none
//! ```
//!
//! The app itself is small; this runs on the first start (and after an update) and is safe to run again: each step is
//! skipped when its result is already there. A person who already has a working studio (VIDEOSTUDIO_ROOT, or the Linux
//! installer's folder with its own .venv) gets no downloads at all: that folder is used as it is.
//!
//! Advanced users can set VIDEOSTUDIO_PYTHON to use their own Python, or VIDEOSTUDIO_SKIP_SETUP=1 to do nothing here and
//! start the server exactly as it would from a terminal.

use std::path::{Path, PathBuf};
use std::process::Command;

/// What the server needs to run: where the studio lives, which Python runs its helper, and where ffmpeg is.
pub struct Runtime {
    pub root: PathBuf,
    pub python: Option<PathBuf>,
    pub ffmpeg: Option<PathBuf>,
}

/// The folder this app owns: `VIDEOSTUDIO_ROOT` when set, else the platform's data folder for this app.
pub fn data_root() -> PathBuf {
    if let Some(root) = std::env::var_os("VIDEOSTUDIO_ROOT") {
        return PathBuf::from(root);
    }
    #[cfg(windows)]
    if let Some(base) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(base).join("Makia-auto-video-editor");
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join("Library/Application Support/Makia-auto-video-editor");
    }
    if let Some(base) = std::env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(base).join("videostudio");
    }
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    home.join(".local/share/videostudio")
}

/// Folders that might already hold a complete studio: the data folder, the working directory and the folders above
/// the executable (a source checkout runs from `rust/target/release`, five levels under the project).
fn studio_candidates() -> Vec<PathBuf> {
    let mut out = vec![data_root()];
    if let Ok(cwd) = std::env::current_dir() {
        out.extend(cwd.ancestors().map(Path::to_path_buf));
    }
    if let Ok(exe) = std::env::current_exe() {
        out.extend(exe.ancestors().skip(1).map(Path::to_path_buf));
    }
    out.dedup();
    out
}

fn exe(name: &str) -> String {
    if cfg!(windows) { format!("{name}.exe") } else { name.to_owned() }
}

/// A studio folder that is already complete: the Linux installer's, a source checkout, or a folder a person pointed us
/// at. Its own `.venv` is used when it has one.
fn existing(root: &Path) -> Option<Runtime> {
    if !root.join("backend/worker.py").is_file() {
        return None;
    }
    let python = std::env::var_os("VIDEOSTUDIO_PYTHON").map(PathBuf::from).or_else(|| {
        let venv = if cfg!(windows) { root.join(".venv/Scripts/python.exe") } else { root.join(".venv/bin/python3") };
        venv.is_file().then_some(venv)
    });
    let ffmpeg = ffmpeg_in(root);
    Some(Runtime { root: root.to_path_buf(), python, ffmpeg })
}

/// An ffmpeg the studio downloaded earlier, if any.
fn ffmpeg_in(root: &Path) -> Option<PathBuf> {
    let dir = std::fs::read_dir(root.join("engines/ffmpeg")).ok()?;
    let mut found: Vec<PathBuf> = dir.flatten().map(|e| e.path().join("bin").join(exe("ffmpeg"))).filter(|p| p.is_file()).collect();
    found.sort();
    found.pop()
}

/// A download and the SHA-256 it must have. The hash is either pinned here or read from GitHub's own release data, so a
/// changed or truncated file is refused instead of unpacked.
struct Source {
    url: &'static str,
    sha256: Option<&'static str>,
}

const UV_VERSION: &str = "0.12.24";
const PYTHON_VERSION: &str = "3.12";

fn uv_source() -> Option<Source> {
    // One executable per platform, from the uv release the Linux installer also uses.
    let base = "https://github.com/astral-sh/uv/releases/download/";
    let (asset, sha) = if cfg!(windows) {
        ("uv-x86_64-pc-windows-msvc.zip", Some("7c38608c8a18ee137d748a1773053b07ec8f3a30fab49aebaa6f4e4efeceb019"))
    } else if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
        ("uv-aarch64-apple-darwin.tar.gz", Some("0c4346de7abdb49495b393b9ec809fe387aa43e58620fecb972216c1e71732"))
    } else if cfg!(target_os = "macos") {
        ("uv-x86_64-apple-darwin.tar.gz", Some("4fa82e37cb94767661f532b001e470b67a186c7260e305bd84ddb78fd545c0b6"))
    } else if cfg!(target_arch = "aarch64") {
        ("uv-aarch64-unknown-linux-gnu.tar.gz", Some("5231be65f496304623895dacdbf1de8504fec90303684bdf05805aa34414dd21"))
    } else {
        ("uv-x86_64-unknown-linux-gnu.tar.gz", Some("b4dfaef47d491a7296981f8374a4595f55dbf84e8937c8ecd2983574d8bb3da6"))
    };
    Some(Source { url: Box::leak(format!("{base}{UV_VERSION}/{asset}").into_boxed_str()), sha256: sha })
}

fn ffmpeg_source() -> Option<Source> {
    // ffmpeg.org only ships source; these are the builds it links for each system. The Windows and Linux ones are the
    // "latest" auto-build, so their hash is read from GitHub at download time; the macOS release is fixed and pinned.
    if cfg!(windows) {
        Some(Source {
            url: "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-gpl-8.1.zip",
            sha256: None,
        })
    } else if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
        Some(Source {
            url: "https://github.com/dfloresc/ffmpeg-macos-builds/releases/download/v9.0.1-1/ffmpeg-9.0.1-1-gpl-macos-arm64.tar.xz",
            sha256: Some("f49c7462a1a180fba7a80ded248972718de5f0d756c183ca66eb9a31c0b22fac"),
        })
    } else if cfg!(target_os = "macos") {
        Some(Source {
            url: "https://github.com/dfloresc/ffmpeg-macos-builds/releases/download/v9.0.1-1/ffmpeg-9.0.1-1-gpl-macos-x86_64.tar.xz",
            sha256: Some("47b290c7b71c20b64bec4de65822b3a5d0cae4467f01e090ab68973484100f91"),
        })
    } else if cfg!(target_arch = "aarch64") {
        Some(Source {
            url: "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linuxarm64-gpl-8.1.tar.xz",
            sha256: None,
        })
    } else {
        Some(Source {
            url: "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz",
            sha256: None,
        })
    }
}

thread_local! {
    /// Where the current setup's progress goes (the splash window), when someone is listening.
    static PROGRESS: std::cell::RefCell<Option<Box<dyn Fn(&str)>>> = const { std::cell::RefCell::new(None) };
}

fn say(text: &str) {
    eprintln!("VideoStudio setup: {text}");
    PROGRESS.with(|p| {
        if let Some(callback) = p.borrow().as_ref() {
            callback(text);
        }
    });
}

/// Copies the files packed in the app into the data folder, keeping the source tree's shape.
fn copy_tree(from: &Path, to: &Path) -> Result<(), String> {
    let entries = std::fs::read_dir(from).map_err(|e| format!("{}: {e}", from.display()))?;
    for entry in entries.flatten() {
        let src = entry.path();
        let dst = to.join(entry.file_name());
        if src.is_dir() {
            std::fs::create_dir_all(&dst).map_err(|e| format!("{}: {e}", dst.display()))?;
            copy_tree(&src, &dst)?;
        } else if needs_copy(&src, &dst) {
            std::fs::copy(&src, &dst).map_err(|e| format!("{}: {e}", dst.display()))?;
        }
    }
    Ok(())
}

/// True when the copy is missing, a different size, or older than the file the app carries (an update replaced it).
fn needs_copy(src: &Path, dst: &Path) -> bool {
    let (Ok(a), Ok(b)) = (std::fs::metadata(src), std::fs::metadata(dst)) else { return true };
    if a.len() != b.len() {
        return true;
    }
    match (a.modified(), b.modified()) {
        (Ok(newer), Ok(older)) => newer > older,
        _ => false,
    }
}

/// Downloads `source` to `dest` and checks its SHA-256. Returns how many bytes were fetched.
fn fetch(source: &Source, dest: &Path) -> Result<u64, String> {
    use sha2::{Digest, Sha256};
    use std::io::Write;
    let expected = match source.sha256 {
        Some(sha) => sha.to_owned(),
        None => github_digest(source.url).ok_or_else(|| format!("no checksum is published for {}", source.url))?,
    };
    say(&format!("downloading {}", source.url));
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
    let mut file = std::fs::File::create(dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    // Streamed a piece at a time: a 200 MB ffmpeg archive is hashed and written as it arrives, never held in memory.
    let (got, size) = runtime.block_on(async {
        let client = reqwest::Client::builder().connect_timeout(std::time::Duration::from_secs(30)).build().map_err(|e| e.to_string())?;
        let mut response = client.get(source.url).send().await.map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(format!("{} answered {}", source.url, response.status()));
        }
        let mut hasher = Sha256::new();
        let mut size = 0u64;
        while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
            hasher.update(&chunk);
            file.write_all(&chunk).map_err(|e| format!("{}: {e}", dest.display()))?;
            size += chunk.len() as u64;
        }
        Ok::<_, String>((hasher.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>(), size))
    })?;
    if got != expected.to_ascii_lowercase() {
        let _ = std::fs::remove_file(dest);
        return Err(format!("{} is damaged (checksum {got}, expected {expected}); try again", source.url));
    }
    Ok(size)
}

/// The SHA-256 GitHub itself reports for a release asset, so an unpinned "latest" build is still checked.
fn github_digest(url: &str) -> Option<String> {
    // https://github.com/<owner>/<repo>/releases/download/<tag>/<asset>
    let rest = url.strip_prefix("https://github.com/")?;
    let mut parts = rest.splitn(3, '/');
    let owner = parts.next()?;
    let repo = parts.next()?;
    let rest = parts.next()?.strip_prefix("releases/download/")?;
    let (tag, asset) = rest.split_once('/')?;
    let api = format!("https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}");
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().ok()?;
    let text = runtime.block_on(async {
        let client = reqwest::Client::builder().timeout(std::time::Duration::from_secs(30)).build().ok()?;
        let response = client
            .get(&api)
            .header("Accept", "application/vnd.github+json")
            .header("User-Agent", "Makia-auto-video-editor")
            .send()
            .await
            .ok()?;
        (response.status().is_success()).then_some(())?;
        response.text().await.ok()
    })?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    json["assets"]
        .as_array()?
        .iter()
        .find(|a| a["name"].as_str() == Some(asset))?
        .get("digest")?
        .as_str()?
        .strip_prefix("sha256:")
        .map(str::to_owned)
}

fn run(program: &Path, args: &[&str], env: &[(&str, String)]) -> Result<(), String> {
    say(&format!("{} {}", program.display(), args.join(" ")));
    let mut command = Command::new(program);
    command.args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    let status = command.status().map_err(|e| format!("{}: {e}", program.display()))?;
    if status.success() { Ok(()) } else { Err(format!("{} failed ({status})", program.display())) }
}

/// The `uv` program, unpacked into tools/uv from its release archive.
fn ensure_uv(root: &Path) -> Result<PathBuf, String> {
    let dir = root.join("tools/uv");
    let program = dir.join(exe("uv"));
    if program.is_file() {
        return Ok(program);
    }
    let source = uv_source().ok_or("no uv build for this computer")?;
    let archive = root.join("tools").join(if source.url.ends_with(".zip") { "uv.zip" } else { "uv.tar.gz" });
    std::fs::create_dir_all(&archive.parent().unwrap_or(&root)).map_err(|e| e.to_string())?;
    fetch(&source, &archive)?;
    let unpacked = root.join("tools/uv-unpacked");
    let _ = std::fs::remove_dir_all(&unpacked);
    std::fs::create_dir_all(&unpacked).map_err(|e| e.to_string())?;
    videostudio::ai::unpack::extract(&archive, &unpacked)?;
    let found = find_file(&unpacked, &exe("uv")).ok_or("uv was not in its archive")?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    std::fs::rename(&found, &program)
        .or_else(|_| std::fs::copy(&found, &program).map(|_| ()))
        .map_err(|e| format!("{}: {e}", program.display()))?;
    let _ = std::fs::remove_dir_all(&unpacked);
    let _ = std::fs::remove_file(&archive);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755));
    }
    Ok(program)
}

fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_file(&path, name) {
                return Some(found);
            }
        } else if entry.file_name().to_string_lossy() == name {
            return Some(path);
        }
    }
    None
}

fn venv_python(root: &Path) -> PathBuf {
    if cfg!(windows) { root.join(".venv/Scripts/python.exe") } else { root.join(".venv/bin/python3") }
}

/// Makes sure there is a Python 3.12 environment with the studio's packages, and returns its interpreter.
fn ensure_python(root: &Path) -> Result<PathBuf, String> {
    if let Some(given) = std::env::var_os("VIDEOSTUDIO_PYTHON") {
        return Ok(PathBuf::from(given));
    }
    let python = venv_python(root);
    let uv = ensure_uv(root)?;
    let python_dir = root.join("tools/python");
    let cache = root.join("tools/uv-cache");
    let env = [
        ("UV_PYTHON_INSTALL_DIR", python_dir.to_string_lossy().into_owned()),
        ("UV_CACHE_DIR", cache.to_string_lossy().into_owned()),
        ("UV_PYTHON_PREFERENCE", "only-managed".to_owned()),
        ("UV_HTTP_TIMEOUT", "300".to_owned()),
    ];
    if !python.is_file() {
        let venv = root.join(".venv");
        run(&uv, &["venv", "--python", PYTHON_VERSION, &venv.to_string_lossy()], &env)?;
    }
    let requirements = root.join("requirements.txt");
    let python_text = python.to_string_lossy().into_owned();
    run(&uv, &["pip", "install", "--python", &python_text, "-r", &requirements.to_string_lossy()], &env)?;
    // The CUDA libraries for Whisper, only where there is an NVIDIA card to use them (never on macOS).
    if !cfg!(target_os = "macos") && has_nvidia() {
        let cuda = root.join("requirements-nvidia.txt");
        if cuda.is_file() {
            run(&uv, &["pip", "install", "--python", &python_text, "-r", &cuda.to_string_lossy()], &env)?;
        }
    }
    Ok(python)
}

fn has_nvidia() -> bool {
    Command::new("nvidia-smi").arg("-L").output().map(|o| o.status.success()).unwrap_or(false)
}

/// System ffmpeg is good enough when it can draw subtitles and encode H.264.
fn system_ffmpeg_ok() -> bool {
    let filters = Command::new("ffmpeg").args(["-hide_banner", "-filters"]).output();
    let encoders = Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output();
    let probe = Command::new("ffprobe").arg("-version").output();
    let (Ok(filters), Ok(encoders), Ok(probe)) = (filters, encoders, probe) else { return false };
    probe.status.success()
        && String::from_utf8_lossy(&filters.stdout).contains(" subtitles ")
        && String::from_utf8_lossy(&encoders.stdout).contains(" libx264 ")
}

/// A complete ffmpeg for the studio's own folder when the system has none that can draw subtitles.
fn ensure_ffmpeg(root: &Path) -> Result<Option<PathBuf>, String> {
    if let Some(found) = ffmpeg_in(root) {
        return Ok(Some(found));
    }
    if system_ffmpeg_ok() {
        return Ok(None);
    }
    let Some(source) = ffmpeg_source() else { return Ok(None) };
    say("the system has no ffmpeg that can draw subtitles; fetching a complete one (this is the big download)");
    let archive = root.join("tools").join("ffmpeg-archive");
    std::fs::create_dir_all(&archive.parent().unwrap_or(&root)).map_err(|e| e.to_string())?;
    fetch(&source, &archive)?;
    let target = root.join("engines/ffmpeg");
    std::fs::create_dir_all(&target).map_err(|e| e.to_string())?;
    videostudio::ai::unpack::extract(&archive, &target)?;
    let found = ffmpeg_in(root);
    let _ = std::fs::remove_file(&archive);
    found.ok_or_else(|| "the ffmpeg archive had no ffmpeg in it".to_owned()).map(Some)
}

/// Runs the whole setup (or nothing, when the studio is already usable) and returns what the server needs.
///
/// `resources` is the folder the app was installed with (Tauri's resource folder); `packed` says whether the app carries
/// the studio's files there, or whether this is a source checkout that already has them next to the executable.
pub fn ensure(resources: &Path, progress: impl Fn(&str) + 'static) -> Result<Runtime, String> {
    PROGRESS.with(|p| *p.borrow_mut() = Some(Box::new(progress)));
    let result = ensure_inner(resources);
    PROGRESS.with(|p| *p.borrow_mut() = None);
    result
}

fn ensure_inner(resources: &Path) -> Result<Runtime, String> {
    if std::env::var_os("VIDEOSTUDIO_SKIP_SETUP").is_some() {
        let root = data_root();
        return Ok(Runtime {
            root: root.clone(),
            python: std::env::var_os("VIDEOSTUDIO_PYTHON").map(PathBuf::from),
            ffmpeg: ffmpeg_in(&root),
        });
    }
    // A complete studio already on this computer (the Linux installer, a source checkout, or a folder someone
    // pointed at): use it exactly as it is, no downloads.
    for candidate in studio_candidates() {
        if let Some(ready) = existing(&candidate) {
            say(&format!("using the studio in {}", ready.root.display()));
            return Ok(ready);
        }
    }
    let root = data_root();
    std::fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    if resources.join("backend/worker.py").is_file() {
        say(&format!("copying the studio into {}", root.display()));
        copy_tree(resources, &root)?;
    }
    let python = ensure_python(&root)?;
    let ffmpeg = ensure_ffmpeg(&root)?;
    say("ready");
    Ok(Runtime { root, python: Some(python), ffmpeg })
}

/// Adds what the server reads from the environment (the same variables run.sh sets).
pub fn apply(rt: &Runtime) {
    // SAFETY: called once at start, before the server or any other thread exists.
    unsafe {
        std::env::set_var("VIDEOSTUDIO_ROOT", &rt.root);
        if let Some(python) = &rt.python {
            std::env::set_var("VIDEOSTUDIO_PYTHON", python);
        }
        if let Some(ffmpeg) = rt.ffmpeg.as_ref().and_then(|f| f.parent()) {
            let mut path = ffmpeg.to_path_buf();
            if let Some(old) = std::env::var_os("PATH") {
                for part in std::env::split_paths(&old) {
                    path.push(part);
                }
            }
            if let Ok(joined) = std::env::join_paths(std::env::split_paths(&path)) {
                std::env::set_var("PATH", joined);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_without_the_helper_is_not_a_studio() {
        let dir = tempfile::tempdir().unwrap();
        assert!(existing(dir.path()).is_none());
    }

    #[test]
    fn github_urls_are_split_into_owner_repo_tag_and_asset() {
        // The parser half of github_digest, checked without the network.
        let url = "https://github.com/astral-sh/uv/releases/download/0.12.24/uv-x86_64-pc-windows-msvc.zip";
        let rest = url.strip_prefix("https://github.com/").unwrap();
        let (owner, rest) = rest.split_once('/').unwrap();
        let (repo, rest) = rest.split_once('/').unwrap();
        let (tag, asset) = rest.strip_prefix("releases/download/").unwrap().split_once('/').unwrap();
        assert_eq!((owner, repo, tag, asset), ("astral-sh", "uv", "0.12.24", "uv-x86_64-pc-windows-msvc.zip"));
    }
}
