//! Where things are and which port is used.
//!
//! This server and its Python helper work on the same folders, so both must agree on them:
//!
//! ```text
//! <root>/uploads   files people add          <root>/output    finished videos
//! <root>/cache     thumbnails, jobs, proxies <root>/fonts     subtitle fonts
//! <root>/frontend/dist   the built web page  <root>/backend/worker.py   the Python helper (see worker.rs)
//! ```
//!
//! `<root>` is `VIDEOSTUDIO_ROOT` when set, otherwise the first of the current folder and the folders above the running
//! program that holds `backend/worker.py`. The port (default 8000, `PORT`) is the studio's only one: the helper has
//! none, it talks to this server over pipes.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Config {
    pub root: PathBuf,
    pub uploads: PathBuf,
    pub output: PathBuf,
    pub cache: PathBuf,
    pub fonts: PathBuf,
    pub dist: PathBuf,
    pub home: PathBuf,
    /// Address people connect to (loopback by default; home-network sharing requires an explicit host).
    pub listen: SocketAddr,
    /// The Python that runs the helper (`VIDEOSTUDIO_PYTHON`, else the project's environment), or None to run without
    /// it (tests, `--no-python`): then only the parts written in Rust answer.
    pub python_bin: Option<PathBuf>,
}

impl Config {
    /// Reads the environment. Fails only when no project folder can be found.
    pub fn from_env() -> Result<Self, String> {
        let root = find_root().ok_or("no VideoStudio folder found: run from the project folder or set VIDEOSTUDIO_ROOT")?;
        let port: u16 = env_parse("PORT").unwrap_or(8000);
        let host: IpAddr = env_parse("HOST").unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
        let python_bin = std::env::var_os("VIDEOSTUDIO_PYTHON").map(PathBuf::from).or_else(|| default_python(&root));
        Ok(Self::at(root, SocketAddr::new(host, port), python_bin))
    }

    /// A config for a given folder and address (used by tests and the desktop app).
    pub fn at(root: PathBuf, listen: SocketAddr, python_bin: Option<PathBuf>) -> Self {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"));
        Self {
            uploads: root.join("uploads"),
            output: root.join("output"),
            cache: root.join("cache"),
            fonts: root.join("fonts"),
            dist: root.join("frontend").join("dist"),
            home: home.canonicalize().unwrap_or(home),
            root,
            listen,
            python_bin,
        }
    }

    /// Makes the shared folders (the helper makes them too; whichever starts first wins) and canonicalises their paths, so
    /// access checks compare real paths with real paths.
    pub fn prepare(mut self) -> std::io::Result<Self> {
        for dir in [&self.uploads, &self.output, &self.cache, &self.fonts] {
            std::fs::create_dir_all(dir)?;
        }
        for dir in [&mut self.uploads, &mut self.output, &mut self.cache, &mut self.fonts, &mut self.root] {
            *dir = dir.canonicalize()?;
        }
        Ok(self)
    }
}

fn env_parse<T: std::str::FromStr>(key: &str) -> Option<T> {
    std::env::var(key).ok()?.trim().parse().ok()
}

fn is_root(dir: &Path) -> bool {
    dir.join("backend").join("worker.py").is_file()
}

fn find_root() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VIDEOSTUDIO_ROOT").map(PathBuf::from) {
        return is_root(&dir).then_some(dir);
    }
    let cwd = std::env::current_dir().ok();
    let exe = std::env::current_exe().ok();
    [cwd, exe].into_iter().flatten().find_map(|start| start.ancestors().find(|d| is_root(d)).map(Path::to_path_buf))
}

/// The same search order as run.sh: the project's own .venv, then the older environment, then python3 on PATH.
fn default_python(root: &Path) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    [root.join(".venv/bin/python3"), home.join("video-subtitle-ai/venv/bin/python3")]
        .into_iter()
        .find(|p| p.is_file())
        .or_else(|| Some(PathBuf::from("python3")))
}
