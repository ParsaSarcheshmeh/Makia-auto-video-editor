//! What this computer can run: graphics card and its memory, RAM, processor threads, free disk (a port of
//! `backend/ai/machine.py`). Read from nvidia-smi and /proc/meminfo; every probe gives zeros instead of failing when
//! something is missing (no card, no nvidia-smi).
//!
//! `profile()` is cached for 3 seconds (video memory changes whenever a model loads); the compute capability and the
//! CUDA version the driver supports are read once.

use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

/// GPU probes must return even if a driver command hangs during startup.
fn output(cmd: &str, args: &[&str], timeout: Duration) -> String {
    use std::process::{Command, Stdio};

    let Ok(mut child) = Command::new(cmd).args(args).stdin(Stdio::null()).stderr(Stdio::null()).stdout(Stdio::piped()).spawn() else {
        return String::new();
    };
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                return child.wait_with_output().map(|out| String::from_utf8_lossy(&out.stdout).into_owned()).unwrap_or_default();
            }
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return String::new();
            }
        }
    }
}

fn cpu_inference() -> bool {
    std::env::var("VIDEOSTUDIO_CPU_INFERENCE").as_deref() == Ok("1")
}

fn has_nvidia_smi() -> bool {
    !cpu_inference() && std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d.join("nvidia-smi").is_file()))
}

fn gpu() -> (String, i64, i64) {
    if !has_nvidia_smi() {
        return (String::new(), 0, 0);
    }
    let raw = output("nvidia-smi", &["--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"], Duration::from_secs(5));
    let Some(first) = raw.trim().lines().next() else { return (String::new(), 0, 0) };
    let parts: Vec<&str> = first.split(',').map(str::trim).collect();
    match parts.as_slice() {
        [name, total, free] => match (total.parse::<i64>(), free.parse::<i64>()) {
            (Ok(t), Ok(f)) => ((*name).to_owned(), t, f),
            _ => (String::new(), 0, 0),
        },
        _ => (String::new(), 0, 0),
    }
}

/// The first NVIDIA card's compute capability (8.9 for an RTX 40, 12.0 for an RTX 50), 0.0 without one.
pub fn compute_capability() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| {
        if !has_nvidia_smi() {
            return 0.0;
        }
        output("nvidia-smi", &["--query-gpu=compute_cap", "--format=csv,noheader"], Duration::from_secs(5)).trim().lines().next().and_then(|l| l.trim().parse().ok()).unwrap_or(0.0)
    })
}

/// The newest CUDA version the driver supports (from nvidia-smi's header), 0.0 without a card.
pub fn cuda_driver_version() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| {
        if !has_nvidia_smi() {
            return 0.0;
        }
        let head = output("nvidia-smi", &[], Duration::from_secs(10));
        // "CUDA Version: 13.0" (newer drivers say "CUDA UMD Version: 13.0").
        for marker in ["CUDA UMD Version:", "CUDA Version:"] {
            if let Some(i) = head.find(marker) {
                let num: String = head[i + marker.len()..].trim_start().chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
                if let Some((a, b)) = num.split_once('.') {
                    let b: String = b.chars().take_while(char::is_ascii_digit).collect();
                    if !a.is_empty() && !b.is_empty() {
                        return format!("{a}.{b}").parse().unwrap_or(0.0);
                    }
                }
            }
        }
        0.0
    })
}

/// A card a Vulkan engine could use (NVIDIA, AMD or Intel): a render node in /dev/dri.
pub fn any_gpu() -> bool {
    !cpu_inference() && (compute_capability() > 0.0
        || std::fs::read_dir("/dev/dri").into_iter().flatten().flatten().any(|e| e.file_name().to_string_lossy().starts_with("renderD")))
}

/// An NVIDIA Blackwell card (RTX 50 and newer): the only ones with NVFP4 in hardware.
pub fn blackwell() -> bool {
    compute_capability() >= 10.0
}

fn meminfo() -> (i64, i64) {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let get = |key: &str| {
        text.lines()
            .find_map(|l| l.split_once(':').filter(|(k, _)| *k == key).and_then(|(_, rest)| rest.split_whitespace().next()?.parse::<i64>().ok()))
            .map_or(0, |kb| kb / 1024)
    };
    (get("MemTotal"), get("MemAvailable"))
}

/// Free space of the disk holding `dir`, in GB to one decimal (0.0 when unknown).
pub fn disk_free_gb(dir: &Path) -> f64 {
    #[cfg(not(unix))]
    {
        let _ = dir;
        return 0.0;
    }
    #[cfg(unix)]
    {
    use std::os::unix::ffi::OsStrExt;
    let Ok(c) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else { return 0.0 };
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: a valid C string and an owned, zeroed statvfs buffer.
    if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
        return 0.0;
    }
    crate::util::py_round((st.f_bavail as f64 * st.f_frsize as f64) / 1e9, 1)
    }
}

type Cached = Option<(Instant, Map<String, Value>)>;
static CACHE: OnceLock<Mutex<Cached>> = OnceLock::new();

/// The machine snapshot (machine.profile), cached for 3 seconds. `models_dir` adds the free disk there.
pub fn profile(models_dir: Option<&Path>) -> Map<String, Value> {
    let cache = CACHE.get_or_init(|| Mutex::new(None));
    if let Some((at, v)) = cache.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        && at.elapsed() < Duration::from_secs(3)
    {
        return v.clone();
    }
    let (name, total, free) = gpu();
    let (ram_total, ram_free) = meminfo();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let value = json!({
        "gpu_name": name, "vram_total_mb": total, "vram_free_mb": free,
        "ram_total_mb": ram_total, "ram_free_mb": ram_free, "cpu_threads": threads,
        "disk_free_gb": models_dir.map_or(0.0, disk_free_gb),
    })
    .as_object()
    .cloned()
    .unwrap_or_default();
    *cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), value.clone()));
    value
}

/// Memory the studio's own engines hold right now: (video memory in MiB, RAM in MiB: anonymous and shared pages, which
/// only the process's exit returns; a model read into RAM with `--load-mode none` sits in the shared ones). The engines it starts
/// (llama-server and the others) carry `VIDEOSTUDIO_ENGINE_OWNER` in their environment; their video memory comes from
/// nvidia-smi per process, their RAM from /proc. A model card compares a model with the machine as it would be with
/// those engines stopped (the studio stops them before it starts another), so a model loaded for one request does not
/// make every other card say "no room".
pub fn engine_memory_mb() -> (f64, f64) {
    type Held = Option<(Instant, (f64, f64))>;
    static CACHE: OnceLock<Mutex<Held>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(None));
    if let Some((at, v)) = *cache.lock().unwrap_or_else(|e| e.into_inner())
        && at.elapsed() < Duration::from_secs(3)
    {
        return v;
    }
    let mut ours: Vec<(i64, f64)> = Vec::new();
    for entry in std::fs::read_dir("/proc").into_iter().flatten().flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|n| n.parse::<i64>().ok()) else { continue };
        let owned = std::fs::read(entry.path().join("environ")).is_ok_and(|e| e.split(|b| *b == 0).any(|kv| kv.starts_with(b"VIDEOSTUDIO_ENGINE_OWNER=")));
        if !owned {
            continue;
        }
        let status = std::fs::read_to_string(entry.path().join("status")).unwrap_or_default();
        let kb = |key: &str| status.lines().find_map(|l| l.strip_prefix(key)?.split_whitespace().next()?.parse::<f64>().ok()).unwrap_or(0.0);
        ours.push((pid, (kb("RssAnon:") + kb("RssShmem:")) / 1024.0));
    }
    let ram: f64 = ours.iter().map(|(_, mb)| mb).sum();
    let vram: f64 = if ours.is_empty() || !has_nvidia_smi() {
        0.0
    } else {
        output("nvidia-smi", &["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], Duration::from_secs(5))
            .lines()
            .filter_map(|l| {
                let (pid, mb) = l.split_once(',')?;
                let pid = pid.trim().parse::<i64>().ok()?;
                ours.iter().any(|(p, _)| *p == pid).then(|| mb.trim().parse::<f64>().ok()).flatten()
            })
            .sum()
    };
    *cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), (vram, ram)));
    (vram, ram)
}

/// `profile`, measured now: the cached snapshot may be three seconds old, which is too old right after a model was unloaded.
pub fn fresh_profile(models_dir: Option<&Path>) -> Map<String, Value> {
    if let Some(cache) = CACHE.get() {
        *cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    profile(models_dir)
}

/// Where a model of `size_gb` can live here (machine.fit): "gpu" (fits in free video memory with about 1 GB to
/// spare), "mixed" (spills into RAM: fine for mixture-of-experts models, slower for dense ones) or "no".
pub fn fit(size_gb: f64, prof: &Map<String, Value>) -> &'static str {
    let num = |k: &str| prof.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let need = size_gb * 1024.0 + 900.0;
    let (vram, ram) = (num("vram_free_mb"), num("ram_free_mb"));
    if vram != 0.0 && need <= vram {
        "gpu"
    } else if need <= vram + ram * 0.85 {
        "mixed"
    } else {
        "no"
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn driver_probes_time_out() {
        assert_eq!(output("sh", &["-c", "printf ready"], Duration::from_secs(1)), "ready");
        assert!(output("sh", &["-c", "exec sleep 10"], Duration::from_millis(60)).is_empty());
    }
}
