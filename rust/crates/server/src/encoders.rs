//! Which video encoders ffmpeg can really use on this machine (a port of `backend/hwenc.py`).
//!
//! Many Linux ffmpeg builds list `h264_nvenc` and friends even without an NVIDIA card, so a hardware encoder only counts
//! after it has encoded three small frames for real. Worked out once per process (a few tenths of a second per hardware
//! encoder); `VIDEOSTUDIO_SOFTWARE_ONLY=1` skips the graphics card.
//!
//! ```text
//! usable()          the encoders that work
//! pick("hevc")      the encoder for a family (the card's when it works, else the processor's); a full name such as
//!                   "av1_nvenc" falls back the same way, and anything unknown to `default`
//! GET /api/system/encoders   {"gpu": name | null, "families": {"h264": {"encoder", "hardware", "fallback"}, ...}}
//! ```

use std::collections::HashSet;
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::tools;

pub const HARDWARE: &[&str] = &["h264_nvenc", "hevc_nvenc", "av1_nvenc"];
const SOFTWARE: &[&str] = &["libx264", "libx265", "libsvtav1", "libvpx-vp9"];
/// Codec family -> (hardware encoder, processor encoder), in the order Python lists them.
pub const FAMILIES: &[(&str, (&str, &str))] =
    &[("h264", ("h264_nvenc", "libx264")), ("hevc", ("hevc_nvenc", "libx265")), ("av1", ("av1_nvenc", "libsvtav1"))];

static USABLE: OnceLock<HashSet<&'static str>> = OnceLock::new();

/// The encoders that work here (blocking on first use while ffmpeg is asked; call from a blocking-safe place).
pub async fn usable(root: &Path) -> &'static HashSet<&'static str> {
    if let Some(found) = USABLE.get() {
        return found;
    }
    let listed = tools::run(root, "ffmpeg", &["-hide_banner", "-encoders"], Duration::from_secs(20)).await;
    let listed = String::from_utf8_lossy(&listed.stdout).into_owned();
    let mut found: HashSet<&'static str> = SOFTWARE.iter().copied().filter(|n| listed.contains(n)).collect();
    let software_only = matches!(std::env::var("VIDEOSTUDIO_SOFTWARE_ONLY").unwrap_or_default().trim(), "1" | "true" | "yes");
    if !software_only {
        for name in HARDWARE.iter().copied().filter(|n| listed.contains(n)) {
            let args = [
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:r=30:d=0.2",
                "-frames:v",
                "3",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                name,
                "-f",
                "null",
                "-",
            ];
            if tools::run(root, "ffmpeg", &args, Duration::from_secs(20)).await.ok {
                found.insert(name);
            }
        }
    }
    USABLE.get_or_init(|| found)
}

/// The encoder to use for `codec` (see the module notes).
pub fn pick(found: &HashSet<&str>, codec: &str, default: &'static str) -> String {
    let family = FAMILIES
        .iter()
        .find(|(f, _)| *f == codec)
        .map(|(_, p)| *p)
        .or_else(|| FAMILIES.iter().map(|(_, p)| *p).find(|(h, s)| *h == codec || *s == codec));
    let Some((hw, sw)) = family else {
        return if found.contains(codec) { codec.to_owned() } else { default.to_owned() };
    };
    let is_family = FAMILIES.iter().any(|(f, _)| *f == codec);
    let order: Vec<&str> = if is_family { vec![hw, sw] } else { vec![codec, hw, sw] };
    order.into_iter().find(|n| found.contains(n)).map(str::to_owned).unwrap_or_else(|| default.to_owned())
}

/// The NVIDIA card's name ("NVIDIA GeForce RTX 5070 Laptop GPU"), or None.
pub async fn gpu_name() -> Option<String> {
    let out = tokio::process::Command::new("nvidia-smi").args(["--query-gpu=name", "--format=csv,noheader"]).output();
    let out = tokio::time::timeout(Duration::from_secs(10), out).await.ok()?.ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.trim().lines().next()?.trim().to_owned();
    (out.status.success() && !first.is_empty()).then_some(first)
}

pub async fn system_encoders(State(st): State<std::sync::Arc<AppState>>) -> Json<Value> {
    let found = usable(&st.cfg.root).await;
    let mut families = Map::new();
    for (family, (hw, sw)) in FAMILIES {
        let name = pick(found, family, "libx264");
        families.insert(
            (*family).into(),
            json!({"encoder": name, "hardware": HARDWARE.contains(&name.as_str()), "fallback": name != *hw && name != *sw}),
        );
    }
    Json(json!({"gpu": gpu_name().await, "families": families}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picking_falls_back_like_python() {
        let with_card: HashSet<&str> = ["h264_nvenc", "libx264", "libx265"].into();
        let without: HashSet<&str> = ["libx264", "libx265"].into();
        assert_eq!(pick(&with_card, "h264", "libx264"), "h264_nvenc");
        assert_eq!(pick(&without, "h264", "libx264"), "libx264");
        assert_eq!(pick(&without, "hevc_nvenc", "libx264"), "libx265");
        assert_eq!(pick(&without, "av1", "libx264"), "libx264", "no AV1 encoder at all: the default");
        assert_eq!(pick(&without, "libvpx-vp9", "libx264"), "libx264");
    }
}

/// Whether an export's error text says the graphics card refused the encoder, so a software retry can work
/// (a port of `backend/hwenc.gpu_failed`). The startup probe can pass while a loaded model leaves no room for a
/// full render.
pub fn gpu_failed(text: &str) -> bool {
    let low = text.to_lowercase();
    ["cuda", "nvenc", "no capable devices", "cannot load libcuda", "out of memory"]
        .iter()
        .any(|hint| low.contains(hint))
}
