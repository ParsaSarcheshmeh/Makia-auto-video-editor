//! Timeline edit export in one ffmpeg run (a port of `backend/editor.py`).
//!
//! The video graph has two halves:
//!
//! ```text
//! SOURCE TIME (seconds of the original clip, what the timeline shows)
//!   stabilise -> crop / rotate / flip -> basic look -> look preset -> adjust -> effects -> zooms -> custom nodes
//!   -> filters for chosen time ranges -> canvas -> picture / video layers -> titles -> subtitles -> cut out ranges -> speed
//! OUTPUT TIME (seconds of the exported file)
//!   -> constant frame rate -> freeze frames -> cut transitions -> reverse / boomerang -> fades -> size -> encoder
//! ```
//!
//! Audio follows the same split; added tracks are placed at the output moment matching their source position (`map_time`,
//! the one function that turns a source second into an output second, mirrored in the browser's lib/timing.ts).
//!
//! The command must be identical to Python's for the same edit (rust/scripts/edit_check.py compares them), so every
//! number goes through the same rounding: Python's `round`, `int()`, compensated `sum()` and `{:.3f}` formatting.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde_json::{Map, Value, json};
use tokio::io::AsyncReadExt;

use crate::ass;
use crate::config::Config;
use crate::custom_fx;
use crate::effects::{adjust_filters, audio_fx_chain, audio_tempo_factor, cut_transition_filters, look_filters, video_effect_filters, zoom_moment_filters};
use crate::media::{self, MediaInfo};
use crate::util::{py_float, py_round_int, py_str, py_sum, py_truthy};

pub const SAMPLE_RATE: i64 = 48000;
const IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp"];
const OUTPUT_FORMATS: &[&str] = &["mp4", "webm", "gif", "mp3", "wav"];
const TITLE_FONTS: &[&str] = &["Lalezar", "Vazirmatn", "Anton", "Bebas Neue", "Montserrat"];
/// Seconds of sound dipped on each side of a cut so the join does not click.
const SEAM_FADE: f64 = 0.008;

/// libass reads `\fs` as the font's cell height; the browser's font-size is the em size. Per-font cell/em ratio.
fn font_cell_ratio(font: &str) -> f64 {
    match font {
        "Lalezar" => 1.567,
        "Vazirmatn" => 1.709,
        "Anton" => 1.733,
        "Bebas Neue" => 1.3,
        "Montserrat" => 1.562,
        _ => 1.5,
    }
}

fn canvas_ratio(r: &str) -> Option<f64> {
    Some(match r {
        "9:16" => 9.0 / 16.0,
        "16:9" => 16.0 / 9.0,
        "1:1" => 1.0,
        "4:5" => 4.0 / 5.0,
        "4:3" => 4.0 / 3.0,
        "3:4" => 3.0 / 4.0,
        "21:9" => 21.0 / 9.0,
        _ => return None,
    })
}

/// editor._clamp: a number clamped to [lo, hi]; unreadable or NaN reads as `lo`.
pub fn clamp(v: Option<&Value>, lo: f64, hi: f64) -> f64 {
    let x = v.and_then(py_float).filter(|x| !x.is_nan()).unwrap_or(lo);
    x.min(hi).max(lo)
}

/// editor._clamp for a number already in hand: NaN reads as `lo` (unlike `f64::clamp`, which keeps NaN).
pub fn clampf(x: f64, lo: f64, hi: f64) -> f64 {
    let x = if x.is_nan() { lo } else { x };
    x.min(hi).max(lo)
}

/// A path as an ffmpeg filter option value, in single quotes (`'` and `\` escaped).
pub fn filter_path(p: &Path) -> String {
    format!("'{}'", p.to_string_lossy().replace('\\', "\\\\").replace('\'', "\\'"))
}

fn even(v: f64) -> i64 {
    ((v as i64) & !1).max(2)
}

fn hexc(color: Option<&Value>, fallback: &str) -> String {
    let text = color.filter(|v| py_truthy(v)).map(py_str).unwrap_or_default();
    let text = text.trim_start_matches('#');
    let t = if text.chars().count() != 6 || !text.chars().all(|c| c.is_ascii_hexdigit()) { fallback } else { text };
    t.to_uppercase()
}

fn truthy(m: &Map<String, Value>, k: &str) -> bool {
    m.get(k).is_some_and(py_truthy)
}

/// `.get(k) or default` with Python truthiness.
fn or<'a>(m: &'a Map<String, Value>, k: &str, default: &'a Value) -> &'a Value {
    m.get(k).filter(|v| py_truthy(v)).unwrap_or(default)
}

// ───────────────────────── timing ─────────────────────────

/// Merged, trim-clamped cut ranges relative to the trim start, and the seconds they remove.
fn normalized_cuts(cuts: Option<&Value>, trim_start: f64, trim_end: f64) -> (Vec<(f64, f64)>, f64) {
    let mut prepared: Vec<(f64, f64)> = Vec::new();
    for pair in cuts.and_then(Value::as_array).into_iter().flatten() {
        let item = |i: usize| match pair {
            Value::Array(a) => a.get(i).and_then(py_float),
            Value::String(s) => s.chars().nth(i).and_then(|c| c.to_string().parse().ok()),
            _ => None,
        };
        let (Some(a), Some(b)) = (item(0), item(1)) else { continue };
        let (a, b) = (a.min(b), a.max(b));
        let (a, b) = (clampf(a, trim_start, trim_end), clampf(b, trim_start, trim_end));
        if b - a >= 0.03 {
            prepared.push((a, b));
        }
    }
    prepared.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (a, b) in prepared {
        match merged.last_mut() {
            Some(last) if a <= last.1 + 0.03 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let relative: Vec<(f64, f64)> = merged.iter().map(|(a, b)| (a - trim_start, b - trim_start)).collect();
    let removed = py_sum(relative.iter().map(|(a, b)| b - a));
    (relative, removed)
}

/// All timing facts of one edit (editor.Timing): base = trim + cuts + speed; final = base + freezes (x2 for boomerang).
#[derive(Clone, Debug)]
pub struct Timing {
    pub start: f64,
    pub end: f64,
    pub length: f64,
    pub speed: f64,
    pub cuts: Vec<(f64, f64)>,
    pub base: f64,
    pub playback: String,
    pub freezes: Vec<(f64, f64)>,
    pub final_: f64,
}

impl Timing {
    pub fn new(edit: &Map<String, Value>, duration: f64) -> Timing {
        let duration = duration.max(0.0);
        let zero = json!(0.0);
        let start = clamp(Some(or(edit, "trim_start", &zero)), 0.0, duration);
        let mut end = clamp(Some(or(edit, "trim_end", &zero)), 0.0, if duration > 0.0 { duration } else { 1e9 });
        if end <= start {
            end = if duration > start { duration } else { start + 1.0 };
        }
        let length = (end - start).max(0.1);
        let speed = clamp(Some(edit.get("speed").unwrap_or(&json!(1.0))), 0.25, 4.0);
        let (cuts, removed) = normalized_cuts(edit.get("cuts"), start, end);
        let base = ((length - removed) / speed).max(0.05);
        let mut playback = edit.get("playback").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "normal".into());
        if !["normal", "reverse", "boomerang"].contains(&playback.as_str()) {
            playback = "normal".into();
        }
        let mut t = Timing { start, end, length, speed, cuts, base, playback, freezes: Vec::new(), final_: 0.0 };
        let mut freezes: Vec<(f64, f64)> = Vec::new();
        for item in edit.get("freezes").and_then(Value::as_array).into_iter().flatten() {
            let Some(obj) = item.as_object() else { continue };
            let Some(at) = obj.get("at").and_then(py_float) else { continue };
            let hold = clamp(Some(obj.get("duration").unwrap_or(&json!(1.0))), 0.1, 10.0);
            if start <= at && at <= end {
                freezes.push((t.base_time(at), hold));
            }
        }
        let mut f: Vec<(f64, f64)> = if base > 0.1 { freezes.into_iter().map(|(at, d)| (at.max(0.0).min(base - 0.05), d)).collect() } else { Vec::new() };
        f.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.total_cmp(&y.1)));
        f.truncate(20);
        let held = py_sum(f.iter().map(|p| p.1));
        t.freezes = f;
        let forward = base + held;
        t.final_ = if t.playback == "boomerang" { forward * 2.0 } else { forward };
        t
    }

    /// Source second -> output second before freeze holds.
    fn base_time(&self, src: f64) -> f64 {
        let rel = clampf(src - self.start, 0.0, self.length);
        let mut removed = 0.0;
        for (a, b) in &self.cuts {
            if rel >= *b {
                removed += b - a;
            } else if rel > *a {
                removed += rel - a;
            }
        }
        ((rel - removed) / self.speed).max(0.0)
    }

    /// Source second -> output second (forward pass, freezes included).
    pub fn map_time(&self, src: f64) -> f64 {
        let t = self.base_time(src);
        t + py_sum(self.freezes.iter().filter(|(at, _)| *at < t - 1e-6).map(|p| p.1))
    }

    /// Output seconds where two kept pieces meet.
    pub fn junctions(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for (a, _) in &self.cuts {
            if 0.02 < *a && *a < self.length - 0.02 {
                let t = self.base_time(self.start + a);
                out.push(t + py_sum(self.freezes.iter().filter(|(at, _)| *at < t - 1e-6).map(|p| p.1)));
            }
        }
        out
    }
}

/// atempo takes 0.5..100 per stage, so slow motion is chained.
fn atempo_chain(speed: f64) -> Vec<String> {
    let mut parts = Vec::new();
    let mut remaining = speed;
    while remaining < 0.5 - 1e-6 {
        parts.push("atempo=0.500".to_owned());
        remaining /= 0.5;
    }
    if (remaining - 1.0).abs() > 1e-4 {
        parts.push(format!("atempo={remaining:.6}"));
    }
    parts
}

fn kept_ranges(cuts: &[(f64, f64)], length: f64) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut at = 0.0f64;
    for (a, b) in cuts {
        if a - at > 0.02 {
            out.push((at, *a));
        }
        at = at.max(*b);
    }
    if length - at > 0.02 {
        out.push((at, length));
    }
    out
}

fn cut_expression(cuts: &[(f64, f64)]) -> String {
    format!("not({})", cuts.iter().map(|(a, b)| format!("between(t,{a:.3},{b:.3})")).collect::<Vec<_>>().join("+"))
}

// ───────────────────────── titles -> ASS ─────────────────────────

fn hex_to_ass(color: Option<&Value>, alpha: i64) -> String {
    let t = hexc(color, "FFFFFF");
    format!("&H{alpha:02X}{}{}{}", &t[4..6], &t[2..4], &t[0..2]).to_uppercase()
}

/// editor._ass_time (its own rounding, unlike the subtitle engine's).
fn ass_time(sec: f64) -> String {
    let sec = sec.max(0.0);
    let mut total = sec as i64;
    let mut cs = py_round_int((sec - total as f64) * 100.0);
    if cs >= 100 {
        total += 1;
        cs = 0;
    }
    format!("{}:{:02}:{:02}.{cs:02}", total.div_euclid(3600), total.rem_euclid(3600).div_euclid(60), total.rem_euclid(60))
}

fn ass_escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('{', "\\{").replace('}', "\\}").replace("\r\n", "\\N").replace(['\n', '\r'], "\\N")
}

fn title_events(item: &Map<String, Value>, width: i64, height: i64, start: f64, end: f64) -> Vec<String> {
    let body = item.get("text").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default().trim().to_owned();
    let (h, w) = (height as f64, width as f64);
    let x = clamp(Some(item.get("x").unwrap_or(&json!(50))), 0.0, 100.0) / 100.0;
    let y = clamp(Some(item.get("y").unwrap_or(&json!(50))), 0.0, 100.0) / 100.0;
    let size_pct = clamp(Some(item.get("size").unwrap_or(&json!(6))), 1.0, 60.0);
    let mut font = item.get("font").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "Lalezar".into());
    if !TITLE_FONTS.contains(&font.as_str()) {
        font = "Lalezar".into();
    }
    let px = py_round_int(h * size_pct / 100.0 * font_cell_ratio(&font)).max(8);
    let (pos_x, pos_y) = (py_round_int(w * x), py_round_int(h * y));
    let bold = if item.get("bold").map(py_truthy).unwrap_or(true) { 1 } else { 0 };
    let outline = clamp(Some(item.get("outline").unwrap_or(&json!(3))), 0.0, 20.0) * h / 720.0;
    let boxed = truthy(item, "box");
    let mut tags = vec![format!("\\fn{font}"), format!("\\fs{px}"), format!("\\b{bold}"), format!("\\c{}", hex_to_ass(item.get("color"), 0))];
    if boxed {
        let box_alpha = py_round_int((1.0 - clamp(Some(item.get("box_opacity").unwrap_or(&json!(0.85))), 0.0, 1.0)) * 255.0);
        let black = json!("#000000");
        tags.push(format!("\\3c{}", hex_to_ass(Some(or(item, "box_color", &black)), 0)));
        tags.push(format!("\\3a&H{box_alpha:02X}&"));
        tags.push(format!("\\bord{:.1}", (h * size_pct / 100.0 * 0.25).max(4.0)));
        tags.push("\\shad0".into());
    } else {
        let black = json!("#000000");
        tags.push(format!("\\3c{}", hex_to_ass(Some(or(item, "outline_color", &black)), 0)));
        tags.push(format!("\\bord{outline:.1}"));
        tags.push(format!("\\shad{:.1}", (outline * 0.6).max(0.0)));
    }
    let anim = item.get("anim").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "none".into());
    let dur_ms = ((end - start).max(0.1) * 1000.0) as i64;
    let in_ms = 450.min(dur_ms.div_euclid(2));
    let mut mv = format!("\\pos({pos_x},{pos_y})");
    match anim.as_str() {
        "fade" => tags.push(format!("\\fad({in_ms},{})", 350.min(dur_ms.div_euclid(3)))),
        "pop" => {
            let p = (in_ms as f64 * 0.6) as i64;
            tags.extend(["\\fscx0\\fscy0".to_owned(), format!("\\t(0,{p},\\fscx118\\fscy118)"), format!("\\t({p},{in_ms},\\fscx100\\fscy100)")]);
        }
        "slide_up" | "slide_down" => {
            let off = py_round_int(h * 0.08) * if anim == "slide_up" { 1 } else { -1 };
            mv = format!("\\move({pos_x},{},{pos_x},{pos_y},0,{in_ms})", pos_y + off);
            tags.push(format!("\\fad({in_ms},200)"));
        }
        "zoom" => tags.extend(["\\fscx40\\fscy40".to_owned(), format!("\\t(0,{in_ms},0.6,\\fscx100\\fscy100)"), format!("\\fad({},200)", in_ms.div_euclid(2))]),
        "spin" => tags.extend(["\\frz-180\\fscx20\\fscy20".to_owned(), format!("\\t(0,{in_ms},\\frz0\\fscx100\\fscy100)")]),
        "blink" => {
            let step = 250i64;
            for i in 1..40.min(dur_ms.div_euclid(step)) {
                tags.push(format!("\\t({},{},\\alpha&H{}&)", i * step, i * step + 1, if i % 2 == 1 { "FF" } else { "00" }));
            }
        }
        _ => {}
    }
    let head = format!("{{{}{mv}}}", tags.concat());
    let style = if boxed { "Box" } else { "Title" };
    let text = if anim == "typewriter" {
        let words: Vec<String> = body.replace('\r', "").split(' ').map(str::to_owned).collect();
        let total = words.len().max(1) as f64;
        let reveal = (dur_ms as f64 * 0.7).min(180.0 * total);
        words
            .iter()
            .enumerate()
            .map(|(i, word)| {
                let at = (reveal * i as f64 / total) as i64;
                format!("{{\\alpha&HFF&\\t({at},{},\\alpha&H00&)}}{}", at + 1, ass_escape(word))
            })
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        ass_escape(&body)
    };
    vec![format!("Dialogue: 0,{},{},{style},,0,0,0,,{head}{text}", ass_time(start), ass_time(end))]
}

fn write_titles(texts: &[&Map<String, Value>], width: i64, height: i64, trim_start: f64, trim_end: f64, path: &Path) -> std::io::Result<()> {
    let mut lines: Vec<String> = vec![
        "[Script Info]".into(),
        "ScriptType: v4.00+".into(),
        format!("PlayResX: {}", width.max(2)),
        format!("PlayResY: {}", height.max(2)),
        "WrapStyle: 0".into(),
        "ScaledBorderAndShadow: yes".into(),
        String::new(),
        "[V4+ Styles]".into(),
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding".into(),
        "Style: Title,Lalezar,48,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,0,5,30,30,30,1".into(),
        "Style: Box,Lalezar,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,3,8,0,5,30,30,30,1".into(),
        String::new(),
        "[Events]".into(),
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text".into(),
    ];
    let span = (trim_end - trim_start).max(0.1);
    for item in texts {
        if item.get("text").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default().trim().is_empty() {
            continue;
        }
        let start = clampf(item.get("start").and_then(py_float).unwrap_or(0.0) - trim_start, 0.0, span);
        let end = clampf(item.get("end").and_then(py_float).unwrap_or(0.0) - trim_start, 0.0, span);
        if end > start {
            lines.extend(title_events(item, width, height, start, end));
        }
    }
    std::fs::write(path, lines.join("\n") + "\n")
}

/// The caption ASS for the final frame size, in the source-time clock (shifted by the trim start; captions outside dropped).
async fn write_subtitles(cfg: &Config, subtitles: &Map<String, Value>, width: i64, height: i64, start: f64, end: f64, out: &Path) -> std::io::Result<()> {
    let mut shifted = Vec::new();
    for cap in subtitles.get("captions").and_then(Value::as_array).into_iter().flatten() {
        let Some(c) = cap.as_object() else { continue };
        let a = c.get("start").and_then(py_float).unwrap_or(0.0) - start;
        let b = c.get("end").and_then(py_float).unwrap_or(0.0) - start;
        if b <= 0.0 || a >= end - start {
            continue;
        }
        let words: Vec<Value> = c
            .get("words")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|w| {
                let mut m = w.as_object().cloned().unwrap_or_default();
                let ws = m.get("start").and_then(py_float).unwrap_or(0.0) - start;
                let we = m.get("end").and_then(py_float).unwrap_or(0.0) - start;
                m.insert("start".into(), json!(ws));
                m.insert("end".into(), json!(we));
                Value::Object(m)
            })
            .collect();
        let mut m = c.clone();
        m.insert("start".into(), json!(a.max(0.0)));
        m.insert("end".into(), json!(b));
        m.insert("words".into(), Value::Array(words));
        shifted.push(Value::Object(m));
    }
    let empty = Map::new();
    let preset = subtitles.get("preset").and_then(Value::as_object).filter(|p| !p.is_empty()).unwrap_or(&empty);
    let paths = ass::Paths { root: &cfg.root, fonts: &cfg.fonts, cache: &cfg.cache };
    let text = ass::generate(&paths, &shifted, preset, width, height).await;
    std::fs::write(out, text)
}

// ───────────────────────── graph pieces ─────────────────────────

fn canvas_size(canvas: &Map<String, Value>, cw: i64, ch: i64) -> Option<(i64, i64, &'static str)> {
    let ratio = canvas_ratio(&canvas.get("ratio").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default())?;
    let mode = if canvas.get("fit").and_then(Value::as_str) == Some("fill") { "fill" } else { "fit" };
    let (cwf, chf) = (cw as f64, ch as f64);
    let content = cwf / ch.max(1) as f64;
    if (content - ratio).abs() < 0.01 {
        return None;
    }
    let (w, h) = if mode == "fit" {
        if content > ratio { (cwf, cwf / ratio) } else { (chf * ratio, chf) }
    } else if content > ratio {
        (chf * ratio, chf)
    } else {
        (cwf, cwf / ratio)
    };
    let scale = (cw.max(ch) as f64 / w.max(h)).min(1.0);
    Some((even(w * scale), even(h * scale), mode))
}

fn canvas_segments(src: &str, canvas: &Map<String, Value>, size: (i64, i64, &str)) -> (Vec<String>, String) {
    let (w, h, mode) = size;
    if mode == "fill" {
        return (vec![format!("[{src}]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1[cv]")], "cv".into());
    }
    let bg = canvas.get("bg").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "blur".into());
    let blur = 8.0 + clamp(Some(canvas.get("blur").unwrap_or(&json!(0.6))), 0.0, 1.0) * 40.0;
    let back = match bg.as_str() {
        "color" => format!("scale={w}:{h},drawbox=c=0x{}:t=fill", hexc(canvas.get("color"), "000000")),
        "black" => format!("scale={w}:{h},drawbox=c=black:t=fill"),
        _ => format!("scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},gblur=sigma={blur:.1},eq=brightness=-0.06:saturation=1.1"),
    };
    (
        vec![
            format!("[{src}]split[cvf][cvb]"),
            format!("[cvb]{back},setsar=1[cvbg]"),
            format!("[cvf]scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1[cvfg]"),
            "[cvbg][cvfg]overlay=(W-w)/2:(H-h)/2[cv]".into(),
        ],
        "cv".into(),
    )
}

fn layer_path(layer: &Map<String, Value>) -> PathBuf {
    PathBuf::from(layer.get("path").map(py_str).unwrap_or_default())
}

fn is_still(layer: &Map<String, Value>) -> bool {
    let ext = layer_path(layer).extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    layer.get("kind").and_then(Value::as_str) != Some("video") && IMAGE_EXTS.contains(&ext.as_str())
}

fn layer_input_args(layer: &Map<String, Value>, length: f64) -> Vec<String> {
    let path = layer_path(layer).to_string_lossy().into_owned();
    if layer.get("kind").and_then(Value::as_str) == Some("video") || is_still(layer) {
        return vec!["-i".into(), path];
    }
    vec!["-ignore_loop".into(), "0".into(), "-t".into(), format!("{length:.3}"), "-i".into(), path]
}

fn layer_segments(index: usize, layer: &Map<String, Value>, current: &str, frame_w: i64, timing: &Timing, fps: f64) -> (Vec<String>, String) {
    let x = clamp(Some(layer.get("x").unwrap_or(&json!(50))), 0.0, 100.0) / 100.0;
    let y = clamp(Some(layer.get("y").unwrap_or(&json!(50))), 0.0, 100.0) / 100.0;
    let scale = clamp(Some(layer.get("scale").unwrap_or(&json!(25))), 2.0, 200.0);
    let opacity = clamp(Some(layer.get("opacity").unwrap_or(&json!(1))), 0.0, 1.0);
    let show_from = clampf(layer.get("start").and_then(py_float).unwrap_or(0.0) - timing.start, 0.0, timing.length);
    let end_v = layer.get("end").and_then(py_float).unwrap_or(timing.end);
    let show_to = (show_from + 0.05).max(clampf(end_v - timing.start, 0.0, timing.length));
    let pixels = even(frame_w as f64 * scale / 100.0).max(8);
    let mut chain: Vec<String> = Vec::new();
    let video = layer.get("kind").and_then(Value::as_str) == Some("video");
    if video {
        let trim_in = layer.get("trim_in").filter(|v| py_truthy(v)).and_then(py_float).unwrap_or(0.0).max(0.0);
        chain.push(format!("trim=start={trim_in:.3}:duration={:.3}", show_to - show_from));
        chain.push(format!("setpts=PTS-STARTPTS+{show_from:.3}/TB"));
    }
    chain.push(format!("scale={pixels}:-2"));
    chain.push("format=rgba".into());
    if truthy(layer, "key_color") {
        let sim = clamp(Some(layer.get("key_similarity").unwrap_or(&json!(0.3))), 0.01, 1.0);
        chain.push(format!("colorkey=0x{}:{sim:.3}:0.08", hexc(layer.get("key_color"), "00FF00")));
    }
    if truthy(layer, "hflip") {
        chain.push("hflip".into());
    }
    let rot = clamp(Some(layer.get("rotation").unwrap_or(&json!(0))), -180.0, 180.0);
    if rot.abs() > 0.5 {
        let a = format!("{rot:.2}*PI/180");
        chain.push(format!("rotate={a}:c=none:ow=rotw({a}):oh=roth({a})"));
    }
    if opacity < 0.999 {
        chain.push(format!("colorchannelmixer=aa={opacity:.3}"));
    }
    let still = is_still(layer);
    if still {
        let first = (show_from * fps).floor() as i64;
        let copies = (show_to * fps).ceil() as i64 - first + 2;
        chain.push(format!("loop=loop={copies}:size=1:start=0"));
        chain.push("settb=AVTB".into());
        chain.push(format!("setpts=(N+{first})/({fps:.3}*TB)"));
        let push = clamp(Some(layer.get("push").unwrap_or(&json!(0))), -0.3, 0.3);
        if push.abs() > 0.001 {
            let a = if layer.get("push_start").is_some_and(|v| !v.is_null()) {
                let v = layer.get("push_start").and_then(py_float).unwrap_or(0.0);
                clampf(v - timing.start, -3600.0, timing.length)
            } else {
                show_from
            };
            let b = if layer.get("push_end").is_some_and(|v| !v.is_null()) {
                let v = layer.get("push_end").and_then(py_float).unwrap_or(0.0);
                clampf(v - timing.start, a + 0.05, 36000.0)
            } else {
                show_to
            };
            let along = format!("clip((t-{a:.3})/{:.3},0,1)", (b - a).max(0.05));
            let grow = format!("(1+{:.4}*{})", push.abs(), if push > 0.0 { along.clone() } else { format!("(1-{along})") });
            chain.push(format!("scale=w='round({pixels}*{grow})':h=-1:eval=frame:flags=bilinear"));
        }
    }
    let fade_in = clamp(Some(layer.get("fade_in").unwrap_or(&json!(0))), 0.0, 5.0);
    let fade_out = clamp(Some(layer.get("fade_out").unwrap_or(&json!(0))), 0.0, 5.0);
    if fade_in > 0.01 {
        chain.push(format!("fade=t=in:st={show_from:.3}:d={fade_in:.3}:alpha=1"));
    }
    if fade_out > 0.01 {
        chain.push(format!("fade=t=out:st={:.3}:d={fade_out:.3}:alpha=1", show_from.max(show_to - fade_out)));
    }
    let label = format!("vo{index}");
    let eof = if video || still { ":eof_action=pass" } else { "" };
    (
        vec![
            format!("[{index}:v]{}[img{index}]", chain.join(",")),
            format!("[{current}][img{index}]overlay=x=(main_w*{x:.4})-(overlay_w/2):y=(main_h*{y:.4})-(overlay_h/2){eof}:enable='between(t,{show_from:.3},{show_to:.3})'[{label}]"),
        ],
        label,
    )
}

async fn video_encoder_args(cfg: &Config, fmt: &str, quality: &str, software: bool) -> Vec<String> {
    let q = match quality {
        "medium" => 1,
        "small" => 2,
        _ => 0,
    };
    let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
    if fmt == "webm" {
        let mut a = s(&["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8", "-row-mt", "1", "-crf"]);
        a.push([30, 36, 42][q].to_string());
        a.extend(s(&["-b:v", "0", "-pix_fmt", "yuv420p"]));
        return a;
    }
    if !software && crate::encoders::usable(&cfg.root).await.contains("h264_nvenc") {
        let mut a = s(&["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq"]);
        a.push([20, 26, 32][q].to_string());
        a.extend(s(&["-b:v", "0", "-pix_fmt", "yuv420p"]));
        return a;
    }
    let mut a = s(&["-c:v", "libx264", "-preset", "veryfast", "-crf"]);
    a.push([20, 25, 30][q].to_string());
    a.extend(s(&["-pix_fmt", "yuv420p"]));
    a
}

/// ".mp4" unless the edit asks for another known format.
pub fn output_suffix(edit: &Map<String, Value>) -> String {
    let fmt = edit.get("output").and_then(Value::as_object).and_then(|o| o.get("format")).filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "mp4".into());
    format!(".{}", if OUTPUT_FORMATS.contains(&fmt.as_str()) { fmt.as_str() } else { "mp4" })
}

/// The brightness / contrast / saturation / blur / grayscale / vignette sliders.
pub fn basic_look_filters(look: Option<&Map<String, Value>>) -> Vec<String> {
    let mut l: Map<String, Value> = [("brightness", 0.0), ("contrast", 1.0), ("saturation", 1.0), ("blur", 0.0), ("grayscale", 0.0), ("vignette", 0.0)]
        .iter()
        .map(|(k, v)| ((*k).to_owned(), json!(v)))
        .collect();
    for (k, v) in look.into_iter().flatten() {
        l.insert(k.clone(), v.clone());
    }
    let mut out = Vec::new();
    let brightness = clamp(l.get("brightness"), -0.8, 0.8);
    let contrast = clamp(l.get("contrast"), 0.2, 3.0);
    let saturation = clamp(l.get("saturation"), 0.0, 3.0);
    let eff_sat = saturation * (1.0 - clamp(l.get("grayscale"), 0.0, 1.0));
    if brightness.abs() > 0.001 || (contrast - 1.0).abs() > 0.001 || (eff_sat - 1.0).abs() > 0.001 {
        out.push(format!("eq=brightness={brightness:.4}:contrast={contrast:.4}:saturation={eff_sat:.4}"));
    }
    let blur = clamp(l.get("blur"), 0.0, 40.0);
    if blur > 0.01 {
        out.push(format!("gblur=sigma={blur:.2}"));
    }
    let vignette = clamp(l.get("vignette"), 0.0, 1.0);
    if vignette > 0.01 {
        out.push(format!("vignette={:.4}", std::f64::consts::PI / 5.0 * vignette));
    }
    out
}

fn fx_range_segments(ranges: Option<&Value>, mut current: String, frame_w: i64, frame_h: i64, trim_start: f64, length: f64) -> (Vec<String>, String) {
    let mut segments = Vec::new();
    for (i, item) in ranges.and_then(Value::as_array).into_iter().flatten().take(8).enumerate() {
        let Some(m) = item.as_object() else { continue };
        let (Some(a), Some(b)) = (m.get("start").and_then(py_float), m.get("end").and_then(py_float)) else { continue };
        let (a, b) = (clampf(a - trim_start, 0.0, length), clampf(b - trim_start, 0.0, length));
        if b - a < 0.1 {
            continue;
        }
        let mut chain = basic_look_filters(m.get("filters").filter(|v| py_truthy(v)).and_then(Value::as_object));
        chain.extend(look_filters(m.get("look"), clamp(Some(m.get("look_strength").unwrap_or(&json!(1.0))), 0.0, 1.0)));
        chain.extend(adjust_filters(m.get("adjust").and_then(Value::as_object)));
        chain.extend(video_effect_filters(m.get("effects").and_then(Value::as_object), frame_w, frame_h, length));
        if chain.is_empty() {
            continue;
        }
        segments.push(format!(
            "[{current}]split[fa{i}][fb{i}];[fb{i}]{}[ff{i}];[fa{i}][ff{i}]overlay=enable='between(t,{a:.3},{b:.3})':eof_action=pass[fr{i}]",
            chain.join(",")
        ));
        current = format!("fr{i}");
    }
    (segments, current)
}

/// An added sound with its output delay worked out.
struct Track<'a> {
    item: &'a Map<String, Value>,
    delay: f64,
}

/// Builds the ffmpeg command (editor.build_edit_command). With `ass_path` the title and subtitle ASS files are written there.
#[allow(clippy::too_many_arguments)]
pub async fn build_edit_command(
    cfg: &Config,
    video: &Path,
    output_path: &Path,
    edit: &Map<String, Value>,
    overlays: &[Map<String, Value>],
    duration: f64,
    ass_path: Option<&Path>,
    tracks: &[Map<String, Value>],
) -> Result<Vec<String>, String> {
    build_edit_command_with(cfg, video, output_path, edit, overlays, duration, ass_path, tracks, false).await
}

/// `build_edit_command` with the encoder forced to the processor, for a retry after the card refuses one.
#[allow(clippy::too_many_arguments)]
pub async fn build_edit_command_with(
    cfg: &Config,
    video: &Path,
    output_path: &Path,
    edit: &Map<String, Value>,
    overlays: &[Map<String, Value>],
    duration: f64,
    ass_path: Option<&Path>,
    tracks: &[Map<String, Value>],
    software: bool,
) -> Result<Vec<String>, String> {
    let info: MediaInfo = media::probe(cfg, video).await?;
    let (width, height, has_audio, src_fps) = (info.width, info.height, info.has_audio, info.fps);
    let timing = Timing::new(edit, duration);
    if timing.base <= 0.06 {
        return Err("The edit leaves no footage — relax the trim or the cuts.".into());
    }
    let empty = Map::new();
    let output = edit.get("output").filter(|v| py_truthy(v)).and_then(Value::as_object).unwrap_or(&empty);
    let mut fmt = output.get("format").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "mp4".into());
    if !OUTPUT_FORMATS.contains(&fmt.as_str()) {
        fmt = "mp4".into();
    }
    let audio_only = fmt == "mp3" || fmt == "wav";
    let quality = output.get("quality").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "high".into());
    let mut out_fps = output.get("fps").filter(|v| py_truthy(v)).and_then(py_float).unwrap_or(0.0);
    if fmt == "gif" {
        out_fps = (if out_fps != 0.0 { out_fps } else { 15.0 }).min(24.0);
    }
    let work_fps = if out_fps != 0.0 { out_fps } else { src_fps };
    let length = timing.length;
    // Where the input starts without dropping the sound that comes before the first picture frame (see `Opening`).
    let open = media::Opening::new(timing.start, info.lead);
    let mut cmd: Vec<String> = ["ffmpeg", "-y"].map(String::from).to_vec();
    if let Some(seek) = open.seek {
        cmd.extend(["-ss".to_owned(), format!("{seek:.3}")]);
    }
    cmd.push("-t".into());
    cmd.push(format!("{:.3}", open.read(length)));
    cmd.push("-i".into());
    cmd.push(video.to_string_lossy().into_owned());
    let layers: &[Map<String, Value>] = if audio_only { &[] } else { overlays };
    for layer in layers {
        cmd.extend(layer_input_args(layer, length));
    }
    let track_base = 1 + layers.len();
    let mut usable: Vec<Track> = Vec::new();
    for track in tracks {
        let delay = timing.map_time(track.get("start").and_then(py_float).unwrap_or(timing.start));
        if delay >= timing.final_ - 0.05 {
            continue;
        }
        if truthy(track, "loop") {
            cmd.extend(["-stream_loop".to_owned(), "-1".to_owned()]);
        }
        cmd.extend(["-i".to_owned(), track.get("path").map(py_str).unwrap_or_default()]);
        usable.push(Track { item: track, delay });
    }
    if audio_only && !has_audio && usable.is_empty() {
        return Err("There is no sound to export — the clip is silent and no audio tracks were added.".into());
    }
    let mut segments: Vec<String> = Vec::new();
    let mut picture_in = "0:v".to_owned();
    if let Some(head) = open.video_head().filter(|_| !audio_only) {
        segments.push(format!("[0:v]{head}[vh]"));
        picture_in = "vh".into();
    }
    let mut current = picture_in.clone();
    if !audio_only {
        let rotate = py_round_int(edit.get("rotate").filter(|v| py_truthy(v)).and_then(py_float).unwrap_or(0.0)).rem_euclid(360);
        let mut crop: Map<String, Value> = [("x", 0.0), ("y", 0.0), ("w", 100.0), ("h", 100.0)].iter().map(|(k, v)| ((*k).to_owned(), json!(v))).collect();
        for (k, v) in edit.get("crop").filter(|v| py_truthy(v)).and_then(Value::as_object).into_iter().flatten() {
            crop.insert(k.clone(), v.clone());
        }
        let crop_x = clamp(Some(crop.get("x").unwrap_or(&json!(0))), 0.0, 98.0);
        let crop_w = clamp(Some(crop.get("w").unwrap_or(&json!(100))), 2.0, 100.0 - crop_x);
        let crop_y = clamp(Some(crop.get("y").unwrap_or(&json!(0))), 0.0, 98.0);
        let crop_h = clamp(Some(crop.get("h").unwrap_or(&json!(100))), 2.0, 100.0 - crop_y);
        let mut base: Vec<String> = Vec::new();
        if truthy(edit, "stabilize") {
            base.push("deshake=rx=32:ry=32:edge=mirror".into());
        }
        let (wf, hf) = (width as f64, height as f64);
        let has_crop = crop_x > 0.01 || crop_y > 0.01 || crop_w < 99.99 || crop_h < 99.99;
        let (cw, ch) = if has_crop {
            base.push(format!("crop={}:{}:{}:{}", even(wf * crop_w / 100.0), even(hf * crop_h / 100.0), even(wf * crop_x / 100.0), even(hf * crop_y / 100.0)));
            (even(wf * crop_w / 100.0), even(hf * crop_h / 100.0))
        } else {
            if width % 2 != 0 || height % 2 != 0 {
                base.push("scale=trunc(iw/2)*2:trunc(ih/2)*2".into());
            }
            (even(wf), even(hf))
        };
        match rotate {
            90 => base.push("transpose=1".into()),
            180 => base.extend(["hflip".to_owned(), "vflip".to_owned()]),
            270 => base.push("transpose=2".into()),
            _ => {}
        }
        if truthy(edit, "hflip") {
            base.push("hflip".into());
        }
        if truthy(edit, "vflip") {
            base.push("vflip".into());
        }
        let (mut frame_w, mut frame_h) = if rotate == 90 || rotate == 270 { (ch, cw) } else { (cw, ch) };
        base.extend(basic_look_filters(edit.get("filters").filter(|v| py_truthy(v)).and_then(Value::as_object)));
        base.extend(look_filters(edit.get("look"), clamp(Some(edit.get("look_strength").unwrap_or(&json!(1.0))), 0.0, 1.0)));
        base.extend(adjust_filters(edit.get("adjust").and_then(Value::as_object)));
        base.extend(video_effect_filters(edit.get("effects").and_then(Value::as_object), frame_w, frame_h, length));
        base.extend(zoom_moment_filters(edit.get("zooms").and_then(Value::as_array).map(Vec::as_slice), timing.start, frame_w, frame_h));
        if !base.is_empty() {
            segments.push(format!("[{picture_in}]{}[vb0]", base.join(",")));
            current = "vb0".into();
        }
        let (fx_segments, after) = custom_fx::segments(edit.get("custom_fx"), &current);
        segments.extend(fx_segments);
        current = after;
        let (range_segments, after) = fx_range_segments(edit.get("fx_ranges"), current, frame_w, frame_h, timing.start, timing.length);
        segments.extend(range_segments);
        current = after;
        let canvas = edit.get("canvas").filter(|v| py_truthy(v)).and_then(Value::as_object).unwrap_or(&empty);
        if let Some(size) = canvas_size(canvas, frame_w, frame_h) {
            let (segs, after) = canvas_segments(&current, canvas, size);
            segments.extend(segs);
            current = after;
            (frame_w, frame_h) = (size.0, size.1);
        }
        for (i, layer) in layers.iter().enumerate() {
            let (segs, after) = layer_segments(i + 1, layer, &current, frame_w, &timing, src_fps);
            segments.extend(segs);
            current = after;
        }
        let texts: Vec<&Map<String, Value>> = edit
            .get("texts")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .filter(|t| !t.get("text").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default().trim().is_empty())
            .collect();
        if let Some(ass_path) = ass_path
            && !texts.is_empty()
        {
            write_titles(&texts, frame_w, frame_h, timing.start, timing.end, ass_path).map_err(|e| e.to_string())?;
            segments.push(format!("[{current}]ass=filename={}:fontsdir={}[vt]", filter_path(ass_path), filter_path(&cfg.fonts)));
            current = "vt".into();
        }
        let subtitles = edit.get("subtitles").filter(|v| py_truthy(v)).and_then(Value::as_object).unwrap_or(&empty);
        if let Some(ass_path) = ass_path
            && subtitles.get("captions").is_some_and(py_truthy)
        {
            let sub_ass = ass_path.with_extension("subs.ass");
            write_subtitles(cfg, subtitles, frame_w, frame_h, timing.start, timing.end, &sub_ass).await.map_err(|e| e.to_string())?;
            segments.push(format!("[{current}]ass=filename={}:fontsdir={}[vs]", filter_path(&sub_ass), filter_path(&cfg.fonts)));
            current = "vs".into();
        }
        let mut post: Vec<String> = Vec::new();
        if !timing.cuts.is_empty() {
            post.push(format!("select='{}'", cut_expression(&timing.cuts)));
            post.push("setpts=N/FRAME_RATE/TB".into());
        }
        if (timing.speed - 1.0).abs() > 1e-4 {
            post.push(format!("setpts=PTS/{:.6}", timing.speed));
        }
        if (timing.speed - 1.0).abs() > 1e-4 || !timing.freezes.is_empty() || out_fps != 0.0 {
            post.push(format!("fps={work_fps:.3}"));
        }
        if !timing.freezes.is_empty() {
            let mut fr = timing.freezes.clone();
            fr.sort_by(|x, y| y.0.total_cmp(&x.0).then(y.1.total_cmp(&x.1)));
            for (at, hold) in fr {
                let idx = py_round_int(at * work_fps).max(0);
                post.push(format!("loop=loop={}:size=1:start={idx}", py_round_int(hold * work_fps).max(1)));
            }
            post.push("setpts=N/FRAME_RATE/TB".into());
        }
        let transition = edit.get("transition").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "none".into());
        post.extend(cut_transition_filters(&transition, &timing.junctions(), frame_w, frame_h));
        if !post.is_empty() {
            segments.push(format!("[{current}]{}[vp]", post.join(",")));
            current = "vp".into();
        }
        if timing.playback == "reverse" {
            segments.push(format!("[{current}]reverse[vr]"));
            current = "vr".into();
        } else if timing.playback == "boomerang" {
            segments.push(format!("[{current}]split[bf][bb];[bb]reverse[br];[bf][br]concat=n=2:v=1:a=0[vr]"));
            current = "vr".into();
        }
        let mut fin: Vec<String> = Vec::new();
        let vfade_in = clamp(Some(edit.get("vfade_in").unwrap_or(&json!(0))), 0.0, 10.0);
        let vfade_out = clamp(Some(edit.get("vfade_out").unwrap_or(&json!(0))), 0.0, 10.0);
        if vfade_in > 0.01 {
            fin.push(format!("fade=t=in:st=0:d={:.3}", vfade_in.min(timing.final_)));
        }
        if vfade_out > 0.01 {
            fin.push(format!("fade=t=out:st={:.3}:d={:.3}", (timing.final_ - vfade_out).max(0.0), vfade_out.min(timing.final_)));
        }
        let res_text = output.get("resolution").filter(|v| py_truthy(v)).map(py_str).unwrap_or_default();
        let mut res: i64 = if !res_text.is_empty() && res_text.chars().all(|c| c.is_ascii_digit()) { res_text.parse().unwrap_or(0) } else { 0 };
        if fmt == "gif" {
            res = (if res != 0 { res } else { 480 }).min(720);
        }
        if res != 0 {
            fin.push(format!("scale='if(lt(iw,ih),{res},-2)':'if(lt(iw,ih),-2,{res})':flags=lanczos"));
        }
        if fmt == "gif" {
            fin.push(format!("fps={work_fps:.3}"));
            fin.push("split[gf0][gf1];[gf0]palettegen=stats_mode=diff[gpal];[gf1][gpal]paletteuse=dither=bayer:bayer_scale=4".into());
        } else {
            fin.push("format=yuv420p".into());
        }
        segments.push(format!("[{current}]{}[vout]", fin.join(",")));
        current = "vout".into();
    }
    let mut sound_in = "0:a".to_owned();
    if let Some(head) = open.audio_head().filter(|_| has_audio && fmt != "gif") {
        segments.push(format!("[0:a]{head}[ah]"));
        sound_in = "ah".into();
    }
    let audio_label = if fmt != "gif" { audio_graph(&mut segments, edit, &timing, has_audio, &usable, track_base, &sound_in) } else { None };
    cmd.extend(["-filter_complex".to_owned(), segments.join(";")]);
    if !audio_only {
        cmd.extend(["-map".to_owned(), format!("[{current}]")]);
    }
    match audio_label {
        Some(label) if fmt != "gif" => {
            cmd.extend(["-map".to_owned(), format!("[{label}]")]);
            let a: &[&str] = match fmt.as_str() {
                "mp3" => &["-c:a", "libmp3lame", "-b:a", "192k"],
                "wav" => &["-c:a", "pcm_s16le"],
                "webm" => &["-c:a", "libopus", "-b:a", "160k"],
                _ => &["-c:a", "aac", "-b:a", "192k"],
            };
            cmd.extend(a.iter().map(|s| (*s).to_owned()));
        }
        _ => cmd.push("-an".into()),
    }
    if audio_only {
        cmd.push("-vn".into());
    } else if fmt == "gif" {
        cmd.extend(["-loop".to_owned(), "0".to_owned()]);
    } else {
        cmd.extend(video_encoder_args(cfg, &fmt, &quality, software).await);
        if fmt == "mp4" {
            cmd.extend(["-movflags".to_owned(), "+faststart".to_owned()]);
        }
    }
    cmd.extend(["-t".to_owned(), format!("{:.3}", timing.final_ + 0.05), output_path.to_string_lossy().into_owned()]);
    Ok(cmd)
}

/// Appends the audio filters to `segments` and returns the output label (editor._audio_graph). `sound_in` is the label of the
/// video file's own sound: `0:a`, or the head-trimmed copy of it when the input is read from its very beginning.
fn audio_graph(segments: &mut Vec<String>, edit: &Map<String, Value>, timing: &Timing, has_audio: bool, tracks: &[Track], track_base: usize, sound_in: &str) -> Option<String> {
    if !has_audio && tracks.is_empty() {
        return None;
    }
    let fmt = format!("aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo");
    let zero = json!(0.0);
    let gain = clamp(Some(edit.get("volume").unwrap_or(&json!(1.0))), 0.0, 4.0);
    let fade_in = clamp(Some(or(edit, "fade_in", &zero)), 0.0, 60.0);
    let fade_out = clamp(Some(or(edit, "fade_out", &zero)), 0.0, 60.0);
    if has_audio {
        let mut chain = vec![fmt.clone()];
        let mut source = format!("[{sound_in}]");
        let keeps = if timing.cuts.is_empty() { Vec::new() } else { kept_ranges(&timing.cuts, timing.length) };
        if keeps.len() > 1 {
            let names: String = (0..keeps.len()).map(|i| format!("[ks{i}]")).collect();
            segments.push(format!("[{sound_in}]{fmt},asplit={}{names}", keeps.len()));
            for (i, (a, b)) in keeps.iter().enumerate() {
                let mut fades = String::new();
                if i > 0 {
                    fades += &format!(",afade=t=in:st=0:d={SEAM_FADE:.3}");
                }
                if i < keeps.len() - 1 {
                    fades += &format!(",afade=t=out:st={:.4}:d={SEAM_FADE:.3}", (b - a - SEAM_FADE).max(0.0));
                }
                segments.push(format!("[ks{i}]atrim=start={a:.4}:end={b:.4},asetpts=PTS-STARTPTS{fades}[kp{i}]"));
            }
            segments.push(format!("{}concat=n={}:v=0:a=1[acut]", (0..keeps.len()).map(|i| format!("[kp{i}]")).collect::<String>(), keeps.len()));
            source = "[acut]".into();
        } else if !timing.cuts.is_empty() {
            chain.push(format!("aselect='{}'", cut_expression(&timing.cuts)));
            chain.push("asetpts=N/SR/TB".into());
        }
        chain.extend(atempo_chain(timing.speed));
        let empty = Map::new();
        let fx = edit.get("audio_fx").filter(|v| py_truthy(v)).and_then(Value::as_object).unwrap_or(&empty);
        chain.extend(audio_fx_chain(Some(fx), SAMPLE_RATE));
        let tempo = audio_tempo_factor(fx.get("preset"));
        if (tempo - 1.0).abs() > 1e-3 {
            let c = atempo_chain(1.0 / tempo);
            if c.is_empty() {
                chain.push(format!("atempo={:.5}", 1.0 / tempo));
            } else {
                chain.extend(c);
            }
        }
        if gain <= 0.001 {
            chain.push("volume=0".into());
        } else if (gain - 1.0).abs() > 1e-4 {
            chain.push(format!("volume={gain:.3}"));
            if gain > 1.0 {
                chain.push("alimiter=limit=0.989:level=disabled".into());
            }
        }
        chain.push(fmt.clone());
        segments.push(format!("{source}{}[ao0]", chain.join(",")));
    } else {
        segments.push(format!("anullsrc=r={SAMPLE_RATE}:cl=stereo,atrim=0:{:.3}[ao0]", timing.base));
    }
    let mut current = "ao0".to_owned();
    if !timing.freezes.is_empty() {
        let points: Vec<f64> = timing.freezes.iter().map(|p| p.0).collect();
        let pieces = points.len() + 1;
        segments.push(format!("[{current}]asplit={pieces}{}", (0..pieces).map(|i| format!("[fz{i}]")).collect::<String>()));
        let mut concat_in = String::new();
        let mut bounds: Vec<Option<f64>> = vec![Some(0.0)];
        bounds.extend(points.iter().map(|p| Some(*p)));
        bounds.push(None);
        for i in 0..pieces {
            let a = bounds[i].unwrap_or(0.0);
            let trim = format!("atrim=start={a:.3}") + &bounds[i + 1].map(|b| format!(":end={b:.3}")).unwrap_or_default();
            segments.push(format!("[fz{i}]{trim},asetpts=PTS-STARTPTS[fzp{i}]"));
            concat_in += &format!("[fzp{i}]");
            if i < points.len() {
                segments.push(format!("anullsrc=r={SAMPLE_RATE}:cl=stereo,atrim=0:{:.3},{fmt}[fzs{i}]", timing.freezes[i].1));
                concat_in += &format!("[fzs{i}]");
            }
        }
        segments.push(format!("{concat_in}concat=n={}:v=0:a=1[afz]", pieces * 2 - 1));
        current = "afz".into();
    }
    if timing.playback == "reverse" {
        segments.push(format!("[{current}]areverse[arv]"));
        current = "arv".into();
    } else if timing.playback == "boomerang" {
        segments.push(format!("[{current}]asplit[abf][abb];[abb]areverse[abr];[abf][abr]concat=n=2:v=0:a=1[arv]"));
        current = "arv".into();
    }
    let mut fades = Vec::new();
    if fade_in > 0.01 {
        fades.push(format!("afade=t=in:st=0:d={:.3}", fade_in.min(timing.final_)));
    }
    if fade_out > 0.01 {
        fades.push(format!("afade=t=out:st={:.3}:d={:.3}", (timing.final_ - fade_out).max(0.0), fade_out.min(timing.final_)));
    }
    if !fades.is_empty() {
        segments.push(format!("[{current}]{}[afd]", fades.join(",")));
        current = "afd".into();
    }
    if tracks.is_empty() {
        return Some(current);
    }
    let ducked = tracks.iter().filter(|t| truthy(t.item, "duck") && has_audio).count();
    if ducked > 0 {
        segments.push(format!("[{current}]asplit={}{}", ducked + 1, (0..=ducked).map(|i| format!("[sc{i}]")).collect::<String>()));
        current = "sc0".into();
    }
    let mut mix = vec![format!("[{current}]")];
    let mut duck_i = 0;
    for (n, track) in tracks.iter().enumerate() {
        let t = track.item;
        let idx = track_base + n;
        let trim_in = t.get("trim_in").filter(|v| py_truthy(v)).and_then(py_float).unwrap_or(0.0).max(0.0);
        let remaining = (timing.final_ - track.delay).max(0.05);
        let dur = t.get("duration").filter(|v| py_truthy(v)).cloned().unwrap_or(json!(remaining));
        let use_ = remaining.min(clamp(Some(&dur), 0.05, 3600.0));
        let mut chain = vec![format!("atrim=start={trim_in:.3}"), "asetpts=PTS-STARTPTS".to_owned(), fmt.clone()];
        let empty = Map::new();
        chain.extend(audio_fx_chain(Some(t.get("fx").filter(|v| py_truthy(v)).and_then(Value::as_object).unwrap_or(&empty)), SAMPLE_RATE));
        let rate = clamp(Some(t.get("speed").unwrap_or(&json!(1.0))), 0.5, 2.0);
        if rate < 1.0 {
            chain.extend(atempo_chain(rate));
        } else if (rate - 1.0).abs() > 1e-3 {
            chain.push(format!("atempo={rate:.4}"));
        }
        chain.push(format!("atrim=0:{use_:.3}"));
        let vol = clamp(Some(t.get("volume").unwrap_or(&json!(1.0))), 0.0, 4.0);
        if (vol - 1.0).abs() > 1e-3 {
            chain.push(format!("volume={vol:.3}"));
        }
        let t_in = clamp(Some(t.get("fade_in").unwrap_or(&json!(0))), 0.0, 30.0);
        let t_out = clamp(Some(t.get("fade_out").unwrap_or(&json!(0))), 0.0, 30.0);
        if t_in > 0.01 {
            chain.push(format!("afade=t=in:st=0:d={:.3}", t_in.min(use_)));
        }
        if t_out > 0.01 {
            chain.push(format!("afade=t=out:st={:.3}:d={:.3}", (use_ - t_out).max(0.0), t_out.min(use_)));
        }
        let delay_ms = py_round_int(track.delay * 1000.0);
        if delay_ms > 0 {
            chain.push(format!("adelay={delay_ms}:all=1"));
        }
        chain.push(fmt.clone());
        let mut label = format!("tr{n}");
        segments.push(format!("[{idx}:a]{}[{label}]", chain.join(",")));
        if truthy(t, "duck") && has_audio {
            duck_i += 1;
            let amount = clamp(Some(t.get("duck_amount").unwrap_or(&json!(0.7))), 0.1, 1.0);
            segments.push(format!(
                "[{label}][sc{duck_i}]sidechaincompress=threshold=0.02:ratio={:.1}:attack=20:release=400:makeup=1[{label}d]",
                2.0 + amount * 14.0
            ));
            label = format!("{label}d");
        }
        mix.push(format!("[{label}]"));
    }
    segments.push(format!("{}amix=inputs={}:duration=first:normalize=0:dropout_transition=0,alimiter=limit=0.97:level=disabled[amix]", mix.concat(), mix.len()));
    Some("amix".into())
}

// ───────────────────────── running ffmpeg ─────────────────────────

/// "HH:MM:SS.ss" (or MM:SS, or seconds) -> seconds (enhancer._time_to_seconds).
pub fn time_to_seconds(t: &str) -> f64 {
    let parts: Vec<&str> = t.trim().split(':').collect();
    let n = |s: &str| s.parse::<f64>().unwrap_or(0.0);
    match parts.as_slice() {
        [h, m, s] => n(h) * 3600.0 + n(m) * 60.0 + n(s),
        [m, s] => n(m) * 60.0 + n(s),
        [s] => n(s),
        _ => 0.0,
    }
}

/// (time seconds, speed text, fps) from one ffmpeg stats line (enhancer.PROGRESS_RE / FRAME_RE), when it has a time.
pub fn parse_progress(line: &str) -> Option<(f64, String, f64)> {
    let at = line.find("time=")? + 5;
    let rest = line[at..].trim_start_matches('-');
    let time: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == ':' || *c == '.').collect();
    if time.split(':').count() != 3 {
        return None;
    }
    let sp = line[at..].find("speed=")? + at + 6;
    let speed: String = line[sp..].trim_start().chars().take_while(|c| c.is_ascii_digit() || *c == '.' || *c == 'N' || *c == '/' || *c == 'A').collect();
    if speed.is_empty() {
        return None;
    }
    let fps = line.find("fps=").and_then(|i| line[i + 4..].trim_start().split(|c: char| !(c.is_ascii_digit() || c == '.')).next()?.parse().ok()).unwrap_or(0.0);
    Some((time_to_seconds(&time), speed, fps))
}

/// Runs an ffmpeg command, calling `progress(seconds_done, speed, fps)` for each stats line. Err holds the last 20
/// lines ffmpeg printed. Killed if the returned future is dropped (the export was abandoned).
pub async fn run_ffmpeg(cfg: &Config, cmd: &[String], progress: impl FnMut(f64, &str, f64)) -> Result<(), String> {
    run_ffmpeg_coded(cfg, cmd, progress).await.map_err(|(_, tail)| tail)
}

/// `run_ffmpeg` that also gives ffmpeg's exit code when it fails (-1 when it never ran or was killed by a signal).
pub async fn run_ffmpeg_coded(cfg: &Config, cmd: &[String], mut progress: impl FnMut(f64, &str, f64)) -> Result<(), (i32, String)> {
    let bin = crate::tools::binary(&cfg.root, &cmd[0]);
    let mut child = tokio::process::Command::new(bin)
        .args(&cmd[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| (-1, format!("ffmpeg could not start: {e}")))?;
    let mut stderr = child.stderr.take().expect("stderr is piped");
    let mut tail: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = stderr.read(&mut chunk).await.map_err(|e| (-1, e.to_string()))?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        while let Some(pos) = buf.iter().position(|&b| b == b'\n' || b == b'\r') {
            let line = String::from_utf8_lossy(&buf[..pos]).into_owned();
            buf.drain(..=pos);
            if line.trim().is_empty() {
                continue;
            }
            if let Some((t, speed, fps)) = parse_progress(&line) {
                progress(t, &speed, fps);
            }
            tail.push_back(line);
            if tail.len() > 20 {
                tail.pop_front();
            }
        }
    }
    let status = child.wait().await.map_err(|e| (-1, e.to_string()))?;
    if status.success() { Ok(()) } else { Err((status.code().unwrap_or(-1), tail.into_iter().collect::<Vec<_>>().join("\n"))) }
}

/// Runs the whole export (editor.export_edit): only layers and tracks whose files exist are used, muted tracks are skipped,
/// progress goes to `progress(json)`, and the temporary ASS files are always removed.
#[allow(clippy::too_many_arguments)]
pub async fn export_edit(
    cfg: &Config,
    video: &Path,
    output_path: &Path,
    edit: &Map<String, Value>,
    overlays: &[Map<String, Value>],
    duration: f64,
    tracks: &[Map<String, Value>],
    mut progress: impl FnMut(Value),
) -> Result<PathBuf, String> {
    let video = video.canonicalize().map_err(|e| e.to_string())?;
    if let Some(dir) = output_path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let resolved = |m: &Map<String, Value>| {
        let p = PathBuf::from(m.get("path").map(py_str).unwrap_or_default());
        p.canonicalize().ok().filter(|p| p.is_file()).map(|p| {
            let mut m = m.clone();
            m.insert("path".into(), json!(p.to_string_lossy()));
            m
        })
    };
    let usable: Vec<Map<String, Value>> = overlays.iter().filter_map(resolved).collect();
    let usable_tracks: Vec<Map<String, Value>> = tracks.iter().filter(|t| !truthy(t, "muted")).filter_map(resolved).collect();
    let ass_path = output_path.with_extension("titles.ass");
    let result = async {
        let cmd = build_edit_command_with(cfg, &video, output_path, edit, &usable, duration, Some(&ass_path), &usable_tracks, false).await?;
        let out_duration = Timing::new(edit, duration).final_;
        let mut ran = run_ffmpeg(cfg, &cmd, |t, speed, fps| {
            progress(json!({"stage": "editing", "percent": (crate::util::py_round(t / out_duration * 100.0, 1)).min(99.9), "fps": fps, "speed": speed}));
        })
        .await;
        let fmt = edit.get("output").and_then(Value::as_object).and_then(|o| o.get("format")).filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "mp4".into());
        let retry = (fmt != "webm" && fmt != "gif") && matches!(&ran, Err(tail) if crate::encoders::gpu_failed(tail));
        if retry {
            let _ = std::fs::remove_file(output_path);
            progress(json!({"stage": "editing", "percent": 0.0, "message": "graphics card busy; encoding on the processor"}));
            let cmd = build_edit_command_with(cfg, &video, output_path, edit, &usable, duration, Some(&ass_path), &usable_tracks, true).await?;
            ran = run_ffmpeg(cfg, &cmd, |t, speed, fps| {
                progress(json!({"stage": "editing", "percent": (crate::util::py_round(t / out_duration * 100.0, 1)).min(99.9), "fps": fps, "speed": speed}));
            })
            .await;
        }
        ran.map_err(|tail| format!("Edit export failed:\n{tail}"))?;
        let size = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
        if size < 512 {
            return Err("Edit export produced an empty file".to_owned());
        }
        progress(json!({"stage": "editing", "percent": 100.0}));
        Ok(output_path.to_path_buf())
    }
    .await;
    let _ = std::fs::remove_file(&ass_path);
    let _ = std::fs::remove_file(ass_path.with_extension("subs.ass"));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_lines() {
        let l = "frame=  240 fps= 61 q=29.0 size=    1024kB time=00:00:08.04 bitrate=1043.3kbits/s speed=2.04x";
        assert_eq!(parse_progress(l), Some((8.04, "2.04".into(), 61.0)));
        assert_eq!(parse_progress("size=N/A time=-00:00:00.02 bitrate=N/A speed=N/A"), Some((0.02, "N/A".into(), 0.0)));
        assert_eq!(parse_progress("no stats"), None);
        assert_eq!(ass_time(3661.995), "1:01:01.99");
    }
}
