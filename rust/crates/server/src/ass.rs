//! Animated subtitles as an ASS file (a port of `backend/ass_engine.py`): every word is its own event, placed by this code,
//! with a box behind the spoken word, a pop or other animation, emoji badges and per-caption looks.
//!
//! The output must stay byte-identical to Python's for the same captions and preset (the export pipeline, the golden tests
//! and the browser preview all depend on the exact numbers), so every formula, rounding and order follows ass_engine.py:
//! `{:.1}` formatting rounds like Python's `f"{x:.1f}"` (ties to even on the exact value), integer cuts are truncations
//! like `int()`, and `format_ass_time` uses Python's float divmod.
//!
//! Word widths: the letter table below is a guess. `measure_words` asks libass itself (one ffmpeg run draws all unmeasured
//! words on a tall sheet; the lit columns give each word's real ink width and offset) and keeps the answers in
//! `cache/word_widths.json`, shared with Python; a font change makes the stored widths stale (the file records the fonts).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::tools;
use crate::util::{self, py_divmod, py_float, py_round, py_round_int, py_str, py_truthy};

/// Every subtitle is drawn this much bigger than its style says (the browser preview uses the same number).
pub const SUBTITLE_SIZE_BOOST: f64 = 1.4;
/// Highlighted words in a display face (Lalezar) set wider than the Vazirmatn letter table: measured this much wider.
const DISPLAY_FACE_WIDER: f64 = 1.14;
const MEASURE_SIZE: f64 = 100.0;
const ROW_H: usize = 220;
const ROWS: usize = 30;
const SHEET_W: usize = 3000;

fn glyph_width(c: char) -> Option<f64> {
    Some(match c {
        'ا' | 'ر' | 'ز' | 'ژ' => 0.22,
        'آ' => 0.24,
        'ل' => 0.26,
        'د' | 'ذ' => 0.30,
        'و' => 0.28,
        '،' | '؛' | ':' => 0.18,
        '.' => 0.16,
        ' ' => 0.25,
        'ب' | 'پ' | 'ت' | 'ث' | 'ک' => 0.40,
        'ن' | 'ئ' => 0.36,
        'ی' | 'ف' => 0.38,
        'گ' | 'ق' | 'غ' | 'م' => 0.42,
        'ه' => 0.32,
        'س' | 'ص' | 'ض' => 0.52,
        'ش' => 0.54,
        'ط' | 'ظ' => 0.48,
        'ع' | 'ح' | 'خ' | 'ج' | 'چ' => 0.40,
        '۰'..='۹' => 0.45,
        _ => return None,
    })
}

fn zero_width(c: char) -> bool {
    matches!(c, '\u{200c}' | '\u{200d}' | '\u{200e}' | '\u{200f}' | '\u{feff}')
}

/// Arabic-script text (Persian), which is laid out right to left.
pub fn is_rtl(text: &str) -> bool {
    text.chars().any(|c| matches!(c, '\u{0600}'..='\u{06FF}' | '\u{0750}'..='\u{077F}' | '\u{FB50}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFF}'))
}

/// #RRGGBB (or #RGB) -> ASS &HBBGGRR&; anything else is white.
pub fn hex_to_ass_bgr(hex: &str) -> String {
    let c = hex.trim().trim_start_matches('#');
    let c: String = if c.chars().count() == 3 { c.chars().flat_map(|ch| [ch, ch]).collect() } else { c.to_owned() };
    if c.chars().count() != 6 || !c.is_ascii() {
        return "&HFFFFFF&".into();
    }
    format!("&H{}{}{}&", c[4..6].to_uppercase(), c[2..4].to_uppercase(), c[0..2].to_uppercase())
}

/// Seconds -> ASS time H:MM:SS.cc (exactly ass_engine.format_ass_time).
pub fn format_ass_time(sec: f64) -> String {
    let sec = if sec < 0.0 { 0.0 } else { sec };
    let mut h = py_divmod(sec, 3600.0).0 as i64;
    let mut m = py_divmod(py_divmod(sec, 3600.0).1, 60.0).0 as i64;
    let mut s = py_divmod(sec, 60.0).1 as i64;
    let mut cs = py_round_int((sec - sec.floor()) * 100.0);
    if cs >= 100 {
        cs = 0;
        s += 1;
        if s >= 60 {
            s = 0;
            m += 1;
            if m >= 60 {
                m = 0;
                h += 1;
            }
        }
    }
    format!("{h}:{m:02}:{s:02}.{cs:02}")
}

/// An ASS vector drawing of a rounded box from (0,0) to (w,h); libass `\an5` centres it on `\pos`.
pub fn make_box_path(w: f64, h: f64, r: f64) -> String {
    if r <= 0.5 {
        return format!("m 0 0 l {w:.1} 0 l {w:.1} {h:.1} l 0 {h:.1}");
    }
    let r = r.min(w * 0.45).min(h * 0.45);
    let k = 0.5522847498 * r;
    format!(
        "m {:.1} 0 l {:.1} 0 b {:.1} 0 {:.1} {:.1} {:.1} {:.1} l {:.1} {:.1} b {:.1} {:.1} {:.1} {:.1} {:.1} {:.1} l {:.1} {:.1} b {:.1} {:.1} 0 {:.1} 0 {:.1} l 0 {:.1} b 0 {:.1} {:.1} 0 {:.1} 0",
        r,
        w - r,
        w - r + k,
        w,
        r - k,
        w,
        r,
        w,
        h - r,
        w,
        h - r + k,
        w - r + k,
        h,
        w - r,
        h,
        r,
        h,
        r - k,
        h,
        h - r + k,
        h - r,
        r,
        r - k,
        r - k,
        r
    )
}

/// The letter-table guess of a word's width at `font_size`.
pub fn estimate_word_width(word: &str, font_size: f64) -> f64 {
    let mut total = 0.0;
    for c in word.chars() {
        if zero_width(c) {
            continue;
        }
        total += match glyph_width(c) {
            Some(f) => f * font_size,
            None if (c as u32) < 128 => 0.45 * font_size,
            None => 0.40 * font_size,
        };
    }
    total.max(font_size * 0.4)
}

// ───────────────────────── word widths measured by libass ─────────────────────────

struct Widths {
    loaded: bool,
    map: HashMap<String, (f64, f64)>,
}

fn widths() -> &'static Mutex<Widths> {
    static W: OnceLock<Mutex<Widths>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(Widths { loaded: false, map: HashMap::new() }))
}

/// Changes when a font file is added, replaced or removed (ass_engine._fonts_stamp).
fn fonts_stamp(fonts: &Path) -> String {
    let mut files: Vec<PathBuf> = std::fs::read_dir(fonts)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()).is_some_and(|e| e == "ttf" || e == "otf"))
        .collect();
    files.sort();
    files.iter().map(|f| format!("{}:{}", f.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(), std::fs::metadata(f).map_or(0, |m| m.len()))).collect::<Vec<_>>().join("|")
}

fn width_key(text: &str, font: &str, bold: i64) -> String {
    format!("{font}|{}|{text}", if bold != 0 { 1 } else { 0 })
}

fn read_widths_file(file: &Path, stamp: &str) -> HashMap<String, (f64, f64)> {
    let Some(data) = std::fs::read(file).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else { return HashMap::new() };
    if data.get("fonts").and_then(Value::as_str) != Some(stamp) {
        return HashMap::new();
    }
    data.get("widths")
        .and_then(Value::as_object)
        .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), (v.get(0)?.as_f64()?, v.get(1)?.as_f64()?)))).collect())
        .unwrap_or_default()
}

/// Files the width-measuring run needs.
pub struct Paths<'a> {
    pub root: &'a Path,
    pub fonts: &'a Path,
    pub cache: &'a Path,
}

fn ffmpeg_escape(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "\\\\").replace(':', "\\:").replace('\'', "\\'")
}

/// Measures every (text, font, bold) not measured before (ass_engine.measure_words) and remembers it.
pub async fn measure_words(paths: &Paths<'_>, items: &[(String, String, i64)]) {
    let file = paths.cache.join("word_widths.json");
    let stamp = fonts_stamp(paths.fonts);
    let todo: Vec<(String, String, i64)> = {
        let mut w = widths().lock().unwrap_or_else(|e| e.into_inner());
        if !w.loaded {
            w.loaded = true;
            w.map.extend(read_widths_file(&file, &stamp));
        }
        let mut seen = std::collections::HashSet::new();
        items.iter().filter(|it| !it.0.trim().is_empty() && seen.insert((*it).clone()) && !w.map.contains_key(&width_key(&it.0, &it.1, it.2))).cloned().collect()
    };
    if todo.is_empty() {
        return;
    }
    let sheets: Vec<&[(String, String, i64)]> = todo.chunks(ROWS).collect();
    let height = ROW_H * ROWS;
    let Ok(dir) = tempfile_dir() else { return };
    let ass = dir.join("measure.ass");
    let mut rows = vec![
        "[Script Info]".to_owned(),
        "ScriptType: v4.00+".into(),
        "WrapStyle: 2".into(),
        format!("PlayResX: {SHEET_W}"),
        format!("PlayResY: {height}"),
        "ScaledBorderAndShadow: yes".into(),
        String::new(),
        "[V4+ Styles]".into(),
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding".into(),
        format!("Style: M,Vazirmatn,{MEASURE_SIZE:.0},&H00FFFFFF&,&H00000000&,&H00000000&,&H00000000&,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1"),
        String::new(),
        "[Events]".into(),
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text".into(),
    ];
    for (n, sheet) in sheets.iter().enumerate() {
        for (r, (text, font, bold)) in sheet.iter().enumerate() {
            let y = (r * ROW_H) as f64 + ROW_H as f64 / 2.0;
            rows.push(format!(
                "Dialogue: 0,{},{},M,,0,0,0,,{{\\an5\\pos({:.0},{y:.0})\\fn{font}\\b{}\\bord0\\shad0}}{text}",
                format_ass_time(n as f64),
                format_ass_time((n + 1) as f64),
                SHEET_W as f64 / 2.0,
                if *bold != 0 { 1 } else { 0 }
            ));
        }
    }
    if std::fs::write(&ass, rows.join("\n") + "\n").is_err() {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    }
    let size = format!("color=black:s={SHEET_W}x{height}:r=1:d={}", sheets.len());
    let vf = format!("ass=filename='{}':fontsdir='{}',format=gray", ffmpeg_escape(&ass), ffmpeg_escape(paths.fonts));
    let frames = sheets.len().to_string();
    let out = tools::run(paths.root, "ffmpeg", &["-v", "error", "-f", "lavfi", "-i", &size, "-vf", &vf, "-frames:v", &frames, "-f", "rawvideo", "-"], Duration::from_secs(120)).await;
    let _ = std::fs::remove_dir_all(&dir);
    if !out.ok || out.stdout.len() != sheets.len() * height * SHEET_W {
        return;
    }
    let mut w = widths().lock().unwrap_or_else(|e| e.into_inner());
    for (n, sheet) in sheets.iter().enumerate() {
        let frame = &out.stdout[n * height * SHEET_W..(n + 1) * height * SHEET_W];
        for (r, (text, font, bold)) in sheet.iter().enumerate() {
            let band = &frame[r * ROW_H * SHEET_W..(r + 1) * ROW_H * SHEET_W];
            let lit = |x: usize| band.as_chunks::<SHEET_W>().0.iter().any(|row| row[x] > 60);
            let (first, last) = ((0..SHEET_W).find(|&x| lit(x)), (0..SHEET_W).rev().find(|&x| lit(x)));
            if let (Some(l), Some(rr)) = (first, last)
                && l > 0
                && rr < SHEET_W - 1
            {
                let (left, right) = (l as f64, (rr + 1) as f64);
                w.map.insert(width_key(text, font, *bold), (py_round(right - left, 1), py_round((left + right) / 2.0 - SHEET_W as f64 / 2.0, 1)));
            }
        }
    }
    // Merge with what is on disk now (Python may have measured other words meanwhile), then save.
    let mut all = read_widths_file(&file, &stamp);
    all.extend(w.map.iter().map(|(k, v)| (k.clone(), *v)));
    let widths_json: Map<String, Value> = all.iter().map(|(k, (a, b))| (k.clone(), json!([a, b]))).collect();
    let text = serde_json::to_vec(&json!({"fonts": stamp, "widths": widths_json})).unwrap_or_default();
    let _ = util::write_atomic(&file, &text);
}

fn tempfile_dir() -> std::io::Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("vs-measure-{}-{}", std::process::id(), util::random_id(8)));
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// (width, ink offset) of a word at `font_size`: measured when known, else the letter table (times `wider`).
pub fn word_metrics(text: &str, font: &str, bold: i64, font_size: f64, wider: f64) -> (f64, f64) {
    let got = widths().lock().unwrap_or_else(|e| e.into_inner()).map.get(&width_key(text, font, bold)).copied();
    match got {
        Some((w, off)) => {
            let k = font_size / MEASURE_SIZE;
            ((w * k).max(font_size * 0.2), off * k)
        }
        None => (estimate_word_width(text, font_size) * wider, 0.0),
    }
}

/// A word of a right-to-left caption between right-to-left marks, so its punctuation stays on its left.
pub fn bidi_word(text: &str, rtl: bool) -> String {
    if rtl && !text.is_empty() { format!("\u{200f}{text}\u{200f}") } else { text.to_owned() }
}

fn transform_word_text(text: &str, mode: &str) -> String {
    match mode {
        "uppercase" => text.to_uppercase(),
        "capitalize" => {
            let mut cs = text.chars();
            cs.next().map(|f| f.to_uppercase().collect::<String>() + cs.as_str()).unwrap_or_default()
        }
        _ => text.to_owned(),
    }
}

fn weight_to_bold_flag(weight: Option<&Value>) -> i64 {
    let w = weight.filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "Bold".into()).trim().to_lowercase();
    if ["regular", "book", "light", "thin", "medium"].contains(&w.as_str()) { 0 } else { -1 }
}

#[allow(clippy::too_many_arguments)]
fn active_anim_tags(anim: &str, pop_scale: f64, pop_dur: f64, slice_ms: i64, word_w: f64, word_y: f64, font_sz: f64, pos_x: f64, rtl: bool, glow_c: Option<&str>) -> String {
    let pk = ((pop_dur * 500.0) as i64).max(1);
    let pk2 = ((pop_dur * 1000.0) as i64).max(2);
    let pop_pct = (pop_scale * 100.0) as i64;
    let settle = (((slice_ms as f64 / 1000.0).min(0.4) * 1000.0) as i64).max(1);
    let glow = glow_c.map(|g| format!("\\blur2.5\\3c{g}\\4c{g}")).unwrap_or_default();
    let g = || glow_c.map(|g| format!("\\3c{g}\\4c{g}")).unwrap_or_default();
    match anim {
        "karaoke_fill" => glow,
        "typewriter" => {
            let half_h = font_sz * 0.85;
            let (x0, x1, ytop, ybot) = (pos_x - word_w / 2.0, pos_x + word_w / 2.0, word_y - half_h, word_y + half_h);
            let rev = (slice_ms - 20).max(1);
            let start = if rtl { x1 } else { x0 };
            format!("\\clip({start:.0},{ytop:.0},{start:.0},{ybot:.0})\\t(0,{rev},\\clip({x0:.0},{ytop:.0},{x1:.0},{ybot:.0})){glow}")
        }
        "underline" => format!("\\fscx100\\fscy100{glow}"),
        "hormozi_flash" => format!("\\fscx120\\fscy120\\t(0,{pk2},\\fscx100\\fscy100){glow}"),
        "mrbeast" => format!("\\fscx130\\fscy130\\frz-3\\t(0,{pk2},\\fscx100\\fscy100\\frz0){glow}"),
        "neon_glow" => {
            let half = (slice_ms.div_euclid(2)).max(1);
            let end = (half + 1).max(slice_ms);
            format!("\\blur2{}\\t(0,{half},\\blur5)\\t({half},{end},\\blur2)", g())
        }
        "glow_wave" => {
            let rev = (slice_ms - 20).max(1);
            format!("\\blur6{}\\t(0,{rev},\\blur1.5)", g())
        }
        "tilt_3d" => format!("\\frx35\\fry-25\\t(0,{settle},\\frx0\\fry0){glow}"),
        "bouncy_pop" => {
            let mid = (pk + 1).max((pop_dur * 900.0) as i64);
            let end = (mid + 1).max((pop_dur * 1400.0) as i64);
            format!("\\fscx80\\fscy80\\t(0,{pk},\\fscx{pop_pct}\\fscy{pop_pct})\\t({pk},{mid},\\fscx95\\fscy95)\\t({mid},{end},\\fscx100\\fscy100){glow}")
        }
        "cinematic" => {
            let slow = (((slice_ms as f64 / 1000.0).min(0.6) * 1000.0) as i64).max(1);
            format!("\\fad(120,0)\\fscx96\\fscy96\\t(0,{slow},\\fscx100\\fscy100){glow}")
        }
        "ali_abdaal" => format!("\\fad(80,0)\\fscx98\\fscy98\\t(0,{settle},\\fscx100\\fscy100){glow}"),
        "pastel" => format!("\\fad(60,0)\\fscx96\\fscy96\\t(0,{settle},1.6,\\fscx100\\fscy100){glow}"),
        "comic" => format!("\\fscx115\\fscy115\\frz-4\\t(0,{pk2},\\fscx100\\fscy100\\frz0){glow}"),
        "single_word" => format!("\\fscx130\\fscy130\\alpha&H40&\\t(0,70,\\alpha&H00&)\\t(0,{pk2},\\fscx100\\fscy100)\\fad(0,70){glow}"),
        _ => format!("\\fscx85\\fscy85\\t(0,{pk},\\fscx{pop_pct}\\fscy{pop_pct})\\t({pk},{pk2},\\fscx100\\fscy100){glow}"),
    }
}

/// The `\1a` tag for an opacity in 0..1, nothing when opaque.
fn alpha_tag(opacity: f64) -> String {
    let o = opacity.clamp(0.0, 1.0);
    if o >= 0.999 { String::new() } else { format!("\\1a&H{:02X}&", py_round_int((1.0 - o) * 255.0)) }
}

/// Everything the event loop reads from one preset, scaled to the video (ass_engine._Look).
struct Look {
    font_name: String,
    font_size: f64,
    imp_font_name: String,
    imp_font_size: f64,
    primary_c: String,
    active_c: String,
    imp_c: String,
    outline_c: String,
    shadow_c: String,
    outline_w: f64,
    shadow_s: f64,
    box_enabled: bool,
    box_c: String,
    box_txt_c: String,
    box_imp_c: String,
    box_pad_x: f64,
    box_pad_y: f64,
    box_radius: f64,
    box_alpha_tag: String,
    anim_type: String,
    pop_scale: f64,
    pop_dur: f64,
    emoji_on: bool,
    text_transform: String,
    font_bold: i64,
    imp_bold: i64,
    glow_c: Option<String>,
    h_align: String,
    word_spacing: f64,
    max_words_per_line: usize,
    line_spacing: f64,
    target_y: f64,
    plate: bool,
    plate_c: String,
    plate_alpha_tag: String,
    plate_radius: f64,
    plate_pad_x: f64,
    plate_pad_y: f64,
    plate_border_c: String,
    plate_border_w: f64,
    accent: bool,
    accent_c: String,
    accent_h: f64,
    halo: f64,
    anim_glow: Option<String>,
}

impl Look {
    fn new(p: &Map<String, Value>, scale: f64, video_h: f64, own: bool) -> Self {
        // `.get(key, default)`: the stored value when the key exists (even null), else the default.
        let raw = |k: &str| p.get(k);
        let num = |k: &str, d: f64| raw(k).map_or(Some(d), py_float).unwrap_or(d);
        let text = |k: &str, d: &str| raw(k).map_or_else(|| d.to_owned(), py_str);
        let flag = |k: &str, d: bool| raw(k).map_or(d, py_truthy);
        let color = |k: &str, d: &str| hex_to_ass_bgr(&text(k, d));
        let or_text = |k: &str, d: &str| raw(k).filter(|v| py_truthy(v)).map_or_else(|| d.to_owned(), py_str);
        let anim_type = or_text("animation_type", "shifting_box");
        let glow_c = raw("glow_color").filter(|v| py_truthy(v)).map(|v| hex_to_ass_bgr(&py_str(v)));
        let anim_glow = if !own || anim_type == "neon_glow" || anim_type == "glow_wave" { glow_c.clone() } else { None };
        Look {
            font_name: text("font_family", "Vazirmatn"),
            font_size: num("font_size", 58.0) * SUBTITLE_SIZE_BOOST * scale,
            imp_font_name: or_text("important_font_family", "Lalezar"),
            imp_font_size: num("important_font_size", 62.0) * SUBTITLE_SIZE_BOOST * scale,
            primary_c: color("primary_color", "#FFFFFF"),
            active_c: color("active_color", "#FFE600"),
            imp_c: color("important_color", "#FF3355"),
            outline_c: color("outline_color", "#000000"),
            shadow_c: color("shadow_color", "#000000"),
            outline_w: num("outline_width", 4.0) * scale,
            shadow_s: num("shadow_size", 4.0) * scale,
            box_enabled: flag("box_enabled", true),
            box_c: color("box_color", "#FFE600"),
            box_txt_c: color("box_active_text_color", "#000000"),
            box_imp_c: color("box_important_color", "#FF3355"),
            box_pad_x: num("box_padding_x", 20.0) * scale,
            box_pad_y: num("box_padding_y", 12.0) * scale,
            box_radius: num("box_corner_radius", 8.0) * scale,
            box_alpha_tag: alpha_tag(num("box_opacity", 1.0)),
            pop_scale: num("pop_scale", 1.14),
            pop_dur: num("pop_duration", 0.13),
            emoji_on: flag("emoji_enabled", true),
            text_transform: or_text("text_transform", "none").to_lowercase(),
            font_bold: weight_to_bold_flag(Some(raw("font_weight").cloned().unwrap_or(json!("Bold"))).as_ref()),
            imp_bold: weight_to_bold_flag(Some(raw("important_font_weight").cloned().unwrap_or(json!("Black"))).as_ref()),
            glow_c,
            h_align: or_text("horizontal_align", "center").to_lowercase(),
            word_spacing: num("word_spacing", 18.0) * scale,
            max_words_per_line: {
                let v = raw("max_words_per_line").map_or(Some(4.0), |v| if py_truthy(v) { py_float(v) } else { Some(4.0) }).unwrap_or(4.0);
                (v.trunc() as i64).max(1) as usize
            },
            line_spacing: num("line_spacing", 1.30).max(0.5),
            target_y: video_h * (1.0 - num("position_from_bottom_pct", 13.0) / 100.0),
            plate: flag("plate_enabled", false),
            plate_c: color("plate_color", "#000000"),
            plate_alpha_tag: alpha_tag(num("plate_opacity", 0.6)),
            plate_radius: num("plate_radius", 24.0) * scale,
            plate_pad_x: num("plate_padding_x", 36.0) * scale,
            plate_pad_y: num("plate_padding_y", 20.0) * scale,
            plate_border_c: color("plate_border_color", "#FFFFFF"),
            plate_border_w: num("plate_border_width", 0.0) * scale,
            accent: flag("accent_enabled", false),
            accent_c: color("accent_color", "#FFE600"),
            accent_h: num("accent_height", 8.0) * scale,
            halo: num("glow_strength", 0.0) * scale,
            anim_type,
            anim_glow,
        }
    }
}

fn important(w: &Value) -> bool {
    w.get("is_important").is_some_and(py_truthy)
}

fn word_text_of(w: &Value) -> String {
    match w.get("text") {
        None | Some(Value::Null) => String::new(),
        Some(v) => py_str(v),
    }
}

/// The ASS file for `captions` drawn with `preset` on a `video_w` x `video_h` frame (AssEngine.generate).
pub async fn generate(paths: &Paths<'_>, captions: &[Value], preset: &Map<String, Value>, video_w: i64, video_h: i64) -> String {
    let (vw, vh) = (video_w as f64, video_h as f64);
    let scale = vw / 1080.0;
    let base = Look::new(preset, scale, vh, false);
    let header = format!(
        "[Script Info]\nTitle: Video-Editor Studio Subtitles\nScriptType: v4.00+\nWrapStyle: 2\nPlayResX: {video_w}\nPlayResY: {video_h}\nScaledBorderAndShadow: yes\n\n[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
Style: Default,{},{:.1},{},&H00000000&,{},{},{},0,0,0,100,100,0,0,1,{:.1},{:.1},5,40,40,40,1\n\
Style: Important,{},{:.1},{},&H00000000&,{},{},{},0,0,0,100,100,0,0,1,{:.1},{:.1},5,40,40,40,1\n\
Style: BoxDrawing,{},{:.1},{},&H00000000&,&H00000000&,&H00000000&,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n\
Style: EmojiStyle,Noto Color Emoji,{:.1},&H00FFFFFF&,&H00000000&,&H00000000&,&H00000000&,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
        base.font_name, base.font_size, base.primary_c, base.outline_c, base.shadow_c, base.font_bold, base.outline_w, base.shadow_s,
        base.imp_font_name, base.imp_font_size, base.imp_c, base.outline_c, base.shadow_c, base.imp_bold, base.outline_w, base.shadow_s,
        base.font_name, base.font_size, base.box_c,
        base.font_size * 0.9,
    );
    let mut events: Vec<String> = Vec::new();
    for cap in captions {
        let words: Vec<Value> = cap.get("words").and_then(Value::as_array).cloned().unwrap_or_default();
        if words.is_empty() {
            continue;
        }
        let own_map = cap.get("look").and_then(Value::as_object).filter(|m| !m.is_empty());
        let merged;
        let own_look;
        let l: &Look = match own_map {
            Some(own) => {
                merged = preset.iter().chain(own.iter()).map(|(k, v)| (k.clone(), v.clone())).collect::<Map<String, Value>>();
                own_look = Look::new(&merged, scale, vh, true);
                &own_look
            }
            None => &base,
        };
        let own = own_map.is_some();
        let (font_size, imp_font_size) = (l.font_size, l.imp_font_size);
        let (imp_font_name, font_name) = (l.imp_font_name.as_str(), l.font_name.as_str());
        let (outline_w, shadow_s) = (l.outline_w, l.shadow_s);
        let mut target_y = l.target_y;
        let cap_start = cap.get("start").and_then(py_float).unwrap_or(0.0);
        let cap_end = cap.get("end").and_then(py_float).unwrap_or(0.0);
        let rtl = is_rtl(&word_text_of(&json!({"text": cap.get("text").cloned().unwrap_or(json!(""))})));

        let texts: Vec<String> = words.iter().map(|w| bidi_word(&transform_word_text(&word_text_of(w), &l.text_transform), rtl)).collect();
        let faces: Vec<(String, i64)> = words.iter().map(|w| if important(w) { (imp_font_name.to_owned(), l.imp_bold) } else { (font_name.to_owned(), l.font_bold) }).collect();
        let items: Vec<(String, String, i64)> = texts.iter().zip(&faces).map(|(t, (f, b))| (t.clone(), f.clone(), *b)).collect();
        measure_words(paths, &items).await;
        let metrics = |fit: f64| -> Vec<(f64, f64)> {
            texts
                .iter()
                .zip(&faces)
                .zip(&words)
                .map(|((t, (f, b)), w)| {
                    let size = if important(w) { imp_font_size } else { font_size } * fit;
                    let wider = if important(w) && imp_font_name != font_name { DISPLAY_FACE_WIDER } else { 1.0 };
                    word_metrics(t, f, *b, size, wider)
                })
                .collect()
        };
        let mut measured = metrics(1.0);
        let mut word_widths: Vec<f64> = measured.iter().map(|m| m.0).collect();
        let mut spacing = if l.box_enabled { l.word_spacing.max(l.box_pad_x + 8.0 * scale) } else { l.word_spacing };
        let gaps = words.len().saturating_sub(1) as f64;
        let mut phrase_w = util::py_sum(word_widths.iter().copied()) + gaps * spacing;
        let max_phrase_w = vw * 0.92;
        let mut fit_scale = 1.0;
        if phrase_w > max_phrase_w {
            fit_scale = (max_phrase_w / phrase_w).max(0.55);
        }
        if fit_scale < 1.0 {
            measured = metrics(fit_scale);
            word_widths = measured.iter().map(|m| m.0).collect();
            spacing *= fit_scale;
            phrase_w = util::py_sum(word_widths.iter().copied()) + gaps * spacing;
        }
        let _ = phrase_w;
        let mut lines: Vec<Vec<usize>> = Vec::new();
        let (mut cur, mut cur_w): (Vec<usize>, f64) = (Vec::new(), 0.0);
        for (i, &ww) in word_widths.iter().enumerate() {
            let mut add = if cur.is_empty() { ww } else { ww + spacing };
            if !cur.is_empty() && (cur.len() >= l.max_words_per_line || cur_w + add > max_phrase_w) {
                lines.push(std::mem::take(&mut cur));
                cur_w = 0.0;
                add = ww;
            }
            cur.push(i);
            cur_w += add;
        }
        if !cur.is_empty() {
            lines.push(cur);
        }
        let ink_off: Vec<f64> = measured.iter().map(|m| m.1).collect();
        let line_gap = font_size * fit_scale * l.line_spacing;
        let n_lines = lines.len() as f64;
        target_y = target_y.min(vh * 0.96 - (n_lines - 1.0) / 2.0 * line_gap - font_size * fit_scale * 0.6);
        let margin_x = vw * 0.05;
        let mut pos: Vec<(f64, f64, f64)> = vec![(0.0, 0.0, target_y); words.len()];
        for (line_no, idx) in lines.iter().enumerate() {
            let line_w = util::py_sum(idx.iter().map(|&i| word_widths[i])) + idx.len().saturating_sub(1) as f64 * spacing;
            let start_x = match l.h_align.as_str() {
                "left" => margin_x,
                "right" => vw - margin_x - line_w,
                _ => (vw - line_w) / 2.0,
            };
            let word_y = target_y + (line_no as f64 - (n_lines - 1.0) / 2.0) * line_gap;
            if rtl {
                let mut right = start_x + line_w;
                for &i in idx {
                    pos[i] = (right - word_widths[i] / 2.0, word_widths[i], word_y);
                    right -= word_widths[i] + spacing;
                }
            } else {
                let mut left = start_x;
                for &i in idx {
                    pos[i] = (left + word_widths[i] / 2.0, word_widths[i], word_y);
                    left += word_widths[i] + spacing;
                }
            }
        }
        if l.plate || l.accent {
            events.extend(decoration(l, cap_start, cap_end, &pos, &words, fit_scale));
        }
        for (active_idx, active_w) in words.iter().enumerate() {
            let w_start = active_w.get("start").and_then(py_float).unwrap_or(0.0);
            let w_end = if active_idx + 1 < words.len() { words[active_idx + 1].get("start").and_then(py_float).unwrap_or(0.0) } else { cap_end };
            let (t0, t1) = (format_ass_time(w_start), format_ass_time(w_end));
            let slice_ms = ((w_end - w_start).max(0.05) * 1000.0) as i64;
            if l.halo > 0.0
                && let Some(glow) = &l.glow_c
            {
                for (wi, w) in words.iter().enumerate() {
                    let (hx, _, hy) = pos[wi];
                    let h_font = if important(w) { format!("\\fn{imp_font_name}\\fs{imp_font_size:.1}") } else { format!("\\fn{font_name}\\fs{font_size:.1}") };
                    events.push(format!(
                        "Dialogue: 0,{t0},{t1},Default,,0,0,0,,{{\\an5\\pos({:.1},{hy:.1}){h_font}\\1c{glow}\\3c{glow}\\bord{:.1}\\blur{:.1}\\shad0}}{}",
                        hx - ink_off[wi],
                        outline_w + l.halo,
                        l.halo * 0.8,
                        texts[wi]
                    ));
                }
            }
            if l.box_enabled {
                let (pos_x, width, word_y) = pos[active_idx];
                let eff_font = if important(active_w) { imp_font_size } else { font_size } * fit_scale;
                let (pad_x, pad_y) = (l.box_pad_x * fit_scale, l.box_pad_y * fit_scale);
                let path = make_box_path(width + pad_x * 2.0, eff_font * 1.35 + pad_y * 2.0, l.box_radius * fit_scale);
                let color = if important(active_w) { &l.box_imp_c } else { &l.box_c };
                events.push(format!("Dialogue: 0,{t0},{t1},BoxDrawing,,0,0,0,,{{\\an5\\pos({pos_x:.1},{word_y:.1})\\1c{color}{}\\bord0\\shad0\\p1}}{path}{{\\p0}}", l.box_alpha_tag));
            }
            for (wi, w) in words.iter().enumerate() {
                let (pos_x, width, word_y) = pos[wi];
                let is_imp = important(w);
                let style = if is_imp { "Important" } else { "Default" };
                let font_tag = if own {
                    let (face, size, bold) = if is_imp { (imp_font_name, imp_font_size, l.imp_bold) } else { (font_name, font_size, l.font_bold) };
                    format!("\\fn{face}\\fs{size:.1}\\b{}", if bold != 0 { 1 } else { 0 })
                } else if is_imp {
                    format!("\\fn{imp_font_name}\\fs{imp_font_size:.1}")
                } else {
                    String::new()
                };
                let word_text = &texts[wi];
                if wi == active_idx {
                    let custom = w.get("custom_color").filter(|v| py_truthy(v)).map(|v| hex_to_ass_bgr(&py_str(v)));
                    let color = custom.unwrap_or_else(|| if l.box_enabled { l.box_txt_c.clone() } else { l.active_c.clone() });
                    let bord = if l.box_enabled { "\\bord0\\shad0".to_owned() } else { format!("\\bord{outline_w:.1}\\3c{}\\shad{shadow_s:.1}", l.outline_c) };
                    let size = if is_imp { imp_font_size } else { font_size } * fit_scale;
                    let anim = active_anim_tags(&l.anim_type, l.pop_scale, l.pop_dur, slice_ms, width, word_y, size, pos_x, rtl, l.anim_glow.as_deref());
                    events.push(format!("Dialogue: 1,{t0},{t1},{style},,0,0,0,,{{\\an5\\pos({:.1},{word_y:.1}){font_tag}\\1c{color}{bord}{anim}}}{word_text}", pos_x - ink_off[wi]));
                    if l.emoji_on
                        && let Some(emoji) = w.get("emoji").filter(|v| py_truthy(v)).map(py_str)
                    {
                        let emoji_y = word_y - (font_size * 0.9 + l.box_pad_y) * fit_scale;
                        let peak = ((l.pop_dur * 500.0) as i64).max(1);
                        let end = ((l.pop_dur * 1000.0) as i64).max(2);
                        events.push(format!(
                            "Dialogue: 2,{t0},{t1},EmojiStyle,,0,0,0,,{{\\an5\\pos({pos_x:.1},{emoji_y:.1})\\fscx80\\fscy80\\t(0,{peak},\\fscx120\\fscy120)\\t({peak},{end},\\fscx100\\fscy100)}}{emoji}"
                        ));
                    }
                } else {
                    let color = if is_imp { &l.imp_c } else { &l.primary_c };
                    events.push(format!(
                        "Dialogue: 1,{t0},{t1},{style},,0,0,0,,{{\\an5\\pos({:.1},{word_y:.1}){font_tag}\\1c{color}\\bord{outline_w:.1}\\3c{}\\shad{shadow_s:.1}}}{word_text}",
                        pos_x - ink_off[wi],
                        l.outline_c
                    ));
                }
            }
        }
    }
    format!("{header}{}\n", events.join("\n"))
}

/// The plate behind the phrase and the bar under it, lasting the whole caption (AssEngine._decoration).
fn decoration(l: &Look, start: f64, end: f64, pos: &[(f64, f64, f64)], words: &[Value], fit: f64) -> Vec<String> {
    let mut left = pos.iter().map(|(x, w, _)| x - w / 2.0).fold(f64::INFINITY, f64::min);
    let mut right = pos.iter().map(|(x, w, _)| x + w / 2.0).fold(f64::NEG_INFINITY, f64::max);
    let biggest = words.iter().map(|w| if important(w) { l.imp_font_size } else { l.font_size }).fold(f64::NEG_INFINITY, f64::max) * fit;
    let top = pos.iter().map(|p| p.2).fold(f64::INFINITY, f64::min) - biggest * 0.675;
    let bottom = pos.iter().map(|p| p.2).fold(f64::NEG_INFINITY, f64::max) + biggest * 0.675;
    let (t0, t1) = (format_ass_time(start), format_ass_time(end));
    let mut out = Vec::new();
    let mut edge = bottom;
    if l.plate {
        let pw = right - left + 2.0 * l.plate_pad_x * fit;
        let ph = bottom - top + 2.0 * l.plate_pad_y * fit;
        let (cx, cy) = ((left + right) / 2.0, (top + bottom) / 2.0);
        let border = if l.plate_border_w > 0.0 { format!("\\bord{:.1}\\3c{}", l.plate_border_w, l.plate_border_c) } else { "\\bord0".into() };
        out.push(format!(
            "Dialogue: 0,{t0},{t1},BoxDrawing,,0,0,0,,{{\\an5\\pos({cx:.1},{cy:.1})\\fad(90,70)\\1c{}{}{border}\\shad0\\p1}}{}{{\\p0}}",
            l.plate_c,
            l.plate_alpha_tag,
            make_box_path(pw, ph, l.plate_radius * fit)
        ));
        edge = cy + ph / 2.0 + l.plate_border_w;
        (left, right) = (cx - pw / 2.0, cx + pw / 2.0);
    }
    if l.accent {
        let bar_h = l.accent_h.max(2.0);
        let bar_w = (right - left) * 0.9;
        let bar_y = edge + bar_h * 2.0;
        out.push(format!(
            "Dialogue: 0,{t0},{t1},BoxDrawing,,0,0,0,,{{\\an5\\pos({:.1},{bar_y:.1})\\fad(90,70)\\1c{}\\bord0\\shad0\\p1}}{}{{\\p0}}",
            (left + right) / 2.0,
            l.accent_c,
            make_box_path(bar_w, bar_h, bar_h / 2.0)
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_pieces_match_python() {
        // Values from ass_engine.py.
        assert_eq!(format_ass_time(0.0), "0:00:00.00");
        assert_eq!(format_ass_time(3661.995), "1:01:01.99", "3661.995 is 3661.99499... as a float");
        assert_eq!(format_ass_time(59.999), "0:01:00.00");
        assert_eq!(format_ass_time(-3.0), "0:00:00.00");
        assert_eq!(hex_to_ass_bgr("#FFE600"), "&H00E6FF&");
        assert_eq!(hex_to_ass_bgr("#abc"), "&HCCBBAA&");
        assert_eq!(hex_to_ass_bgr("nope"), "&HFFFFFF&");
        assert_eq!(make_box_path(100.0, 40.0, 0.0), "m 0 0 l 100.0 0 l 100.0 40.0 l 0 40.0");
        assert_eq!(alpha_tag(0.5), "\\1a&H80&");
        assert_eq!(alpha_tag(1.0), "");
    }
}
