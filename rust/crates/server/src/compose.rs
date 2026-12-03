//! Putting the video tracks together (a port of `backend/compose.py`).
//!
//! The studio's video is a list of clips in timeline seconds. Track 0 is the main track (pieces of videos, pictures and
//! held frames one after another, gaps allowed); tracks 1-4 are stacked above it. Every clip has its own speed (steady or
//! a 16-slice ramp), direction, volume, fades, position/size/turn/opacity (each keyframable), mask, blend mode and filters.
//!
//! `compose_main` renders all of that into one intermediate file whose clock is the timeline; the export
//! (`editor::export_edit`) then applies everything else to that file as if it were a single source video. A project whose
//! main track is one untouched clip and nothing else skips this step (`is_plain`).
//!
//! The command must match Python's for the same clips (rust/scripts/edit_check.py), and the ramp and keyframe arithmetic
//! must match frontend/src/lib/motion.ts, so the order of every operation, Python's rounding and its compensated `sum()`
//! are kept.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::config::Config;
use crate::editor::{SAMPLE_RATE, clamp, clampf};
use crate::effects::{adjust_filters, blend_transition, cut_transition_filters, look_filters};
use crate::media::{self, MediaInfo};
use crate::util::{py_float, py_round_int, py_str, py_sum, py_truthy};

const MIN_LEN: f64 = 0.04;
const MAX_CLIPS: usize = 400;
const MAX_TRACK: i64 = 4;
const CURVE_CHUNKS: usize = 16;
const MIN_RATE: f64 = 0.1;
const MAX_RATE: f64 = 16.0;
/// Perspective tilt axes and their limit, matching `backend/compose.py`.
const TILT_AXES: [&str; 2] = ["tiltX", "tiltY"];
const TILT_LIMIT: f64 = 45.0;
/// Seconds of sound dipped on each side of a cut between two main-track clips.
const SEAM_FADE: f64 = 0.008;
const ANIMATED: [&str; 7] = ["x", "y", "scale", "rotation", "opacity", "tiltX", "tiltY"];

fn blend_mode(m: &str) -> Option<&'static str> {
    Some(match m {
        "multiply" => "multiply",
        "screen" => "screen",
        "overlay" => "overlay",
        "darken" => "darken",
        "lighten" => "lighten",
        "dodge" => "dodge",
        "burn" => "burn",
        "softlight" => "softlight",
        "hardlight" => "hardlight",
        "difference" => "difference",
        "exclusion" => "exclusion",
        "add" => "addition",
        _ => return None,
    })
}

/// The colour that changes nothing under each blend mode.
fn neutral(m: &str) -> &'static str {
    match m {
        "multiply" | "darken" | "burn" => "white",
        "overlay" | "softlight" | "hardlight" => "0x808080",
        _ => "black",
    }
}

type Clip = Map<String, Value>;

fn f(c: &Clip, k: &str, d: f64) -> f64 {
    c.get(k).and_then(py_float).unwrap_or(d)
}

fn kind_of(c: &Clip) -> String {
    c.get("kind").map(py_str).unwrap_or_else(|| "video".into())
}

fn truthy(c: &Clip, k: &str) -> bool {
    c.get(k).is_some_and(py_truthy)
}

fn obj<'a>(c: &'a Clip, k: &str) -> Option<&'a Clip> {
    c.get(k).and_then(Value::as_object)
}

pub fn track_of(c: &Clip) -> i64 {
    let v = c.get("track").filter(|v| py_truthy(v));
    let n = match v {
        None => 0,
        Some(Value::String(s)) => match s.trim().parse::<i64>() {
            Ok(n) => n,
            Err(_) => return 0,
        },
        Some(other) => match py_float(other) {
            Some(x) if x.is_finite() => x.trunc() as i64,
            _ => return 0,
        },
    };
    n.clamp(0, MAX_TRACK)
}

/// The ramp's speed multiplier at progress `at` (0..1): straight lines between points, flat beyond the ends.
pub fn curve_at(points: &[Value], at: f64) -> f64 {
    if points.is_empty() {
        return 1.0;
    }
    let mut p: Vec<(f64, f64)> = points.iter().map(|q| (q.get("at").and_then(py_float).unwrap_or(0.0), q.get("speed").and_then(py_float).unwrap_or(1.0))).collect();
    p.sort_by(|a, b| a.0.total_cmp(&b.0));
    if at <= p[0].0 {
        return p[0].1;
    }
    if at >= p[p.len() - 1].0 {
        return p[p.len() - 1].1;
    }
    let mut i = 0;
    while i + 2 < p.len() && at >= p[i + 1].0 {
        i += 1;
    }
    let (a, b) = (p[i], p[i + 1]);
    let span = b.0 - a.0;
    a.1 + (b.1 - a.1) * if span > 1e-9 { (at - a.0) / span } else { 1.0 }
}

/// One steady-speed slice of a clip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chunk {
    pub lo: f64,
    pub hi: f64,
    pub speed: f64,
    pub length: f64,
    pub offset: f64,
}

fn curve(c: &Clip) -> Vec<Value> {
    c.get("curve").filter(|v| py_truthy(v)).and_then(Value::as_array).cloned().unwrap_or_default()
}

/// The steady-speed slices a clip plays, in playing order.
pub fn chunks_of(c: &Clip) -> Vec<Chunk> {
    let (src_in, src_out) = (f(c, "src_in", 0.0), f(c, "src_out", 0.0));
    let span = (src_out - src_in).max(0.0);
    let kind = kind_of(c);
    let cv = curve(c);
    let speed_v = c.get("speed").cloned().unwrap_or(json!(1.0));
    if kind != "video" || cv.is_empty() {
        let speed = if kind == "video" { clamp(Some(&speed_v), 0.05, 16.0) } else { 1.0 };
        return vec![Chunk { lo: src_in, hi: src_out, speed, length: span / speed, offset: 0.0 }];
    }
    let n = CURVE_CHUNKS as f64;
    let m = span / n;
    let mut out = Vec::new();
    let mut offset = 0.0;
    for k in 0..CURVE_CHUNKS {
        let speed = clampf(clamp(Some(&speed_v), 0.05, 16.0) * curve_at(&cv, (k as f64 + 0.5) / n), MIN_RATE, MAX_RATE);
        let lo = if truthy(c, "reverse") { src_out - (k as f64 + 1.0) * m } else { src_in + k as f64 * m };
        let length = m / speed;
        out.push(Chunk { lo, hi: lo + m, speed, length, offset });
        offset += length;
    }
    out
}

/// Seconds a clip lasts on the timeline.
pub fn clip_length(c: &Clip) -> f64 {
    let span = (f(c, "src_out", 0.0) - f(c, "src_in", 0.0)).max(0.0);
    if kind_of(c) == "video" {
        if !curve(c).is_empty() {
            return py_sum(chunks_of(c).iter().map(|k| k.length));
        }
        return span / clamp(Some(&c.get("speed").cloned().unwrap_or(json!(1.0))), 0.1, 16.0);
    }
    span
}

fn ease_expr(kind: &str, u: &str) -> String {
    match kind {
        "in" => format!("({u})*({u})"),
        "out" => format!("(1-(1-({u}))*(1-({u})))"),
        "inout" => format!("(({u})*({u})*(3-2*({u})))"),
        "hold" => "0".into(),
        _ => format!("({u})"),
    }
}

type Key = (f64, f64, String);

fn key_points(c: &Clip, prop: &str) -> Vec<Key> {
    let raw = obj(c, "keyframes").and_then(|k| k.get(prop)).filter(|v| py_truthy(v)).and_then(Value::as_array).cloned().unwrap_or_default();
    let mut pts: Vec<Key> = raw
        .iter()
        .map(|k| (k.get("t").and_then(py_float).unwrap_or(0.0), k.get("v").and_then(py_float).unwrap_or(0.0), k.get("ease").map(py_str).unwrap_or_else(|| "linear".into())))
        .collect();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    pts
}

/// An ffmpeg expression for a keyframed value in terms of `time_var` (seconds from the clip's start).
fn kf_expr(points: &[Key], base: f64, time_var: &str) -> String {
    if points.is_empty() {
        return format!("{base:.5}");
    }
    if points.len() == 1 {
        return format!("{:.5}", points[0].1);
    }
    let tv = format!("({time_var})");
    let mut expr = format!("{:.5}", points[points.len() - 1].1);
    for i in (0..points.len() - 1).rev() {
        let ((ta, va, ea), (tb, vb, _)) = (&points[i], &points[i + 1]);
        let span = (tb - ta).max(1e-6);
        let u = format!("({tv}-{ta:.5})/{span:.5}");
        let seg = format!("({va:.5}+({:.5})*{})", vb - va, ease_expr(ea, &u));
        expr = format!("if(lt({tv},{tb:.5}),{seg},{expr})");
    }
    format!("if(lt({tv},{:.5}),{:.5},{expr})", points[0].0, points[0].1)
}

fn is_animated(c: &Clip) -> bool {
    ANIMATED.iter().any(|p| obj(c, "keyframes").and_then(|k| k.get(*p)).filter(|v| py_truthy(v)).and_then(Value::as_array).is_some_and(|a| !a.is_empty()))
}

/// The plain, centred, full-frame transform that does nothing else to the picture.
fn is_still(c: &Clip) -> bool {
    let empty = Map::new();
    let t = obj(c, "transform").filter(|t| !t.is_empty()).unwrap_or(&empty);
    (f(t, "scale", 1.0) - 1.0).abs() < 1e-6
        && f(t, "rotation", 0.0).abs() < 1e-6
        && (f(t, "opacity", 1.0) - 1.0).abs() < 1e-6
        && (f(t, "x", 50.0) - 50.0).abs() < 1e-6
        && (f(t, "y", 50.0) - 50.0).abs() < 1e-6
        && TILT_AXES.iter().all(|axis| f(t, axis, 0.0).abs() < 1e-9)
        && !truthy(c, "mask")
        && !is_animated(c)
}

fn non_overlapping(items: Vec<&Clip>) -> Vec<Clip> {
    let mut ordered: Vec<&Clip> = items.into_iter().filter(|c| clip_length(c) >= MIN_LEN).collect();
    ordered.sort_by(|a, b| f(a, "start", 0.0).total_cmp(&f(b, "start", 0.0)));
    let mut cursor = 0.0f64;
    let mut out = Vec::new();
    for c in ordered {
        let start = f(c, "start", 0.0).max(cursor);
        let mut m = c.clone();
        m.insert("start".into(), json!(start));
        cursor = start + clip_length(c);
        out.push(m);
    }
    out
}

/// The main track's clips, sorted and never overlapping.
pub fn normalize(clips: &[Clip]) -> Vec<Clip> {
    let mut out = non_overlapping(clips.iter().filter(|c| track_of(c) == 0).collect());
    out.truncate(MAX_CLIPS);
    out
}

/// Upper-track clips, back to front, each track free of overlaps.
pub fn layers_of(clips: &[Clip]) -> Vec<Clip> {
    let mut out = Vec::new();
    for n in 1..=MAX_TRACK {
        for mut c in non_overlapping(clips.iter().filter(|c| track_of(c) == n).collect()) {
            c.insert("track".into(), json!(n));
            out.push(c);
        }
    }
    out.truncate(MAX_CLIPS);
    out
}

pub fn total_seconds(clips: &[Clip]) -> f64 {
    normalize(clips).iter().chain(layers_of(clips).iter()).map(|c| f(c, "start", 0.0) + clip_length(c)).fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x)))).unwrap_or(0.0)
}

/// One untouched video clip from the start of its file, nothing above: the file itself is the main track.
pub fn is_plain(clips: &[Clip]) -> bool {
    if !layers_of(clips).is_empty() {
        return false;
    }
    let live = normalize(clips);
    if live.len() != 1 {
        return false;
    }
    let c = &live[0];
    let empty = Map::new();
    let t = obj(c, "transform").unwrap_or(&empty);
    let look_ok = match c.get("look") {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s == "none" || s.is_empty(),
        _ => false,
    };
    kind_of(c) == "video"
        && f(c, "start", 0.0) < 0.01
        && f(c, "src_in", 0.0) < 0.01
        && (f(c, "speed", 1.0) - 1.0).abs() < 1e-6
        && !truthy(c, "reverse")
        && (f(c, "volume", 1.0) - 1.0).abs() < 1e-6
        && !truthy(c, "muted")
        && !truthy(c, "fade_in")
        && !truthy(c, "fade_out")
        && !truthy(c, "filters")
        && look_ok
        && !truthy(c, "adjust")
        && !truthy(c, "curve")
        && !truthy(t, "hflip")
        && !truthy(t, "vflip")
        && is_still(c)
}

/// The growing command: input arguments in order and the filter graph connecting them.
struct Graph {
    scratch: PathBuf,
    inputs: Vec<String>,
    count: usize,
    parts: Vec<String>,
    uid: usize,
    temp_files: Vec<PathBuf>,
}

impl Graph {
    fn add_input(&mut self, args: &[String]) -> usize {
        self.inputs.extend(args.iter().cloned());
        self.count += 1;
        self.count - 1
    }
    fn label(&mut self, hint: &str) -> String {
        self.uid += 1;
        format!("{hint}{}", self.uid)
    }
    fn add(&mut self, text: String) {
        self.parts.push(text);
    }
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| (*x).to_owned()).collect()
}

fn silence(g: &mut Graph, seconds: f64, label: &str) {
    g.add(format!("anullsrc=r={SAMPLE_RATE}:cl=stereo,atrim=duration={:.4},asetpts=PTS-STARTPTS[{label}]", seconds.max(0.0)));
}

struct Piece {
    lo: f64,
    hi: f64,
    speed: f64,
    reverse: bool,
}

/// The media pieces of a video clip plus how much of the extra head/tail seconds the file could not supply.
fn pieces(c: &Clip, head: f64, tail: f64, duration: f64) -> (Vec<Piece>, f64, f64) {
    let reverse = truthy(c, "reverse");
    let mut ps: Vec<Piece> = chunks_of(c).iter().map(|k| Piece { lo: k.lo, hi: k.hi, speed: k.speed, reverse }).collect();
    let (mut short_head, mut short_tail) = (head, tail);
    if curve(c).is_empty() && !reverse {
        let (speed, lo, hi) = (ps[0].speed, ps[0].lo, ps[0].hi);
        if head > 0.0 {
            let take = (head * speed).min(lo);
            if take > 0.02 {
                ps.insert(0, Piece { lo: lo - take, hi: lo, speed, reverse: false });
                short_head = head - take / speed;
            }
        }
        if tail > 0.0 {
            let room = if duration > 0.0 { (duration - hi).max(0.0) } else { 0.0 };
            let take = (tail * speed).min(room);
            if take > 0.02 {
                ps.push(Piece { lo: hi, hi: hi + take, speed, reverse: false });
                short_tail = tail - take / speed;
            }
        }
    }
    (ps, short_head.max(0.0), short_tail.max(0.0))
}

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

/// Perspective projection around the clip's centre, matching Python's `_perspective_filters`.
fn perspective_filters(c: &Clip, fps: f64, head: f64) -> Vec<String> {
    let empty = Map::new();
    let t = obj(c, "transform").filter(|t| !t.is_empty()).unwrap_or(&empty);
    let points: Vec<Vec<Key>> = TILT_AXES.iter().map(|axis| key_points(c, axis)).collect();
    let bases: Vec<f64> = TILT_AXES
        .iter()
        .map(|axis| clamp(Some(&t.get(*axis).cloned().unwrap_or(json!(0.0))), -TILT_LIMIT, TILT_LIMIT))
        .collect();
    if points.iter().all(Vec::is_empty) && bases.iter().all(|b| b.abs() < 1e-9) {
        return Vec::new();
    }
    // FFmpeg counts input frames from one. The transition's lead-in precedes clip-local time zero.
    let clock = format!("((in-1)/{fps:.8}-{head:.8})");
    let angles: Vec<String> = points
        .iter()
        .zip(&bases)
        .map(|(keys, base)| {
            let pts: Vec<Key> = keys.iter().map(|(a, b, e)| (*a, clampf(*b, -TILT_LIMIT, TILT_LIMIT), e.clone())).collect();
            format!("({})*PI/180", kf_expr(&pts, *base, &clock))
        })
        .collect();
    let (ax, ay) = (&angles[0], &angles[1]);
    let distance = "(2*max(W-4,H-4))";
    let mut corners: Vec<String> = Vec::new();
    for (n, (sx, sy)) in [(-1, -1), (1, -1), (-1, 1), (1, 1)].iter().enumerate() {
        let x = format!("({sx}*W/2)");
        let y = format!("({sy}*H/2)");
        let depth = format!("(-{x}*sin({ay})+{y}*sin({ax})*cos({ay}))");
        let zoom = format!("({distance}/({distance}-{depth}))");
        corners.push(format!("x{n}='W/2+({x}*cos({ay})+{y}*sin({ax})*sin({ay}))*{zoom}'"));
        corners.push(format!("y{n}='H/2+{y}*cos({ax})*{zoom}'"));
    }
    vec![
        "format=yuva444p".into(),
        "pad=iw+4:ih+4:2:2:color=black@0".into(),
        format!("perspective=sense=destination:eval=frame:{}", corners.join(":")),
        "crop=iw-4:ih-4:2:2".into(),
        "format=rgba".into(),
    ]
}

/// Mask, opacity, size and turn: the label of a picture with transparency.
#[allow(clippy::too_many_arguments)]
fn transform_stage(g: &mut Graph, c: &Clip, src: &str, fw: i64, fh: i64, fps: f64, stream_len: f64, head: f64) -> Result<String, String> {
    let empty = Map::new();
    let t = obj(c, "transform").filter(|t| !t.is_empty()).unwrap_or(&empty);
    let ct = if head != 0.0 { format!("t-{head:.5}") } else { "t".to_owned() };
    let ct_geq = ct.replacen('t', "T", 1);
    let [kx, ky, ks, kr, ko, _tx, _ty] = ANIMATED.map(|p| key_points(c, p));
    let _ = (kx, ky);
    let base_scale = clamp(Some(&t.get("scale").cloned().unwrap_or(json!(1.0))), 0.05, 8.0);
    let base_rot = clamp(Some(&t.get("rotation").cloned().unwrap_or(json!(0.0))), -360.0, 360.0);
    let base_op = clamp(Some(&t.get("opacity").cloned().unwrap_or(json!(1.0))), 0.0, 1.0);
    let mut cur = src.to_owned();
    g.add(format!("[{cur}]format=rgba[{cur}r]"));
    cur = format!("{cur}r");
    let mut alpha_parts: Vec<String> = Vec::new();
    if let Some(mask) = c.get("mask").filter(|v| py_truthy(v)) {
        let path = g.scratch.join(format!("mask_{}_{}.png", g.uid, g.temp_files.len()));
        let spec = crate::masks::clean(mask.as_object());
        let png = crate::masks::png(&spec, fw, fh).map_err(|e| e.to_string())?;
        std::fs::write(&path, png).map_err(|e| e.to_string())?;
        g.temp_files.push(path.clone());
        let mi = g.add_input(&[s(&["-loop", "1", "-framerate"]), vec![format!("{fps:.3}"), "-t".into(), format!("{stream_len:.4}"), "-i".into(), path.to_string_lossy().into_owned()]].concat());
        let ml = g.label("mk");
        g.add(format!("[{mi}:v]alphaextract,format=gray,fps={fps:.3},trim=duration={stream_len:.4},setpts=PTS-STARTPTS[{ml}]"));
        alpha_parts.push(ml);
    }
    if !ko.is_empty() {
        let pts: Vec<Key> = ko.iter().map(|(a, b, e)| (*a, clampf(*b, 0.0, 1.0), e.clone())).collect();
        let expr = kf_expr(&pts, base_op, &ct_geq);
        let ol = g.label("op");
        g.add(format!("color=c=white:s=16x16:r={fps:.3}:d={stream_len:.4},format=gray,geq=lum='255*clip({expr},0,1)',scale={fw}:{fh}:flags=neighbor,format=gray[{ol}]"));
        alpha_parts.push(ol);
    }
    if !alpha_parts.is_empty() {
        let mut mixed = alpha_parts[0].clone();
        for extra in &alpha_parts[1..] {
            let out = g.label("am");
            g.add(format!("[{mixed}][{extra}]blend=all_mode=multiply[{out}]"));
            mixed = out;
        }
        let merged = g.label("pm");
        g.add(format!("[{cur}][{mixed}]alphamerge[{merged}]"));
        cur = merged;
        g.add(format!("[{cur}]format=rgba[{cur}f]"));
        cur = format!("{cur}f");
    }
    let mut chain: Vec<String> = perspective_filters(c, fps, head);
    if !ks.is_empty() {
        let pts: Vec<Key> = ks.iter().map(|(a, b, e)| (*a, clampf(*b, 0.05, 8.0), e.clone())).collect();
        let se = kf_expr(&pts, base_scale, &ct);
        chain.push(format!("scale=w='trunc(iw*({se})/2)*2+2':h='trunc(ih*({se})/2)*2+2':eval=frame"));
    } else if (base_scale - 1.0).abs() > 1e-6 {
        chain.push(format!("scale=trunc(iw*{base_scale:.4}/2)*2:trunc(ih*{base_scale:.4}/2)*2"));
    }
    if !kr.is_empty() {
        let re = kf_expr(&kr, base_rot, &ct);
        chain.push(format!("rotate=a='({re})*PI/180':ow='ceil(hypot(iw,ih)/2)*2':oh='ceil(hypot(iw,ih)/2)*2':c=none"));
    } else if base_rot.abs() > 1e-6 {
        let a = format!("{base_rot:.3}*PI/180");
        chain.push(format!("rotate={a}:c=none:ow=rotw({a}):oh=roth({a})"));
    }
    if ko.is_empty() && base_op < 0.999 {
        chain.push(format!("colorchannelmixer=aa={base_op:.3}"));
    }
    if !chain.is_empty() {
        let out = g.label("tf");
        g.add(format!("[{cur}]{},format=rgba[{out}]", chain.join(",")));
        cur = out;
    }
    Ok(cur)
}

/// Overlay x / y expressions placing the picture's centre (% of the frame, keyframed or fixed).
fn position(c: &Clip, width: i64, height: i64, time_var: &str) -> (String, String) {
    let empty = Map::new();
    let t = obj(c, "transform").filter(|t| !t.is_empty()).unwrap_or(&empty);
    let pts = |p: &str| key_points(c, p).into_iter().map(|(a, b, e)| (a, clampf(b, -100.0, 200.0), e)).collect::<Vec<_>>();
    let x = kf_expr(&pts("x"), clamp(Some(&t.get("x").cloned().unwrap_or(json!(50.0))), -100.0, 200.0), time_var);
    let y = kf_expr(&pts("y"), clamp(Some(&t.get("y").cloned().unwrap_or(json!(50.0))), -100.0, 200.0), time_var);
    (format!("{width}*({x})/100-w/2"), format!("{height}*({y})/100-h/2"))
}

/// One clip's picture and sound: (video label, sound label, stream length).
#[allow(clippy::too_many_arguments)]
async fn clip_stream(
    cfg: &Config,
    g: &mut Graph,
    c: &Clip,
    n: usize,
    width: i64,
    height: i64,
    fps: f64,
    head: f64,
    tail: f64,
    role: &str,
    probes: &mut HashMap<String, MediaInfo>,
    seam: (bool, bool),
) -> Result<(String, Option<String>, f64), String> {
    let kind = kind_of(c);
    let length = clip_length(c);
    let stream_len = head + length + tail;
    let path = c.get("path").map(py_str).unwrap_or_default();
    if !probes.contains_key(&path) {
        let info = media::probe(cfg, Path::new(&path)).await?;
        probes.insert(path.clone(), info);
    }
    let info = probes[&path].clone();
    let src_in = f(c, "src_in", 0.0);
    let tag = format!("c{n}_{role}");
    let mut vparts: Vec<String> = Vec::new();
    let mut aparts: Vec<String> = Vec::new();
    let volume_v = c.get("volume").cloned().unwrap_or(json!(1.0));
    let sound = kind == "video" && info.has_audio && !truthy(c, "muted") && clamp(Some(&volume_v), 0.0, 4.0) > 0.001;
    let mut vlabel: String;
    if kind == "image" {
        let i = g.add_input(&[s(&["-loop", "1", "-framerate"]), vec![format!("{fps:.3}"), "-t".into(), format!("{stream_len:.4}"), "-i".into(), path.clone()]].concat());
        g.add(format!("[{i}:v]setpts=PTS-STARTPTS,fps={fps:.3}[{tag}v0]"));
        vlabel = format!("{tag}v0");
    } else if kind == "freeze" {
        let i = g.add_input(&[vec!["-ss".to_owned(), format!("{src_in:.4}")], s(&["-t", "0.5", "-i"]), vec![path.clone()]].concat());
        g.add(format!("[{i}:v]trim=end_frame=1,setpts=PTS-STARTPTS,fps={fps:.3},tpad=stop_mode=clone:stop_duration={stream_len:.4}[{tag}v0]"));
        vlabel = format!("{tag}v0");
    } else {
        let (ps, short_head, short_tail) = pieces(c, head, tail, info.duration);
        for (k, p) in ps.iter().enumerate() {
            // A piece that starts before the file's first picture frame is read from the top, not seeked (see `Opening`).
            let open = media::Opening::new(p.lo, info.lead);
            let seek: Vec<String> = open.seek.into_iter().flat_map(|s| ["-ss".to_owned(), format!("{s:.4}")]).collect();
            let i = g.add_input(&[seek, vec!["-t".into(), format!("{:.4}", open.read(p.hi - p.lo)), "-i".into(), path.clone()]].concat());
            let mut v: Vec<String> = open.video_head().into_iter().collect();
            if p.reverse {
                v.push("reverse".into());
            }
            v.push("setpts=PTS-STARTPTS".into());
            if (p.speed - 1.0).abs() > 1e-6 {
                v.push(format!("setpts=PTS/{:.6}", p.speed));
            }
            v.push(format!("fps={fps:.3}"));
            g.add(format!("[{i}:v]{}[{tag}p{k}]", v.join(",")));
            vparts.push(format!("[{tag}p{k}]"));
            if sound {
                let mut a: Vec<String> = open.audio_head().into_iter().collect();
                if p.reverse {
                    a.push("areverse".into());
                }
                a.push("asetpts=PTS-STARTPTS".into());
                a.extend(atempo_chain(p.speed));
                a.push(format!("aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo"));
                g.add(format!("[{i}:a]{}[{tag}q{k}]", a.join(",")));
                aparts.push(format!("[{tag}q{k}]"));
            }
        }
        if vparts.len() > 1 {
            g.add(format!("{}concat=n={}:v=1:a=0[{tag}v0]", vparts.concat(), vparts.len()));
            vlabel = format!("{tag}v0");
        } else {
            vlabel = vparts[0].trim_matches(|ch| ch == '[' || ch == ']').to_owned();
        }
        let mut pad = Vec::new();
        if short_head > 0.01 {
            pad.push(format!("start_mode=clone:start_duration={short_head:.4}"));
        }
        if short_tail > 0.01 {
            pad.push(format!("stop_mode=clone:stop_duration={short_tail:.4}"));
        }
        if !pad.is_empty() {
            g.add(format!("[{vlabel}]tpad={}[{tag}v1]", pad.join(":")));
            vlabel = format!("{tag}v1");
        }
        if sound {
            let mut seq = Vec::new();
            if short_head > 0.01 {
                silence(g, short_head, &format!("{tag}sh"));
                seq.push(format!("[{tag}sh]"));
            }
            seq.extend(aparts.clone());
            if short_tail > 0.01 {
                silence(g, short_tail, &format!("{tag}st"));
                seq.push(format!("[{tag}st]"));
            }
            if seq.len() > 1 {
                g.add(format!("{}concat=n={}:v=0:a=1[{tag}a0]", seq.concat(), seq.len()));
                aparts = vec![format!("[{tag}a0]")];
            } else {
                aparts = seq;
            }
        }
    }
    let (iw, ih) = (if info.width != 0 { info.width } else { width }, if info.height != 0 { info.height } else { height });
    let (fw, fh) = crate::masks::fitted_size(iw, ih, width, height);
    let mut chain: Vec<String> = Vec::new();
    let empty = Map::new();
    let tr = obj(c, "transform").filter(|t| !t.is_empty()).unwrap_or(&empty);
    if truthy(tr, "hflip") {
        chain.push("hflip".into());
    }
    if truthy(tr, "vflip") {
        chain.push("vflip".into());
    }
    chain.extend(crate::editor::basic_look_filters(c.get("filters").filter(|v| py_truthy(v)).and_then(Value::as_object)));
    chain.extend(look_filters(c.get("look"), clamp(Some(&c.get("look_strength").cloned().unwrap_or(json!(1.0))), 0.0, 1.0)));
    chain.extend(adjust_filters(c.get("adjust").and_then(Value::as_object)));
    chain.push(format!("scale={fw}:{fh}:flags=bicubic"));
    chain.push("setsar=1".into());
    let fade_in = clamp(Some(&c.get("fade_in").cloned().unwrap_or(json!(0))), 0.0, length);
    let fade_out = clamp(Some(&c.get("fade_out").cloned().unwrap_or(json!(0))), 0.0, length);
    let flat = role == "main" && is_still(c);
    let out_label: String;
    if flat {
        chain.push(format!("pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black"));
        if fade_in > 0.01 {
            chain.push(format!("fade=t=in:st={head:.3}:d={fade_in:.3}"));
        }
        if fade_out > 0.01 {
            chain.push(format!("fade=t=out:st={:.3}:d={fade_out:.3}", (head + length - fade_out).max(0.0)));
        }
        chain.extend([format!("trim=duration={stream_len:.4}"), "setpts=PTS-STARTPTS".into(), "format=yuv420p".into(), "settb=AVTB".into()]);
        g.add(format!("[{vlabel}]{}[{tag}v]", chain.join(",")));
        out_label = format!("{tag}v");
    } else {
        g.add(format!("[{vlabel}]{}[{tag}f]", chain.join(",")));
        let picture = transform_stage(g, c, &format!("{tag}f"), fw, fh, fps, stream_len, head)?;
        let mut fades: Vec<String> = Vec::new();
        if fade_in > 0.01 {
            fades.push(format!("fade=t=in:st={head:.3}:d={fade_in:.3}:alpha=1"));
        }
        if fade_out > 0.01 {
            fades.push(format!("fade=t=out:st={:.3}:d={fade_out:.3}:alpha=1", (head + length - fade_out).max(0.0)));
        }
        fades.extend([format!("trim=duration={stream_len:.4}"), "setpts=PTS-STARTPTS".into(), "settb=AVTB".into()]);
        g.add(format!("[{picture}]{}[{tag}t]", fades.join(",")));
        if role == "main" {
            let ct = if head != 0.0 { format!("t-{head:.5}") } else { "t".to_owned() };
            let (px, py) = position(c, width, height, &ct);
            g.add(format!("color=c=black:s={width}x{height}:r={fps:.3}:d={stream_len:.4},format=yuv420p,setsar=1[{tag}bg]"));
            g.add(format!("[{tag}bg][{tag}t]overlay=x='{px}':y='{py}':shortest=1:format=auto,format=yuv420p,setsar=1,settb=AVTB[{tag}v]"));
            out_label = format!("{tag}v");
        } else {
            out_label = format!("{tag}t");
        }
    }
    let mut alabel = None;
    if sound {
        let mut a = Vec::new();
        let volume = clamp(Some(&volume_v), 0.0, 4.0);
        if (volume - 1.0).abs() > 1e-3 {
            a.push(format!("volume={volume:.3}"));
        }
        if fade_in > 0.01 {
            a.push(format!("afade=t=in:st={head:.3}:d={fade_in:.3}"));
        } else if seam.0 && length > 0.1 {
            a.push(format!("afade=t=in:st={head:.3}:d={SEAM_FADE:.3}"));
        }
        if fade_out > 0.01 {
            a.push(format!("afade=t=out:st={:.3}:d={fade_out:.3}", (head + length - fade_out).max(0.0)));
        } else if seam.1 && length > 0.1 {
            a.push(format!("afade=t=out:st={:.3}:d={SEAM_FADE:.3}", (head + length - SEAM_FADE).max(0.0)));
        }
        a.extend([
            format!("aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo"),
            format!("apad=whole_dur={stream_len:.4}"),
            format!("atrim=duration={stream_len:.4}"),
            "asetpts=PTS-STARTPTS".into(),
        ]);
        g.add(format!("{}{}[{tag}a]", aparts[0], a.join(",")));
        alabel = Some(format!("{tag}a"));
    } else if role == "main" {
        silence(g, stream_len, &format!("{tag}a"));
        alabel = Some(format!("{tag}a"));
    }
    Ok((out_label, alabel, stream_len))
}

/// For each main clip: the blending transition into it (xfade name, seconds) when it has one and touches the clip before.
fn blend_plan(clips: &[Clip]) -> Vec<Option<(String, f64)>> {
    let mut plan = Vec::new();
    for (n, c) in clips.iter().enumerate() {
        let empty = Map::new();
        let tr = obj(c, "transition").filter(|t| !t.is_empty()).unwrap_or(&empty);
        let kind = tr.get("type").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "none".into());
        let Some(xfade) = blend_transition(&kind).filter(|_| n > 0) else {
            plan.push(None);
            continue;
        };
        let prev = &clips[n - 1];
        if (f(c, "start", 0.0) - (f(prev, "start", 0.0) + clip_length(prev))).abs() > 0.02 {
            plan.push(None);
            continue;
        }
        let d = tr.get("duration").filter(|v| py_truthy(v)).and_then(py_float).unwrap_or(0.5).min(0.9 * clip_length(prev)).min(0.9 * clip_length(c));
        plan.push((d >= 0.08).then(|| (xfade.to_owned(), d)));
    }
    plan
}

/// The command that renders the video tracks, its length, and the scratch files to delete afterwards.
pub async fn build_command(cfg: &Config, clips: &[Clip], out_path: &Path, width: i64, height: i64, fps: f64) -> Result<(Vec<String>, f64, Vec<PathBuf>), String> {
    build_command_with(cfg, clips, out_path, width, height, fps, false).await
}

/// `build_command` with the encoder forced to the processor (`software`), for a retry after the card refuses.
pub async fn build_command_with(cfg: &Config, clips: &[Clip], out_path: &Path, width: i64, height: i64, fps: f64, software: bool) -> Result<(Vec<String>, f64, Vec<PathBuf>), String> {
    let main = normalize(clips);
    let upper = layers_of(clips);
    let total = total_seconds(clips);
    let nvenc = !software && crate::encoders::usable(&cfg.root).await.contains("h264_nvenc");
    let mut g = Graph { scratch: out_path.parent().map(Path::to_path_buf).unwrap_or_default(), inputs: Vec::new(), count: 0, parts: Vec::new(), uid: 0, temp_files: Vec::new() };
    let mut probes: HashMap<String, MediaInfo> = HashMap::new();
    let plan = blend_plan(&main);
    let mut segments: Vec<(String, String, f64)> = Vec::new();
    let mut current: Option<(String, String, f64)> = None;
    let mut cursor = 0.0f64;
    let mut junctions: Vec<(f64, String)> = Vec::new();
    fn gap(g: &mut Graph, segments: &mut Vec<(String, String, f64)>, seconds: f64, hint: &str, width: i64, height: i64, fps: f64) {
        let (v, a) = (g.label(&format!("{hint}v")), g.label(&format!("{hint}a")));
        g.add(format!("color=c=black:s={width}x{height}:r={fps:.3}:d={seconds:.4},format=yuv420p,setsar=1,settb=AVTB[{v}]"));
        silence(g, seconds, &a);
        segments.push((v, a, seconds));
    }
    for (n, c) in main.iter().enumerate() {
        let start = f(c, "start", 0.0);
        if start - cursor > 0.02 {
            if let Some(cur) = current.take() {
                segments.push(cur);
            }
            gap(&mut g, &mut segments, start - cursor, "g", width, height, fps);
            cursor = start;
        }
        let head = plan[n].as_ref().map_or(0.0, |p| p.1 / 2.0);
        let tail = plan.get(n + 1).and_then(Option::as_ref).map_or(0.0, |p| p.1 / 2.0);
        let touches_prev = n > 0 && plan[n].is_none() && (start - (f(&main[n - 1], "start", 0.0) + clip_length(&main[n - 1]))).abs() <= 0.02;
        let touches_next = n + 1 < main.len() && plan[n + 1].is_none() && (f(&main[n + 1], "start", 0.0) - (start + clip_length(c))).abs() <= 0.02;
        let (v, a, stream_len) = clip_stream(cfg, &mut g, c, n, width, height, fps, head, tail, "main", &mut probes, (touches_prev, touches_next)).await?;
        let a = a.expect("a main clip always has sound (silence when it has none)");
        match (&plan[n], current.take()) {
            (Some((name, d)), Some((cv, ca, clen))) => {
                let (xv, xa) = (g.label("xv"), g.label("xa"));
                // A speed-segment concat, overlay, or earlier transition can drop frame-rate metadata.
                // Give xfade two constant-rate inputs with the same time base at every join.
                let (left, right) = (g.label("xf_left"), g.label("xf_right"));
                g.add(format!("[{cv}]fps={fps:.3},settb=AVTB[{left}]"));
                g.add(format!("[{v}]fps={fps:.3},settb=AVTB[{right}]"));
                g.add(format!("[{left}][{right}]xfade=transition={name}:duration={d:.4}:offset={:.4},format=yuv420p,setsar=1,settb=AVTB[{xv}]", (clen - d).max(0.0)));
                g.add(format!("[{ca}][{a}]acrossfade=d={d:.4}:c1=tri:c2=tri[{xa}]"));
                current = Some((xv, xa, clen + stream_len - d));
            }
            (_, prev) => {
                if let Some(p) = prev {
                    segments.push(p);
                }
                current = Some((v, a, stream_len));
                let empty = Map::new();
                let tr = obj(c, "transition").filter(|t| !t.is_empty()).unwrap_or(&empty);
                let kind = tr.get("type").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "none".into());
                let raw_kind = tr.get("type").map(py_str).unwrap_or_else(|| "None".into());
                if n > 0 && kind != "none" && !kind.is_empty() && blend_transition(&raw_kind).is_none() && (start - cursor).abs() < 0.02 && cursor > 0.0 {
                    junctions.push((cursor, raw_kind));
                }
            }
        }
        cursor = start + clip_length(c);
    }
    if let Some(cur) = current.take() {
        segments.push(cur);
    }
    if total - cursor > 0.02 {
        gap(&mut g, &mut segments, total - cursor, "e", width, height, fps);
    }
    let joined: String = segments.iter().map(|(v, a, _)| format!("[{v}][{a}]")).collect();
    if segments.len() == 1 {
        g.add(format!("[{}]null[vcat];[{}]anull[acat]", segments[0].0, segments[0].1));
    } else {
        g.add(format!("{joined}concat=n={}:v=1:a=1[vcat][acat]", segments.len()));
    }
    let mut current_v = "vcat".to_owned();
    let mut kinds: Vec<String> = Vec::new();
    for (_, k) in &junctions {
        if !kinds.contains(k) {
            kinds.push(k.clone());
        }
    }
    for kind in kinds {
        let points: Vec<f64> = junctions.iter().filter(|(_, k)| *k == kind).map(|(t, _)| *t).collect();
        let fx = cut_transition_filters(&kind, &points, width, height);
        if !fx.is_empty() {
            let nxt = format!("vt{kind}");
            g.add(format!("[{current_v}]{}[{nxt}]", fx.join(",")));
            current_v = nxt;
        }
    }
    let mut mix: Vec<String> = Vec::new();
    for (k, c) in upper.iter().enumerate() {
        let start = f(c, "start", 0.0);
        let length = clip_length(c);
        let (v, a, stream_len) = clip_stream(cfg, &mut g, c, 100 + k, width, height, fps, 0.0, 0.0, "layer", &mut probes, (false, false)).await?;
        let shifted = g.label("ls");
        g.add(format!("[{v}]setpts=PTS+{start:.4}/TB[{shifted}]"));
        let (px, py) = position(c, width, height, &format!("t-{start:.5}"));
        let window = format!("between(t,{start:.4},{:.4})", start + length);
        let mode = c.get("blend").filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "normal".into());
        let out = g.label("lv");
        if let Some(bm) = blend_mode(&mode) {
            let canvas = g.label("lc");
            g.add(format!("color=c={}:s={width}x{height}:r={fps:.3}:d={stream_len:.4},format=rgba,settb=AVTB,setpts=PTS+{start:.4}/TB[{canvas}]", neutral(&mode)));
            let full = g.label("lf");
            g.add(format!("[{canvas}][{shifted}]overlay=x='{px}':y='{py}':eof_action=pass:format=auto,format=gbrp[{full}]"));
            let base = g.label("lb");
            g.add(format!("[{current_v}]format=gbrp[{base}]"));
            g.add(format!("[{base}][{full}]blend=all_mode={bm}:enable='{window}':eof_action=pass,format=yuv420p,setsar=1[{out}]"));
        } else {
            g.add(format!("[{current_v}][{shifted}]overlay=x='{px}':y='{py}':enable='{window}':eof_action=pass:format=auto,format=yuv420p,setsar=1[{out}]"));
        }
        current_v = out;
        if let Some(a) = a {
            let mixed = g.label("la");
            g.add(format!("[{a}]adelay={}:all=1[{mixed}]", py_round_int(start * 1000.0)));
            mix.push(mixed);
        }
    }
    let mut final_a = "acat".to_owned();
    if !mix.is_empty() {
        g.add(format!("[acat]{}amix=inputs={}:duration=longest:normalize=0:dropout_transition=0[amix]", mix.iter().map(|m| format!("[{m}]")).collect::<String>(), mix.len() + 1));
        final_a = "amix".into();
    }
    let mut cmd: Vec<String> = s(&["ffmpeg", "-y"]);
    cmd.extend(g.inputs.clone());
    cmd.extend(["-filter_complex".to_owned(), g.parts.join(";"), "-map".to_owned(), format!("[{current_v}]"), "-map".to_owned(), format!("[{final_a}]")]);
    if nvenc {
        cmd.extend(s(&["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "14", "-b:v", "0", "-pix_fmt", "yuv420p"]));
    } else {
        cmd.extend(s(&["-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p"]));
    }
    cmd.extend(["-c:a".to_owned(), "pcm_s16le".to_owned(), "-t".to_owned(), format!("{:.3}", total + 0.02), out_path.to_string_lossy().into_owned()]);
    Ok((cmd, total, g.temp_files))
}

fn even(v: f64) -> i64 {
    ((v as i64) & !1).max(2)
}

/// Width, height and frame rate of the video: those of the first non-picture clip of the main track.
pub async fn canvas_for(cfg: &Config, clips: &[Clip]) -> Result<(i64, i64, f64), String> {
    let mut main = normalize(clips);
    if main.is_empty() {
        main = layers_of(clips);
    }
    for c in &main {
        if kind_of(c) != "image" {
            let info = media::probe(cfg, Path::new(&c.get("path").map(py_str).unwrap_or_default())).await?;
            let fps = if info.fps != 0.0 { info.fps } else { 30.0 };
            return Ok((even(info.width as f64), even(info.height as f64), fps.clamp(24.0, 60.0)));
        }
    }
    if let Some(c) = main.first() {
        let info = media::probe(cfg, Path::new(&c.get("path").map(py_str).unwrap_or_default())).await?;
        return Ok((even(if info.width != 0 { info.width } else { 1080 } as f64), even(if info.height != 0 { info.height } else { 1920 } as f64), 30.0));
    }
    Ok((1080, 1920, 30.0))
}

/// Renders the video tracks to `out_path` (an .mkv); returns its length in seconds.
pub async fn compose_main(cfg: &Config, clips: &[Clip], out_path: &Path, mut progress: impl FnMut(Value)) -> Result<f64, String> {
    if normalize(clips).is_empty() {
        return Err("The main track is empty: add a video first.".into());
    }
    for c in clips {
        let p = c.get("path").map(py_str).unwrap_or_default();
        if !Path::new(&p).is_file() {
            return Err(format!("A clip's file is missing: {}", c.get("name").filter(|v| py_truthy(v)).map(py_str).unwrap_or(p)));
        }
    }
    let (width, height, fps) = canvas_for(cfg, clips).await?;
    if let Some(dir) = out_path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let (mut cmd, total, mut scratch) = build_command_with(cfg, clips, out_path, width, height, fps, false).await?;
    let mut ran = crate::editor::run_ffmpeg(cfg, &cmd, |t, _, _| {
        let pct = crate::util::py_round(t / total.max(0.1) * 100.0, 1).min(99.0);
        progress(json!({"stage": "composing", "percent": pct, "message": "putting the clips together"}));
    })
    .await;
    let retry = matches!(&ran, Err(tail) if crate::encoders::gpu_failed(tail));
    if retry {
        for p in scratch.drain(..) {
            let _ = std::fs::remove_file(p);
        }
        let _ = std::fs::remove_file(out_path);
        progress(json!({"stage": "composing", "percent": 0.0, "message": "graphics card busy; composing on the processor"}));
        let (c, _total, s) = build_command_with(cfg, clips, out_path, width, height, fps, true).await?;
        cmd = c;
        scratch = s;
        ran = crate::editor::run_ffmpeg(cfg, &cmd, |t, _, _| {
            let pct = crate::util::py_round(t / total.max(0.1) * 100.0, 1).min(99.0);
            progress(json!({"stage": "composing", "percent": pct, "message": "putting the clips together"}));
        })
        .await;
    }
    for p in scratch {
        let _ = std::fs::remove_file(p);
    }
    ran.map_err(|tail| format!("Putting the clips together failed:\n{tail}"))?;
    if std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0) < 512 {
        return Err("Putting the clips together produced an empty file".into());
    }
    Ok(total)
}
