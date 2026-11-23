//! Looks, video effects, zoom moments, cut transitions and audio FX as ffmpeg filter strings (a port of
//! `backend/effects.py`). Nothing here runs ffmpeg; the export stitches the returned pieces into one filtergraph.
//!
//! Rule every builder keeps (as in Python): the filters never change the frame size or the stream length (except the two
//! music presets that change tempo on purpose), so they can be dropped anywhere in a chain.
//!
//! The tables (names, groups, filter lists, preview CSS) are `data/effects.json`, exported from effects.py so they are the
//! same to the letter; the functions follow effects.py number for number (Python's rounding and formatting).

use std::sync::OnceLock;

use axum::Json;
use serde_json::{Map, Value, json};

use crate::util::{py_float, py_round_int, py_str, py_sum, py_truthy};

const DATA: &str = include_str!("../data/effects.json");

struct Tables {
    looks: Vec<(String, Value)>,
    default_adjust: Vec<(String, f64)>,
    video_effects: Vec<(String, Value)>,
    cut_transitions: Vec<(String, String)>,
    blend_transitions: Vec<(String, (String, String))>,
    audio_presets: Vec<(String, Value)>,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let v: Value = serde_json::from_str(DATA).expect("effects.json is valid");
        let pairs = |k: &str| -> Vec<(String, Value)> {
            v[k].as_array().into_iter().flatten().filter_map(|p| Some((p.get(0)?.as_str()?.to_owned(), p.get(1)?.clone()))).collect()
        };
        Tables {
            looks: pairs("looks"),
            default_adjust: pairs("default_adjust").into_iter().map(|(k, x)| (k, x.as_f64().unwrap_or(0.0))).collect(),
            video_effects: pairs("video_effects"),
            cut_transitions: pairs("cut_transitions").into_iter().map(|(k, x)| (k, x.as_str().unwrap_or("").to_owned())).collect(),
            blend_transitions: pairs("blend_transitions")
                .into_iter()
                .map(|(k, x)| (k, (x[0].as_str().unwrap_or("").to_owned(), x[1].as_str().unwrap_or("").to_owned())))
                .collect(),
            audio_presets: pairs("audio_presets"),
        }
    })
}

/// The ffmpeg xfade name of a blending transition id ("dissolve" -> "fade"), None when it is not one.
pub fn blend_transition(id: &str) -> Option<&'static str> {
    tables().blend_transitions.iter().find(|(k, _)| k == id).map(|(_, (_, x))| x.as_str())
}

/// effects._num: a number clamped to [lo, hi]; unreadable or NaN -> 0 when 0 is allowed, else `lo`.
pub fn num(value: Option<&Value>, lo: f64, hi: f64) -> f64 {
    let fallback = if lo <= 0.0 && 0.0 <= hi { 0.0 } else { lo };
    match value.and_then(py_float) {
        Some(v) if v.is_nan() => fallback,
        Some(v) => v.min(hi).max(lo),
        None => fallback,
    }
}

/// `look_filters`: the grade's filters; strength < 1 blends it with the original in one labelled stage.
pub fn look_filters(look_id: Option<&Value>, strength: f64) -> Vec<String> {
    let id = look_id.filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "none".into());
    let Some((_, look)) = tables().looks.iter().find(|(k, _)| *k == id) else { return Vec::new() };
    let filters: Vec<String> = look["filters"].as_array().into_iter().flatten().map(py_str).collect();
    if filters.is_empty() {
        return Vec::new();
    }
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.01 {
        return Vec::new();
    }
    let chain = filters.join(",");
    if strength >= 0.99 || chain.contains('[') {
        return filters;
    }
    vec![format!("split[lk0][lk1];[lk1]{chain}[lk2];[lk0][lk2]blend=all_mode=normal:all_opacity={strength:.3}")]
}

/// `adjust_filters`: temperature, tint, hue, vibrance, gamma, highlights/shadows/fade and sharpen.
pub fn adjust_filters(adjust: Option<&Map<String, Value>>) -> Vec<String> {
    let mut a: Map<String, Value> = tables().default_adjust.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
    if let Some(given) = adjust {
        for (k, v) in given {
            a.insert(k.clone(), v.clone());
        }
    }
    let mut out = Vec::new();
    let temp = num(a.get("temperature"), -1.0, 1.0);
    if temp.abs() > 0.01 {
        let kelvin = if temp > 0.0 { 6500.0 - temp * 3000.0 } else { 6500.0 - temp * 4500.0 };
        out.push(format!("colortemperature=temperature={kelvin:.0}"));
    }
    let tint = num(a.get("tint"), -1.0, 1.0);
    if tint.abs() > 0.01 {
        let g = -0.25 * tint;
        out.push(format!("colorbalance=gs={g:.3}:gm={g:.3}:gh={g:.3}"));
    }
    let hue = num(a.get("hue"), -180.0, 180.0);
    if hue.abs() > 0.5 {
        out.push(format!("hue=h={hue:.1}"));
    }
    let vib = num(a.get("vibrance"), -1.0, 1.0);
    if vib.abs() > 0.01 {
        out.push(format!("vibrance=intensity={vib:.3}"));
    }
    let gamma = num(a.get("gamma"), 0.4, 2.5);
    if (gamma - 1.0).abs() > 0.01 {
        out.push(format!("eq=gamma={gamma:.3}"));
    }
    let (hi, sh, fade) = (num(a.get("highlights"), -1.0, 1.0), num(a.get("shadows"), -1.0, 1.0), num(a.get("fade"), 0.0, 1.0));
    if hi.abs() > 0.01 || sh.abs() > 0.01 || fade > 0.01 {
        let black = 0.18 * fade;
        let low = (0.25 + 0.12 * sh).clamp(0.02, 0.95);
        let high = (0.75 + 0.12 * hi).clamp(0.3, 0.98);
        out.push(format!("curves=all='0/{black:.3} 0.25/{low:.3} 0.75/{high:.3} 1/1'"));
    }
    let sharp = num(a.get("sharpen"), 0.0, 1.0);
    if sharp > 0.01 {
        out.push(format!("unsharp=5:5:{:.2}:5:5:0", 0.4 + sharp * 1.6));
    }
    out
}

/// `video_effect_filters`: the enabled effects (amount 0..1 each) at frame size w x h for a clip of `duration` seconds.
pub fn video_effect_filters(effects: Option<&Map<String, Value>>, width: i64, height: i64, duration: f64) -> Vec<String> {
    let mut out = Vec::new();
    let (w, h) = (width.max(2), height.max(2));
    let dur = duration.max(0.1);
    let known: Vec<&str> = tables().video_effects.iter().map(|(k, _)| k.as_str()).collect();
    for (key, raw) in effects.into_iter().flatten() {
        let amt = num(Some(raw), 0.0, 1.0);
        if amt <= 0.01 || !known.contains(&key.as_str()) {
            continue;
        }
        match key.as_str() {
            "grain" => out.push(format!("noise=alls={:.0}:allf=t", 4.0 + amt * 30.0)),
            "vhs" => {
                let shift = py_round_int(2.0 + amt * 8.0).max(1);
                out.push(format!("rgbashift=rh={shift}:bh=-{shift}:edge=smear,noise=alls={:.0}:allf=t,eq=saturation={:.2}", 6.0 + amt * 18.0, 1.0 + amt * 0.4));
            }
            "glitch" => {
                let shift = py_round_int(4.0 + amt * 24.0).max(2);
                out.push(format!(
                    "rgbashift=rh={shift}:gv=-{}:bh=-{shift}:edge=wrap:enable='lt(mod(t\\,0.6)\\,{:.3})'",
                    (shift.div_euclid(3)).max(1),
                    0.06 + amt * 0.12
                ));
            }
            "pixelate" => {
                let size = py_round_int(4.0 + amt * 36.0).max(2);
                out.push(format!("pixelize=width={size}:height={size}"));
            }
            "posterize" => {
                let levels = py_round_int(8.0 - amt * 5.0).max(2);
                let step = 256i64.div_euclid(levels);
                let expr = format!("trunc(val/{step})*{step}");
                out.push(format!("lutrgb=r='{expr}':g='{expr}':b='{expr}'"));
            }
            "sketch" => out.push(format!("edgedetect=low=0.05:high={:.3}:mode=wires,negate", 0.3 - amt * 0.2)),
            "edges" => out.push(format!("edgedetect=low=0.08:high=0.25:mode=colormix,eq=saturation={:.2}", 1.0 + amt * 2.0)),
            "mirror" => {
                let half = (w.div_euclid(2) & !1).max(2);
                out.push(format!("split[mr0][mr1];[mr0]crop={half}:{h}:0:0[mrl];[mr1]crop={half}:{h}:0:0,hflip[mrr];[mrl][mrr]hstack,scale={w}:{h}"));
            }
            "zoomin" | "zoomout" => {
                let z = 0.08 + amt * 0.42;
                let grow = if key == "zoomin" { format!("(1+{z:.3}*t/{dur:.3})") } else { format!("(1+{z:.3}*(1-t/{dur:.3}))") };
                out.push(format!("scale=w='trunc(iw*{grow}/2)*2':h='trunc(ih*{grow}/2)*2':eval=frame,crop={w}:{h}"));
            }
            "shake" => {
                let px = py_round_int(4.0 + amt * 26.0).max(2);
                out.push(format!("scale={}:{},crop={w}:{h}:x='{px}+{px}*sin(t*23)*cos(t*7)':y='{px}+{px}*cos(t*19)*sin(t*5)'", w + 2 * px, h + 2 * px));
            }
            "blurbg" => out.push(format!(
                "split[sf0][sf1];[sf1]gblur=sigma={:.1}[sf2];[sf0][sf2]blend=all_mode=screen:all_opacity={:.2}",
                3.0 + amt * 10.0,
                0.25 + amt * 0.35
            )),
            "sharpen" => out.push(format!("unsharp=7:7:{:.2}", 0.6 + amt * 2.0)),
            "rainbow" => out.push(format!("hue=H='2*PI*t*{:.3}':s={:.2}", 0.1 + amt * 0.6, 1.0 + amt * 0.5)),
            "strobe" => out.push(format!("eq=eval=frame:brightness='0.35*gt(sin(2*PI*t*{:.2})\\,0.85)'", 2.0 + amt * 8.0)),
            _ => {}
        }
    }
    out
}

/// Seconds an Auto Edit framing shot takes to zoom when an older plan asked for a snap.
const AUTO_SHOT_RAMP: f64 = 0.3;

/// `zoom_moment_filters`: punch-in zooms at chosen moments ({start, end, amount, ramp_in/out, fx/fy, kind}, source
/// seconds), eased with smoothstep, toward one anchor point; `t` in the filter is trim-relative.
pub fn zoom_moment_filters(zooms: Option<&[Value]>, trim_start: f64, width: i64, height: i64) -> Vec<String> {
    let mut terms = Vec::new();
    let (mut fxs, mut fys) = (Vec::new(), Vec::new());
    for z in zooms.into_iter().flatten().take(80) {
        let Some(zm) = z.as_object() else { continue };
        let (Some(a), Some(b)) = (zm.get("start").and_then(py_float), zm.get("end").and_then(py_float)) else { continue };
        let (a, b) = (a - trim_start, b - trim_start);
        if b - a < 0.1 {
            continue;
        }
        let amt = 0.05 + num(Some(zm.get("amount").unwrap_or(&json!(0.5))), 0.0, 1.0) * 0.4;
        let both = zm.get("ramp").filter(|v| !v.is_null()).cloned().unwrap_or(json!(0.25));
        let mut r_in = num(Some(zm.get("ramp_in").unwrap_or(&both)), 0.02, 3.0);
        let mut r_out = num(Some(zm.get("ramp_out").unwrap_or(&both)), 0.02, 3.0);
        if zm.get("kind").and_then(Value::as_str) == Some("shot") {
            r_in = if r_in < 0.1 && a > 0.1 { AUTO_SHOT_RAMP } else { r_in };
            r_out = if r_out < 0.1 { AUTO_SHOT_RAMP } else { r_out };
        }
        let (r_in, r_out) = (r_in.min((b - a) / 2.0), r_out.min((b - a) / 2.0));
        let up = format!("min(1\\,max(0\\,(t-{a:.3})/{r_in:.3}))");
        let down = format!("min(1\\,max(0\\,({b:.3}-t)/{r_out:.3}))");
        let ease = |k: &str| format!("({k}*{k}*(3-2*{k}))");
        terms.push(format!("{amt:.3}*{}*{}", ease(&up), ease(&down)));
        if zm.get("fx").is_some_and(|v| !v.is_null()) && zm.get("fy").is_some_and(|v| !v.is_null()) {
            fxs.push(num(zm.get("fx"), 0.0, 1.0));
            fys.push(num(zm.get("fy"), 0.0, 1.0));
        }
    }
    if terms.is_empty() {
        return Vec::new();
    }
    let (w, h) = (width.max(2), height.max(2));
    let grow = format!("(1+{})", terms.join("+"));
    let fx = if fxs.is_empty() { 0.5 } else { py_sum(fxs.iter().copied()) / fxs.len() as f64 };
    let fy = if fys.is_empty() { 0.5 } else { py_sum(fys.iter().copied()) / fys.len() as f64 };
    vec![format!("scale=w='trunc(iw*{grow}/2)*2':h='trunc(ih*{grow}/2)*2':eval=frame,crop={w}:{h}:x='{fx:.4}*{w}*({grow}-1)':y='{fy:.4}*{h}*({grow}-1)'")]
}

/// `cut_transition_filters`: short transitions centred on each cut point (output seconds).
pub fn cut_transition_filters(kind: &str, junctions: &[f64], width: i64, height: i64) -> Vec<String> {
    let points: Vec<f64> = junctions.iter().copied().filter(|p| *p > 0.05).take(60).collect();
    let known = tables().cut_transitions.iter().any(|(k, _)| k == kind);
    if !known || kind == "none" || points.is_empty() {
        return Vec::new();
    }
    let half = 0.18;
    let tri = points.iter().map(|p| format!("max(0\\,1-abs(t-{p:.3})/{half})")).collect::<Vec<_>>().join("+");
    match kind {
        "dip_black" => vec![format!("eq=eval=frame:brightness='-0.95*min(1\\,{tri})'")],
        "flash" => vec![format!("eq=eval=frame:brightness='0.9*min(1\\,{tri})':contrast='1-0.5*min(1\\,{tri})'")],
        "zoom" => {
            let (w, h) = (width.max(2), height.max(2));
            let grow = format!("(1+0.25*min(1\\,{tri}))");
            vec![format!("scale=w='trunc(iw*{grow}/2)*2':h='trunc(ih*{grow}/2)*2':eval=frame,crop={w}:{h}")]
        }
        "blur" => {
            let enable = points.iter().map(|p| format!("between(t\\,{:.3}\\,{:.3})", p - half, p + half)).collect::<Vec<_>>().join("+");
            vec![format!("gblur=sigma=14:enable='{enable}'")]
        }
        _ => Vec::new(),
    }
}

/// Pitch shift that keeps the duration (asetrate changes both, atempo undoes the speed).
fn pitch(ratio: f64, sr: i64) -> String {
    let mut chain = vec![format!("asetrate={sr}*{ratio:.4}"), format!("aresample={sr}")];
    let mut remaining = 1.0 / ratio;
    while remaining < 0.5 {
        chain.push("atempo=0.5".into());
        remaining /= 0.5;
    }
    while remaining > 2.0 {
        chain.push("atempo=2.0".into());
        remaining /= 2.0;
    }
    chain.push(format!("atempo={remaining:.5}"));
    chain.join(",")
}

/// `audio_preset_filters`: voice changer / character presets.
pub fn audio_preset_filters(preset: Option<&Value>, sr: i64) -> Vec<String> {
    let p = preset.filter(|v| py_truthy(v)).map(py_str).unwrap_or_else(|| "none".into());
    let s = |x: &str| x.to_owned();
    match p.as_str() {
        "chipmunk" => vec![pitch(1.6, sr)],
        "helium" => vec![pitch(1.3, sr), s("highpass=f=200")],
        "deep" => vec![pitch(0.72, sr), s("bass=g=3")],
        "monster" => vec![pitch(0.55, sr), s("aecho=0.8:0.7:40:0.35"), s("bass=g=5")],
        "robot" => vec![s("afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75"), s("aecho=0.8:0.6:8:0.4")],
        "alien" => vec![pitch(1.25, sr), s("vibrato=f=7:d=0.6"), s("aphaser=type=t:speed=2")],
        "telephone" => vec![s("highpass=f=400"), s("lowpass=f=3200"), s("acompressor=threshold=0.1:ratio=6"), s("volume=1.6")],
        "radio" => vec![s("highpass=f=500"), s("lowpass=f=2800"), s("acrusher=bits=10:mix=0.25"), s("volume=1.5")],
        "megaphone" => vec![s("highpass=f=800"), s("lowpass=f=3500"), s("acrusher=bits=8:mix=0.35"), s("volume=2.2"), s("alimiter=limit=0.9")],
        "underwater" => vec![s("lowpass=f=450"), s("aecho=0.8:0.8:60:0.5"), s("vibrato=f=1.5:d=0.3")],
        "lofi" => vec![s("lowpass=f=3800"), s("highpass=f=120"), s("acrusher=bits=12:mix=0.3"), s("aecho=0.8:0.4:30:0.2")],
        "echo" => vec![s("aecho=0.8:0.88:280:0.45")],
        "hall" => vec![s("aecho=0.8:0.85:60|120|240|480:0.35|0.28|0.2|0.12")],
        "room" => vec![s("aecho=0.8:0.7:20|45:0.3|0.18")],
        "cave" => vec![s("aecho=0.8:0.9:500|1000:0.45|0.3"), s("lowpass=f=5000")],
        "chorus" => vec![s("chorus=0.6:0.9:50|60|40:0.4|0.32|0.3:0.25|0.4|0.3:2|2.3|1.3")],
        "vibrato" => vec![s("vibrato=f=6:d=0.5")],
        "tremolo" => vec![s("tremolo=f=6:d=0.6")],
        "flanger" => vec![s("flanger=delay=2:depth=4:speed=0.4")],
        "8d" => vec![s("apulsator=hz=0.125:amount=0.85")],
        "bassboost" => vec![s("bass=g=9:f=90"), s("alimiter=limit=0.95")],
        "vocal" => vec![s("highpass=f=90"), s("equalizer=f=3000:t=q:w=1.2:g=4"), s("acompressor=threshold=0.08:ratio=3:makeup=2")],
        "warmth" => vec![s("bass=g=3:f=200"), s("treble=g=-3")],
        "nightcore" => vec![format!("asetrate={sr}*1.25"), format!("aresample={sr}")],
        "slowed" => vec![format!("asetrate={sr}*0.85"), format!("aresample={sr}"), s("aecho=0.8:0.85:60|120|240:0.3|0.22|0.14")],
        _ => Vec::new(),
    }
}

/// Playback-rate change a preset brings (1.0 = none).
pub fn audio_tempo_factor(preset: Option<&Value>) -> f64 {
    match preset.filter(|v| py_truthy(v)).map(py_str).as_deref() {
        Some("nightcore") => 1.25,
        Some("slowed") => 0.85,
        _ => 1.0,
    }
}

/// 3-band EQ in dB.
pub fn eq_filters(bass: Option<&Value>, mid: Option<&Value>, treble: Option<&Value>) -> Vec<String> {
    let (b, m, t) = (num(bass, -15.0, 15.0), num(mid, -15.0, 15.0), num(treble, -15.0, 15.0));
    let mut out = Vec::new();
    if b.abs() > 0.1 {
        out.push(format!("bass=g={b:.1}:f=110"));
    }
    if m.abs() > 0.1 {
        out.push(format!("equalizer=f=1200:t=q:w=0.9:g={m:.1}"));
    }
    if t.abs() > 0.1 {
        out.push(format!("treble=g={t:.1}:f=5000"));
    }
    out
}

/// Full per-stream audio FX: denoise -> preset -> EQ -> pitch -> loudness.
pub fn audio_fx_chain(fx: Option<&Map<String, Value>>, sr: i64) -> Vec<String> {
    let empty = Map::new();
    let fx = fx.unwrap_or(&empty);
    let zero = json!(0);
    let mut out = Vec::new();
    if fx.get("denoise").is_some_and(py_truthy) {
        out.push("afftdn=nr=14:nf=-40".into());
    }
    out.extend(audio_preset_filters(fx.get("preset"), sr));
    out.extend(eq_filters(Some(fx.get("bass").unwrap_or(&zero)), Some(fx.get("mid").unwrap_or(&zero)), Some(fx.get("treble").unwrap_or(&zero))));
    let semis = num(Some(fx.get("pitch").unwrap_or(&zero)), -12.0, 12.0);
    if semis.abs() > 0.05 {
        out.push(pitch(2f64.powf(semis / 12.0), sr));
    }
    if fx.get("normalize").is_some_and(py_truthy) {
        out.push("loudnorm=I=-16:TP=-1.5:LRA=11".into());
    }
    out
}

/// GET /api/effects/catalog
pub async fn catalog() -> Json<Value> {
    let t = tables();
    let with_id = |list: &[(String, Value)]| -> Vec<Value> {
        list.iter()
            .map(|(k, v)| {
                let mut m = Map::new();
                m.insert("id".into(), json!(k));
                for (kk, vv) in v.as_object().into_iter().flatten() {
                    m.insert(kk.clone(), vv.clone());
                }
                Value::Object(m)
            })
            .collect()
    };
    let looks: Vec<Value> = t.looks.iter().map(|(k, v)| json!({"id": k, "name": v["name"], "group": v["group"], "css": v["css"]})).collect();
    let mut transitions: Vec<Value> = t.cut_transitions.iter().map(|(k, v)| json!({"id": k, "name": v})).collect();
    transitions.extend(t.blend_transitions.iter().map(|(k, (name, _))| json!({"id": k, "name": name, "blend": true})));
    Json(json!({"looks": looks, "video_effects": with_id(&t.video_effects), "transitions": transitions, "audio_presets": with_id(&t.audio_presets)}))
}
