//! Custom effect nodes: a look built from small, safe building blocks (a port of `backend/custom_fx.py`).
//!
//! An effect is a list of nodes applied in order, e.g.
//! `[{"type": "bloom", "params": {"amount": 0.6, "radius": 30}}, {"type": "duotone", "params": {...}}]`.
//! The list may come from sliders or from an AI model, so neither may inject filter text: every node type has fixed,
//! named parameters with a range; unknown types are dropped, numbers clamped, colours checked. Whatever comes in, the
//! filter graph is one of these known shapes. Each node compiles to one `[in]...[out]` segment.
//!
//! The node table (`data/custom_fx.json`) is exported from custom_fx.py with each number's int/float kind, because a value
//! clamped to a limit comes back as that limit's literal (60, not 60.0), which shows in the JSON the AI routes return.

use std::sync::OnceLock;

use serde_json::{Map, Value, json};

use crate::util::{py_float, py_round_int, py_str};

const DATA: &str = include_str!("../data/custom_fx.json");

struct Node {
    id: String,
    name: String,
    group: String,
    hint: String,
    /// (parameter name, rule): a colour rule is ["color", default]; a number rule is [lo, hi, default, label].
    params: Vec<(String, Vec<Value>)>,
}

fn nodes() -> &'static Vec<Node> {
    static N: OnceLock<Vec<Node>> = OnceLock::new();
    N.get_or_init(|| {
        let v: Value = serde_json::from_str(DATA).expect("custom_fx.json is valid");
        v["nodes"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|n| Node {
                id: n[0].as_str().unwrap_or("").to_owned(),
                name: n[1]["name"].as_str().unwrap_or("").to_owned(),
                group: n[1]["group"].as_str().unwrap_or("").to_owned(),
                hint: n[1]["hint"].as_str().unwrap_or("").to_owned(),
                params: n[1]["params"].as_array().into_iter().flatten().map(|p| (p[0].as_str().unwrap_or("").to_owned(), p[1].as_array().cloned().unwrap_or_default())).collect(),
            })
            .collect()
    })
}

/// custom_fx._clamp, keeping Python's result type: the value as a float, or the limit itself when it is hit.
fn clamp(value: &Value, lo: &Value, hi: &Value, default: &Value) -> Value {
    let Some(v) = py_float(value).filter(|v| v.is_finite()) else {
        return default.clone();
    };
    let (l, h) = (lo.as_f64().unwrap_or(0.0), hi.as_f64().unwrap_or(0.0));
    // min(hi, v): v when v < hi, else hi; then max(lo, that): it when it > lo, else lo (Python keeps the first on ties).
    let upper = if v < h { json!(v) } else { hi.clone() };
    let u = upper.as_f64().unwrap_or(0.0);
    if u > l { upper } else { lo.clone() }
}

/// Python's `re.match(r"^#[0-9a-fA-F]{6}$", value)` (whose `$` also accepts one trailing newline).
fn is_hex(s: &str) -> bool {
    let s = s.strip_suffix('\n').unwrap_or(s);
    s.len() == 7 && s.starts_with('#') && s[1..].bytes().all(|b| b.is_ascii_hexdigit())
}

/// Validates a node list (at most `limit` nodes): unknown types dropped, every value clamped or checked.
pub fn clean(nodes_in: Option<&Value>, limit: usize) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(list) = nodes_in.and_then(Value::as_array) else { return out };
    for node in list.iter().take(limit) {
        let Some(obj) = node.as_object() else { continue };
        let type_name = obj.get("type").map(py_str).unwrap_or_default();
        let Some(spec) = nodes().iter().find(|n| n.id == type_name) else { continue };
        let empty = Map::new();
        let given = obj.get("params").and_then(Value::as_object).unwrap_or(&empty);
        let mut params = Map::new();
        for (name, rule) in &spec.params {
            if rule.first().and_then(Value::as_str) == Some("color") {
                let value = given.get(name).map(py_str).unwrap_or_else(|| py_str(&rule[1]));
                params.insert(name.clone(), if is_hex(&value) { json!(value) } else { rule[1].clone() });
            } else {
                let default = &rule[2];
                params.insert(name.clone(), clamp(given.get(name).unwrap_or(default), &rule[0], &rule[1], default));
            }
        }
        out.push(json!({"type": obj["type"], "params": params}));
    }
    out
}

fn rgb(hex: &str) -> (i64, i64, i64) {
    let h = hex.trim_start_matches('#');
    let p = |a: usize| h.get(a..a + 2).and_then(|s| i64::from_str_radix(s, 16).ok()).unwrap_or(0);
    (p(0), p(2), p(4))
}

fn glow(p: &Map<String, Value>, i: &str, o: &str, u: &str, tint: &str) -> String {
    let extra = if tint.is_empty() { String::new() } else { format!(",{tint}") };
    format!(
        "[{i}]split[g{u}a][g{u}b];[g{u}b]curves=all='0/0 0.5/0 1/1',gblur=sigma={:.1}{extra}[g{u}c];[g{u}a][g{u}c]blend=all_mode=screen:all_opacity={:.3}[{o}]",
        f(p, "radius"),
        f(p, "amount")
    )
}

fn f(p: &Map<String, Value>, k: &str) -> f64 {
    p.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

fn s<'a>(p: &'a Map<String, Value>, k: &str) -> &'a str {
    p.get(k).and_then(Value::as_str).unwrap_or("#000000")
}

/// One node's graph segment from input label `i` to output label `o` (`u` keeps inner labels unique).
fn build(kind: &str, p: &Map<String, Value>, i: &str, o: &str, u: &str) -> String {
    match kind {
        "bloom" => glow(p, i, o, u, ""),
        "halation" => glow(p, i, o, u, "colorchannelmixer=rr=1.0:gg=0.22:bb=0.04"),
        "chromatic" => {
            let sh = py_round_int(f(p, "amount"));
            format!("[{i}]rgbashift=rh={sh}:bh={}[{o}]", -sh)
        }
        "duotone" => {
            let ((rs, gs, bs), (rh, gh, bh)) = (rgb(s(p, "shadow")), rgb(s(p, "highlight")));
            let gray = "colorchannelmixer=.299:.587:.114:0:.299:.587:.114:0:.299:.587:.114";
            let lut = format!("lutrgb=r='{rs}+({rh}-{rs})*val/255':g='{gs}+({gh}-{gs})*val/255':b='{bs}+({bh}-{bs})*val/255'");
            if f(p, "amount") >= 0.995 {
                format!("[{i}]{gray},{lut}[{o}]")
            } else {
                format!("[{i}]split[d{u}a][d{u}b];[d{u}b]{gray},{lut}[d{u}c];[d{u}a][d{u}c]blend=all_mode=normal:all_opacity={:.3}[{o}]", f(p, "amount"))
            }
        }
        "split_tone" => {
            let amount = f(p, "amount");
            let shift = |hex: &str| {
                let (r, g, b) = rgb(hex);
                [r, g, b].map(|c| ((c as f64 / 255.0 - 0.5) * 2.0 * amount * 0.6).clamp(-1.0, 1.0))
            };
            let ([srs, sgs, sbs], [srh, sgh, sbh]) = (shift(s(p, "shadow")), shift(s(p, "highlight")));
            format!("[{i}]colorbalance=rs={srs:.3}:gs={sgs:.3}:bs={sbs:.3}:rh={srh:.3}:gh={sgh:.3}:bh={sbh:.3}[{o}]")
        }
        "letterbox" => {
            let bar = format!("max(0\\,(ih-iw/{:.3})/2)", f(p, "ratio"));
            format!("[{i}]drawbox=x=0:y=0:w=iw:h={bar}:color=black:t=fill,drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:color=black:t=fill[{o}]")
        }
        "color_pop" => {
            let (r, g, b) = rgb(s(p, "color"));
            format!("[{i}]colorhold=color=0x{r:02x}{g:02x}{b:02x}:similarity={:.3}:blend={:.3}[{o}]", f(p, "tolerance"), f(p, "softness"))
        }
        "scanlines" => format!("[{i}]drawgrid=w=iw:h={}:t=1:c=black@{:.3}[{o}]", f(p, "spacing") as i64, 0.55 * f(p, "strength")),
        "lens" => {
            let k = -0.35 * f(p, "strength");
            format!("[{i}]lenscorrection=k1={k:.3}:k2={:.3}[{o}]", k * 0.3)
        }
        "echo" => {
            let n = f(p, "frames") as i64;
            let decay = f(p, "decay");
            let weights = (0..n).map(|k| format!("{:.3}", decay.powf(k as f64))).collect::<Vec<_>>().join(" ");
            format!("[{i}]tmix=frames={n}:weights='{weights}'[{o}]")
        }
        "tone_curve" => {
            let (c, lift) = (f(p, "contrast"), f(p, "lift"));
            let pts = [(0.0, 0.16 * lift), (0.25, 0.25 - 0.1 * c), (0.75, 0.75 + 0.1 * c), (1.0, 1.0 - 0.06 * lift)];
            let curve = pts.iter().map(|(x, y)| format!("{x:.3}/{:.3}", y.clamp(0.0, 1.0))).collect::<Vec<_>>().join(" ");
            format!("[{i}]curves=all='{curve}'[{o}]")
        }
        "clarity" => format!("[{i}]unsharp=13:13:{:.2}:13:13:0[{o}]", 1.6 * f(p, "amount")),
        _ => String::new(),
    }
}

/// Compiles nodes into filter_complex segments; returns (segments, last label).
pub fn segments(nodes_in: Option<&Value>, current: &str) -> (Vec<String>, String) {
    let mut segs = Vec::new();
    let mut current = current.to_owned();
    for (k, node) in clean(nodes_in, 8).iter().enumerate() {
        let out = format!("cfx{k}");
        let empty = Map::new();
        let p = node["params"].as_object().unwrap_or(&empty);
        segs.push(build(&py_str(&node["type"]), p, &current, &out, &k.to_string()));
        current = out;
    }
    (segs, current)
}

/// The nodes for the UI with their parameter ranges (custom_fx.catalog).
pub fn catalog() -> Value {
    Value::Array(
        nodes()
            .iter()
            .map(|n| {
                let params: Vec<Value> = n
                    .params
                    .iter()
                    .map(|(name, r)| {
                        if r.first().and_then(Value::as_str) == Some("color") {
                            json!({"id": name, "type": "color", "default": r[1]})
                        } else {
                            json!({"id": name, "type": "number", "min": r[0], "max": r[1], "default": r[2], "label": r[3]})
                        }
                    })
                    .collect();
                json!({"id": n.id, "name": n.name, "group": n.group, "hint": n.hint, "params": params})
            })
            .collect(),
    )
}
