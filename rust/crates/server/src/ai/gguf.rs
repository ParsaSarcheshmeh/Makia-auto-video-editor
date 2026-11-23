//! Reading GGUF file names: quantizations, shards, and which files make one real choice (a port of
//! `backend/ai/gguf.py`).
//!
//! A Hugging Face GGUF repository is a pile of files whose names encode two things:
//! * the quantization: `Qwen3.5-4B-UD-Q4_K_XL.gguf` is level Q4_K_XL of the Unsloth Dynamic (`UD-`) builds, which keep
//!   the important tensors at higher precision and are not the same thing as a plain Q4_K_XL;
//! * sharding: `...-00002-of-00004.gguf` is one of four parts, and llama.cpp needs every part beside the first under
//!   exactly these names.
//!
//! `groups()` turns a flat file list into one entry per real choice, each with every shard it needs, its true size and
//! a warning for levels known to misbehave. A shard set counts only when it runs 00001..0000N with nothing missing.

use std::collections::HashMap;
use std::sync::OnceLock;

use fancy_regex::Regex;
use serde_json::{Value, json};

use crate::util::py_str;

macro_rules! re {
    ($pat:expr) => {{
        static R: OnceLock<Regex> = OnceLock::new();
        R.get_or_init(|| Regex::new($pat).expect("a valid pattern"))
    }};
}

const LEVEL: &str = r"(BF16|F16|F32|FP16|FP32|MXFP\d[A-Z0-9_]*|(?:I?Q\d(?:_[A-Z0-9]+)+)|Q\d(?:_[A-Z0-9]+)+|TQ\d(?:_[A-Z0-9]+)+)";

fn quant_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(&format!(r"(?i)[-_.](UD-)?({LEVEL})$")).expect("a valid pattern"))
}

pub const DYNAMIC_PREFIX: &str = "UD-";

const LEVEL_BITS: &[(&str, f64)] = &[
    ("IQ1_S", 1.1), ("IQ1_M", 1.2), ("IQ2_XXS", 2.0), ("IQ2_XS", 2.1), ("IQ2_S", 2.3), ("IQ2_M", 2.5),
    ("Q2_K", 2.6), ("Q2_K_S", 2.7), ("Q2_K_XL", 2.9), ("IQ3_XXS", 3.0), ("IQ3_S", 3.1), ("IQ3_M", 3.3),
    ("Q3_K_S", 3.4), ("Q3_K_M", 3.6), ("Q3_K_L", 3.7), ("Q3_K_XL", 3.8),
    ("IQ4_XS", 4.0), ("IQ4_NL", 4.0), ("Q4_0", 4.0),
    ("Q4_1", 4.1), ("Q4_K_S", 4.3), ("Q4_K_M", 4.6), ("Q4_K_L", 4.8), ("Q4_K_XL", 4.9),
    ("Q5_0", 5.0), ("Q5_1", 5.1), ("Q5_K_S", 5.3), ("Q5_K_M", 5.6), ("Q5_K_L", 5.8),
    ("Q6_K", 6.5), ("Q6_K_L", 6.6), ("Q8_0", 8.5), ("Q8_K_L", 8.6), ("Q8_K_XL", 8.7),
    ("MXFP4_MOE", 4.0), ("BF16", 16.0), ("F16", 16.0), ("F32", 32.0), ("FP16", 16.0), ("FP32", 32.0),
];

/// Levels Unsloth documents as unsafe: offered, but flagged and never recommended.
const BROKEN_BELOW: &[&str] = &["IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS"];

const LEVEL_NOTE: &[(&str, &str)] = &[
    ("IQ1_S", "1-bit. Unsloth documents broken tool calling and empty answers — experimental only."),
    ("IQ1_M", "1-bit. Unsloth documents broken tool calling and empty answers — experimental only."),
    ("IQ2_XXS", "2-bit, the smallest build. Unsloth documents broken tool calling and looping."),
    ("IQ2_XS", "2-bit, near the floor. Expect weaker long generations and no tool calling."),
    ("IQ2_S", "2-bit. Below the level Unsloth considers safe for long generations."),
    ("Q2_K_XL", "The lowest level Unsloth considers safe for tool calling and long answers."),
    ("BF16", "Unquantized reference weights: the most accurate and by far the largest."),
];

const DYNAMIC_NOTE: &[(&str, &str)] = &[
    ("Q2_K_XL", "Unsloth Dynamic 2-bit. The bottom of the dynamic range: fits anything, quality drops."),
    ("Q3_K_XL", "Unsloth Dynamic 3-bit: a good fit when VRAM is tight and you want more than 2-bit."),
    ("Q4_K_XL", "Unsloth Dynamic 4-bit. The usual sweet spot: measurably more accurate than a plain Q4_K_M of the same size."),
    ("Q5_K_XL", "Unsloth Dynamic 5-bit: close to the 8-bit quality on about two thirds of the disk."),
    ("Q6_K_XL", "Unsloth Dynamic 6-bit: for machines with room and no patience for loss."),
    ("Q8_K_XL", "Unsloth Dynamic 8-bit: essentially lossless, and enormous."),
];

fn lookup<'a>(table: &'a [(&str, &str)], key: &str) -> Option<&'a str> {
    table.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

fn shard_re() -> &'static Regex {
    re!(r"-(\d{5})-of-(\d{5})$")
}

/// The file name without folder, `.gguf` or shard suffix (gguf.stem_of).
pub fn stem_of(filename: &str) -> String {
    let mut stem = filename.rsplit('/').next().unwrap_or("").to_owned();
    if stem.to_lowercase().ends_with(".gguf") {
        stem.truncate(stem.len() - 5);
    }
    shard_re().replace(&stem, "").into_owned()
}

fn quant_caps(filename: &str) -> Option<(bool, String)> {
    let stem = stem_of(filename);
    let c = quant_re().captures(&stem).ok().flatten()?;
    Some((c.get(1).is_some(), c.get(2).map_or(String::new(), |m| m.as_str().to_uppercase())))
}

pub fn is_dynamic(filename: &str) -> bool {
    quant_caps(filename).is_some_and(|(d, _)| d)
}

/// The name shown and sorted by: `UD-Q4_K_XL`, `Q4_K_M`, `BF16` ... (gguf.quant_label).
pub fn quant_label(filename: &str) -> String {
    match quant_caps(filename) {
        Some((dynamic, level)) => format!("{}{level}", if dynamic { DYNAMIC_PREFIX } else { "" }),
        None => stem_of(filename).rsplit('-').next().unwrap_or("").to_uppercase(),
    }
}

/// Approximate bits per weight of a label (gguf.bits_of).
pub fn bits_of(label: &str) -> f64 {
    let plain = label.replace(DYNAMIC_PREFIX, "").to_uppercase();
    LEVEL_BITS.iter().find(|(k, _)| *k == plain).map_or(0.0, |(_, b)| *b)
}

/// `...-00002-of-00004.gguf` -> (2, 4).
pub fn shard_of(filename: &str) -> Option<(u32, u32)> {
    let mut stem = filename.rsplit('/').next().unwrap_or("").to_owned();
    if stem.to_lowercase().ends_with(".gguf") {
        stem.truncate(stem.len() - 5);
    }
    let c = shard_re().captures(&stem).ok().flatten()?;
    Some((c.get(1)?.as_str().parse().ok()?, c.get(2)?.as_str().parse().ok()?))
}

/// A speculative-decoding draft module (MTP, dFlash, EAGLE) rather than the model.
pub fn is_auxiliary(name: &str) -> bool {
    re!(r"(?i)(^|[/._-])(mtp|dflash|eagle|draft)([/._-]|$)").is_match(name).unwrap_or(false) && !name.to_lowercase().contains("mmproj")
}

/// A GGUF holding the model's weights: not a projector, tokenizer, imatrix or draft, and with a readable level.
pub fn is_model_file(name: &str) -> bool {
    let low = name.to_lowercase();
    if !low.ends_with(".gguf") {
        return false;
    }
    let tail = low.rsplit('/').next().unwrap_or("");
    if tail.starts_with("mmproj") || tail.contains("tokenizer") || tail.contains("imatrix") || is_auxiliary(name) {
        return false;
    }
    quant_re().is_match(&stem_of(name)).unwrap_or(false)
}

pub fn is_projector(name: &str) -> bool {
    name.to_lowercase().rsplit('/').next().unwrap_or("").starts_with("mmproj")
}

fn size(f: &Value) -> i64 {
    f["size"].as_i64().filter(|s| *s != 0).unwrap_or(0)
}

/// The draft modules of a repository, smallest first (listed, never downloaded).
pub fn draft_modules(files: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = files
        .iter()
        .filter(|f| py_str(&f["name"]).to_lowercase().ends_with(".gguf") && is_auxiliary(&py_str(&f["name"])))
        .map(|f| json!({"name": f["name"], "size": size(f)}))
        .collect();
    out.sort_by_key(|f| f["size"].as_i64().unwrap_or(0));
    out
}

fn quant_dir(name: &str) -> String {
    name.rsplit_once('/').map_or(String::new(), |(d, _)| d.to_owned())
}

/// Every downloadable weight choice, best quality first, smaller first among equals (gguf.groups).
pub fn groups(files: &[Value]) -> Vec<Value> {
    let mut order: Vec<(String, String)> = Vec::new();
    let mut buckets: HashMap<(String, String), Vec<Value>> = HashMap::new();
    for f in files {
        let name = py_str(&f["name"]);
        if !is_model_file(&name) {
            continue;
        }
        let key = (stem_of(&name), quant_dir(&name));
        if !buckets.contains_key(&key) {
            order.push(key.clone());
        }
        buckets.entry(key).or_default().push(f.clone());
    }
    let mut out: Vec<Value> = Vec::new();
    for key in order {
        let mut parts = buckets.remove(&key).unwrap_or_default();
        parts.sort_by_key(|f| py_str(&f["name"]));
        let shards: Vec<Option<(u32, u32)>> = parts.iter().map(|f| shard_of(&py_str(&f["name"]))).collect();
        let mut have: Vec<u32> = shards.iter().flatten().map(|s| s.0).collect();
        let total = shards.first().copied().flatten().map_or(1, |s| s.1);
        have.sort_unstable();
        if total > 1 && have != (1..=total).collect::<Vec<_>>() {
            continue;
        }
        let first = py_str(&parts[0]["name"]);
        let label = quant_label(&first);
        let plain = label.replace(DYNAMIC_PREFIX, "");
        let dynamic = is_dynamic(&first);
        let warning = if dynamic { lookup(DYNAMIC_NOTE, &plain).or_else(|| lookup(LEVEL_NOTE, &plain)) } else { lookup(LEVEL_NOTE, &plain) };
        out.push(json!({
            "label": label, "dynamic": dynamic, "bits": bits_of(&label), "files": parts,
            "size": parts.iter().map(size).sum::<i64>(), "shards": total, "folder": key.1,
            "warning": warning.unwrap_or(""), "broken": BROKEN_BELOW.contains(&plain.as_str()),
        }));
    }
    out.sort_by(|a, b| {
        let (ba, bb) = (a["bits"].as_f64().unwrap_or(0.0), b["bits"].as_f64().unwrap_or(0.0));
        bb.total_cmp(&ba).then(a["size"].as_i64().cmp(&b["size"].as_i64()))
    });
    out
}

/// The file llama.cpp is pointed at: shard 1 of a set, or the only file.
pub fn first_shard(parts: &[Value]) -> Value {
    parts.iter().find(|f| shard_of(&py_str(&f["name"])).is_none_or(|s| s.0 == 1)).cloned().unwrap_or_else(|| parts.first().cloned().unwrap_or(Value::Null))
}

/// Will this choice fit, keeping half the free disk for the videos (gguf.fits_disk)? Unknown free space never blocks.
pub fn fits_disk(size_bytes: i64, free_bytes: f64) -> bool {
    free_bytes <= 0.0 || size_bytes as f64 <= free_bytes * 0.5
}
