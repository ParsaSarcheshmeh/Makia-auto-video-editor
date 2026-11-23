//! What a GGUF file says about itself: architecture, layers, experts, context length, and how many bytes every tensor
//! takes. Only the header is read (the weights are never touched), so a 20 GB model answers in a few milliseconds.
//!
//! Why it exists: the studio must tell a mixture-of-experts model (many "expert" feed-forward blocks, only a few used
//! per word) from a dense one *by looking at the file*, whatever app downloaded it (`placement` then decides what goes
//! to video memory and what stays in RAM), and it must tell a chat model from a projector, an adapter or a music or
//! picture model that happens to be a `.gguf` too (`discover`).
//!
//! The format (version 2 and 3): `GGUF`, version, tensor count, key count, then the keys (`name`, type, value; arrays
//! hold a type and a length first), then one record per tensor (`name`, dimensions, ggml type, offset into the data
//! block). A tensor's size is the distance to the next offset; the last one ends where the file ends. Everything is
//! little-endian. Big arrays (the tokenizer's 250 000 words) are skipped, not stored.
//!
//! The result is cached by (path, size, modified time): a model list that is asked for every few seconds reads each
//! file once.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

const MAX_KEYS: u64 = 1 << 20;
const MAX_TENSORS: u64 = 1 << 22;
/// Strings and arrays longer than this are skipped instead of kept (chat templates, tokenizer tables).
const KEEP_STRING: u64 = 512;
const KEEP_ARRAY: u64 = 4096;

/// A value kept from the key/value block.
#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<f64>),
}

/// One tensor: its name and its size on disk in bytes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub bytes: u64,
}

/// Everything the studio reads from a GGUF header.
#[derive(Debug, Clone, Default)]
pub struct Info {
    /// `general.architecture`: `qwen3moe`, `gemma4`, `lfm2moe`, `clip` (a vision projector) ...
    pub arch: String,
    /// `general.name`, else empty.
    pub name: String,
    /// `general.type`: `model` (also when absent), `adapter`, `imatrix` ...
    pub kind: String,
    pub size_label: String,
    pub file_bytes: u64,
    pub layers: u32,
    /// The context length the model was trained for.
    pub ctx_train: u64,
    pub embd: u64,
    /// Layers that keep a key/value cache for the whole context, and layers that keep one for a sliding window only
    /// (Gemma). Layers of recurrent kinds (Qwen3.5/3.6, LFM2) and layers that reuse another layer's cache keep none.
    pub kv_global: u32,
    pub kv_sliding: u32,
    pub sliding_window: u64,
    pub kv_heads: u64,
    pub key_len: u64,
    pub val_len: u64,
    pub key_len_swa: u64,
    pub val_len_swa: u64,
    pub experts: u32,
    pub experts_used: u32,
    pub experts_shared: u32,
    /// How many words a draft model proposes at once (`<arch>.block_size`), 0 when not a draft model or not stated.
    pub draft_block: u32,
    /// `clip.projector_type` of a projector file (`mlp`, `qwen3vl_merger`, `gemma4v`, `whisper` ...), else empty.
    pub projector: String,
    pub vision: bool,
    pub audio: bool,
    /// Size of the language model's embedding a projector writes into (`clip.*.projection_dim`): it must equal the model's
    /// `embd` for the two files to work together.
    pub projection_dim: u64,
    /// The file is shorter than its own header says (a download that stopped).
    pub truncated: bool,
    pub tensors: Vec<Tensor>,
    /// Which part of a split model this file is (1-based) and of how many; 1 of 1 for a plain file.
    pub split_no: u32,
    pub split_count: u32,
}

impl Info {
    /// Many experts in a layer, so only some are used per word.
    pub fn is_moe(&self) -> bool {
        self.experts > 1
    }

    /// A projector (`mmproj`) for a vision or audio encoder, not a language model.
    pub fn is_projector(&self) -> bool {
        self.arch == "clip" || self.arch == "mmproj"
    }

    /// A model that only guesses the next words for a bigger one (speculative decoding): llama.cpp's `--spec-type` value
    /// for it, or None for any other file. The drafter and its target must be started together; it cannot chat.
    pub fn draft_kind(&self) -> Option<&'static str> {
        let name = self.name.to_lowercase();
        match self.arch.as_str() {
            "dflash" if name.contains("dspark") => Some("draft-dspark"),
            "dflash" => Some("draft-dflash"),
            a if a.contains("eagle") => Some("draft-eagle3"),
            a if a.ends_with("-assistant") || a.contains("mtp") => Some("draft-mtp"),
            _ => None,
        }
    }

    /// Layers that keep any key/value cache.
    pub fn attn_layers(&self) -> u32 {
        self.kv_global + self.kv_sliding
    }

    /// Weights of a text model the studio can chat with: not a projector, adapter, importance matrix, voice, music or
    /// picture model, and with layers to run.
    pub fn is_chat_model(&self) -> bool {
        const NOT_CHAT: &[&str] = &[
            "clip",
            "mmproj",
            "whisper",
            "wavtokenizer",
            "bert",
            "nomic-bert",
            "jina-bert-v2",
            "t5",
            "t5encoder",
            "bge-m3",
            "sd1",
            "sd2",
            "sdxl",
            "flux",
            "qwen_image",
            "wan",
            "ltxv",
            "hunyuan_video",
            "z_image",
            "chroma",
            "lumina2",
            "audiocpp",
            "acestep",
            "yue2",
            "snac",
            "parler",
            "vits",
        ];
        matches!(self.kind.as_str(), "" | "model")
            && !self.arch.is_empty()
            && !NOT_CHAT.contains(&self.arch.as_str())
            && !self.arch.starts_with("omnivoice")
            && self.draft_kind().is_none()
            && self.layers > 0
            && !self.tensors.is_empty()
    }
}

struct Reader<R: Read + Seek> {
    r: BufReader<R>,
}

impl<R: Read + Seek> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn skip(&mut self, n: u64) -> io::Result<()> {
        self.r.seek_relative(i64::try_from(n).map_err(|_| bad("a field is too long"))?)
    }

    /// A string of at most `cap` bytes, or None (and the bytes skipped) when it is longer.
    fn string(&mut self, cap: u64) -> io::Result<Option<String>> {
        let len = self.u64()?;
        if len > cap {
            self.skip(len)?;
            return Ok(None);
        }
        let mut buf = vec![0u8; len as usize];
        self.r.read_exact(&mut buf)?;
        Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
    }
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_owned())
}

/// Size in bytes of a fixed-size value type, 0 for strings and arrays.
fn width(ty: u32) -> u64 {
    match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => 0,
    }
}

impl<R: Read + Seek> Reader<R> {
    fn scalar(&mut self, ty: u32) -> io::Result<Val> {
        Ok(match ty {
            0 => Val::Int(i64::from(self.bytes::<1>()?[0])),
            1 => Val::Int(i64::from(self.bytes::<1>()?[0] as i8)),
            2 => Val::Int(i64::from(u16::from_le_bytes(self.bytes()?))),
            3 => Val::Int(i64::from(i16::from_le_bytes(self.bytes()?))),
            4 => Val::Int(i64::from(self.u32()?)),
            5 => Val::Int(i64::from(i32::from_le_bytes(self.bytes()?))),
            6 => Val::Float(f64::from(f32::from_le_bytes(self.bytes()?))),
            7 => Val::Bool(self.bytes::<1>()?[0] != 0),
            10 => Val::Int(i64::try_from(self.u64()?).unwrap_or(i64::MAX)),
            11 => Val::Int(i64::from_le_bytes(self.bytes()?)),
            12 => Val::Float(f64::from_le_bytes(self.bytes()?)),
            _ => return Err(bad("unknown value type")),
        })
    }

    /// One value; None when it is not worth keeping (long strings, big arrays, arrays of strings).
    fn value(&mut self, ty: u32) -> io::Result<Option<Val>> {
        match ty {
            8 => Ok(self.string(KEEP_STRING)?.map(Val::Str)),
            9 => {
                let elem = self.u32()?;
                let len = self.u64()?;
                if elem == 8 {
                    for _ in 0..len {
                        let n = self.u64()?;
                        self.skip(n)?;
                    }
                    return Ok(None);
                }
                if width(elem) == 0 {
                    return Err(bad("an array of arrays"));
                }
                if len > KEEP_ARRAY {
                    self.skip(len.checked_mul(width(elem)).ok_or_else(|| bad("array too long"))?)?;
                    return Ok(None);
                }
                let mut out = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    out.push(match self.scalar(elem)? {
                        Val::Int(i) => i as f64,
                        Val::Float(f) => f,
                        Val::Bool(b) => f64::from(u8::from(b)),
                        _ => 0.0,
                    });
                }
                Ok(Some(Val::List(out)))
            }
            t if width(t) > 0 => Ok(Some(self.scalar(t)?)),
            _ => Err(bad("unknown value type")),
        }
    }
}

fn int(kv: &HashMap<String, Val>, key: &str) -> Option<i64> {
    match kv.get(key)? {
        Val::Int(i) => Some(*i),
        Val::Float(f) => Some(*f as i64),
        _ => None,
    }
}

fn text(kv: &HashMap<String, Val>, key: &str) -> String {
    match kv.get(key) {
        Some(Val::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

/// A number or the largest entry of a per-layer list (head counts of hybrid models are lists).
fn biggest(kv: &HashMap<String, Val>, key: &str) -> u64 {
    match kv.get(key) {
        Some(Val::Int(i)) => (*i).max(0) as u64,
        Some(Val::List(l)) => l.iter().copied().fold(0.0, f64::max) as u64,
        _ => 0,
    }
}

/// Reads the header of one GGUF file. `Err` for anything that is not a version 2/3 GGUF.
pub fn read(path: &Path) -> io::Result<Info> {
    let file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    let mut rd = Reader { r: BufReader::with_capacity(1 << 20, file) };
    if &rd.bytes::<4>()? != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    let version = rd.u32()?;
    if !(2..=3).contains(&version) {
        return Err(bad("unsupported GGUF version"));
    }
    let (n_tensors, n_keys) = (rd.u64()?, rd.u64()?);
    if n_keys > MAX_KEYS || n_tensors > MAX_TENSORS {
        return Err(bad("implausible header"));
    }
    let mut kv: HashMap<String, Val> = HashMap::new();
    for _ in 0..n_keys {
        let Some(key) = rd.string(1024)? else { return Err(bad("a key name that long")) };
        let ty = rd.u32()?;
        if let Some(v) = rd.value(ty)? {
            kv.insert(key, v);
        }
    }
    let mut raw: Vec<(String, u64)> = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let Some(name) = rd.string(1024)? else { return Err(bad("a tensor name that long")) };
        let dims = rd.u32()?;
        if dims > 8 {
            return Err(bad("a tensor with too many dimensions"));
        }
        rd.skip(8 * u64::from(dims) + 4)?;
        raw.push((name, rd.u64()?));
    }
    let align = int(&kv, "general.alignment").filter(|a| *a > 0).unwrap_or(32) as u64;
    let data_start = rd.r.stream_position()?.div_ceil(align) * align;
    let data_len = file_bytes.saturating_sub(data_start);
    let truncated = raw.iter().map(|t| t.1).max().is_some_and(|last| last >= data_len);
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by_key(|i| raw[*i].1);
    let mut tensors = vec![Tensor::default(); raw.len()];
    for (pos, &i) in order.iter().enumerate() {
        let end = order.get(pos + 1).map_or(data_len, |next| raw[*next].1);
        tensors[i] = Tensor { name: raw[i].0.clone(), bytes: end.saturating_sub(raw[i].1) };
    }

    let arch = text(&kv, "general.architecture");
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let layers = int(&kv, &key("block_count")).unwrap_or(0).max(0) as u32;
    let list = |suffix: &str| match kv.get(&key(suffix)) {
        Some(Val::List(l)) => Some(l.clone()),
        _ => None,
    };
    let (pattern, recurrent, heads_per_layer) =
        (list("attention.sliding_window_pattern"), list("attention.recurrent_layers"), list("attention.head_count_kv"));
    let interval = int(&kv, &key("full_attention_interval")).filter(|n| *n > 1).map(|n| n as usize);
    let shared = int(&kv, &key("attention.shared_kv_layers")).unwrap_or(0).max(0) as u32;
    // Which layers keep a cache of their own: the last `shared` layers read an earlier layer's; recurrent layers have
    // none (a per-layer list marks them; else "full attention every N layers" does); a layer with zero cache heads has none.
    let (mut kv_global, mut kv_sliding) = (0u32, 0u32);
    for i in 0..layers.saturating_sub(shared) as usize {
        let keeps = match (&recurrent, &heads_per_layer, interval) {
            (Some(r), _, _) => r.get(i).is_none_or(|v| *v == 0.0),
            (_, Some(h), _) if h.len() > 1 => h.get(i).is_none_or(|v| *v > 0.0),
            (_, _, Some(n)) => (i + 1) % n == 0,
            _ => true,
        };
        if !keeps {
            continue;
        }
        if pattern.as_ref().and_then(|p| p.get(i)).is_some_and(|v| *v > 0.5) {
            kv_sliding += 1;
        } else {
            kv_global += 1;
        }
    }
    let embd = int(&kv, &key("embedding_length")).unwrap_or(0).max(0) as u64;
    let heads = biggest(&kv, &key("attention.head_count"));
    let kv_heads = match biggest(&kv, &key("attention.head_count_kv")) {
        0 => heads,
        n => n,
    };
    let head_dim = embd.checked_div(heads).unwrap_or(0);
    let key_len = int(&kv, &key("attention.key_length")).map_or(head_dim, |n| n.max(0) as u64);
    let val_len = int(&kv, &key("attention.value_length")).map_or(key_len, |n| n.max(0) as u64);
    let key_len_swa = int(&kv, &key("attention.key_length_swa")).map_or(key_len, |n| n.max(0) as u64);
    let val_len_swa = int(&kv, &key("attention.value_length_swa")).map_or(val_len, |n| n.max(0) as u64);
    let flag = |k: &str| match kv.get(k) {
        Some(Val::Bool(b)) => Some(*b),
        _ => None,
    };
    let audio = flag("clip.has_audio_encoder").unwrap_or(false);
    let split = |k: &str| int(&kv, k).unwrap_or(0).max(0) as u32;
    let (split_no, split_count) = match (split("split.no"), split("split.count")) {
        (_, 0) => (1, 1),
        (no, count) => (no + 1, count),
    };
    Ok(Info {
        name: text(&kv, "general.name"),
        kind: text(&kv, "general.type"),
        size_label: text(&kv, "general.size_label"),
        file_bytes,
        layers,
        ctx_train: int(&kv, &key("context_length")).unwrap_or(0).max(0) as u64,
        embd,
        kv_global,
        kv_sliding,
        sliding_window: int(&kv, &key("attention.sliding_window")).unwrap_or(0).max(0) as u64,
        kv_heads,
        key_len,
        val_len,
        key_len_swa,
        val_len_swa,
        draft_block: int(&kv, &key("block_size")).unwrap_or(0).max(0) as u32,
        experts: int(&kv, &key("expert_count")).unwrap_or(0).max(0) as u32,
        experts_used: int(&kv, &key("expert_used_count")).unwrap_or(0).max(0) as u32,
        experts_shared: int(&kv, &key("expert_shared_count")).unwrap_or(0).max(0) as u32,
        projector: text(&kv, "clip.projector_type"),
        vision: flag("clip.has_vision_encoder").unwrap_or(arch == "clip" && !audio),
        audio,
        projection_dim: int(&kv, "clip.vision.projection_dim").or_else(|| int(&kv, "clip.audio.projection_dim")).unwrap_or(0).max(0) as u64,
        truncated,
        tensors,
        split_no,
        split_count,
        arch,
    })
}

type Cache = HashMap<(PathBuf, u64, Option<SystemTime>), Option<Info>>;

/// Like `read`, remembered by (path, size, modified time). A file that cannot be read is remembered too (None), so a
/// folder full of other programs' files is not opened again on every listing.
pub fn cached(path: &Path) -> Option<Info> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    let meta = std::fs::metadata(path).ok()?;
    let key = (path.to_path_buf(), meta.len(), meta.modified().ok());
    let cache = CACHE.get_or_init(Default::default);
    if let Some(hit) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return hit.clone();
    }
    let info = read(path).ok();
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(key, info.clone());
    info
}

/// The shards of a split model, found beside its first file by name (`...-00001-of-00004.gguf`); just the file itself
/// for a plain model. Missing shards are left out, so the caller can compare the count.
pub fn shards(first: &Path) -> Vec<PathBuf> {
    let name = first.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let (Some((_, total)), Some(stem)) = (super::gguf::shard_of(&name), name.strip_suffix(".gguf")) else {
        return vec![first.to_path_buf()];
    };
    // "name-00001-of-00004": the 14 characters are the part number, "-of-" and the count.
    let prefix = &stem[..stem.len() - "00001-of-00004".len()];
    (1..=total).map(|n| first.with_file_name(format!("{prefix}{n:05}-of-{total:05}.gguf"))).filter(|p| p.is_file()).collect()
}

/// The header of a model including every shard: the first file's keys, all files' tensors.
pub fn cached_all(first: &Path) -> Option<Info> {
    let mut info = cached(first)?;
    for part in shards(first).into_iter().filter(|p| p != first) {
        let more = cached(&part)?;
        info.file_bytes += more.file_bytes;
        info.tensors.extend(more.tensors);
    }
    Some(info)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::io::Write;

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// A GGUF header: `keys` as (name, type, raw value bytes), `tensors` as (name, size in bytes), then zeroed weights.
    pub fn build(keys: &[(&str, u32, Vec<u8>)], tensors: &[(&str, u64)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((keys.len() as u64).to_le_bytes());
        for (k, ty, v) in keys {
            string(&mut out, k);
            out.extend(ty.to_le_bytes());
            out.extend(v);
        }
        let mut offset = 0u64;
        for (name, bytes) in tensors {
            string(&mut out, name);
            out.extend(1u32.to_le_bytes());
            out.extend(8u64.to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(offset.to_le_bytes());
            offset += bytes;
        }
        while !out.len().is_multiple_of(32) {
            out.push(0);
        }
        out.extend(vec![0u8; offset as usize]);
        out
    }

    pub fn s(v: &str) -> Vec<u8> {
        let mut o = Vec::new();
        string(&mut o, v);
        o
    }

    pub fn u32v(v: u32) -> Vec<u8> {
        v.to_le_bytes().to_vec()
    }

    #[test]
    fn reads_a_moe_header_and_tensor_sizes() {
        let mut tokens = Vec::new();
        tokens.extend(8u32.to_le_bytes());
        tokens.extend(3u64.to_le_bytes());
        for t in ["a", "bb", "ccc"] {
            string(&mut tokens, t);
        }
        let keys = [
            ("general.architecture", 8, s("qwen3moe")),
            ("general.name", 8, s("Test MoE")),
            ("tokenizer.ggml.tokens", 9, tokens),
            ("qwen3moe.block_count", 4, u32v(2)),
            ("qwen3moe.context_length", 4, u32v(32768)),
            ("qwen3moe.embedding_length", 4, u32v(2048)),
            ("qwen3moe.attention.head_count", 4, u32v(16)),
            ("qwen3moe.attention.head_count_kv", 4, u32v(4)),
            ("qwen3moe.expert_count", 4, u32v(128)),
            ("qwen3moe.expert_used_count", 4, u32v(8)),
        ];
        let bytes = build(
            &keys,
            &[
                ("token_embd.weight", 1000),
                ("blk.0.attn_q.weight", 200),
                ("blk.0.ffn_up_exps.weight", 5000),
                ("blk.1.ffn_up_exps.weight", 6000),
            ],
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        std::fs::File::create(&path).unwrap().write_all(&bytes).unwrap();
        let info = read(&path).unwrap();
        assert_eq!((info.arch.as_str(), info.name.as_str()), ("qwen3moe", "Test MoE"));
        assert_eq!((info.layers, info.experts, info.experts_used, info.ctx_train), (2, 128, 8, 32768));
        assert!(info.is_moe() && info.is_chat_model());
        assert_eq!((info.kv_heads, info.key_len, info.attn_layers()), (4, 128, 2));
        let sizes: Vec<(&str, u64)> = info.tensors.iter().map(|t| (t.name.as_str(), t.bytes)).collect();
        assert_eq!(
            sizes,
            [
                ("token_embd.weight", 1000),
                ("blk.0.attn_q.weight", 200),
                ("blk.0.ffn_up_exps.weight", 5000),
                ("blk.1.ffn_up_exps.weight", 6000)
            ]
        );
    }

    #[test]
    fn hybrid_models_count_only_attention_layers() {
        let keys = [
            ("general.architecture", 8, s("qwen35moe")),
            ("qwen35moe.block_count", 4, u32v(40)),
            ("qwen35moe.full_attention_interval", 4, u32v(4)),
            ("qwen35moe.embedding_length", 4, u32v(2048)),
            ("qwen35moe.attention.head_count", 4, u32v(16)),
            ("qwen35moe.attention.head_count_kv", 4, u32v(2)),
            ("qwen35moe.attention.key_length", 4, u32v(256)),
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("h.gguf");
        std::fs::write(&path, build(&keys, &[("blk.0.attn_q.weight", 64)])).unwrap();
        let info = read(&path).unwrap();
        assert_eq!((info.attn_layers(), info.key_len, info.val_len), (10, 256, 256));
        let lfm = [
            ("general.architecture", 8, s("lfm2moe")),
            ("lfm2moe.block_count", 4, u32v(4)),
            ("lfm2moe.attention.head_count_kv", 9, {
                let mut a = 4u32.to_le_bytes().to_vec();
                a.extend(4u64.to_le_bytes());
                for h in [0u32, 8, 0, 8] {
                    a.extend(h.to_le_bytes());
                }
                a
            }),
        ];
        std::fs::write(&path, build(&lfm, &[("blk.0.attn_q.weight", 64)])).unwrap();
        assert_eq!(read(&path).unwrap().attn_layers(), 2);
    }

    #[test]
    fn sliding_window_and_shared_cache_layers_are_counted() {
        // Six layers: the last two reuse an earlier cache; of the first four, every third is a global one.
        let keys = [
            ("general.architecture", 8, s("gemma4")),
            ("gemma4.block_count", 4, u32v(6)),
            ("gemma4.attention.shared_kv_layers", 4, u32v(2)),
            ("gemma4.attention.sliding_window", 4, u32v(512)),
            ("gemma4.attention.sliding_window_pattern", 9, {
                let mut a = 7u32.to_le_bytes().to_vec();
                a.extend(6u64.to_le_bytes());
                a.extend([1u8, 1, 0, 1, 1, 0]);
                a
            }),
            ("gemma4.attention.head_count_kv", 4, u32v(2)),
            ("gemma4.attention.head_count", 4, u32v(8)),
            ("gemma4.embedding_length", 4, u32v(2560)),
            ("gemma4.attention.key_length", 4, u32v(512)),
            ("gemma4.attention.key_length_swa", 4, u32v(256)),
        ];
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("g.gguf");
        std::fs::write(&path, build(&keys, &[("blk.0.attn_q.weight", 64)])).unwrap();
        let info = read(&path).unwrap();
        assert_eq!((info.kv_global, info.kv_sliding, info.sliding_window), (1, 3, 512));
        assert_eq!((info.key_len, info.key_len_swa), (512, 256));
    }

    #[test]
    fn draft_models_are_not_chat_models() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("d.gguf");
        let keys = [
            ("general.architecture", 8, s("dflash")),
            ("general.name", 8, s("Thing DSpark")),
            ("dflash.block_count", 4, u32v(5)),
            ("dflash.block_size", 4, u32v(15)),
        ];
        std::fs::write(&path, build(&keys, &[("blk.0.attn_q.weight", 64)])).unwrap();
        let info = read(&path).unwrap();
        assert_eq!((info.draft_kind(), info.draft_block, info.is_chat_model()), (Some("draft-dspark"), 15, false));
    }

    #[test]
    fn rejects_files_that_are_not_gguf() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.gguf");
        std::fs::write(&path, b"not a model at all, just text").unwrap();
        assert!(read(&path).is_err());
        std::fs::write(&path, b"GGUF").unwrap();
        assert!(read(&path).is_err());
        assert!(cached(&path).is_none());
    }

    #[test]
    fn projectors_and_chat_models_are_told_apart() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.gguf");
        let clip = [("general.architecture", 8, s("clip")), ("clip.has_vision_encoder", 7, vec![1]), ("clip.projector_type", 8, s("mlp"))];
        std::fs::write(&path, build(&clip, &[("v.blk.0.attn_q.weight", 64)])).unwrap();
        let info = read(&path).unwrap();
        assert!(info.is_projector() && info.vision && !info.is_chat_model());
        assert_eq!(info.projector, "mlp");
    }
}
