//! Where a chat model's weights live on this computer: video memory, RAM, or streamed from disk.
//!
//! A *dense* model reads every weight for every word, so what does not fit the card slows each word. A *mixture of
//! experts* (MoE) model keeps most of its weights in "expert" blocks and uses only a few per word (8 of 256 in
//! a 35B-A3B model), so the experts can sit in ordinary RAM while the parts used for every word (attention, shared
//! layers, the cache of earlier words) stay on the card: a 20 GB model then runs on an 8 GB card at a speed close to a
//! small model's. This module works that out from the file's own header (`gguf_meta`) and the memory free right now.
//!
//! What it decides, in the order of the rules in `plan`:
//! 1. everything fits the card (with `FIT_TARGET_MB` to spare)  -> `gpu`; nothing changes from the launch the studio
//!    always used (llama.cpp's own `--fit on`);
//! 2. an MoE model: dense parts + cache on the card, as many experts as still fit, the rest in RAM -> `moe`; when RAM
//!    cannot hold them either, the file is memory-mapped and the system pages experts in from disk as the words need
//!    them -> `stream` (works, slower the less RAM there is);
//! 3. a dense model: layers move to RAM one by one -> `split`, or `stream` when they do not fit RAM either;
//! 4. weights larger than RAM and card together, and not an MoE model -> `no`.
//!
//! The launch itself stays with llama.cpp's `--fit`, which sizes the card's share from real buffers; this module adds what
//! `--fit` does not look at: free RAM. Two launch choices follow from it. Weights that stay on the processor are read into
//! RAM (`--load-mode none`) only when they fit with room to spare: that reads prompts faster than a memory map, but needs
//! the whole amount; otherwise the file is memory-mapped, which never needs more RAM than the pages in use. And a retry
//! after a start that ran out of memory asks for a bigger margin and a smaller context (`retry`).

use serde_json::{Value, json};

use super::gguf_meta::Info;

const MIB: f64 = 1_048_576.0;

/// Video memory left unused for llama.cpp's compute buffers (its `--fit-target`), as the studio always launched it. A program
/// that keeps other things on the card beside the model (a voice) asks for a bigger margin: `Budget::fit_target_mb`.
pub const FIT_TARGET_MB: f64 = 700.0;

/// Free memory as of this moment, in MiB.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub vram_free_mb: f64,
    pub vram_total_mb: f64,
    pub ram_avail_mb: f64,
    pub ram_total_mb: f64,
    /// Video memory to leave unused: `FIT_TARGET_MB`, or more when the caller needs room beside the model.
    pub fit_target_mb: f64,
}

impl Budget {
    pub fn from_profile(p: &serde_json::Map<String, Value>) -> Budget {
        let num = |k: &str| p.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        Budget {
            vram_free_mb: num("vram_free_mb"),
            vram_total_mb: num("vram_total_mb"),
            ram_avail_mb: num("ram_free_mb"),
            ram_total_mb: num("ram_total_mb"),
            fit_target_mb: FIT_TARGET_MB,
        }
    }

    /// The same machine with a margin of at least `mb` left free on the card (never less than the studio's own).
    pub fn leaving(mut self, mb: f64) -> Budget {
        self.fit_target_mb = self.fit_target_mb.max(mb);
        self
    }

    /// The same machine with `vram_mb` and `ram_mb` given back (what the studio's own engines hold: they are stopped before
    /// another model starts, so a card comparing models must not count them as taken).
    pub fn reclaiming(mut self, vram_mb: f64, ram_mb: f64) -> Budget {
        self.vram_free_mb = (self.vram_free_mb + vram_mb).min(self.vram_total_mb.max(self.vram_free_mb));
        self.ram_avail_mb = (self.ram_avail_mb + ram_mb).min(self.ram_total_mb.max(self.ram_avail_mb));
        self
    }

    /// RAM kept for the system, the studio and the video being edited.
    fn ram_reserve_mb(&self) -> f64 {
        2048.0 + self.ram_total_mb * 0.08
    }
}

/// The weights of a model sorted by where they can go, in MiB.
#[derive(Debug, Default, PartialEq)]
struct Sizes {
    embed: f64,
    output: f64,
    /// Attention, shared experts, norms, routers: used for every word.
    dense: f64,
    other: f64,
    /// Expert blocks, per layer.
    experts: Vec<f64>,
}

impl Sizes {
    fn of(info: &Info) -> Sizes {
        let mut s = Sizes { experts: vec![0.0; info.layers as usize], ..Default::default() };
        for t in &info.tensors {
            let mb = t.bytes as f64 / MIB;
            let layer = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok());
            match (t.name.as_str(), layer) {
                // Read by lookup, one row per word, so they stay in RAM (llama.cpp keeps the input layer on the processor).
                ("token_embd.weight" | "per_layer_token_embd.weight", _) => s.embed += mb,
                ("output.weight", _) => s.output += mb,
                (name, Some(l)) if name.contains("_exps") => {
                    if l >= s.experts.len() {
                        s.experts.resize(l + 1, 0.0);
                    }
                    s.experts[l] += mb;
                }
                (_, Some(_)) => s.dense += mb,
                _ => s.other += mb,
            }
        }
        s
    }

    fn experts_total(&self) -> f64 {
        self.experts.iter().sum()
    }

    /// Always on the card when anything is: the output layer (a copy of the embedding when the two are tied).
    fn card_base(&self) -> f64 {
        self.dense + self.other + if self.output > 0.0 { self.output } else { self.embed }
    }
}

/// The key/value cache for `ctx` words, in MiB (16-bit values). Layers with a sliding window keep only the window (plus
/// a batch's worth of words); layers without a cache of their own, and recurrent layers, keep nothing.
fn kv_mb(info: &Info, ctx: u64) -> f64 {
    if info.kv_heads == 0 || info.key_len == 0 {
        // A header without the attention keys: a typical grouped-attention model.
        return f64::from(info.layers) * info.embd as f64 * 0.5 * ctx as f64 / MIB;
    }
    let heads = info.kv_heads as f64;
    let global = f64::from(info.kv_global) * heads * (info.key_len + info.val_len) as f64 * 2.0 * ctx as f64;
    let window = ctx.min(info.sliding_window + 512) as f64;
    let sliding = f64::from(info.kv_sliding) * heads * (info.key_len_swa + info.val_len_swa) as f64 * 2.0 * window;
    (global + sliding) / MIB
}

/// How the weights are placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Everything on the card.
    Gpu,
    /// Dense parts on the card, experts in RAM (as many as fit stay on the card).
    Moe,
    /// Some layers in RAM (a dense model).
    Split,
    /// The weights in RAM do not all fit: the system pages them in from disk as needed.
    Stream,
    /// No graphics card: everything runs on the processor.
    Cpu,
    /// Cannot work here.
    No,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::Gpu => "gpu",
            Mode::Moe => "moe",
            Mode::Split => "split",
            Mode::Stream => "stream",
            Mode::Cpu => "cpu",
            Mode::No => "no",
        }
    }
}

/// The result: numbers for the UI and the choices for the launch.
#[derive(Debug, Clone)]
pub struct Plan {
    pub mode: Mode,
    pub moe: bool,
    pub layers: u32,
    pub experts: u32,
    pub experts_used: u32,
    pub total_mb: f64,
    pub gpu_mb: f64,
    pub ram_mb: f64,
    /// RAM needed beyond what is free (paged from disk while the model runs).
    pub stream_mb: f64,
    pub kv_mb: f64,
    pub ctx: u64,
    pub gpu_expert_layers: u32,
    pub cpu_expert_layers: u32,
    /// Layers of a dense model that go to the card (llama.cpp's `-ngl`), for builds that cannot size this themselves.
    pub ngl: u32,
    /// `--load-mode none` (weights read into RAM) or `auto` (memory-mapped).
    pub load_none: bool,
    pub fit_target_mb: f64,
    pub notes: Vec<String>,
}

fn gb(mb: f64) -> String {
    format!("{:.1} GB", mb / 1024.0)
}

/// Works out the placement of `info` for `req` in `budget`.
pub fn plan(info: &Info, mmproj_mb: f64, ctx: u64, budget: Budget) -> Plan {
    let s = Sizes::of(info);
    let kv = kv_mb(info, ctx);
    let compute = 250.0 + ctx as f64 / 64.0;
    let moe = info.is_moe() && s.experts_total() > 0.0;
    let total = s.embed + s.output + s.dense + s.other + s.experts_total();
    let card_room = (budget.vram_free_mb - budget.fit_target_mb - mmproj_mb).max(0.0);
    let ram_room = (budget.ram_avail_mb - budget.ram_reserve_mb()).max(0.0);
    let have_card = budget.vram_total_mb > 0.0;
    let all_on_card = total - s.embed + kv + compute;
    let mut notes = Vec::new();

    let mut p = Plan {
        mode: Mode::Gpu,
        moe,
        layers: info.layers,
        experts: info.experts,
        experts_used: info.experts_used,
        total_mb: total,
        gpu_mb: all_on_card + mmproj_mb,
        ram_mb: s.embed,
        stream_mb: 0.0,
        kv_mb: kv,
        ctx,
        gpu_expert_layers: if moe { info.layers } else { 0 },
        cpu_expert_layers: 0,
        ngl: info.layers,
        load_none: false,
        fit_target_mb: budget.fit_target_mb,
        notes: Vec::new(),
    };

    if have_card && all_on_card <= card_room {
        return p;
    }

    if !have_card {
        p.mode = Mode::Cpu;
        p.ngl = 0;
        p.gpu_mb = 0.0;
        p.ram_mb = total + kv + compute;
        p.gpu_expert_layers = 0;
        p.cpu_expert_layers = if moe { s.experts.iter().filter(|e| **e > 0.0).count() as u32 } else { 0 };
        notes.push("No graphics card was found: everything runs on the processor.".into());
    } else if moe {
        let base = s.card_base() + kv + compute;
        // The experts of the LAST layers stay on the card (llama.cpp's `--n-cpu-moe N` keeps the first N in RAM).
        let mut left = (card_room - base).max(0.0);
        let (mut on_card, mut card_experts) = (0u32, 0.0);
        for layer in s.experts.iter().rev().filter(|e| **e > 0.0) {
            if *layer > left {
                break;
            }
            left -= layer;
            card_experts += layer;
            on_card += 1;
        }
        let expert_layers = s.experts.iter().filter(|e| **e > 0.0).count() as u32;
        let dense_spill = (base - card_room).max(0.0);
        if dense_spill > 0.0 {
            notes.push("Even the parts used for every word do not fit the free video memory; some of them run on the processor.".into());
        }
        p.mode = Mode::Moe;
        p.gpu_expert_layers = on_card;
        p.cpu_expert_layers = expert_layers - on_card;
        p.gpu_mb = base.min(card_room) + card_experts + mmproj_mb;
        p.ram_mb = s.embed + (s.experts_total() - card_experts) + dense_spill;
    } else {
        p.mode = Mode::Split;
        p.gpu_mb = card_room.min(all_on_card) + mmproj_mb;
        p.ram_mb = s.embed + (all_on_card - card_room).max(0.0);
        let weights = (total - s.embed).max(1.0);
        let on_card = (card_room - kv - compute).clamp(0.0, weights);
        p.ngl = (f64::from(info.layers) * on_card / weights).floor() as u32;
    }

    // RAM: the load mode and whether it all fits.
    p.stream_mb = (p.ram_mb - ram_room).max(0.0);
    if p.ram_mb + budget.ram_reserve_mb() <= budget.ram_avail_mb && p.ram_mb > 1024.0 {
        p.load_none = true;
    }
    if p.stream_mb > 0.0 {
        if p.ram_mb > budget.ram_total_mb * 0.95 && !moe {
            p.mode = Mode::No;
            notes.push(format!("The weights ({}) are larger than this computer's memory ({}).", gb(p.ram_mb), gb(budget.ram_total_mb)));
        } else {
            p.mode = Mode::Stream;
            notes.push(format!(
                "{} of the weights do not fit the free RAM ({} free): the system reads them from the disk while the model runs. {}",
                gb(p.stream_mb),
                gb(budget.ram_avail_mb),
                if moe {
                    "Only the few experts used for each word are read, so it still works; it is faster the more RAM is free."
                } else {
                    "Every word reads them again, so this is slow."
                }
            ));
        }
    }
    if moe && p.mode != Mode::No {
        notes.push(format!(
            "A mixture-of-experts model: {} of {} experts work on each word, so the experts of {} of {} layers can wait in RAM.",
            info.experts_used,
            info.experts,
            p.cpu_expert_layers,
            p.cpu_expert_layers + p.gpu_expert_layers
        ));
    }
    p.notes = notes;
    p
}

/// A plan for a model that is not downloaded yet, from its size alone: a typical layout (40 layers, a few percent
/// embedding and attention, the rest feed-forward, or experts for a mixture-of-experts model). Good enough to tell
/// "fits", "needs RAM" and "will not run" before spending the download.
pub fn estimate(weights_gb: f64, moe: bool, mmproj_mb: f64, ctx: u64, budget: Budget) -> Plan {
    use super::gguf_meta::Tensor;
    const LAYERS: u32 = 40;
    let total = weights_gb * 1024.0 * MIB;
    let bytes = |share: f64| (total * share) as u64;
    let mut tensors = vec![Tensor { name: "token_embd.weight".into(), bytes: bytes(0.03) }];
    for l in 0..LAYERS {
        tensors.push(Tensor { name: format!("blk.{l}.attn_q.weight"), bytes: bytes(0.07 / f64::from(LAYERS)) });
        let ffn = if moe { "ffn_up_exps" } else { "ffn_up" };
        tensors.push(Tensor { name: format!("blk.{l}.{ffn}.weight"), bytes: bytes(0.90 / f64::from(LAYERS)) });
    }
    let info = Info {
        arch: "estimate".into(),
        layers: LAYERS,
        experts: if moe { 64 } else { 0 },
        experts_used: if moe { 8 } else { 0 },
        kv_global: LAYERS,
        kv_heads: 4,
        key_len: 128,
        val_len: 128,
        embd: 4096,
        tensors,
        ..Default::default()
    };
    plan(&info, mmproj_mb, ctx, budget)
}

impl Plan {
    /// The label the models list has always used: "gpu" fits the card, "mixed" needs RAM too, "no" cannot run.
    pub fn fit(&self) -> &'static str {
        match self.mode {
            Mode::Gpu => "gpu",
            Mode::No => "no",
            _ => "mixed",
        }
    }

    /// One sentence for the model card.
    pub fn headline(&self) -> String {
        let gpu = gb(self.gpu_mb);
        match self.mode {
            Mode::Gpu => format!("All on the graphics card ({gpu})"),
            Mode::Moe => format!("{} on the card, experts of {} layers in RAM ({})", gpu, self.cpu_expert_layers, gb(self.ram_mb)),
            Mode::Split => format!("{} on the card, the rest in RAM ({})", gpu, gb(self.ram_mb)),
            Mode::Stream => {
                format!("{} on the card, {} in RAM, {} read from disk as needed", gpu, gb(self.ram_mb - self.stream_mb), gb(self.stream_mb))
            }
            Mode::Cpu => format!("Runs on the processor ({} of RAM)", gb(self.ram_mb)),
            Mode::No => "Does not fit this computer".into(),
        }
    }

    /// The same, as the browser reads it.
    pub fn to_json(&self) -> Value {
        let r = |v: f64| (v * 10.0).round() / 10.0;
        json!({
            "mode": self.mode.name(), "fit": self.fit(), "moe": self.moe, "headline": self.headline(), "layers": self.layers,
            "experts": self.experts, "experts_used": self.experts_used, "total_mb": r(self.total_mb), "gpu_mb": r(self.gpu_mb),
            "ram_mb": r(self.ram_mb), "stream_mb": r(self.stream_mb), "kv_mb": r(self.kv_mb), "ctx": self.ctx,
            "gpu_expert_layers": self.gpu_expert_layers, "cpu_expert_layers": self.cpu_expert_layers, "ngl": self.ngl,
            "load_mode": if self.load_none { "none" } else { "auto" }, "fit_target_mb": self.fit_target_mb, "notes": self.notes,
        })
    }

    /// The part of the llama-server command line this plan decides. A plan where everything fits the card adds
    /// nothing, so the models that always ran keep their exact command line.
    pub fn args(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.mode == Mode::Gpu {
            return out;
        }
        out.extend(["--fit-target".to_owned(), format!("{}", self.fit_target_mb.round() as i64)]);
        if self.load_none {
            out.extend(["--load-mode".to_owned(), "none".to_owned()]);
        }
        out
    }
}

impl Plan {
    /// The placement as explicit llama-server flags, for a build that has no `--fit` to size it (older releases): every
    /// layer on the card, with the experts of the first N layers kept in RAM for a mixture-of-experts model, or as many
    /// layers as fit for a dense one.
    pub fn explicit_args(&self) -> Vec<String> {
        let mut out = vec!["-ngl".to_owned(), self.ngl.to_string()];
        if self.moe && self.cpu_expert_layers > 0 && self.mode != Mode::Cpu {
            out.extend(["--n-cpu-moe".to_owned(), self.cpu_expert_layers.to_string()]);
        }
        out
    }
}

/// How a failed start is tried again. `attempt` 1 asks for more room on the card and a smaller context, 2 for the
/// smallest context and a single request at a time and the cache quantized to 8 bits. Returns the context to use and
/// the extra arguments, on top of the plan's.
pub fn retry(plan: &Plan, attempt: u32) -> (u64, Vec<String>) {
    match attempt {
        0 => (plan.ctx, Vec::new()),
        1 => ((plan.ctx / 2).max(4096).min(plan.ctx), vec!["--fit-target".into(), format!("{}", (plan.fit_target_mb + 1024.0) as i64)]),
        _ => (
            4096.min(plan.ctx),
            vec![
                "--fit-target".into(),
                format!("{}", (plan.fit_target_mb + 2048.0) as i64),
                "-ctk".into(),
                "q8_0".into(),
                "-ctv".into(),
                "q8_0".into(),
                "-fa".into(),
                "on".into(),
            ],
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::super::gguf_meta::{Info, Tensor};
    use super::*;

    fn moe_info(layers: u32, expert_mb: u64, dense_mb: u64) -> Info {
        let mut tensors =
            vec![Tensor { name: "token_embd.weight".into(), bytes: 400 << 20 }, Tensor { name: "output.weight".into(), bytes: 400 << 20 }];
        for l in 0..layers {
            tensors.push(Tensor { name: format!("blk.{l}.attn_q.weight"), bytes: dense_mb << 20 });
            tensors.push(Tensor { name: format!("blk.{l}.ffn_up_exps.weight"), bytes: expert_mb << 20 });
        }
        Info {
            arch: "qwen3moe".into(),
            layers,
            experts: 128,
            experts_used: 8,
            kv_global: layers,
            kv_heads: 4,
            key_len: 128,
            val_len: 128,
            embd: 2048,
            tensors,
            ..Default::default()
        }
    }

    fn budget(vram: f64, ram: f64) -> Budget {
        Budget { vram_free_mb: vram, vram_total_mb: vram + 2500.0, ram_avail_mb: ram, ram_total_mb: 32768.0, fit_target_mb: FIT_TARGET_MB }
    }

    #[test]
    fn a_model_that_fits_the_card_changes_nothing() {
        let info = moe_info(4, 100, 20);
        let p = plan(&info, 0.0, 8192, budget(8000.0, 20000.0));
        assert_eq!(p.mode, Mode::Gpu);
        assert!(p.args().is_empty());
        assert_eq!(p.fit(), "gpu");
    }

    #[test]
    fn experts_go_to_ram_and_dense_parts_stay_on_the_card() {
        // 40 layers x (600 MiB of experts + 40 MiB attention) = 25 GB: far more than the 5 GB card, less than the RAM.
        let info = moe_info(40, 600, 40);
        let p = plan(&info, 0.0, 8192, budget(5100.0, 30000.0));
        assert_eq!(p.mode, Mode::Moe);
        assert_eq!(p.fit(), "mixed");
        // 4400 MiB of room: 1600 attention + 400 output + 640 cache + 378 buffers = 3018, so two 600 MiB expert layers fit too.
        assert_eq!((p.gpu_expert_layers, p.cpu_expert_layers), (2, 38), "{p:?}");
        assert!((p.gpu_mb - 4218.0).abs() < 2.0 && (p.ram_mb - 23200.0).abs() < 2.0, "{p:?}");
        assert!(p.gpu_mb <= 5100.0 - FIT_TARGET_MB, "the card is never asked for more than it has free");
        assert!(p.stream_mb == 0.0);
        assert_eq!(p.explicit_args(), ["-ngl", "40", "--n-cpu-moe", "38"]);
        assert!(p.load_none, "plenty of free RAM reads the weights into memory");
        assert_eq!(p.args(), ["--fit-target", "700", "--load-mode", "none"]);
    }

    #[test]
    fn tight_ram_streams_experts_from_disk_with_a_memory_map() {
        let info = moe_info(40, 600, 40);
        let p = plan(&info, 0.0, 8192, budget(5100.0, 14000.0));
        assert_eq!(p.mode, Mode::Stream);
        assert!(p.stream_mb > 0.0 && !p.load_none);
        assert_eq!(p.fit(), "mixed");
        assert_eq!(p.args(), ["--fit-target", "700"]);
        assert!(p.notes.iter().any(|n| n.contains("from the disk")), "{:?}", p.notes);
    }

    #[test]
    fn a_dense_model_larger_than_all_memory_does_not_fit() {
        let mut tensors = vec![Tensor { name: "token_embd.weight".into(), bytes: 1 << 30 }];
        for l in 0..60 {
            tensors.push(Tensor { name: format!("blk.{l}.ffn_up.weight"), bytes: 700 << 20 });
        }
        let info = Info {
            arch: "llama".into(),
            layers: 60,
            kv_global: 60,
            kv_heads: 8,
            key_len: 128,
            val_len: 128,
            embd: 8192,
            tensors,
            ..Default::default()
        };
        let p = plan(&info, 0.0, 4096, budget(5000.0, 9000.0));
        assert_eq!(p.mode, Mode::No);
        assert_eq!(p.fit(), "no");
    }

    #[test]
    fn a_dense_model_that_spills_splits_between_card_and_ram() {
        let mut tensors = vec![Tensor { name: "token_embd.weight".into(), bytes: 300 << 20 }];
        for l in 0..40 {
            tensors.push(Tensor { name: format!("blk.{l}.ffn_up.weight"), bytes: 170 << 20 });
        }
        let info = Info {
            arch: "gemma4".into(),
            layers: 40,
            kv_global: 40,
            kv_heads: 4,
            key_len: 256,
            val_len: 256,
            embd: 3840,
            tensors,
            ..Default::default()
        };
        let p = plan(&info, 175.0, 12288, budget(5000.0, 15000.0));
        assert_eq!(p.mode, Mode::Split);
        assert!(!p.moe && p.ram_mb > 0.0 && p.gpu_mb > 3000.0);
        // 4125 MiB of room minus the 1920 cache and 442 buffers leaves 1763 for 6800 of weights: a quarter of the 40 layers.
        assert_eq!(p.ngl, 10);
        assert_eq!(p.explicit_args(), ["-ngl", "10"]);
    }

    #[test]
    fn no_graphics_card_runs_on_the_processor() {
        let info = moe_info(8, 300, 30);
        let p = plan(&info, 0.0, 4096, Budget { vram_free_mb: 0.0, vram_total_mb: 0.0, ram_avail_mb: 20000.0, ram_total_mb: 32768.0, fit_target_mb: FIT_TARGET_MB });
        assert_eq!(p.mode, Mode::Cpu);
        assert_eq!((p.gpu_mb, p.fit()), (0.0, "mixed"));
    }

    #[test]
    fn retries_shrink_the_context_and_widen_the_margin() {
        let info = moe_info(40, 600, 40);
        let p = plan(&info, 0.0, 12288, budget(5100.0, 30000.0));
        assert_eq!(retry(&p, 0), (12288, vec![]));
        let (ctx, args) = retry(&p, 1);
        assert_eq!((ctx, args[1].as_str()), (6144, "1724"));
        let (ctx, args) = retry(&p, 2);
        assert_eq!(ctx, 4096);
        assert!(args.contains(&"q8_0".to_owned()));
    }

    #[test]
    fn a_bigger_margin_leaves_less_room_for_the_context() {
        // 3.4 GB of dense weights, a 2 GB cache and 0.5 GB of buffers need 5.9 GB: with the studio's 700 MiB margin they
        // fit 6.7 GB of free card, with 1100 MiB the same model must give up layers.
        let mut tensors = vec![Tensor { name: "token_embd.weight".into(), bytes: 100 << 20 }];
        for l in 0..32 {
            tensors.push(Tensor { name: format!("blk.{l}.ffn_up.weight"), bytes: 105 << 20 });
        }
        let info = Info { arch: "qwen".into(), layers: 32, kv_global: 32, kv_heads: 8, key_len: 128, val_len: 128, embd: 3072, tensors, ..Default::default() };
        let (tight, wide) = (budget(6700.0, 20000.0), budget(6700.0, 20000.0).leaving(1100.0));
        assert_eq!(wide.fit_target_mb, 1100.0);
        assert_eq!(tight.leaving(300.0).fit_target_mb, FIT_TARGET_MB, "never less than the studio's own margin");
        let (a, b) = (plan(&info, 0.0, 16384, tight), plan(&info, 0.0, 16384, wide));
        assert_eq!((a.mode, a.fit_target_mb), (Mode::Gpu, 700.0), "{a:?}");
        assert_eq!((b.mode, b.fit_target_mb), (Mode::Split, 1100.0), "{b:?}");
        assert!(b.ngl < a.ngl);
        assert_eq!(b.args()[..2], ["--fit-target", "1100"]);
    }
}
