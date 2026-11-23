//! `videostudio check <function>`: runs one pure builder on JSON arguments from stdin and prints its JSON result.
//!
//! Only for the parity scripts in rust/scripts, which call the same function in Python and in Rust with the same
//! arguments and compare the answers. Nothing here touches files or the network.

use serde_json::{Value, json};

use crate::effects;

/// Async checks (they probe media or write files): the export command and the timeline composer's command.
/// Paths of files they write go to `args.out`'s folder; the files' text is returned with the command.
pub async fn run_async(cfg: &crate::Config, name: &str, args: &Value) -> Result<Value, String> {
    let objs = |k: &str| -> Vec<serde_json::Map<String, Value>> { args.get(k).and_then(Value::as_array).into_iter().flatten().filter_map(|v| v.as_object().cloned()).collect() };
    let text = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("").to_owned();
    match name {
        "enhance_filters" => {
            let ecfg = args.get("cfg").and_then(Value::as_object).cloned().unwrap_or_default();
            let input = std::path::PathBuf::from(text("input"));
            Ok(match crate::enhancer::build_filters(cfg, &ecfg, Some(&input)).await {
                Ok((v, a)) => json!([v, a]),
                Err(e) => json!({"error": e}),
            })
        }
        "audio_filters" => Ok(match crate::audio_restorer::build_audio_filters(&cfg.root, args.get("cfg").unwrap_or(&Value::Null)) {
            Ok(chain) => json!(chain),
            Err(e) => json!({"error": e}),
        }),
        "compress_command" => {
            let c = args.get("cfg").and_then(Value::as_object).cloned().unwrap_or_default();
            let (input, output) = (std::path::PathBuf::from(text("input")), std::path::PathBuf::from(text("output")));
            let duration = args.get("duration").and_then(Value::as_f64).unwrap_or(0.0);
            Ok(match crate::compressor::build_command(cfg, &input, &output, &c, duration).await {
                Ok(cmd) => json!(cmd),
                Err(e) => json!({"error": e}),
            })
        }
        "beats" => crate::beats::detect(cfg, std::path::Path::new(&text("path"))).await,
        "onset_env" => {
            let pcm = crate::analyzer::decode_pcm(cfg, std::path::Path::new(&text("path")), 22050, 600.0).await?;
            Ok(json!(crate::beats::onset_strength(&pcm)))
        }
        "download_selftest" => Ok(download_selftest(args).await),
        "hf_search_api" => Ok(json!(crate::ai::hf::search_api(&text("query"), args.get("limit").and_then(Value::as_i64).unwrap_or(15), "", "downloads").await)),
        "unpack" => {
            let (archive, target) = (std::path::PathBuf::from(text("archive")), std::path::PathBuf::from(text("target")));
            Ok(match crate::ai::unpack::extract(&archive, &target) {
                Ok(()) => json!({"ok": true}),
                Err(e) => json!({"error": e}),
            })
        }
        "quality_report" => crate::quality::report(cfg, std::path::Path::new(&text("path"))).await,
        "analyze" => {
            let num = |k: &str, d: f64| args.get(k).and_then(Value::as_f64).unwrap_or(d);
            let path = std::path::PathBuf::from(text("path"));
            crate::analyzer::analyze(cfg, &path, num("duration", 0.0), num("pad", 0.12), num("min_silence", 0.6), args.get("silence_db").and_then(Value::as_f64)).await
        }
        "build_edit_command" => {
            let edit = args.get("edit").and_then(Value::as_object).cloned().unwrap_or_default();
            let out = std::path::PathBuf::from(text("out"));
            let ass = out.with_extension("titles.ass");
            let cmd = crate::editor::build_edit_command(
                cfg,
                std::path::Path::new(&text("video")),
                &out,
                &edit,
                &objs("overlays"),
                args.get("duration").and_then(Value::as_f64).unwrap_or(0.0),
                Some(&ass),
                &objs("tracks"),
            )
            .await;
            let titles = std::fs::read_to_string(&ass).unwrap_or_default();
            let subs = std::fs::read_to_string(ass.with_extension("subs.ass")).unwrap_or_default();
            let _ = std::fs::remove_file(&ass);
            let _ = std::fs::remove_file(ass.with_extension("subs.ass"));
            Ok(match cmd {
                Ok(c) => json!({"cmd": c, "titles": titles, "subs": subs}),
                Err(e) => json!({"error": e}),
            })
        }
        "compose_build" => {
            let clips = objs("clips");
            let out = std::path::PathBuf::from(text("out"));
            let (w, h, fps) = crate::compose::canvas_for(cfg, &clips).await?;
            let (cmd, total, scratch) = crate::compose::build_command(cfg, &clips, &out, w, h, fps).await?;
            let masks: Vec<String> = scratch.iter().map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).collect();
            for p in scratch {
                let _ = std::fs::remove_file(p);
            }
            Ok(json!({"cmd": cmd, "total": total, "size": [w, h, fps], "plain": crate::compose::is_plain(&clips), "masks": masks}))
        }
        _ => Err(format!("no such function: {name}")),
    }
}

/// The result of `name` for `args` (an object of named arguments), or an error message.
pub fn run(name: &str, args: &Value) -> Result<Value, String> {
    let f = |k: &str| args.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let i = |k: &str| args.get(k).and_then(Value::as_i64).unwrap_or(0);
    let obj = |k: &str| args.get(k).and_then(Value::as_object);
    Ok(match name {
        "hf" => hf_pure(args),
        "py_json_error" => match crate::util::py_json_error(args.get("text").and_then(Value::as_str).unwrap_or("")) {
            Some((pos, msg)) => json!([pos, msg]),
            None => Value::Null,
        },
        "look_filters" => json!(effects::look_filters(args.get("look_id"), f("strength"))),
        "adjust_filters" => json!(effects::adjust_filters(obj("adjust"))),
        "video_effect_filters" => json!(effects::video_effect_filters(obj("effects"), i("width"), i("height"), f("duration"))),
        "zoom_moment_filters" => {
            let zooms = args.get("zooms").and_then(Value::as_array).map(Vec::as_slice);
            json!(effects::zoom_moment_filters(zooms, f("trim_start"), i("width"), i("height")))
        }
        "cut_transition_filters" => {
            let points: Vec<f64> = args.get("junctions").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect();
            json!(effects::cut_transition_filters(args.get("kind").and_then(Value::as_str).unwrap_or(""), &points, i("width"), i("height")))
        }
        "audio_fx_chain" => json!(effects::audio_fx_chain(obj("fx"), i("sample_rate"))),
        "audio_tempo_factor" => json!(effects::audio_tempo_factor(args.get("preset"))),
        "mask_alpha" => {
            use sha2::{Digest, Sha256};
            let spec = crate::masks::clean(obj("spec"));
            let (w, h, a) = crate::masks::alpha(&spec, i("width"), i("height")).map_err(|e| e.to_string())?;
            json!({"w": w, "h": h, "sha": Sha256::digest(&a).iter().map(|b| format!("{b:02x}")).collect::<String>()})
        }
        "fitted_size" => json!(crate::masks::fitted_size(i("src_w"), i("src_h"), i("frame_w"), i("frame_h"))),
        "custom_fx_clean" => json!(crate::custom_fx::clean(args.get("nodes"), 8)),
        "custom_fx_segments" => {
            let (segs, last) = crate::custom_fx::segments(args.get("nodes"), args.get("current").and_then(Value::as_str).unwrap_or("b0"));
            json!([segs, last])
        }
        _ => return Err(format!("no such function: {name}")),
    })
}

/// Exercises the download manager for real, inside the folder `dir`: a small file, a bigger one cancelled halfway and
/// resumed with a Range request, a refused address, and build scripts that work, fail and are cancelled.
async fn download_selftest(args: &Value) -> Value {
    use crate::ai::download;
    let dir = std::path::PathBuf::from(args.get("dir").and_then(Value::as_str).unwrap_or("/tmp/vs-dl-test"));
    let small = args.get("small").and_then(Value::as_str).unwrap_or("").to_owned();
    let big = args.get("big").and_then(Value::as_str).unwrap_or("").to_owned();
    let wait = |id: &'static str| async move {
        for _ in 0..1200 {
            let j = download::get(id).unwrap_or(Value::Null);
            if matches!(j["state"].as_str(), Some("done" | "error" | "cancelled")) {
                return j;
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        json!({"state": "timeout"})
    };
    let mut out = serde_json::Map::new();
    download::start("t-small", vec![(small.clone(), dir.join("small.bin"))], None);
    out.insert("small".into(), wait("t-small").await);
    download::start("t-big", vec![(big.clone(), dir.join("big.bin"))], None);
    // Cancel once a few MB are on disk, so the restart below really resumes with a Range request.
    for _ in 0..600 {
        if download::get("t-big").and_then(|j| j["done_bytes"].as_u64()).unwrap_or(0) > 4_000_000 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    download::cancel("t-big");
    let cancelled = wait("t-big").await;
    let part = std::fs::metadata(dir.join("big.bin.part")).map(|m| m.len()).unwrap_or(0);
    out.insert("cancelled".into(), json!({"job": cancelled, "part_bytes": part}));
    download::start("t-big", vec![(big, dir.join("big.bin"))], None);
    out.insert("resumed".into(), wait("t-big").await);
    out.insert("refused".into(), download::start("t-bad", vec![("http://example.com/x".into(), dir.join("x"))], None));
    download::start_command("t-build", "echo \"@@step 1 first\"\necho working\necho \"@@step 2 second\"\necho more\n", &dir, vec![], None);
    out.insert("build".into(), wait("t-build").await);
    download::start_command("t-fail", "echo \"@@step 1 only\"\necho \"it broke\" >&2\nexit 3\n", &dir, vec![], None);
    out.insert("build_fail".into(), wait("t-fail").await);
    download::start_command("t-long", "echo \"@@step 1 waiting\"\nwhile true; do sleep 0.05; done\n", &dir, vec![], None);
    tokio::time::sleep(std::time::Duration::from_millis(700)).await;
    download::cancel("t-long");
    out.insert("build_cancel".into(), wait("t-long").await);
    out.insert("active".into(), json!(download::active().iter().map(|j| j["id"].clone()).collect::<Vec<_>>()));
    Value::Object(out)
}

/// The pure functions of the Hugging Face browser, for rust/scripts/hf_check.py.
fn hf_pure(args: &Value) -> Value {
    use crate::ai::{gguf, hf};
    let text = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("").to_owned();
    let list = |k: &str| -> Vec<String> { args.get(k).and_then(Value::as_array).into_iter().flatten().map(crate::util::py_str).collect() };
    let repo = text("repo");
    match text("op").as_str() {
        "classify" => {
            let files = args.get("files").filter(|f| !f.is_null()).map(|_| list("files"));
            hf::classify(&repo, &list("tags"), &text("pipeline_tag"), files.as_deref(), &text("base_model"))
        }
        "family_of" => hf::family_of(&repo).unwrap_or(Value::Null),
        "status" => json!([hf::is_specialist(&repo), hf::is_finetune(&repo), hf::publish_rank(&repo), hf::base_name(&repo)]),
        "names" => {
            let fam = hf::family_of(&repo);
            let key = fam.as_ref().map(|f| crate::util::py_str(&f["key"])).unwrap_or_default();
            let generation = text("generation");
            let base = hf::base_name(&repo);
            json!({
                "rewrite": hf::rewrite_version(&base, &key, &generation),
                "variants": hf::name_variants(&base, &key, &generation),
                "repos": hf::gguf_repos(&base, &key),
            })
        }
        "row" => hf::row(&args["m"]),
        "groups" => json!(gguf::groups(args["files"].as_array().map(Vec::as_slice).unwrap_or(&[]))),
        "labels" => json!(list("names").iter().map(|n| json!([gguf::quant_label(n), gguf::is_model_file(n), gguf::is_auxiliary(n), gguf::shard_of(n)])).collect::<Vec<_>>()),
        "pick_files" => {
            let files = args["files"].as_array().cloned().unwrap_or_default();
            Value::Object(hf::pick_files(&repo, &files, &args["cls"], args["disk"].as_f64().unwrap_or(0.0), args["budget"].as_f64().unwrap_or(0.0)))
        }
        "benchmarks" => json!(hf::benchmarks_in(&text("card"), &repo)),
        other => json!({"error": format!("unknown op {other}")}),
    }
}
