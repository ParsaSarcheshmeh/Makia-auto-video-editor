//! Speech noise removal and sound clean-up (a port of `backend/audio_restorer.py`).
//!
//! Two denoisers: the AI one (ffmpeg's `arnndn`, an RNNoise network trained on speech at 48 kHz, used when its model
//! file is present) and the classic one (`afftdn`, an FFT denoiser, with `adeclick` / `adeclip`). The channel count is
//! never changed: a voice lift is a narrow EQ boost, because `dialoguenhance` turns stereo into three channels.
//!
//! * `build_audio_filters(cfg)`: the `-af` chain for an enhancement config (`cfg.audio`), or None when sound is off.
//! * `measure_noise_profile(samples)`: how noisy a recording is, judged on its quietest 15 % of 50 ms windows.
//! * `suggest(...)`: the clean-up the quality report proposes from those numbers and the loudness.
//! * `GET /api/audio/capabilities` and `POST /api/audio/preview` (a short restored WAV to compare with the original).

use std::path::{Path, PathBuf};

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde_json::{Map, Value, json};

use crate::npy;
use crate::util::{py_clamp, py_round, py_str, py_to_float, py_truthy};

const RNNOISE_RATE: u32 = 48000;

/// The RNNoise model to use: the project's copy first, then the user's (each must be a real file over 1 KB).
pub fn find_rnnoise_model(root: &Path) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    [root.join("models/rnnoise/sh.rnnn"), home.join(".local/share/rnnoise/sh.rnnn")]
        .into_iter()
        .find(|p| std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 1024))
}

pub fn ai_denoise_available(root: &Path) -> bool {
    find_rnnoise_model(root).is_some()
}

/// A path written inside an ffmpeg filter option (`\`, `:`, `'`, `,`, `[`, `]` escaped).
pub fn escape_filter_path(path: &Path) -> String {
    let mut out = String::new();
    for ch in path.to_string_lossy().chars() {
        if matches!(ch, '\\' | ':' | '\'' | ',' | '[' | ']') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// `float(cfg.get(key, default))`.
fn get_float(cfg: &Map<String, Value>, key: &str, default: f64) -> Result<f64, String> {
    cfg.get(key).map_or(Ok(default), py_to_float)
}

/// `float(cfg.get(key, 0) or 0)`.
fn get_float_or_zero(v: Option<&Value>) -> Result<f64, String> {
    match v {
        Some(x) if py_truthy(x) => py_to_float(x),
        _ => Ok(0.0),
    }
}

/// The audio filter chain for an enhancement config (audio_restorer.build_audio_filters). Order: resample to the model
/// rate, AI or FFT denoise, click and clip repair, rumble cut, presence EQ, voice lift, compression, loudness, limiter.
pub fn build_audio_filters(root: &Path, cfg: &Value) -> Result<Option<String>, String> {
    let empty = Map::new();
    let audio = match cfg.get("audio").filter(|a| py_truthy(a)) {
        None => &empty,
        Some(Value::Object(m)) => m,
        Some(other) => return Err(format!("'{}' object has no attribute 'get'", crate::util::py_type_name(other))),
    };
    if !audio.get("enabled").is_some_and(py_truthy) {
        return Ok(None);
    }
    let mut filters: Vec<String> = Vec::new();
    let denoise = audio.get("denoise").is_some_and(py_truthy);
    let mut engine = audio.get("denoise_engine").filter(|v| py_truthy(v)).map_or_else(|| "ai".to_owned(), py_str).to_lowercase();
    let strength = py_clamp(get_float(audio, "denoise_strength", 0.75)?, 0.05, 1.0);
    if denoise && engine == "ai" {
        match find_rnnoise_model(root) {
            Some(model) => {
                // RNNoise is trained at 48 kHz. mix=1 is fully denoised, mix=-1 is the raw sound.
                let mix = py_clamp(strength * 2.0 - 1.0, -1.0, 1.0);
                filters.push(format!("aresample={RNNOISE_RATE}"));
                filters.push(format!("arnndn=m='{}':mix={mix:.3}", escape_filter_path(&model)));
            }
            None => engine = "classic".into(),
        }
    }
    if denoise && engine != "ai" {
        // afftdn's nr is dB of suppression; 0.05..1.0 maps to about 4..28 dB.
        let nr = py_clamp(4.0 + strength * 24.0, 0.5, 40.0);
        let floor = py_clamp(get_float(audio, "noise_floor", -50.0)?, -80.0, -20.0);
        filters.push(format!("afftdn=nr={nr:.1}:nf={floor:.1}:tn=1:om=o"));
    }
    let on = |k: &str, default: bool| audio.get(k).map_or(default, py_truthy);
    if denoise && on("declick", true) {
        filters.push("adeclick=w=55:o=75:t=2".into());
    }
    if denoise && on("declip", true) {
        filters.push("adeclip=w=55:o=75:m=1".into());
    }
    let highpass = get_float_or_zero(audio.get("highpass_hz"))?;
    if highpass > 0.0 {
        filters.push(format!("highpass=f={:.0}", py_clamp(highpass, 20.0, 300.0)));
    }
    let presence = get_float_or_zero(Some(audio.get("presence_db").unwrap_or_else(|| audio.get("treble_boost_db").unwrap_or(&Value::Null))))?;
    if presence > 0.0 {
        filters.push(format!("equalizer=f=3200:t=q:w=1.1:g={:.1}", py_clamp(presence, 0.0, 8.0)));
    }
    let dialogue = get_float_or_zero(audio.get("dialogue_enhance"))?;
    if dialogue > 0.0 {
        filters.push(format!("equalizer=f=1800:t=q:w=1.4:g={:.1}", py_clamp(dialogue * 1.6, 0.0, 5.0)));
    }
    if on("compressor", false) {
        filters.push("acompressor=threshold=0.089:ratio=3:attack=12:release=180:makeup=1.5".into());
    }
    if on("loudnorm", false) {
        let target = py_clamp(get_float(audio, "target_lufs", -14.0)?, -24.0, -9.0);
        filters.push(format!("loudnorm=I={target:.1}:LRA=7:TP=-1.5"));
    }
    if denoise || on("compressor", false) || on("loudnorm", false) {
        filters.push("alimiter=limit=0.95:level=false".into());
    }
    Ok(if filters.is_empty() { None } else { Some(filters.join(",")) })
}

/// Mean power of the spectrum between `lo` and `hi` Hz (audio_restorer._band_energy, numpy's rfft and rfftfreq).
fn band_energy(planner: &mut FftPlanner<f64>, samples: &[f64], rate: f64, lo: f64, hi: f64) -> f64 {
    let n = samples.len();
    if n < 64 || hi <= lo {
        return 0.0;
    }
    let mut buf: Vec<Complex<f64>> = samples.iter().map(|&x| Complex::new(x, 0.0)).collect();
    planner.plan_fft_forward(n).process(&mut buf);
    let step = 1.0 / (n as f64 * (1.0 / rate));
    let band: Vec<f64> = (0..n / 2 + 1)
        .filter(|&k| {
            let f = k as f64 * step;
            f >= lo && f < hi
        })
        .map(|k| {
            let a = buf[k].re.hypot(buf[k].im);
            a * a
        })
        .collect();
    if band.is_empty() { 0.0 } else { npy::mean64(&band) }
}

/// How noisy a mono recording is (audio_restorer.measure_noise_profile). Speech lives mostly in 300 Hz to 3.4 kHz;
/// energy above 6 kHz and below 80 Hz in the quietest windows is taken as the noise floor.
pub fn measure_noise_profile(data: &[f64], rate: u32) -> Value {
    if data.len() < (rate / 4) as usize {
        return json!({"noise_floor_db": -60.0, "hiss_ratio": 0.0, "rumble_ratio": 0.0, "noise_score": 0.0});
    }
    let rate_f = f64::from(rate);
    let window = ((rate_f * 0.05) as usize).max(1);
    let frames: Vec<&[f64]> = data[..data.len() / window * window].chunks_exact(window).collect();
    let rms: Vec<f64> = frames.iter().map(|w| (npy::mean64(&w.iter().map(|x| x * x).collect::<Vec<_>>()) + 1e-12).sqrt()).collect();
    let quiet_count = ((rms.len() as f64 * 0.15) as usize).max(1);
    let mut order: Vec<usize> = (0..rms.len()).collect();
    order.sort_by(|&a, &b| rms[a].total_cmp(&rms[b]));
    let quiet: Vec<f64> = order[..quiet_count].iter().flat_map(|&i| frames[i].iter().copied()).collect();
    let noise_rms = (npy::mean64(&quiet.iter().map(|x| x * x).collect::<Vec<_>>()) + 1e-12).sqrt();
    let floor_db = 20.0 * crate::util::py_max(noise_rms, 1e-9).log10();
    let top = crate::util::py_min(16000.0, rate_f / 2.0 - 1.0);
    let mut planner = FftPlanner::new();
    let speech = band_energy(&mut planner, &quiet, rate_f, 300.0, 3400.0);
    let hiss = band_energy(&mut planner, &quiet, rate_f, 6000.0, top);
    let rumble = band_energy(&mut planner, data, rate_f, 20.0, 80.0);
    let total = band_energy(&mut planner, data, rate_f, 20.0, top);
    let hiss_ratio = hiss / (speech + 1e-9);
    let rumble_ratio = rumble / (total + 1e-9);
    // -55 dB is a quiet booth, -28 dB is obvious room noise or hiss.
    let floor_score = py_clamp((floor_db + 55.0) / 27.0 * 100.0, 0.0, 100.0);
    let hiss_score = py_clamp(hiss_ratio * 180.0, 0.0, 100.0);
    let noise_score = py_clamp(floor_score * 0.65 + hiss_score * 0.35, 0.0, 100.0);
    json!({
        "noise_floor_db": py_round(floor_db, 1),
        "hiss_ratio": py_round(hiss_ratio, 4),
        "rumble_ratio": py_round(rumble_ratio, 4),
        "noise_score": py_round(noise_score, 1),
    })
}

/// The restoration config the UI can apply, from the measured noise and loudness (suggest_audio_enhancement).
pub fn suggest(root: &Path, noise_score: f64, noise_floor_db: f64, rumble: f64, loudness_status: &str, lufs: f64) -> Value {
    let needs_denoise = noise_score >= 28.0;
    let strength = if noise_score >= 70.0 {
        0.9
    } else if noise_score >= 50.0 {
        0.75
    } else if needs_denoise {
        0.6
    } else {
        0.45
    };
    let needs_loudnorm = matches!(loudness_status, "quiet" | "loud" | "clipping") || lufs < -18.0 || lufs > -11.0;
    let ai = ai_denoise_available(root);
    json!({
        "enabled": true,
        "denoise": needs_denoise,
        "denoise_engine": if ai { "ai" } else { "classic" },
        "denoise_strength": strength,
        "declick": needs_denoise,
        "declip": loudness_status == "clipping",
        "highpass_hz": if rumble > 0.08 { 90 } else if needs_denoise { 70 } else { 0 },
        "presence_db": if needs_denoise { 2.0 } else { 1.0 },
        "dialogue_enhance": if needs_denoise { 1.0 } else { 0.0 },
        "compressor": true,
        "loudnorm": needs_loudnorm,
        "target_lufs": -14.0,
        "noise_score": noise_score,
        "noise_floor_db": noise_floor_db,
        "ai_available": ai,
    })
}

/// Writes the restored stretch of sound to `out` (audio_restorer.restore_audio_preview). Err(None) is a bad config
/// (Python failed outside its own error, a bare 500), Err(Some(text)) is ffmpeg failing.
pub async fn restore_preview(cfg: &crate::config::Config, video: &Path, out: &Path, acfg: &Value, start: f64, duration: f64) -> Result<(), Option<String>> {
    let video = video.canonicalize().map_err(|_| None)?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| Some(e.to_string()))?;
    }
    let af = build_audio_filters(&cfg.root, acfg).map_err(|_| None)?;
    let (ss, t, v, o) = (format!("{:.3}", crate::util::py_max(0.0, start)), format!("{:.3}", crate::util::py_max(0.5, duration)), video.to_string_lossy().into_owned(), out.to_string_lossy().into_owned());
    let mut args = vec!["-y", "-hide_banner", "-ss", &ss, "-t", &t, "-i", &v, "-vn"];
    if let Some(a) = &af {
        args.extend(["-af", a]);
    }
    args.extend(["-c:a", "pcm_s16le", &o]);
    let res = crate::tools::run(&cfg.root, "ffmpeg", &args, std::time::Duration::from_secs(60)).await;
    if res.stderr.starts_with("ffmpeg took longer than") {
        return Err(None);
    }
    if !res.ok || !out.exists() {
        let lines: Vec<&str> = res.stderr.lines().collect();
        return Err(Some(format!("Audio preview failed:\n{}", lines[lines.len().saturating_sub(12)..].join("\n"))));
    }
    Ok(())
}

/// `GET /api/audio/capabilities`: whether the AI denoiser can run here.
pub async fn capabilities(axum::extract::State(st): axum::extract::State<std::sync::Arc<crate::AppState>>) -> axum::Json<Value> {
    let ai = ai_denoise_available(&st.cfg.root);
    axum::Json(json!({"ai_denoise": ai, "engines": if ai { json!(["ai", "classic"]) } else { json!(["classic"]) }, "model": "rnnoise"}))
}

/// `POST /api/audio/preview {video_path, config, start_sec, duration_sec}`: a short restored WAV in `cache/` so the
/// studio can compare the clean-up with the original, plus the filter chain it used.
pub async fn preview_route(axum::extract::State(st): axum::extract::State<std::sync::Arc<crate::AppState>>, request: axum::extract::Request) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use crate::model::{Kind, f, req};
    let guest = crate::media::is_guest(&request);
    let run = async {
        let bytes = axum::body::to_bytes(request.into_body(), 16 * 1024 * 1024).await.map_err(|e| crate::util::err(StatusCode::BAD_REQUEST, e.to_string()))?;
        let fields = [req("video_path", Kind::Str), req("config", Kind::DictAny), f("start_sec", Kind::Float, json!(1.0)), f("duration_sec", Kind::Float, json!(8.0))];
        let v = crate::model::check(&crate::util::body_json(&bytes)?, &fields)?;
        let p = crate::media::resolve_media_path_as(&st.cfg, v.get("video_path").and_then(Value::as_str), guest)?;
        let meta = crate::quality::probe_metadata(&st.cfg, &p).await.map_err(|e| crate::util::err(StatusCode::UNPROCESSABLE_ENTITY, format!("Cannot probe audio: {e}")))?;
        if !meta.has_audio {
            return Err(crate::util::err(StatusCode::BAD_REQUEST, "Video has no audio stream"));
        }
        crate::enhancer::prune_cache_artifacts(&st.cfg.cache);
        let out = st.cfg.cache.join(format!("audio_preview_{}.wav", crate::util::random_id(8)));
        let acfg = v.get("config").cloned().unwrap_or(Value::Null);
        let length = crate::util::py_min(20.0, crate::util::py_max(1.0, v["duration_sec"].as_f64().unwrap_or(8.0)));
        match restore_preview(&st.cfg, &p, &out, &acfg, v["start_sec"].as_f64().unwrap_or(1.0), length).await {
            Ok(()) => {}
            Err(Some(text)) => return Err(crate::util::err(StatusCode::INTERNAL_SERVER_ERROR, text)),
            Err(None) => return Ok((StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error").into_response()),
        }
        let graph = build_audio_filters(&st.cfg.root, &acfg).ok().flatten().unwrap_or_default();
        let name = out.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok::<_, crate::media::ApiError>(axum::Json(json!({"preview_url": format!("/api/cache/{name}"), "preview_path": out.to_string_lossy(), "filtergraph": graph})).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_chain() {
        let root = Path::new("/nonexistent");
        assert_eq!(build_audio_filters(root, &json!({"audio": {"enabled": false}})).unwrap(), None);
        let cfg = json!({"audio": {"enabled": true, "denoise": true, "denoise_engine": "AI", "denoise_strength": 0.5, "highpass_hz": 500, "loudnorm": 1}});
        // No model under this root and (in the test) maybe none at home either: the classic denoiser or RNNoise.
        let chain = build_audio_filters(root, &cfg).unwrap().unwrap();
        assert!(chain.contains("highpass=f=300") && chain.contains("loudnorm=I=-14.0:LRA=7:TP=-1.5") && chain.ends_with("alimiter=limit=0.95:level=false"));
        assert!(build_audio_filters(root, &json!({"audio": {"enabled": true, "denoise_strength": null}})).is_err());
        assert_eq!(escape_filter_path(Path::new("/a:b/c'd,[e]")), "/a\\:b/c\\'d\\,\\[e\\]");
    }
}
