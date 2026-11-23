//! Beats and tempo of a music track (a port of `analyzer.detect_beats`, which called librosa 1.0's `beat_track`,
//! behind `POST /api/audio/beats`).
//!
//! The method (Ellis 2007, as librosa implements it), on mono sound at 22050 Hz:
//!
//! 1. onset strength: a 128-band mel spectrogram (2048-sample windows every 512 samples) in dB; for every frame the
//!    median over the bands of how much each band got louder since the last frame;
//! 2. tempo: the autocorrelation of that curve in 8-second windows (a tempogram), averaged, weighted by a log-normal
//!    preference around 120 BPM, and the best lag turned into BPM;
//! 3. beats: dynamic programming that picks onset peaks about one beat period apart, then drops weak beats at the
//!    start and end.
//!
//! Every step follows librosa's arithmetic and types (float32 where it used float32, its windows, its padding, its
//! loop bounds). Two steps cannot be made bit-identical: librosa multiplied the spectrogram by the mel filters with
//! BLAS and transformed with pocketfft, whose summation orders are not reproducible here. The results are discrete
//! (beat frames, tempo from fixed lag bins), so tiny differences only matter at near-ties.

use std::path::Path;
use std::sync::Arc;

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde_json::{Value, json};

use crate::config::Config;
use crate::npy;
use crate::util::py_round;

const SR: f64 = 22050.0;
const N_FFT: usize = 2048;
const HOP: usize = 512;
const N_MELS: usize = 128;

/// numpy's `linspace(start, stop, num)` (endpoint included) in float64.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let div = (num - 1) as f64;
    let step = (stop - start) / div;
    let mut y: Vec<f64> = (0..num).map(|k| k as f64 * step + start).collect();
    if num > 1 {
        y[num - 1] = stop;
    }
    y
}

/// scipy's periodic Hann window (`get_window("hann", n, fftbins=True)`): 0.5 + 0.5 cos over linspace(-pi, pi, n + 1),
/// the last point dropped.
fn hann(n: usize) -> Vec<f64> {
    let fac = linspace(-std::f64::consts::PI, std::f64::consts::PI, n + 1);
    fac[..n].iter().map(|f| (0.0 + 0.5 * (0.0 * f).cos()) + 0.5 * f.cos()).collect()
}

/// Slaney-style mel scale (librosa.hz_to_mel / mel_to_hz with htk=False): linear below 1 kHz, logarithmic above.
fn hz_to_mel(f: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_mel = (1000.0 - 0.0) / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if f >= 1000.0 { min_log_mel + (f / 1000.0).ln() / logstep } else { (f - 0.0) / f_sp }
}

fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_mel = (1000.0 - 0.0) / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if m >= min_log_mel { 1000.0 * (logstep * (m - min_log_mel)).exp() } else { 0.0 + f_sp * m }
}

/// librosa.filters.mel(sr, n_fft, n_mels=128, fmax=sr/2, norm="slaney") as float32 weights, one row per band.
fn mel_filters() -> Vec<Vec<f32>> {
    let bins = N_FFT / 2 + 1;
    let fft_step = 1.0 / (N_FFT as f64 * (1.0 / SR));
    let fftfreqs: Vec<f64> = (0..bins).map(|k| k as f64 * fft_step).collect();
    let mel_f: Vec<f64> = linspace(hz_to_mel(0.0), hz_to_mel(SR / 2.0), N_MELS + 2).into_iter().map(mel_to_hz).collect();
    let fdiff: Vec<f64> = mel_f.windows(2).map(|w| w[1] - w[0]).collect();
    (0..N_MELS)
        .map(|i| {
            let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
            fftfreqs
                .iter()
                .map(|&f| {
                    let lower = -(mel_f[i] - f) / fdiff[i];
                    let upper = (mel_f[i + 2] - f) / fdiff[i + 1];
                    let w = (lower.min(upper)).max(0.0) as f32;
                    (f64::from(w) * enorm) as f32
                })
                .collect()
        })
        .collect()
}

/// The onset strength envelope (librosa.onset.onset_strength with aggregate=np.median), one value per frame.
pub fn onset_strength(y: &[f32]) -> Vec<f32> {
    let window: Vec<f64> = hann(N_FFT);
    let mut padded = vec![0.0f32; N_FFT / 2];
    padded.extend_from_slice(y);
    padded.extend(std::iter::repeat_n(0.0f32, N_FFT / 2));
    let frames = 1 + (padded.len() - N_FFT) / HOP;
    let fft = FftPlanner::<f64>::new().plan_fft_forward(N_FFT);
    let bins = N_FFT / 2 + 1;
    let mel = mel_filters();
    // Power spectrum (float32, as librosa stored the complex64 STFT), then mel bands in dB.
    let mut db: Vec<Vec<f32>> = Vec::with_capacity(frames);
    let mut buf = vec![Complex::new(0.0f64, 0.0); N_FFT];
    for t in 0..frames {
        let frame = &padded[t * HOP..t * HOP + N_FFT];
        for (k, slot) in buf.iter_mut().enumerate() {
            *slot = Complex::new(window[k] * f64::from(frame[k]), 0.0);
        }
        fft.process(&mut buf);
        let power: Vec<f32> = buf[..bins]
            .iter()
            .map(|c| {
                let m = (c.re as f32).hypot(c.im as f32);
                m * m
            })
            .collect();
        db.push(
            mel.iter()
                .map(|w| {
                    let s = w.iter().zip(&power).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>() as f32;
                    10.0 * s.max(1e-10).log10()
                })
                .collect(),
        );
    }
    let top = db.iter().flatten().copied().fold(f32::NEG_INFINITY, f32::max) - 80.0;
    db.iter_mut().flatten().for_each(|v| *v = v.max(top));
    // Rise per band since the previous frame, median over bands; three frames of zeros in front (lag + n_fft/2/hop).
    let mut env = vec![0.0f32; 3];
    for t in 1..frames {
        let rises: Vec<f32> = (0..N_MELS).map(|m| (db[t][m] - db[t - 1][m]).max(0.0)).collect();
        env.push(npy::median32(&rises));
    }
    env.truncate(frames);
    env
}

/// The tempo in BPM (librosa.feature.tempo with its defaults: 8 s windows, prior centred on 120 BPM, at most 320).
fn tempo(env: &[f32]) -> f64 {
    let win = ((8.0 * SR) as usize) / HOP;
    let n = env.len();
    let half = win / 2;
    // Linear ramps from 0 up to the edge values on both sides (numpy's "linear_ramp" pad, computed in float64).
    let ramp = |edge: f32, k: usize| (k as f64 * (f64::from(edge) / half as f64) + 0.0) as f32;
    let mut padded: Vec<f32> = (0..half).map(|k| ramp(env[0], k)).collect();
    padded.extend_from_slice(env);
    padded.extend((0..half).map(|j| ramp(env[n - 1], half - 1 - j)));
    let window = hann(win);
    let n_pad = 720; // scipy.fft.next_fast_len(2 * 344 - 1, real=True)
    let mut planner = FftPlanner::<f64>::new();
    let (fwd, inv) = (planner.plan_fft_forward(n_pad), planner.plan_fft_inverse(n_pad));
    let mut sums = vec![Vec::with_capacity(n); win];
    let mut buf = vec![Complex::new(0.0, 0.0); n_pad];
    for t in 0..n {
        buf.iter_mut().for_each(|c| *c = Complex::new(0.0, 0.0));
        for k in 0..win {
            buf[k] = Complex::new(f64::from(padded[t + k]) * window[k], 0.0);
        }
        fwd.process(&mut buf);
        buf.iter_mut().for_each(|c| *c = Complex::new(c.re * c.re + c.im * c.im, 0.0));
        inv.process(&mut buf);
        let ac: Vec<f64> = buf[..win].iter().map(|c| c.re / n_pad as f64).collect();
        let peak = ac.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let length = if peak < f64::MIN_POSITIVE { 1.0 } else { peak };
        for (lag, v) in ac.iter().enumerate() {
            sums[lag].push(v / length);
        }
    }
    let mean: Vec<f64> = sums.iter().map(|s| npy::mean64(s)).collect();
    let bpms: Vec<f64> = (0..win).map(|k| if k == 0 { f64::INFINITY } else { 60.0 * SR / (HOP as f64 * k as f64) }).collect();
    let max_idx = bpms.iter().position(|b| *b < 320.0).unwrap_or(0);
    // np.argmax: the first NaN if there is one, else the first of the largest.
    let mut best = (0usize, f64::NEG_INFINITY);
    for (k, (tg, bpm)) in mean.iter().zip(&bpms).enumerate() {
        let prior = if k < max_idx { f64::NEG_INFINITY } else { -0.5 * ((bpm.log2() - 120f64.log2()) / 1.0).powi(2) };
        let score = (1e6 * tg).ln_1p() + prior;
        if score.is_nan() {
            best = (k, score);
            break;
        }
        if score > best.1 {
            best = (k, score);
        }
    }
    bpms[best.0]
}

/// Beat frames for a tempo (librosa.beat.__beat_tracker with tightness 100 and trimming).
fn track(env: &[f32], bpm: f64) -> Vec<usize> {
    let n = env.len();
    let fpb = (SR / HOP as f64 * 60.0 / bpm).round_ties_even();
    // Onsets divided by their (sample) standard deviation.
    let mean = npy::mean32(env);
    let sq: Vec<f32> = env.iter().map(|x| (x - mean) * (x - mean)).collect();
    let std = ((f64::from(npy::sum(&sq)) / (n - 1) as f64) as f32).sqrt();
    let norm: Vec<f32> = env.iter().map(|x| x / (std + f32::MIN_POSITIVE)).collect();
    // Smooth with a Gaussian one beat wide each side (same-size convolution; librosa's loop bound skips k = i + K/2).
    let window: Vec<f64> = (0..=(2.0 * fpb) as i64).map(|j| (-0.5 * ((j as f64 - fpb) * 32.0 / fpb).powi(2)).exp()).collect();
    let k_len = window.len() as i64;
    let local: Vec<f32> = (0..n as i64)
        .map(|i| {
            let mut acc = 0.0f32;
            for k in (i + k_len / 2 - n as i64 + 1).max(0)..(i + k_len / 2).min(k_len) {
                acc = (f64::from(acc) + window[k as usize] * f64::from(norm[(i + k_len / 2 - k) as usize])) as f32;
            }
            acc
        })
        .collect();
    // The dynamic program: each frame's best predecessor about one period back.
    let thresh = 0.01 * f64::from(local.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    let mut back = vec![-1i64; n];
    let mut cum = vec![0.0f64; n];
    let mut first = true;
    let step_near = (fpb / 2.0).round_ties_even() as i64;
    for i in 0..n {
        let score_i = f64::from(local[i]);
        let (mut best, mut at) = (f64::NEG_INFINITY, -1i64);
        let ii = i as i64;
        let mut loc = ii - step_near;
        while loc > ((ii as f64 - 2.0 * fpb - 1.0) as i64) {
            if loc < 0 {
                break;
            }
            let s = cum[loc as usize] - 100.0 * (((ii - loc) as f64).ln() - fpb.ln()).powi(2);
            if s > best {
                best = s;
                at = loc;
            }
            loc -= 1;
        }
        cum[i] = if at >= 0 { score_i + best } else { score_i };
        if first && score_i < thresh {
            back[i] = -1;
        } else {
            back[i] = at;
            first = false;
        }
    }
    // The last beat: the last local maximum of the score above half the median of all local maxima.
    let is_max: Vec<bool> = (0..n)
        .map(|i| {
            if i == n - 1 {
                n > 1 && cum[i] > cum[i - 1]
            } else {
                i > 0 && cum[i] > cum[i - 1] && cum[i] >= cum[i + 1]
            }
        })
        .collect();
    let mut maxima: Vec<f64> = (0..n).filter(|&i| is_max[i]).map(|i| cum[i]).collect();
    maxima.sort_by(f64::total_cmp);
    let median = match maxima.len() {
        0 => f64::NAN,
        m if m % 2 == 1 => maxima[m / 2],
        m => (maxima[m / 2 - 1] + maxima[m / 2]) / 2.0,
    };
    let threshold = 0.5 * median;
    let mut tail = n as i64 - 1;
    let mut j = n as i64 - 1;
    while j >= 0 {
        if is_max[j as usize] && cum[j as usize] >= threshold {
            tail = j;
            break;
        }
        j -= 1;
    }
    let mut beats = vec![false; n];
    let mut b = tail;
    while b >= 0 {
        beats[b as usize] = true;
        b = back[b as usize];
    }
    // Drop beats at the start and end whose smoothed score is under half the RMS of the beats' smoothed scores.
    let at_beats: Vec<f64> = (0..n).filter(|&i| beats[i]).map(|i| f64::from(local[i])).collect();
    let hann5 = [0.0, 0.5, 1.0, 0.5, 0.0];
    let full: Vec<f64> = (0..at_beats.len() + 4)
        .map(|t| (0..5).filter(|&k| t >= k && t - k < at_beats.len()).fold(0.0, |acc, k| acc + at_beats[t - k] * hann5[k]))
        .collect();
    let smooth = &full[2.min(full.len())..(n + 2).min(full.len())];
    let threshold = if smooth.is_empty() { f64::NAN } else { 0.5 * (smooth.iter().map(|x| x * x).sum::<f64>() / smooth.len() as f64).sqrt() };
    let mut s = 0;
    while s < n && f64::from(local[s]) <= threshold {
        beats[s] = false;
        s += 1;
    }
    let mut e = n as i64 - 1;
    while e >= 0 && f64::from(local[e as usize]) <= threshold {
        beats[e as usize] = false;
        e -= 1;
    }
    (0..n).filter(|&i| beats[i]).collect()
}

/// `{tempo, beats}` for a music file (analyzer.detect_beats): beats in seconds to the millisecond, the first ten
/// minutes at most. Err as Python's exception text.
pub async fn detect(cfg: &Config, path: &Path) -> Result<Value, String> {
    let pcm = crate::analyzer::decode_pcm(cfg, path, SR as usize, 600.0).await?;
    if pcm.len() < SR as usize {
        return Ok(json!({"tempo": 0.0, "beats": []}));
    }
    let env = tokio::task::spawn_blocking(move || onset_strength(&pcm)).await.map_err(|e| e.to_string())?;
    if !env.iter().any(|v| *v != 0.0) {
        return Ok(json!({"tempo": 0.0, "beats": []}));
    }
    let (bpm, frames) = tokio::task::spawn_blocking(move || {
        let bpm = tempo(&env);
        (bpm, track(&env, bpm))
    })
    .await
    .map_err(|e| e.to_string())?;
    let beats: Vec<f64> = frames.iter().map(|&f| py_round((f * HOP) as f64 / SR, 3)).collect();
    Ok(json!({"tempo": py_round(bpm, 1), "beats": beats}))
}

/// `POST /api/audio/beats {path}`.
pub async fn route(axum::extract::State(st): axum::extract::State<Arc<crate::AppState>>, request: axum::extract::Request) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    let guest = crate::media::is_guest(&request);
    let run = async {
        let bytes = axum::body::to_bytes(request.into_body(), 1024 * 1024).await.map_err(|e| crate::util::err(StatusCode::BAD_REQUEST, e.to_string()))?;
        let v = crate::model::check(&crate::util::body_json(&bytes)?, &[crate::model::req("path", crate::model::Kind::Str)])?;
        let p = crate::media::resolve_media_path_as(&st.cfg, v.get("path").and_then(Value::as_str), guest)?;
        let out = detect(&st.cfg, &p).await.map_err(|e| crate::util::err(StatusCode::UNPROCESSABLE_ENTITY, format!("Beat detection failed: {e}")))?;
        Ok::<_, crate::media::ApiError>(axum::Json(out).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_and_scales() {
        let w = hann(8);
        assert!((w[2] - 0.5).abs() < 1e-15 && w[0] == 0.0 && (w[4] - 1.0).abs() < 1e-15);
        assert!((mel_to_hz(hz_to_mel(4321.0)) - 4321.0).abs() < 1e-9);
        // A click every half second (120 BPM) is found at 120 BPM.
        let mut y = vec![0.0f32; 22050 * 12];
        for b in 0..24 {
            for k in 0..200 {
                y[b * 11025 + k] = (1.0 - k as f32 / 200.0) * if k % 2 == 0 { 0.9 } else { -0.9 };
            }
        }
        let env = onset_strength(&y);
        let bpm = tempo(&env);
        assert!((bpm - 120.0).abs() < 3.0, "{bpm}");
        assert!(track(&env, bpm).len() > 15);
    }
}
