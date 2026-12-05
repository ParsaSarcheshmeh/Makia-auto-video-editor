//! The shapes that hide part of a clip (a port of `backend/masks.py`).
//!
//! A mask is a picture the size of the clip's fitted frame: white shows the clip, black hides it, grey is the soft edge.
//! The browser preview (`GET /api/media/mask`) and the export use the same picture, so they agree.
//!
//! How a shape is drawn: (1) a yes/no picture of where the shape is (a formula for circle, rounded rectangle, line and band;
//! a filled outline drawn at 4x and shrunk for heart and star); (2) the signed distance of every pixel to the edge
//! (OpenCV's 5x5 distance transform); (3) alpha = 0.5 + distance / feather, between 0 and 1.
//!
//! Python did steps (1) and (3) with float32 numpy arrays, rounding every operation to 32 bits; this does the same f32
//! steps in the same order, so the pictures are identical.

use std::f64::consts::PI;

#[cfg(feature = "opencv")]
use opencv::core::{self, Mat, Point, Size, Vector};
#[cfg(feature = "opencv")]
use opencv::imgproc;
#[cfg(feature = "opencv")]
use opencv::prelude::*;
use serde_json::{Map, Value};

/// Without OpenCV (Windows and macOS builds) the same descriptions are drawn with a small pure-Rust rasteriser.
// The pure-Rust renderer is the one used without OpenCV (Windows, macOS). On Linux it is compiled for tests only, so
// the parity test below can compare it with OpenCV's exact transform.
#[cfg(any(test, not(feature = "opencv")))]
pub(crate) mod pure;
#[cfg(not(feature = "opencv"))]
pub use pure::{alpha, png};

use crate::util::{py_float, py_truthy};

const SHAPES: &[&str] = &["circle", "rect", "linear", "mirror", "heart", "star"];
#[cfg(feature = "opencv")]
const MAX_SIDE: i64 = 4096;
/// OpenCV's DIST_L2 (Euclidean distance); its value is the same in every OpenCV version, and in OpenCV 5 the named
/// constant lives in a module this program does not otherwise need.
#[cfg(feature = "opencv")]
const DIST_L2: i32 = 2;

/// A cleaned mask description (masks.clean).
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub shape: String,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub rotation: f64,
    pub feather: f64,
    pub radius: f64,
    pub invert: bool,
}

fn num(v: Option<&Value>, default: f64, lo: f64, hi: f64) -> f64 {
    match v.and_then(py_float) {
        Some(x) if x.is_finite() => x.min(hi).max(lo),
        _ => default,
    }
}

pub fn clean(spec: Option<&Map<String, Value>>) -> Spec {
    let empty = Map::new();
    let s = spec.unwrap_or(&empty);
    let shape = s.get("shape").and_then(Value::as_str).filter(|x| SHAPES.contains(x)).unwrap_or("circle").to_owned();
    Spec {
        shape,
        x: num(s.get("x"), 50.0, -100.0, 200.0),
        y: num(s.get("y"), 50.0, -100.0, 200.0),
        w: num(s.get("w"), 60.0, 1.0, 400.0),
        h: num(s.get("h"), 60.0, 1.0, 400.0),
        rotation: num(s.get("rotation"), 0.0, -360.0, 360.0),
        feather: num(s.get("feather"), 6.0, 0.0, 100.0),
        radius: num(s.get("radius"), 0.0, 0.0, 100.0),
        invert: s.get("invert").is_some_and(py_truthy),
    }
}

/// Outline points of a heart or star (masks._outline), as float32 like the numpy array Python built.
pub(crate) fn outline(shape: &str, cx: f64, cy: f64, rw: f64, rh: f64, turn: f64) -> Vec<(f32, f32)> {
    let mut pts: Vec<(f64, f64)> = Vec::new();
    if shape == "star" {
        for i in 0..10 {
            let r = if i % 2 == 0 { 1.0 } else { 0.4 };
            let a = -PI / 2.0 + i as f64 * PI / 5.0;
            pts.push((a.cos() * r, a.sin() * r + 0.025));
        }
    } else {
        for i in 0..160 {
            let t = i as f64 / 160.0 * 2.0 * PI;
            let x = 16.0 * t.sin().powi(3);
            let y = -(13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos());
            pts.push((x / 17.0, (y + 2.6) / 15.5));
        }
    }
    let (c, s) = (turn.cos(), turn.sin());
    pts.iter()
        .map(|(x, y)| {
            let (u, v) = (x * rw, y * rh);
            ((cx + u * c - v * s) as f32, (cy + u * s + v * c) as f32)
        })
        .collect()
}

/// Where the shape is: a 0/1 byte per pixel (masks._inside).
#[cfg(feature = "opencv")]
fn inside(s: &Spec, width: i32, height: i32) -> opencv::Result<Vec<u8>> {
    let (wf, hf) = (f64::from(width), f64::from(height));
    let cx = s.x / 100.0 * wf;
    let cy = s.y / 100.0 * hf;
    let rw = (s.w / 100.0 * wf / 2.0).max(0.5);
    let rh = (s.h / 100.0 * hf / 2.0).max(0.5);
    let turn = s.rotation.to_radians();
    let n = (width * height) as usize;
    if s.shape == "heart" || s.shape == "star" {
        let big = Mat::new_rows_cols_with_default(height * 4, width * 4, core::CV_8UC1, core::Scalar::all(0.0))?;
        let mut big = big;
        let pts: Vector<Point> = outline(&s.shape, cx, cy, rw, rh, turn)
            .into_iter()
            .map(|(x, y)| Point::new((x * 4.0).round_ties_even() as i32, (y * 4.0).round_ties_even() as i32))
            .collect();
        let mut polys: Vector<Vector<Point>> = Vector::new();
        polys.push(pts);
        imgproc::fill_poly(&mut big, &polys, core::Scalar::all(255.0), imgproc::LINE_8, 0, Point::new(0, 0))?;
        let mut small = Mat::default();
        imgproc::resize(&big, &mut small, Size::new(width, height), 0.0, 0.0, imgproc::INTER_AREA)?;
        return Ok(small.data_bytes()?.iter().map(|&v| u8::from(v >= 128)).collect());
    }
    let (c, sn) = ((-turn).cos() as f32, (-turn).sin() as f32);
    let (cx, cy, rw32, rh32) = (cx as f32, cy as f32, rw as f32, rh as f32);
    let r = (rw.min(rh) * s.radius / 100.0) as f32;
    let mut out = Vec::with_capacity(n);
    for y in 0..height {
        let dy = y as f32 + 0.5f32 - cy;
        for x in 0..width {
            let dx = x as f32 + 0.5f32 - cx;
            let u = dx * c - dy * sn;
            let v = dx * sn + dy * c;
            let yes = match s.shape.as_str() {
                "circle" => {
                    let (a, b) = (u / rw32, v / rh32);
                    a * a + b * b <= 1.0
                }
                "rect" => {
                    let qx = u.abs() - rw32 + r;
                    let qy = v.abs() - rh32 + r;
                    qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r <= 0.0
                }
                "linear" => v <= 0.0,
                _ => v.abs() <= rh32,
            };
            out.push(u8::from(yes));
        }
    }
    Ok(out)
}

/// The mask as 8-bit values, 255 = the clip shows (masks.alpha).
#[cfg(feature = "opencv")]
pub fn alpha(spec: &Spec, width: i64, height: i64) -> opencv::Result<(i32, i32, Vec<u8>)> {
    let (w, h) = (width.clamp(2, MAX_SIDE) as i32, height.clamp(2, MAX_SIDE) as i32);
    let ins = inside(spec, w, h)?;
    let mask = Mat::new_rows_cols_with_data(h, w, &ins)?.try_clone()?;
    let flipped: Vec<u8> = ins.iter().map(|&v| 1 - v).collect();
    let outside = Mat::new_rows_cols_with_data(h, w, &flipped)?.try_clone()?;
    let (mut d_in, mut d_out) = (Mat::default(), Mat::default());
    imgproc::distance_transform(&mask, &mut d_in, DIST_L2, 5, core::CV_32F)?;
    imgproc::distance_transform(&outside, &mut d_out, DIST_L2, 5, core::CV_32F)?;
    let (di, dout) = (d_in.data_typed::<f32>()?, d_out.data_typed::<f32>()?);
    let feather = (spec.feather / 100.0 * f64::from(w.min(h))).max(1.0) as f32;
    let values = ins
        .iter()
        .enumerate()
        .map(|(i, &yes)| {
            let signed = if yes == 1 { di[i] - 0.5f32 } else { -(dout[i] - 0.5f32) };
            let mut a = (0.5f32 + signed / feather).clamp(0.0, 1.0);
            if spec.invert {
                a = 1.0f32 - a;
            }
            (a * 255.0f32).round_ties_even() as u8
        })
        .collect();
    Ok((w, h, values))
}

/// The mask as a PNG whose alpha channel is the mask (white everywhere), for the CSS mask and for ffmpeg.
#[cfg(feature = "opencv")]
pub fn png(spec: &Spec, width: i64, height: i64) -> opencv::Result<Vec<u8>> {
    let (w, h, a) = alpha(spec, width, height)?;
    let rgba: Vec<u8> = a.iter().flat_map(|&v| [255, 255, 255, v]).collect();
    let img = Mat::new_rows_cols_with_data(h, w * 4, &rgba)?.reshape(4, h)?.try_clone()?;
    let mut buf: Vector<u8> = Vector::new();
    opencv::imgcodecs::imencode(".png", &img, &mut buf, &Vector::new())?;
    Ok(buf.to_vec())
}

/// Size of a src_w x src_h picture fitted inside the frame, both sides even (shared by the export and the mask).
pub fn fitted_size(src_w: i64, src_h: i64, frame_w: i64, frame_h: i64) -> (i64, i64) {
    let s = (frame_w as f64 / src_w.max(1) as f64).min(frame_h as f64 / src_h.max(1) as f64);
    let w = (crate::util::py_round_int(src_w as f64 * s / 2.0) * 2).max(2);
    let h = (crate::util::py_round_int(src_h as f64 * s / 2.0) * 2).max(2);
    (w.min(frame_w + frame_w % 2), h.min(frame_h + frame_h % 2))
}

/// FastAPI's reading of a bool query value (pydantic): true/false, 1/0, yes/no, on/off, t/f, y/n.
fn query_bool(v: &str) -> Option<bool> {
    match v.trim().to_lowercase().as_str() {
        "1" | "true" | "t" | "yes" | "y" | "on" => Some(true),
        "0" | "false" | "f" | "no" | "n" | "off" => Some(false),
        _ => None,
    }
}

/// GET /api/media/mask?shape=&x=&y=&w=&h=&rotation=&feather=&radius=&invert=&width=&height=
pub async fn route(axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let mut problems = Vec::new();
    let mut spec = Map::new();
    spec.insert("shape".into(), Value::String(q.get("shape").cloned().unwrap_or_else(|| "circle".into())));
    for (k, d) in [("x", 50.0), ("y", 50.0), ("w", 60.0), ("h", 60.0), ("rotation", 0.0), ("feather", 6.0), ("radius", 0.0)] {
        let v = match q.get(k) {
            None => d,
            Some(t) => match t.trim().parse::<f64>() {
                Ok(f) => f,
                Err(_) => {
                    let msg = "Input should be a valid number, unable to parse string as a number";
                    problems.push(crate::media::problem("float_parsing", serde_json::json!(["query", k]), msg, serde_json::json!(t)));
                    d
                }
            },
        };
        spec.insert(k.into(), serde_json::json!(v));
    }
    let invert = match q.get("invert") {
        None => false,
        Some(t) => query_bool(t).unwrap_or_else(|| {
            problems.push(crate::media::problem(
                "bool_parsing",
                serde_json::json!(["query", "invert"]),
                "Input should be a valid boolean, unable to interpret input",
                serde_json::json!(t),
            ));
            false
        }),
    };
    spec.insert("invert".into(), Value::Bool(invert));
    let mut size = |k: &str, d: i64| match q.get(k) {
        None => d,
        Some(t) => t.trim().parse::<i64>().unwrap_or_else(|_| {
            problems.push(crate::media::problem(
                "int_parsing",
                serde_json::json!(["query", k]),
                "Input should be a valid integer, unable to parse string as an integer",
                serde_json::json!(t),
            ));
            d
        }),
    };
    let (width, height) = (size("width", 270).clamp(8, 1080), size("height", 480).clamp(8, 1920));
    if !problems.is_empty() {
        return crate::media::ApiError::invalid(problems).into_response();
    }
    let spec = clean(Some(&spec));
    match tokio::task::spawn_blocking(move || png(&spec, width, height)).await {
        Ok(Ok(bytes)) => {
            ([(axum::http::header::CONTENT_TYPE, "image/png"), (axum::http::header::CACHE_CONTROL, "public, max-age=3600")], bytes)
                .into_response()
        }
        Ok(Err(e)) => crate::media::ApiError::new(axum::http::StatusCode::INTERNAL_SERVER_ERROR, format!("could not draw the mask: {e}"))
            .into_response(),
        Err(e) => crate::media::ApiError::new(axum::http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

#[cfg(test)]
mod tests {
    // The only test here compares against OpenCV, so without that feature the module is empty.
    #[cfg(feature = "opencv")]
    use super::*;

    /// The pure renderer (Windows and macOS) must draw what OpenCV draws on Linux, so a mask looks the same wherever the
    /// studio runs. A couple of values of difference are allowed at a soft edge; a shape in the wrong place is not.
    #[cfg(feature = "opencv")]
    #[test]
    fn the_pure_renderer_matches_opencv() {
        let mut specs = Vec::new();
        for shape in SHAPES {
            let mut m = Map::new();
            m.insert("shape".into(), Value::String((*shape).into()));
            m.insert("feather".into(), Value::from(8.0));
            specs.push(clean(Some(&m)));
        }
        let mut rounded = Map::new();
        rounded.insert("shape".into(), Value::String("rect".into()));
        rounded.insert("radius".into(), Value::from(40.0));
        rounded.insert("rotation".into(), Value::from(20.0));
        rounded.insert("invert".into(), Value::Bool(true));
        specs.push(clean(Some(&rounded)));

        for spec in specs {
            // The shape itself must land on the same pixels (a handful of edge pixels may round differently).
            let a = inside(&spec, 120, 80).expect("OpenCV draws");
            let b = pure::inside(&spec, 120, 80);
            let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            assert!(differ * 100 <= a.len(), "{} differs on {differ} of {} pixels", spec.shape, a.len());
            // The soft edge may differ slightly: OpenCV's 5x5 transform approximates the distance, this one is exact.
            let (w, h, opencv) = alpha(&spec, 120, 80).expect("OpenCV draws");
            let (pw, ph, pure) = pure::alpha(&spec, 120, 80).expect("the pure renderer draws");
            assert_eq!((w, h), (pw, ph));
            let sum: u64 = opencv.iter().zip(&pure).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
            let mean = sum as f64 / opencv.len() as f64;
            assert!(mean < 1.0, "{} differs by {mean} on average", spec.shape);
        }
    }
}
