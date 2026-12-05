//! Pure-Rust mask rendering for builds without OpenCV. The shape equations are the same as in `masks.rs`; only the
//! rasteriser and the distance transform differ, so a Windows or macOS studio draws the same masks as the Linux one.
//!
//! The distance transform is the exact Euclidean one by Felzenszwalb and Huttenlocher (a parabola envelope per row
//! and column), not an approximation: a feathered edge has the same width as OpenCV's 5x5 transform to the pixel.

use std::io;

use crate::masks::Spec;

const MAX_SIDE: i64 = 4096;

fn point_in(poly: &[(f32, f32)], x: f32, y: f32) -> bool {
    let mut inside = false;
    let mut i = 0;
    let mut j = poly.len() - 1;
    while i < poly.len() {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi {
            inside = !inside;
        }
        j = i;
        i += 1;
    }
    inside
}

/// Where the shape is: a 0/1 byte per pixel, at 4x resolution and averaged back for the two polygon shapes.
pub(super) fn inside(s: &Spec, width: i32, height: i32) -> Vec<u8> {
    let (wf, hf) = (f64::from(width), f64::from(height));
    let cx = s.x / 100.0 * wf;
    let cy = s.y / 100.0 * hf;
    let rw = (s.w / 100.0 * wf / 2.0).max(0.5);
    let rh = (s.h / 100.0 * hf / 2.0).max(0.5);
    let turn = s.rotation.to_radians();
    let (c, sn) = ((-turn).cos() as f32, (-turn).sin() as f32);

    if s.shape == "heart" || s.shape == "star" {
        // OpenCV fills at 4x and shrinks with INTER_AREA. Four samples per axis give the same coverage to a pixel.
        let poly = crate::masks::outline(&s.shape, cx, cy, rw, rh, turn);
        let mut out = Vec::with_capacity((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let mut hits = 0;
                for dy in 0..4 {
                    for dx in 0..4 {
                        let px = x as f32 + (dx as f32 + 0.5) / 4.0;
                        let py = y as f32 + (dy as f32 + 0.5) / 4.0;
                        if point_in(&poly, px, py) {
                            hits += 1;
                        }
                    }
                }
                out.push(u8::from(hits >= 8));
            }
        }
        return out;
    }

    let (cx, cy, rw32, rh32) = (cx as f32, cy as f32, rw as f32, rh as f32);
    let r = (rw.min(rh) * s.radius / 100.0) as f32;
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let dy = y as f32 + 0.5 - cy;
        for x in 0..width {
            let dx = x as f32 + 0.5 - cx;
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
    out
}

/// Squared distance of every point to the nearest position whose `binary` is zero, in one dimension.
/// `f` is 0 at a zero position and a large sentinel elsewhere; the parabola envelope is built in O(n).
fn edt_1d(f: &[f64], n: usize) -> Vec<f64> {
    const INF: f64 = f64::MAX / 4.0;
    let mut d = vec![0.0; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0.0; n + 1];
    let mut k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for q in 1..n {
        let mut s = ((f[q] + q as f64 * q as f64) - (f[v[k]] + v[k] as f64 * v[k] as f64)) / (2.0 * (q as f64 - v[k] as f64));
        while s <= z[k] {
            k -= 1;
            s = ((f[q] + q as f64 * q as f64) - (f[v[k]] + v[k] as f64 * v[k] as f64)) / (2.0 * (q as f64 - v[k] as f64));
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF;
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        d[q] = (q as f64 - v[k] as f64).powi(2) + f[v[k]];
    }
    d
}

/// Euclidean distance, in pixels, from each cell to the nearest cell holding `target`.
fn distance(binary: &[u8], w: usize, h: usize, target: u8) -> Vec<f32> {
    const INF: f64 = f64::MAX / 4.0;
    let mut f = vec![0.0; w * h];
    for (at, &bit) in binary.iter().enumerate() {
        f[at] = if bit == target { 0.0 } else { INF };
    }
    for y in 0..h {
        let row = edt_1d(&f[y * w..(y + 1) * w], w);
        f[y * w..(y + 1) * w].copy_from_slice(&row);
    }
    let mut column = vec![0.0; h];
    for x in 0..w {
        for y in 0..h {
            column[y] = f[y * w + x];
        }
        let out = edt_1d(&column, h);
        for y in 0..h {
            f[y * w + x] = out[y];
        }
    }
    f.into_iter().map(|v| v.sqrt() as f32).collect()
}

/// The mask as 8-bit values, 255 = the clip shows.
pub fn alpha(spec: &Spec, width: i64, height: i64) -> io::Result<(i32, i32, Vec<u8>)> {
    let (w, h) = (width.clamp(2, MAX_SIDE) as i32, height.clamp(2, MAX_SIDE) as i32);
    let ins = inside(spec, w, h);
    let flipped: Vec<u8> = ins.iter().map(|&v| 1 - v).collect();
    let (ws, hs) = (w as usize, h as usize);
    let d_in = distance(&ins, ws, hs, 0);
    let d_out = distance(&flipped, ws, hs, 0);
    let feather = (spec.feather / 100.0 * f64::from(w.min(h))).max(1.0) as f32;
    let values: Vec<u8> = ins
        .iter()
        .enumerate()
        .map(|(i, &yes)| {
            let signed = if yes == 1 { d_in[i] - 0.5 } else { -(d_out[i] - 0.5) };
            let mut a = (0.5 + signed / feather).clamp(0.0, 1.0);
            if spec.invert {
                a = 1.0 - a;
            }
            (a * 255.0).round_ties_even() as u8
        })
        .collect();
    Ok((w, h, values))
}

/// The same mask as a PNG whose alpha channel is the mask (white everywhere).
pub fn png(spec: &Spec, width: i64, height: i64) -> io::Result<Vec<u8>> {
    let (w, h, a) = alpha(spec, width, height)?;
    let mut rgba = Vec::with_capacity(a.len() * 4);
    for &v in &a {
        rgba.extend_from_slice(&[255, 255, 255, v]);
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, w as u32, h as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(io::Error::other)?;
        writer.write_image_data(&rgba).map_err(io::Error::other)?;
    }
    Ok(out)
}
