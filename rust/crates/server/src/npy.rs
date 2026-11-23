//! numpy's arithmetic, step for step, so measurements ported from Python come out with the same last bits.
//!
//! The studio's Python measured pictures and sound with numpy, and the UI shows those numbers and compares them with
//! thresholds. A plain Rust sum adds left to right, numpy does not, and in float32 the order changes the result. The
//! rules here were checked against numpy 2.5 (the studio's):
//!
//! * a sum over a contiguous array is numpy's pairwise sum (`pairwise`): eight running sums for runs up to 128 values,
//!   split in halves (on a multiple of 8) above that. A reduction starts from 0.0, so a -0.0 total becomes 0.0.
//!   (A strided view is different: numpy copies whole rows into 8192-value buffers and adds the buffers in turn. No
//!   ported code sums a view yet; copy first, as the Python did with `astype`.)
//! * `np.mean` of float32 divides the float32 sum by the count as float64 (the count is an `np.intp`, which is not a
//!   "weak" Python int) and rounds back to float32. `np.var` is the mean of the float32 squares of `x - mean`.
//! * `np.percentile` (linear) finds the index as `(n - 1) * q` in float64. With a plain Python number for `q` the
//!   weight is a weak float, so float32 data interpolates in float32 (`percentile_weak`); with a list of `q` it is
//!   float64 (`percentile`).

/// The two float types numpy reduced in the ported code.
pub trait Float: Copy + std::ops::Add<Output = Self> {
    const NEG_ZERO: Self;
    const ZERO: Self;
}

impl Float for f32 {
    const NEG_ZERO: f32 = -0.0;
    const ZERO: f32 = 0.0;
}

impl Float for f64 {
    const NEG_ZERO: f64 = -0.0;
    const ZERO: f64 = 0.0;
}

/// numpy's `pairwise_sum` over a contiguous run (see the module notes).
pub fn pairwise<T: Float>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        a.iter().fold(T::NEG_ZERO, |acc, &x| acc + x)
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for (k, slot) in r.iter_mut().enumerate() {
                *slot = *slot + a[i + k];
            }
            i += 8;
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        a[i..].iter().fold(head, |acc, &x| acc + x)
    } else {
        let half = n / 2 - (n / 2) % 8;
        pairwise(&a[..half]) + pairwise(&a[half..])
    }
}

/// `np.sum` of a contiguous array.
pub fn sum<T: Float>(a: &[T]) -> T {
    T::ZERO + pairwise(a)
}

/// `np.mean` of float32 values.
pub fn mean32(a: &[f32]) -> f32 {
    (f64::from(sum(a)) / a.len() as f64) as f32
}

/// `np.mean` of float64 values (a Python list of floats becomes one).
pub fn mean64(a: &[f64]) -> f64 {
    sum(a) / a.len() as f64
}

/// `np.var` of float32 values (population variance, ddof 0).
pub fn var32(a: &[f32]) -> f32 {
    let m = mean32(a);
    let sq: Vec<f32> = a.iter().map(|x| (x - m) * (x - m)).collect();
    mean32(&sq)
}

/// `np.std` of float32 values.
pub fn std32(a: &[f32]) -> f32 {
    var32(a).sqrt()
}

/// The two order statistics and the weight `np.percentile` interpolates between, from a lookup of the k-th smallest.
fn bounds(n: usize, q: f64) -> (usize, usize, f64) {
    let virtual_index = (n - 1) as f64 * (q / 100.0);
    if virtual_index >= (n - 1) as f64 {
        (n - 1, n - 1, 0.0)
    } else if virtual_index < 0.0 {
        (0, 0, 0.0)
    } else {
        let p = virtual_index.floor();
        (p as usize, p as usize + 1, virtual_index - p)
    }
}

/// `np.percentile(a, q)` of float32 values with `q` a plain Python number (float32 interpolation).
pub fn percentile_weak(values: &[f32], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f32::total_cmp);
    let (lo, hi, gamma) = bounds(v.len(), q);
    let (a, b) = (v[lo], v[hi]);
    if lo == hi {
        return f64::from(a);
    }
    let diff = b - a;
    f64::from(if gamma >= 0.5 { b - diff * (1.0 - gamma) as f32 } else { a + diff * gamma as f32 })
}

/// `np.percentile(a, [q, ...])` of float32 values given as a k-th-smallest lookup (float64 interpolation).
pub fn percentiles(n: usize, kth: impl Fn(usize) -> f32, qs: &[f64]) -> Vec<f64> {
    qs.iter()
        .map(|&q| {
            let (lo, hi, gamma) = bounds(n, q);
            let (a, b) = (kth(lo), kth(hi));
            let diff = f64::from(b - a);
            if gamma >= 0.5 { f64::from(b) - diff * (1.0 - gamma) } else { f64::from(a) + diff * gamma }
        })
        .collect()
}

/// `np.median` of float32 values: the middle one, or the float32 mean of the two middle ones.
pub fn median32(values: &[f32]) -> f32 {
    let mut v = values.to_vec();
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { mean32(&v[n / 2 - 1..=n / 2]) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy() {
        // Values printed by numpy 2.5 for the same inputs.
        let a: Vec<f32> = (0..1000).map(|i| (i as f32) * 0.1).collect();
        assert_eq!(sum(&a), 49950.0);
        assert_eq!(percentile_weak(&[1.0, 2.0, 3.0, 4.0], 90.0), f64::from(3.7f32));
        assert_eq!(median32(&[3.0, 1.0, 2.0, 10.0]), 2.5);
        let v = [1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(percentiles(4, |k| v[k], &[5.0, 50.0, 95.0]), vec![1.15, 2.5, 3.8499999999999996]);
        assert_eq!(var32(&[1.0, 2.0, 3.0, 4.0]), 1.25);
    }
}
