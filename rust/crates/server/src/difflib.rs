//! Python's `difflib.SequenceMatcher` (with `autojunk=False` and no junk), step for step.
//!
//! Why a port and not another diff algorithm: the studio learns subtitle corrections from the steps this produces
//! ("replace words 3-4 with ..."). A different algorithm finds different, equally valid steps, and would learn different
//! corrections from the same edit than the Python version did. So this follows CPython's code exactly: the longest
//! matching block first (earliest on ties), then the same on each side of it, then the blocks merged and turned into
//! steps.
//!
//! ```text
//! opcodes(&["a","b","c"], &["a","x","c"])  ->  [Equal 0..1 / 0..1, Replace 1..2 / 1..2, Equal 2..3 / 2..3]
//! ```

use std::collections::HashMap;
use std::hash::Hash;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tag {
    Equal,
    Replace,
    Delete,
    Insert,
}

/// One step: `a[i1..i2]` becomes `b[j1..j2]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Op {
    pub tag: Tag,
    pub i1: usize,
    pub i2: usize,
    pub j1: usize,
    pub j2: usize,
}

struct Matcher<'a, T> {
    a: &'a [T],
    b: &'a [T],
    b2j: HashMap<&'a T, Vec<usize>>,
}

impl<'a, T: Eq + Hash> Matcher<'a, T> {
    fn new(a: &'a [T], b: &'a [T]) -> Self {
        let mut b2j: HashMap<&T, Vec<usize>> = HashMap::new();
        for (j, x) in b.iter().enumerate() {
            b2j.entry(x).or_default().push(j);
        }
        Self { a, b, b2j }
    }

    /// The longest block `a[i..i+k] == b[j..j+k]` inside the ranges; the one starting earliest in `a` on ties, then
    /// earliest in `b` (CPython's find_longest_match).
    fn longest(&self, alo: usize, ahi: usize, blo: usize, bhi: usize) -> (usize, usize, usize) {
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for i in alo..ahi {
            let mut new: HashMap<usize, usize> = HashMap::new();
            if let Some(js) = self.b2j.get(&self.a[i]) {
                for &j in js {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = j.checked_sub(1).and_then(|p| j2len.get(&p)).copied().unwrap_or(0) + 1;
                    new.insert(j, k);
                    if k > bestsize {
                        (besti, bestj, bestsize) = (i + 1 - k, j + 1 - k, k);
                    }
                }
            }
            j2len = new;
        }
        // Grow the block over equal neighbours (no junk here, so these only matter in corner cases, kept for fidelity).
        while besti > alo && bestj > blo && self.a[besti - 1] == self.b[bestj - 1] {
            besti -= 1;
            bestj -= 1;
            bestsize += 1;
        }
        while besti + bestsize < ahi && bestj + bestsize < bhi && self.a[besti + bestsize] == self.b[bestj + bestsize] {
            bestsize += 1;
        }
        (besti, bestj, bestsize)
    }

    fn matching_blocks(&self) -> Vec<(usize, usize, usize)> {
        let (la, lb) = (self.a.len(), self.b.len());
        let mut queue = vec![(0, la, 0, lb)];
        let mut blocks = Vec::new();
        while let Some((alo, ahi, blo, bhi)) = queue.pop() {
            let (i, j, k) = self.longest(alo, ahi, blo, bhi);
            if k > 0 {
                blocks.push((i, j, k));
                if alo < i && blo < j {
                    queue.push((alo, i, blo, j));
                }
                if i + k < ahi && j + k < bhi {
                    queue.push((i + k, ahi, j + k, bhi));
                }
            }
        }
        blocks.sort_unstable();
        let mut merged = Vec::new();
        let (mut i1, mut j1, mut k1) = (0, 0, 0);
        for (i2, j2, k2) in blocks {
            if i1 + k1 == i2 && j1 + k1 == j2 {
                k1 += k2;
            } else {
                if k1 > 0 {
                    merged.push((i1, j1, k1));
                }
                (i1, j1, k1) = (i2, j2, k2);
            }
        }
        if k1 > 0 {
            merged.push((i1, j1, k1));
        }
        merged.push((la, lb, 0));
        merged
    }
}

/// The steps that turn `a` into `b` (`SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()`).
pub fn opcodes<T: Eq + Hash>(a: &[T], b: &[T]) -> Vec<Op> {
    let m = Matcher::new(a, b);
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    for (ai, bj, size) in m.matching_blocks() {
        let tag = match (i < ai, j < bj) {
            (true, true) => Some(Tag::Replace),
            (true, false) => Some(Tag::Delete),
            (false, true) => Some(Tag::Insert),
            _ => None,
        };
        if let Some(tag) = tag {
            out.push(Op { tag, i1: i, i2: ai, j1: j, j2: bj });
        }
        (i, j) = (ai + size, bj + size);
        if size > 0 {
            out.push(Op { tag: Tag::Equal, i1: ai, i2: i, j1: bj, j2: j });
        }
    }
    out
}

/// `SequenceMatcher(None, a, b).ratio()` for strings compared character by character: 2·matches / (len a + len b).
pub fn ratio<T: Eq + Hash>(a: &[T], b: &[T]) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    let matches: usize = Matcher::new(a, b).matching_blocks().iter().map(|b| b.2).sum();
    2.0 * matches as f64 / total as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tags(a: &str, b: &str) -> Vec<(Tag, usize, usize, usize, usize)> {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        opcodes(&a, &b).into_iter().map(|o| (o.tag, o.i1, o.i2, o.j1, o.j2)).collect()
    }

    #[test]
    fn matches_cpython() {
        // Reference: difflib.SequenceMatcher(a=..., b=..., autojunk=False).get_opcodes() in CPython 3.14.
        use Tag::*;
        assert_eq!(
            tags("abcd", "acbd"),
            vec![(Equal, 0, 1, 0, 1), (Insert, 1, 1, 1, 2), (Equal, 1, 2, 2, 3), (Delete, 2, 3, 3, 3), (Equal, 3, 4, 3, 4)]
        );
        assert_eq!(
            tags("qabxcd", "abycdf"),
            vec![(Delete, 0, 1, 0, 0), (Equal, 1, 3, 0, 2), (Replace, 3, 4, 2, 3), (Equal, 4, 6, 3, 5), (Insert, 6, 6, 5, 6)]
        );
        assert_eq!(tags("", "ab"), vec![(Insert, 0, 0, 0, 2)]);
        assert_eq!(tags("same", "same"), vec![(Equal, 0, 4, 0, 4)]);
        let a: Vec<char> = "private Thread currentThread;".chars().collect();
        let b: Vec<char> = "private volatile Thread currentThread;".chars().collect();
        assert!((ratio(&a, &b) - 0.8656716417910447).abs() < 1e-12);
    }
}
