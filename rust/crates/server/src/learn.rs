//! What the studio has learned from subtitle edits (a port of `backend/learn.py`), kept in `memory/learned.json`.
//!
//! When a subtitle's wording is fixed (a mishearing like «قضا» that should be «غذا»), the pair "wrong -> right" is noted and
//! used next time the same wrong word appears. Python's subtitle pipeline still reads the same file directly, so the format
//! and every rule here must stay exactly as in learn.py:
//!
//! * Learning: before and after are compared word by word (letters folded, so «ي»/«ی» or a missing half-space is no
//!   change) with difflib's steps; a stretch of 1-3 words replaced by 1-3 words is a correction. The same pair again counts
//!   up; fixing it back the other way switches the old pair off. «قضاهای» -> «غذاهای» is remembered as the stem «قضا» -> «غذا».
//! * Endings: a fix for a word also covers it with a common ending (ها، های، هایی، ی، تر، اش...), the ending kept.
//! * Applying: the judge (`judge.rs`) decides for every fix whether it is used everywhere, only where a neighbouring word is
//!   the same as when it was fixed, or never (switched off, changed back later, putting in a word that is not a word ...).
//!
//! ```text
//! GET    /api/memory                    {corrections, prefs}
//! POST   /api/memory/learn              {before, after}        -> {learned}
//! POST   /api/memory/corrections        {wrong, right}         -> the entry (pinned)
//! PUT    /api/memory/corrections/{id}   {enabled?, pinned?, inflect?, wrong?, right?}
//! DELETE /api/memory/corrections/{id}
//! POST   /api/memory/apply              {captions}             -> {captions, changes}
//! POST   /api/memory/prefs              {settings}             -> prefs
//! ```

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::Json;
use axum::extract::{Path as UrlPath, Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};
use unicode_normalization::UnicodeNormalization;

use crate::AppState;
use crate::difflib::{self, Tag};
use crate::judge;
use crate::lexicon::{Lexicon, Word};
use crate::media::{ApiError, is_guest, problem};
use crate::util::{self, err, py_round};

const MAX_WORDS: usize = 3;
const MAX_ENTRIES: usize = 2000;
const SEED: &[(&str, &str)] = &[("\u{0642}\u{0636}\u{0627}", "\u{063a}\u{0630}\u{0627}")]; // «قضا» -> «غذا»
/// Persian endings, the longest first (هایی، های، ها، ترین، تر، یی، ی، مان، تان، شان، ام، ات، اش، م، ت، ش).
const SUFFIXES: &[&str] = &[
    "\u{0647}\u{0627}\u{06cc}\u{06cc}",
    "\u{0647}\u{0627}\u{06cc}",
    "\u{0647}\u{0627}",
    "\u{062a}\u{0631}\u{06cc}\u{0646}",
    "\u{062a}\u{0631}",
    "\u{06cc}\u{06cc}",
    "\u{06cc}",
    "\u{0645}\u{0627}\u{0646}",
    "\u{062a}\u{0627}\u{0646}",
    "\u{0634}\u{0627}\u{0646}",
    "\u{0627}\u{0645}",
    "\u{0627}\u{062a}",
    "\u{0627}\u{0634}",
    "\u{0645}",
    "\u{062a}",
    "\u{0634}",
];
/// The endings a learned fix is generalised over (plural, "-ish", comparative), not the possessive ones.
const GENERAL: &[&str] = &[
    "\u{0647}\u{0627}\u{06cc}\u{06cc}",
    "\u{0647}\u{0627}\u{06cc}",
    "\u{0647}\u{0627}",
    "\u{062a}\u{0631}\u{06cc}\u{0646}",
    "\u{062a}\u{0631}",
    "\u{06cc}\u{06cc}",
    "\u{06cc}",
];
/// Letters that never join the next one (ا د ذ ر ز ژ و), so no half-space is put after them.
const NON_JOINERS: &[char] = &['\u{0627}', '\u{062f}', '\u{0630}', '\u{0631}', '\u{0632}', '\u{0698}', '\u{0648}'];
const ZWNJ: char = '\u{200c}';

fn diacritic(c: char) -> bool {
    matches!(c, '\u{064b}'..='\u{065f}' | '\u{0670}' | '\u{0640}' | '\u{06d6}'..='\u{06ed}')
}

fn fold(c: char) -> Option<char> {
    match c {
        '\u{064a}' | '\u{0649}' => Some('\u{06cc}'),
        '\u{0643}' => Some('\u{06a9}'),
        '\u{06c0}' | '\u{0629}' => Some('\u{0647}'),
        '\u{0623}' | '\u{0625}' | '\u{0671}' => Some('\u{0627}'),
        '\u{200c}' | '\u{200d}' | '\u{200f}' | '\u{200e}' => None,
        c => Some(c),
    }
}

/// Punctuation stripped from word edges (learn.py `_EDGE`).
fn edge(c: char) -> bool {
    c.is_whitespace() || "\"'«»()[]{}<>.,\u{060c}\u{061b}:!\u{061f}?\u{2026}-\u{2013}\u{2014}".contains(c)
}

/// Punctuation a token may start with that is kept when it is replaced (learn.py `_edges`, the leading part).
fn lead_char(c: char) -> bool {
    c.is_whitespace() || "\"'«»()[]{}<>".contains(c)
}

fn strip_edges(s: &str) -> &str {
    s.trim_matches(edge)
}

/// The form used to compare words: NFKC, marks and half-spaces dropped, letters folded, edge punctuation off, lower case.
pub fn key(word: &str) -> String {
    let folded: String = word.nfkc().filter(|&c| !diacritic(c)).filter_map(fold).collect();
    strip_edges(&folded).to_lowercase()
}

fn edges(token: &str) -> (String, String) {
    let lead: String = token.chars().take_while(|&c| lead_char(c)).collect();
    let mut tail: Vec<char> = token.chars().rev().take_while(|&c| edge(c)).collect();
    tail.reverse();
    (lead, tail.into_iter().collect())
}

fn tokens(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

pub(crate) fn keys_of(text: &str) -> Vec<String> {
    tokens(text).iter().map(|t| key(t)).collect()
}

fn chars_len(s: &str) -> usize {
    s.chars().count()
}

/// The last `n` characters cut off.
fn cut_end(s: &str, n: usize) -> &str {
    let keep = chars_len(s).saturating_sub(n);
    s.char_indices().nth(keep).map_or(s, |(i, _)| &s[..i])
}

/// Every stem + common ending reading of a word (both folded), longest stem first; stems keep two letters at least.
pub fn splits(word: &str) -> Vec<(String, &'static str)> {
    let k = key(word);
    let mut found: Vec<(String, &'static str)> = SUFFIXES
        .iter()
        .filter(|s| k.ends_with(**s) && chars_len(&k) >= chars_len(s) + 2)
        .map(|s| (cut_end(&k, chars_len(s)).to_owned(), *s))
        .collect();
    found.sort_by_key(|(stem, _)| std::cmp::Reverse(chars_len(stem)));
    found
}

/// The corrected word with an ending put back, with a half-space before ها/تر after a letter that joins forward.
fn join_ending(right: &str, ending: &str) -> String {
    let joins = [
        "\u{0647}\u{0627}",
        "\u{0647}\u{0627}\u{06cc}",
        "\u{0647}\u{0627}\u{06cc}\u{06cc}",
        "\u{062a}\u{0631}",
        "\u{062a}\u{0631}\u{06cc}\u{0646}",
    ];
    match right.chars().last() {
        Some(last) if joins.contains(&ending) && !NON_JOINERS.contains(&last) && last != ZWNJ => format!("{right}{ZWNJ}{ending}"),
        _ => format!("{right}{ending}"),
    }
}

fn same(e: &Value, wrong: &str, right: &str) -> bool {
    let w = e.get("wrong").and_then(Value::as_str).unwrap_or("");
    let r = e.get("right").and_then(Value::as_str).unwrap_or("");
    keys_of(w) == keys_of(wrong) && keys_of(r) == keys_of(right)
}

/// Python's `re.fullmatch(r"[\d\W_]+", text)`: nothing in it is a letter.
fn no_letters(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| !c.is_alphanumeric() || c.is_numeric() || c == '_')
}

/// The written form of `word` without its (folded) `ending`, keeping the letters as typed.
fn stem_surface(word: &str, ending: &str) -> String {
    let k = key(word);
    let stem = cut_end(&k, chars_len(ending)).to_owned();
    let mut cut: String = word.to_owned();
    while !cut.is_empty() && key(&cut) != stem {
        cut.pop();
    }
    let trimmed = cut.trim_end_matches(ZWNJ);
    if trimmed.is_empty() { word.to_owned() } else { trimmed.to_owned() }
}

/// The wrong -> right pairs that turn `before` into `after`, each with the folded word on either side of it.
pub fn corrections_in(before: &str, after: &str) -> Vec<(String, String, String, String)> {
    let (a, b) = (tokens(before), tokens(after));
    let (ka, kb): (Vec<String>, Vec<String>) = (a.iter().map(|t| key(t)).collect(), b.iter().map(|t| key(t)).collect());
    let mut out = Vec::new();
    for op in difflib::opcodes(&ka, &kb) {
        let (n_a, n_b) = (op.i2 - op.i1, op.j2 - op.j1);
        if op.tag != Tag::Replace || !(1..=MAX_WORDS).contains(&n_a) || !(1..=MAX_WORDS).contains(&n_b) {
            continue;
        }
        let bare = |t: &String| {
            let s = strip_edges(t);
            if s.is_empty() { t.clone() } else { s.to_owned() }
        };
        let mut wrong = a[op.i1..op.i2].iter().map(bare).collect::<Vec<_>>().join(" ");
        let mut right = b[op.j1..op.j2].iter().map(bare).collect::<Vec<_>>().join(" ");
        let (kw, kr) = (key(&wrong), key(&right));
        if kw.is_empty() || kr.is_empty() || kw == kr || (chars_len(&kw) < 2 && chars_len(&kr) < 2) || no_letters(&format!("{kw}{kr}")) {
            continue;
        }
        let prev = if op.i1 > 0 { key(&a[op.i1 - 1]) } else { String::new() };
        let next = if op.i2 < a.len() { key(&a[op.i2]) } else { String::new() };
        if tokens(&wrong).len() == 1 && tokens(&right).len() == 1 {
            // Two different endings of one word never have the same length, so "the longest" is never a tie.
            let longest_ending = |w: &str| splits(w).into_iter().max_by_key(|x| chars_len(x.1));
            if let (Some(lw), Some(lr)) = (longest_ending(&wrong), longest_ending(&right))
                && lw.1 == lr.1
                && GENERAL.contains(&lw.1)
                && lw.0 != lr.0
            {
                (wrong, right) = (stem_surface(strip_edges(&wrong), lw.1), stem_surface(strip_edges(&right), lr.1));
            }
        }
        out.push((wrong, right, prev, next));
    }
    out
}

/// The memory file, read and written whole under one lock (it is small: at most 2000 entries).
#[derive(Default)]
pub struct Memory {
    lock: Mutex<()>,
}

fn file(st: &AppState) -> PathBuf {
    st.cfg.root.join("memory").join("learned.json")
}

fn entry(wrong: &str, right: &str, source: &str, pinned: bool, prev: &str, next: &str, now: f64) -> Value {
    json!({
        "id": format!("m_{}", util::random_id(8)), "wrong": wrong.trim(), "right": right.trim(), "count": 1, "prev": prev, "next": next,
        "source": source, "pinned": pinned, "enabled": true, "first": now, "last": now,
    })
}

/// A new memory: version 1, the seed corrections (pinned), no settings.
fn empty() -> Map<String, Value> {
    let now = util::now();
    let corrections: Vec<Value> = SEED.iter().map(|(w, r)| entry(w, r, "manual", true, "", "", now)).collect();
    let mut data = Map::new();
    data.insert("version".into(), json!(1));
    data.insert("corrections".into(), Value::Array(corrections));
    data.insert("prefs".into(), json!({}));
    data
}

fn load(st: &AppState) -> Map<String, Value> {
    let path = file(st);
    if !path.is_file() {
        let mut data = empty();
        save(st, &mut data);
        return data;
    }
    // A damaged file reads as a new memory (not saved over it), as in learn.py.
    let mut data = std::fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_else(empty);
    data.entry("corrections").or_insert_with(|| json!([]));
    data.entry("prefs").or_insert_with(|| json!({}));
    data
}

/// Writes the judge's verdict into every entry (`scope`, `why`, `note`, `hot`), so the panel can show it and the Python helper,
/// which reads the same file, obeys it. Run on every save and whenever the list is read for use.
pub fn refresh(list: &mut [Value]) {
    let verdicts = judge::judge(list, Lexicon::get());
    for (e, v) in list.iter_mut().zip(verdicts) {
        if let Some(obj) = e.as_object_mut() {
            obj.insert("scope".into(), json!(v.scope.as_str()));
            obj.insert("why".into(), json!(v.why));
            obj.insert("note".into(), json!(v.note));
            obj.insert("hot".into(), json!(v.hot));
        }
    }
}

fn save(st: &AppState, data: &mut Map<String, Value>) {
    let mut list: Vec<Value> = data.get("corrections").and_then(Value::as_array).cloned().unwrap_or_default();
    let last = |e: &Value| e.get("last").and_then(Value::as_f64).unwrap_or(0.0);
    list.sort_by(|a, b| last(b).total_cmp(&last(a)));
    list.truncate(MAX_ENTRIES);
    refresh(&mut list);
    data.insert("corrections".into(), Value::Array(list));
    // learn.py writes with indent=1; the same layout keeps the file readable and diffable either way.
    let mut out = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
    if serde::Serialize::serialize(&Value::Object(data.clone()), &mut ser).is_ok() {
        let _ = util::write_atomic(&file(st), &out);
    }
}

fn corrections(data: &Map<String, Value>) -> Vec<Value> {
    data.get("corrections").and_then(Value::as_array).cloned().unwrap_or_default()
}

pub(crate) fn count(e: &Value) -> i64 {
    e.get("count").and_then(util_int).unwrap_or(1)
}

fn count_of(e: &Value, k: &str) -> i64 {
    e.get(k).and_then(util_int).unwrap_or(0)
}

fn util_int(v: &Value) -> Option<i64> {
    v.as_i64().or_else(|| v.as_f64().map(|f| f as i64))
}

pub(crate) fn truthy(e: &Value, k: &str) -> bool {
    e.get(k).is_some_and(util::py_truthy)
}

fn active(e: &Value) -> bool {
    e.get("enabled").map(util::py_truthy).unwrap_or(true)
}

/// May the fix be used at a place whose neighbours are `prev` and `next` (folded)? The judge's verdict decides: `anywhere`
/// always, `held` never, `context` (and `verify`, which needs a model this route does not have) only next to the words it was
/// made beside. For a very common wrong word (`why` = "common") every neighbour the fix remembers must match, otherwise one is
/// enough.
fn applies(e: &Value, prev: &str, next: &str) -> bool {
    match e.get("scope").and_then(Value::as_str) {
        Some("anywhere") => true,
        Some("held") => false,
        _ => {
            let seen = |k: &str, here: &str| e.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()).map(|s| s == here);
            let hits: Vec<bool> = [seen("prev", prev), seen("next", next)].into_iter().flatten().collect();
            if e.get("why").and_then(Value::as_str) == Some("common") {
                !hits.is_empty() && hits.iter().all(|&h| h)
            } else {
                hits.contains(&true)
            }
        }
    }
}

/// The active corrections by their folded wrong words, best first (pinned/manual, then most used, then most recent).
fn table(data: &Map<String, Value>) -> HashMap<Vec<String>, Vec<Value>> {
    let mut table: HashMap<Vec<String>, Vec<Value>> = HashMap::new();
    let mut list = corrections(data);
    refresh(&mut list);
    for e in list.into_iter().filter(|e| active(e) && e.get("scope").and_then(Value::as_str) != Some("held")) {
        let ks = keys_of(e.get("wrong").and_then(Value::as_str).unwrap_or(""));
        if !ks.is_empty() && ks.iter().all(|k| !k.is_empty()) {
            table.entry(ks).or_default().push(e);
        }
    }
    for items in table.values_mut() {
        let rank = |e: &Value| {
            let first = truthy(e, "pinned") || e.get("source").and_then(Value::as_str) == Some("manual");
            (first, e.get("count").and_then(Value::as_f64).unwrap_or(1.0), e.get("last").and_then(Value::as_f64).unwrap_or(0.0))
        };
        items.sort_by(|a, b| {
            let (x, y) = (rank(a), rank(b));
            y.0.cmp(&x.0).then(y.1.total_cmp(&x.1)).then(y.2.total_cmp(&x.2))
        });
    }
    table
}

/// One change made by `apply_tokens`.
struct Change {
    at: usize,
    n: usize,
    right: String,
}

/// The tokens with learned corrections applied (longest wrong stretch first), and what was changed.
fn apply_tokens(toks: &[String], table: &HashMap<Vec<String>, Vec<Value>>) -> (Vec<String>, Vec<Change>) {
    if table.is_empty() {
        return (toks.to_vec(), Vec::new());
    }
    let keys: Vec<String> = toks.iter().map(|t| key(t)).collect();
    let (mut out, mut changes, mut i) = (Vec::new(), Vec::new(), 0);
    while i < toks.len() {
        let mut done = false;
        for n in (1..=MAX_WORDS.min(toks.len() - i)).rev() {
            let mut ending = "";
            let mut entries = table.get(&keys[i..i + n].to_vec());
            if entries.is_none() && n == 1 {
                for (stem, suf) in splits(&toks[i]) {
                    if let Some(found) = table.get(&vec![stem]) {
                        entries = Some(found);
                        ending = suf;
                        break;
                    }
                }
            }
            let Some(entries) = entries else { continue };
            let prev = if i > 0 { keys[i - 1].as_str() } else { "" };
            let next = keys.get(i + n).map_or("", String::as_str);
            let Some(e) = entries.iter().find(|x| applies(x, prev, next) && (ending.is_empty() || (inflects(x) && !extends(x)))) else {
                continue;
            };
            let (lead, _) = edges(&toks[i]);
            let (_, tail) = edges(&toks[i + n - 1]);
            let mut new = tokens(e.get("right").and_then(Value::as_str).unwrap_or(""));
            if new.is_empty() {
                continue;
            }
            if !ending.is_empty() {
                let last = new.len() - 1;
                new[last] = join_ending(&new[last], ending);
            }
            new[0] = format!("{lead}{}", new[0]);
            let last = new.len() - 1;
            new[last] = format!("{}{tail}", new[last]);
            if new.iter().map(|t| key(t)).collect::<Vec<_>>() == keys[i..i + n] {
                continue;
            }
            changes.push(Change { at: i, n, right: new.join(" ") });
            out.extend(new);
            i += n;
            done = true;
            break;
        }
        if !done {
            out.push(toks[i].clone());
            i += 1;
        }
    }
    (out, changes)
}

/// Does the fix cover the word with an ending? (The ها button of the panel turns it off.)
fn inflects(e: &Value) -> bool {
    e.get("inflect").map(util::py_truthy).unwrap_or(true)
}

/// Is one side of the fix the other with letters added («غذا» -> «غذاها»)? Putting an ending on such a fix would double it
/// («غذاهای» -> «غذاهاهای»), so it is used on the exact word only.
fn extends(e: &Value) -> bool {
    let (w, r) = (
        keys_of(e.get("wrong").and_then(Value::as_str).unwrap_or("")).join(" "),
        keys_of(e.get("right").and_then(Value::as_str).unwrap_or("")).join(" "),
    );
    w != r && (r.starts_with(&w) || w.starts_with(&r))
}

fn num(v: Option<&Value>) -> Option<f64> {
    v.and_then(util::py_float)
}

/// Shares `[start, end]` over `toks` by their length; each new word copies the fields of `span[idx]` (or the last one).
fn share_time(span: &[Value], toks: &[String], start: f64, end: f64, tag: &str) -> Vec<Value> {
    let weights: Vec<f64> = toks.iter().map(|t| chars_len(t).max(1) as f64).collect();
    let total: f64 = weights.iter().sum();
    let mut t0 = start;
    toks.iter()
        .zip(weights)
        .enumerate()
        .map(|(idx, (tok, wt))| {
            let piece = (end - start) * wt / total;
            let src = &span[idx.min(span.len() - 1)];
            let mut w = src.as_object().cloned().unwrap_or_default();
            let src_id = src.get("id").map(util::py_str).unwrap_or_default();
            let id = if idx < span.len() { src.get("id").cloned().unwrap_or(Value::Null) } else { json!(format!("{src_id}_{tag}{idx}")) };
            w.insert("id".into(), id);
            w.insert("text".into(), json!(tok));
            w.insert("start".into(), json!(py_round(t0, 3)));
            w.insert("end".into(), json!(py_round(t0 + piece, 3)));
            t0 += piece;
            Value::Object(w)
        })
        .collect()
}

/// The caption's words made to agree with its text (rebuilt from the text when they disagree).
fn consistent_words(cap: &Value) -> Vec<Value> {
    let words: Vec<Value> = cap.get("words").and_then(Value::as_array).cloned().unwrap_or_default();
    let toks = tokens(&cap.get("text").map(util::py_str).filter(|_| cap.get("text").is_some_and(|t| !t.is_null())).unwrap_or_default());
    let word_keys: Vec<String> = words.iter().map(|w| key(&w.get("text").map(util::py_str).unwrap_or_default())).collect();
    if words.is_empty() || toks.is_empty() || word_keys == toks.iter().map(|t| key(t)).collect::<Vec<_>>() {
        return words;
    }
    let start = num(words[0].get("start")).or(num(cap.get("start"))).unwrap_or(0.0);
    let end = num(words[words.len() - 1].get("end")).or(num(cap.get("end"))).unwrap_or(start);
    share_time(&words, &toks, start, end, "T")
}

/// Captions with learned corrections applied to their words, and what changed (learn.apply_to_captions).
pub fn apply_to_captions(data: &Map<String, Value>, captions: &[Value]) -> (Vec<Value>, Vec<Value>) {
    let table = table(data);
    let (mut result, mut changed) = (Vec::new(), Vec::new());
    for cap in captions {
        let words = consistent_words(cap);
        if words.is_empty() {
            let toks =
                tokens(&cap.get("text").map(util::py_str).filter(|_| cap.get("text").is_some_and(|t| !t.is_null())).unwrap_or_default());
            let (new, ch) = apply_tokens(&toks, &table);
            if ch.is_empty() {
                result.push(cap.clone());
            } else {
                changed.push(json!({"caption_id": cap.get("id"), "before": toks.join(" "), "after": new.join(" ")}));
                let mut c = cap.as_object().cloned().unwrap_or_default();
                c.insert("text".into(), json!(new.join(" ")));
                result.push(Value::Object(c));
            }
            continue;
        }
        let toks: Vec<String> = words
            .iter()
            .map(|w| w.get("text").map(util::py_str).filter(|_| w.get("text").is_some_and(|t| !t.is_null())).unwrap_or_default())
            .collect();
        let (_, ch) = apply_tokens(&toks, &table);
        if ch.is_empty() {
            result.push(cap.clone());
            continue;
        }
        let by_at: HashMap<usize, &Change> = ch.iter().map(|c| (c.at, c)).collect();
        let mut out_words = Vec::new();
        let mut i = 0;
        while i < words.len() {
            let Some(c) = by_at.get(&i) else {
                out_words.push(words[i].clone());
                i += 1;
                continue;
            };
            let span = &words[i..i + c.n];
            let start = num(span[0].get("start")).unwrap_or(0.0);
            let end = num(span[span.len() - 1].get("end")).unwrap_or(start);
            out_words.extend(share_time(span, &tokens(&c.right), start, end, "L"));
            i += c.n;
        }
        let text = out_words.iter().map(|w| w.get("text").map(util::py_str).unwrap_or_default()).collect::<Vec<_>>().join(" ");
        let before = cap.get("text").filter(|t| util::py_truthy(t)).map(util::py_str).unwrap_or_else(|| toks.join(" "));
        changed.push(json!({"caption_id": cap.get("id"), "before": before, "after": text}));
        let mut c = cap.as_object().cloned().unwrap_or_default();
        c.insert("text".into(), json!(text));
        c.insert("words".into(), Value::Array(out_words));
        result.push(Value::Object(c));
    }
    (result, changed)
}

/// An entry as the panel shows it: plus `learning` (used only next to the same words) and `inflect`.
fn public(e: &Value) -> Value {
    let mut out = e.as_object().cloned().unwrap_or_default();
    out.insert("learning".into(), json!(e.get("scope").and_then(Value::as_str) == Some("context")));
    out.insert("inflect".into(), json!(e.get("inflect").map(util::py_truthy).unwrap_or(true)));
    Value::Object(out)
}

fn owner_only(req: &Request) -> Result<(), ApiError> {
    if is_guest(req) { Err(err(StatusCode::FORBIDDEN, "Only the laptop owner can change this")) } else { Ok(()) }
}

async fn body(req: Request) -> Result<Value, ApiError> {
    let bytes = axum::body::to_bytes(req.into_body(), 256 * 1024 * 1024).await.map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    util::body_json(&bytes)
}

/// Required text fields of a body, checked as pydantic does (missing / not text), all reported together.
fn texts(v: &Value, fields: &[&str]) -> Result<Vec<String>, ApiError> {
    let mut problems = Vec::new();
    let mut out = Vec::new();
    for f in fields {
        match v.get(*f) {
            Some(Value::String(s)) => out.push(s.clone()),
            Some(other) => problems.push(problem("string_type", json!(["body", f]), "Input should be a valid string", other.clone())),
            None => problems.push(problem("missing", json!(["body", f]), "Field required", v.clone())),
        }
    }
    if problems.is_empty() { Ok(out) } else { Err(ApiError::invalid(problems)) }
}

/// Writes the judge's verdicts into an existing memory file (one made before the judge existed, or edited by hand) when they
/// differ from what is stored. The file as it was is kept once as `learned.before-judge.json`. Called at start-up, so the
/// Python helper, which reads the file directly, obeys the same verdicts from its first job.
pub fn repair(st: &AppState) {
    let _held = st.memory.lock.lock().unwrap_or_else(|e| e.into_inner());
    let path = file(st);
    if !path.is_file() {
        return;
    }
    let mut data = load(st);
    let stored = corrections(&data);
    let mut list = stored.clone();
    refresh(&mut list);
    if list == stored {
        return;
    }
    let backup = path.with_file_name("learned.before-judge.json");
    if !backup.exists() {
        let _ = std::fs::copy(&path, &backup);
    }
    let count = |scope: &str| list.iter().filter(|e| e.get("scope").and_then(Value::as_str) == Some(scope)).count();
    eprintln!("videostudio: memory judged: {} fixes held back, {} used only next to their words", count("held"), count("context"));
    data.insert("corrections".into(), Value::Array(list));
    save(st, &mut data);
}

/// POST /internal/memory/words  {words: [..]} -> {unknown: [..], common: [..], empty: bool}
///
/// For the Python helper (which has no word list of its own): which of the words are Persian letters that make no word the
/// list knows, and which are among the very common ones. `empty` is true when the list could not be read, so the caller knows
/// "nothing is unknown" means "cannot say". Only the helper may ask (the key this server gave it, from this computer).
pub async fn words(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let key = req.headers().get("x-videostudio-key").and_then(|v| v.to_str().ok()).unwrap_or_default().to_owned();
    if is_guest(&req) || !crate::same_secret(key.as_bytes(), st.worker.internal_key().as_bytes()) {
        return err(StatusCode::FORBIDDEN, "Forbidden").into_response();
    }
    let run = async {
        let v = body(req).await?;
        let list: Vec<&str> = v.get("words").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).take(2000).collect();
        let lex = Lexicon::get();
        let pick = |keep: &dyn Fn(&str) -> bool| list.iter().filter(|w| keep(w)).collect::<Vec<_>>();
        Ok::<_, ApiError>(
            Json(json!({
                "unknown": pick(&|w| lex.word(w) == Word::Unknown), "common": pick(&|w| lex.common(w)), "empty": lex.is_empty(),
            }))
            .into_response(),
        )
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

pub async fn listing(State(st): State<Arc<AppState>>) -> Response {
    let _held = st.memory.lock.lock().unwrap_or_else(|e| e.into_inner());
    let data = load(&st);
    let mut list = corrections(&data);
    refresh(&mut list);
    Json(json!({"corrections": list.iter().map(public).collect::<Vec<_>>(), "prefs": data.get("prefs").cloned().unwrap_or(json!({}))}))
        .into_response()
}

pub async fn learn(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let run = async {
        owner_only(&req)?;
        let v = body(req).await?;
        let f = texts(&v, &["before", "after"])?;
        let found = corrections_in(&f[0], &f[1]);
        if found.is_empty() {
            return Ok(Json(json!({"learned": []})).into_response());
        }
        let _held = st.memory.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut data = load(&st);
        let mut list = corrections(&data);
        let now = util::now();
        let mut touched: Vec<usize> = Vec::new();
        for (wrong, right, prev, next) in found {
            // Fixing a fix back the other way means it was wrong. The judge reads `undone_at` (newest decision wins, even over
            // a pinned fix); a fix that was not pinned is also switched off, as before.
            for e in list.iter_mut().filter(|e| same(e, &right, &wrong)) {
                e["undone"] = json!(count_of(e, "undone") + 1);
                e["undone_at"] = json!(now);
                if truthy(e, "enabled") && !truthy(e, "pinned") {
                    e["enabled"] = json!(false);
                }
            }
            if let Some(i) = list.iter().position(|e| same(e, &wrong, &right)) {
                let hit = &mut list[i];
                hit["count"] = json!(count(hit) + 1);
                hit["last"] = json!(now);
                let enabled = if hit.get("source").and_then(Value::as_str) != Some("manual") {
                    json!(true)
                } else {
                    hit.get("enabled").cloned().unwrap_or(json!(true))
                };
                hit["enabled"] = enabled;
                touched.push(i);
            } else {
                list.push(entry(&wrong, &right, "edit", false, &prev, &next, now));
                touched.push(list.len() - 1);
            }
        }
        refresh(&mut list);
        let learned: Vec<Value> = touched.iter().map(|&i| public(&list[i])).collect();
        data.insert("corrections".into(), Value::Array(list));
        save(&st, &mut data);
        Ok::<_, ApiError>(Json(json!({"learned": learned})).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

pub async fn add(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let run = async {
        owner_only(&req)?;
        let v = body(req).await?;
        let f = texts(&v, &["wrong", "right"])?;
        let (wrong, right) = (&f[0], &f[1]);
        let unprocessable = |m: &str| err(StatusCode::UNPROCESSABLE_ENTITY, m);
        if key(wrong).is_empty() || key(right).is_empty() {
            return Err(unprocessable("Write both the wrong word and the right one"));
        }
        if key(wrong) == key(right) {
            return Err(unprocessable("They are the same word"));
        }
        if tokens(wrong).len() > MAX_WORDS || tokens(right).len() > MAX_WORDS {
            return Err(unprocessable(&format!("Use at most {MAX_WORDS} words on each side")));
        }
        let _held = st.memory.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut data = load(&st);
        let mut list = corrections(&data);
        let entry_value = match list.iter().position(|e| same(e, wrong, right)) {
            Some(i) => {
                list[i]["pinned"] = json!(true);
                list[i]["enabled"] = json!(true);
                list[i]["last"] = json!(util::now());
                list[i].clone()
            }
            None => {
                let e = entry(wrong, right, "manual", true, "", "", util::now());
                list.push(e.clone());
                e
            }
        };
        refresh(&mut list);
        let entry_value = list.iter().find(|e| e.get("id") == entry_value.get("id")).cloned().unwrap_or(entry_value);
        data.insert("corrections".into(), Value::Array(list));
        save(&st, &mut data);
        Ok(Json(public(&entry_value)).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

pub async fn change(State(st): State<Arc<AppState>>, UrlPath(id): UrlPath<String>, req: Request) -> Response {
    let run = async {
        owner_only(&req)?;
        let v = body(req).await?;
        let _held = st.memory.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut data = load(&st);
        let mut list = corrections(&data);
        let Some(i) = list.iter().position(|e| e.get("id").and_then(Value::as_str) == Some(id.as_str())) else {
            return Err(err(StatusCode::NOT_FOUND, "No such correction"));
        };
        for field in ["enabled", "pinned", "inflect"] {
            if let Some(x) = v.get(field).filter(|x| !x.is_null()) {
                list[i][field] = json!(util::py_truthy(x));
            }
        }
        for field in ["wrong", "right"] {
            if let Some(Value::String(x)) = v.get(field)
                && !key(x).is_empty()
            {
                list[i][field] = json!(x.trim());
            }
        }
        refresh(&mut list);
        let out = public(&list[i]);
        data.insert("corrections".into(), Value::Array(list));
        save(&st, &mut data);
        Ok::<_, ApiError>(Json(out).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

pub async fn remove(State(st): State<Arc<AppState>>, UrlPath(id): UrlPath<String>, req: Request) -> Response {
    if let Err(e) = owner_only(&req) {
        return e.into_response();
    }
    let _held = st.memory.lock.lock().unwrap_or_else(|e| e.into_inner());
    let mut data = load(&st);
    let list = corrections(&data);
    let kept: Vec<Value> = list.iter().filter(|e| e.get("id").and_then(Value::as_str) != Some(id.as_str())).cloned().collect();
    if kept.len() == list.len() {
        return err(StatusCode::NOT_FOUND, "No such correction").into_response();
    }
    data.insert("corrections".into(), Value::Array(kept));
    save(&st, &mut data);
    Json(json!({"ok": true})).into_response()
}

pub async fn apply(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let run = async {
        let v = body(req).await?;
        let captions = match v.get("captions") {
            Some(Value::Array(list)) => list.clone(),
            Some(other) => {
                return Err(ApiError::invalid(vec![problem(
                    "list_type",
                    json!(["body", "captions"]),
                    "Input should be a valid list",
                    other.clone(),
                )]));
            }
            None => return Err(util::missing_field("captions", &v)),
        };
        let data = {
            let _held = st.memory.lock.lock().unwrap_or_else(|e| e.into_inner());
            load(&st)
        };
        let (captions, changes) = apply_to_captions(&data, &captions);
        Ok::<_, ApiError>(Json(json!({"captions": captions, "changes": changes})).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

/// Small remembered settings: keys of `[a-z_.]{1,40}`, values plain numbers, text or true/false shorter than 200 characters.
pub async fn prefs(State(st): State<Arc<AppState>>, req: Request) -> Response {
    let run = async {
        owner_only(&req)?;
        let v = body(req).await?;
        let settings = match v.get("settings") {
            Some(Value::Object(m)) => m.clone(),
            Some(other) => {
                return Err(ApiError::invalid(vec![problem(
                    "dict_type",
                    json!(["body", "settings"]),
                    "Input should be a valid dictionary",
                    other.clone(),
                )]));
            }
            None => return Err(util::missing_field("settings", &v)),
        };
        let _held = st.memory.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut data = load(&st);
        let mut prefs = data.get("prefs").and_then(Value::as_object).cloned().unwrap_or_default();
        for (k, val) in settings {
            let name_ok = (1..=40).contains(&k.len()) && k.bytes().all(|b| b.is_ascii_lowercase() || b == b'_' || b == b'.');
            let plain = matches!(val, Value::Number(_) | Value::String(_) | Value::Bool(_));
            if name_ok && plain && chars_len(&util::py_str(&val)) < 200 {
                prefs.insert(k, val);
            }
        }
        data.insert("prefs".into(), Value::Object(prefs.clone()));
        save(&st, &mut data);
        Ok::<_, ApiError>(Json(Value::Object(prefs)).into_response())
    };
    run.await.unwrap_or_else(IntoResponse::into_response)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_fold_like_python() {
        assert_eq!(key("«قضاي»،"), "قضای");
        assert_eq!(key("مي\u{200c}خوام"), "میخوام");
        assert_eq!(key("Hello!"), "hello");
        assert_eq!(key("كتابٌ"), "کتاب", "marks dropped, Arabic kaf folded");
    }

    #[test]
    fn an_ending_is_not_put_on_a_fix_that_already_adds_letters() {
        let entry = |w: &str, r: &str| json!({"id": "m_1", "wrong": w, "right": r, "source": "manual", "pinned": true, "enabled": true, "count": 1, "prev": "", "next": "", "first": 1.0, "last": 1.0});
        let run = |w: &str, r: &str, text: &str| {
            let mut data = Map::new();
            data.insert("corrections".into(), json!([entry(w, r)]));
            let toks = tokens(text);
            apply_tokens(&toks, &table(&data)).0.join(" ")
        };
        assert_eq!(run("غذا", "غذاها", "غذا خوب"), "غذاها خوب", "the exact word is fixed");
        assert_eq!(run("غذا", "غذاها", "غذاهای خوب"), "غذاهای خوب", "«غذاهای» is not turned into «غذاهاهای»");
        assert_eq!(run("قضا", "غذا", "قضاهای خوب"), "غذاهای خوب", "an ordinary fix still covers the endings");
    }

    #[test]
    fn learning_and_stems() {
        let found = corrections_in("امروز قضاهای خوب", "امروز غذاهای خوب");
        assert_eq!(found, vec![("قضا".into(), "غذا".into(), "امروز".into(), "خوب".into())]);
        assert!(corrections_in("یک دو", "یک دو سه").is_empty(), "only added words: not a correction");
        assert!(corrections_in("سال 1402", "سال 1403").is_empty(), "numbers only: not a correction");
        let s = splits("قضاهایی");
        assert_eq!(s[0], ("قضاهای".into(), "ی"));
        assert_eq!(join_ending("نان", "ها"), "نان\u{200c}ها");
        assert_eq!(join_ending("غذا", "ها"), "غذاها", "ا does not join forward");
    }
}
