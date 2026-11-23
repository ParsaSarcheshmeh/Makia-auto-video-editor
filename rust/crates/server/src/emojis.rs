//! Emojis for subtitles (a port of `backend/emoji_engine.py`): the picker's catalogue, and one fitting emoji per caption
//! from a keyword list in Persian and English.
//!
//! ```text
//! GET  /api/emojis/catalog          the picker's categories
//! POST /api/emojis/auto {captions}  the captions with at most one emoji added per caption
//! ```
//!
//! Matching (in this order, first hit wins, list order as in Python): the cleaned word equals a keyword; or, for Persian
//! keywords of 3+ letters only, the word starts or ends with it, or (word of 4+ letters) the keyword starts or ends with
//! the word. English keywords must match exactly, so "win" never fires on "window".

use std::sync::OnceLock;

use axum::Json;
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use serde_json::{Value, json};

use crate::media::problem;
use crate::util;

const DATA: &str = include_str!("../data/emojis.json");

struct Table {
    keywords: Vec<(String, String)>,
    categories: Value,
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let v: Value = serde_json::from_str(DATA).expect("emojis.json is valid");
        let keywords = v["keywords"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| Some((p.get(0)?.as_str()?.to_owned(), p.get(1)?.as_str()?.to_owned())))
            .collect();
        Table { keywords, categories: v["categories"].clone() }
    })
}

fn arabic(c: char) -> bool {
    ('\u{0600}'..='\u{06FF}').contains(&c)
}

/// Python's clean_word: keep letters, digits, `_`, spaces and the Arabic block; trim; lower-case; unify ي/ك/ۀ.
pub fn clean_word(word: &str) -> String {
    let kept: String = word.chars().filter(|&c| c.is_alphanumeric() || c == '_' || c.is_whitespace() || arabic(c)).collect();
    kept.trim().to_lowercase().replace('ي', "ی").replace('ك', "ک").replace('ۀ', "ه")
}

pub fn emoji_for(word: &str) -> Option<&'static str> {
    let w = clean_word(word);
    if w.is_empty() {
        return None;
    }
    let t = table();
    if let Some((_, e)) = t.keywords.iter().find(|(k, _)| *k == w) {
        return Some(e);
    }
    let long_word = w.chars().count() >= 4;
    t.keywords
        .iter()
        .find(|(k, _)| {
            k.chars().count() >= 3
                && k.chars().any(arabic)
                && (w.starts_with(k.as_str()) || w.ends_with(k.as_str()) || (long_word && (k.starts_with(&w) || k.ends_with(&w))))
        })
        .map(|(_, e)| e.as_str())
}

/// Adds an emoji (and marks the word important) to the first matching word without one, once per caption.
fn annotate(words: &[Value]) -> Vec<Value> {
    let mut assigned = 0;
    words
        .iter()
        .map(|w| {
            let mut w = w.clone();
            let has = w.get("emoji").is_some_and(util::py_truthy);
            if !has
                && assigned < 1
                && let Some(obj) = w.as_object_mut()
                && let Some(e) = emoji_for(
                    &obj.get("text").map(util::py_str).filter(|_| obj.get("text").is_some_and(|t| !t.is_null())).unwrap_or_default(),
                )
            {
                obj.insert("emoji".into(), json!(e));
                obj.insert("is_important".into(), json!(true));
                assigned += 1;
            }
            w
        })
        .collect()
}

pub async fn catalog() -> Response {
    Json(table().categories.clone()).into_response()
}

pub async fn auto(body: Bytes) -> Response {
    let body = match util::body_json(&body) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    let Some(captions) = body.get("captions") else {
        return util::missing_field("captions", &body).into_response();
    };
    let Some(list) = captions.as_array() else {
        return crate::media::ApiError::invalid(vec![problem(
            "list_type",
            json!(["body", "captions"]),
            "Input should be a valid list",
            captions.clone(),
        )])
        .into_response();
    };
    let out: Vec<Value> = list
        .iter()
        .map(|cap| {
            let mut cap = cap.clone();
            if let Some(words) = cap.get("words").and_then(Value::as_array).filter(|w| !w.is_empty()) {
                let words = annotate(words);
                cap["words"] = Value::Array(words);
            }
            cap
        })
        .collect();
    Json(out).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_rules() {
        assert_eq!(emoji_for("پول!"), Some("💰"));
        assert_eq!(emoji_for("پولدار"), Some("💰"), "Persian stems match at the start");
        assert_eq!(emoji_for("Money,"), Some("💰"));
        assert_eq!(emoji_for("window"), None, "English keywords match exactly");
        assert_eq!(emoji_for("..."), None);
        // Python gives the same: «سلام» is the start of the keyword «سلامت» (4+ letters), so it takes the one emoji.
        let words = vec![json!({"text": "سلام"}), json!({"text": "پول"}), json!({"text": "آتش"})];
        let out = annotate(&words);
        assert_eq!(out[0], json!({"text": "سلام", "emoji": "🥗", "is_important": true}));
        assert!(out[1].get("emoji").is_none() && out[2].get("emoji").is_none(), "one emoji per caption");
    }
}
