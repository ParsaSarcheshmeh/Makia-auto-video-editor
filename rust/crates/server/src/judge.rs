//! The memory judge: for every fix in `memory/learned.json`, may it be used, and where?
//!
//! The memory used to take every fix it was shown on trust: once a fix was pinned or seen twice it rewrote the word in every
//! subtitle of every video. One typed-in «یا» -> «یاعسه» was enough to turn each «یا» into «یاعسه», and fixing those back by
//! hand changed nothing, because a pinned fix was never switched off. The judge weighs the evidence instead, in this order:
//!
//! 1. **Switched off** by the user, or **changed back later** (a newer edit turned the fix's result into its wrong word again):
//!    not used. The newest decision of the user wins.
//! 2. **Poisoned**: a newer, firm fix replaces the very word this fix puts in («یاعسه» -> «یا»), so that word is known to be wrong.
//! 3. **Not a word**: the wrong word is a real word of the word list (`lexicon.rs`) and the right one is not («یا» -> «یاعسه»).
//!    That is a typo or a test, not a mishearing. Fixes typed into the panel by hand are exempt (the user knows the word).
//! 4. **Very common wrong word** (یا، که، اینکه ...): used only where the words around it are the same as when it was fixed.
//! 5. A real word swapped for another real word («طبق» -> «طب») is a choice that depends on the sentence. It is used everywhere only
//!    after it was made `REPEATS` times (or typed in by hand); before that it is `Verify`: Auto Edit lets the AI model read each
//!    place and use the fix where the model agrees, and every other program uses it next to the same words only. A mishearing that
//!    is no word at all («هومون» -> «هورمون») is used everywhere once it was made twice or pinned.
//! 6. A fix seen once, or one whose right-hand word the list does not know, is used only next to the same words (pinning
//!    the second kind says "I know this word": it then applies everywhere).
//!
//! The result is written back into each entry (`scope`, `why`, `note`, `hot`), so the panel can say why a fix is held and
//! the Python helper, which reads the same file, obeys the same verdict.

use std::collections::HashMap;

use serde_json::Value;

use crate::learn::{count, keys_of, truthy};
use crate::lexicon::{Lexicon, Word};

/// How often a fix between two real words must have been made before it is used everywhere.
const REPEATS: i64 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scope {
    /// Wherever the wrong word stands.
    Anywhere,
    /// Only where the words around it are the same as when the fix was made.
    Context,
    /// Wherever the wrong word stands, but only where the AI model, shown the sentence, agrees the fix is right (Auto Edit). A
    /// program that cannot ask a model treats it as `Context`.
    Verify,
    /// Never.
    Held,
}

impl Scope {
    pub fn as_str(self) -> &'static str {
        match self {
            Scope::Anywhere => "anywhere",
            Scope::Context => "context",
            Scope::Verify => "verify",
            Scope::Held => "held",
        }
    }
}

pub struct Verdict {
    pub scope: Scope,
    /// A short code for the reason (`off`, `undone`, `poisoned`, `notaword`, `common`, `once`, `realwords`, `unlisted`); empty when nothing holds the fix back.
    pub why: &'static str,
    /// The reason in a sentence, for the panel.
    pub note: String,
    /// May the right-hand words be handed to the speech recogniser as hot words?
    pub hot: bool,
}

/// One entry, read once: the folded words, the times and the flags the rules look at.
struct Row<'a> {
    wrong: &'a str,
    right: &'a str,
    w: Vec<String>,
    r: Vec<String>,
    last: f64,
    undone_at: f64,
    count: i64,
    on: bool,
    manual: bool,
    pinned: bool,
}

fn text<'a>(e: &'a Value, k: &str) -> &'a str {
    e.get(k).and_then(Value::as_str).unwrap_or("")
}

fn time(e: &Value, k: &str) -> f64 {
    e.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

impl<'a> Row<'a> {
    fn of(e: &'a Value) -> Row<'a> {
        let (wrong, right) = (text(e, "wrong"), text(e, "right"));
        Row {
            wrong,
            right,
            w: keys_of(wrong),
            r: keys_of(right),
            last: time(e, "last"),
            undone_at: time(e, "undone_at"),
            count: count(e),
            on: e.get("enabled").map(crate::util::py_truthy).unwrap_or(true),
            manual: text(e, "source") == "manual",
            pinned: truthy(e, "pinned"),
        }
    }

    /// Typed in, pinned or seen twice: meant to hold everywhere.
    fn firm(&self) -> bool {
        self.manual || self.pinned || self.count >= 2
    }

    /// Is this edit newer than `other`? (Later time; the one seen more often when the times are equal.)
    fn newer_than(&self, other: &Row) -> bool {
        self.last > other.last || (self.last == other.last && self.count > other.count)
    }
}

/// The folded words as one lookup key: `"a b" -> "c"` becomes `"a b\u{1}c"`.
fn pair_key(a: &[String], b: &[String]) -> String {
    format!("{}\u{1}{}", a.join(" "), b.join(" "))
}

/// Known if every word is known; unknown if any is; otherwise (only numbers, English ...) nothing to judge.
fn state(lex: &Lexicon, keys: &[String]) -> Word {
    let words: Vec<Word> = keys.iter().map(|k| lex.word(k)).collect();
    if words.contains(&Word::Unknown) {
        Word::Unknown
    } else if words.contains(&Word::Known) {
        Word::Known
    } else {
        Word::Neutral
    }
}

fn held(why: &'static str, note: String) -> Verdict {
    Verdict { scope: Scope::Held, why, note, hot: false }
}

/// The verdict for every entry of `list`, in the same order. See the module notes for the rules.
pub fn judge(list: &[Value], lex: &Lexicon) -> Vec<Verdict> {
    let rows: Vec<Row> = list.iter().map(Row::of).collect();
    let by_pair: HashMap<String, Vec<usize>> = rows.iter().enumerate().filter(|(_, x)| x.on).fold(HashMap::new(), |mut m, (i, x)| {
        m.entry(pair_key(&x.w, &x.r)).or_default().push(i);
        m
    });
    // Each fix on its own: switched off, changed back by a newer edit (the reverse pair, or the `undone_at` the learn route
    // sets), then what the word list and the way it was made say.
    let mut out: Vec<Verdict> = rows
        .iter()
        .map(|x| {
            if !x.on {
                return held("off", String::new());
            }
            if x.undone_at > x.last || by_pair.get(&pair_key(&x.r, &x.w)).is_some_and(|js| js.iter().any(|&j| rows[j].newer_than(x))) {
                return softened(x, "undone", format!("You changed «{}» back to «{}» later", x.right, x.wrong));
            }
            alone(x, lex)
        })
        .collect();
    // A newer fix that holds everywhere and replaces a word this fix puts in proves that word wrong. Only fixes that apply
    // everywhere count as proof: one made for a single place says nothing about the word elsewhere.
    let mut away: HashMap<&str, Vec<usize>> = HashMap::new();
    for (j, x) in rows.iter().enumerate() {
        if x.w.len() == 1 && out[j].scope == Scope::Anywhere {
            away.entry(x.w[0].as_str()).or_default().push(j);
        }
    }
    for (i, x) in rows.iter().enumerate() {
        if out[i].scope == Scope::Held || !x.on {
            continue;
        }
        let proof =
            x.r.iter()
                .find_map(|k| away.get(k.as_str()).and_then(|js| js.iter().find(|&&j| j != i && rows[j].newer_than(x))).map(|&j| (k, j)));
        if let Some((k, j)) = proof {
            out[i] = softened(
                x,
                "poisoned",
                format!("You corrected «{}» to «{}» later, and «{k}» is the word this fix puts in", rows[j].wrong, rows[j].right),
            );
        }
    }
    out
}

/// A fix the user's later edits argued against: held, or (when the user typed it in by hand) kept for the words around it.
fn softened(x: &Row, why: &'static str, reason: String) -> Verdict {
    if x.manual {
        Verdict { scope: Scope::Context, why, note: format!("{reason}, so this fix is used only next to the same words."), hot: true }
    } else {
        held(why, format!("{reason}, so this fix is not used."))
    }
}

/// The verdict for one fix judged by itself (the word list and how firmly it was made).
fn alone(x: &Row, lex: &Lexicon) -> Verdict {
    let (w, r) = (state(lex, &x.w), state(lex, &x.r));
    let hot = x.manual || r != Word::Unknown;
    if !x.manual && w == Word::Known && r == Word::Unknown {
        return held(
            "notaword",
            format!("«{}» is a real word and «{}» is not one the studio knows, so this fix is not used.", x.wrong, x.right),
        );
    }
    let (scope, why, note) = if x.w.len() == 1 && lex.common(&x.w[0]) {
        let note = format!(
            "«{}» is a very common word, so this is used only where the words around it are the same as when you fixed it.",
            x.wrong
        );
        (Scope::Context, "common", note)
    } else if !x.firm() {
        (Scope::Context, "once", "Seen once: used only next to the same words. One more fix, or the pin, makes it general.".to_string())
    } else if !x.manual && w == Word::Known && x.count < REPEATS {
        let note = format!(
            "«{}» is a real word, and swapping one real word for another depends on the sentence: Auto Edit uses this fix where the AI model agrees it is right, anywhere else only next to the same words. Type it into the list yourself to use it everywhere.",
            x.wrong
        );
        (Scope::Verify, "realwords", note)
    } else if !x.manual && r == Word::Unknown && !x.pinned {
        let note = format!(
            "«{}» is not in the studio's word list, so this is used only next to the same words. Pin it to use it everywhere.",
            x.right
        );
        (Scope::Context, "unlisted", note)
    } else {
        (Scope::Anywhere, "", String::new())
    };
    Verdict { scope, why, note, hot }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fix(wrong: &str, right: &str, source: &str, pinned: bool, count: i64, last: f64) -> Value {
        json!({"wrong": wrong, "right": right, "source": source, "pinned": pinned, "count": count, "last": last, "enabled": true, "prev": "", "next": "هستند"})
    }

    fn scopes(list: &[Value]) -> Vec<(Scope, &'static str)> {
        judge(list, Lexicon::get()).iter().map(|v| (v.scope, v.why)).collect()
    }

    #[test]
    fn a_typed_in_nonsense_word_is_never_put_in_for_a_common_word() {
        // The real memory: «یا» -> «یاعسه» pinned, then «یاعسه» -> «یا» four times (newer).
        let list = vec![fix("یا", "یاعسه", "edit", true, 1, 100.0), fix("یاعسه", "یا", "edit", false, 4, 200.0)];
        assert_eq!(scopes(&list)[0], (Scope::Held, "undone"));
        // The same fix alone is still refused: a real word turned into one the list does not know.
        assert_eq!(scopes(&list[..1])[0], (Scope::Held, "notaword"));
    }

    #[test]
    fn the_newest_decision_wins_even_for_a_pinned_fix() {
        let list = vec![fix("کلیه", "کلیه ها", "edit", true, 3, 100.0), fix("کلیه ها", "کلیه", "edit", false, 1, 300.0)];
        assert_eq!(scopes(&list)[0], (Scope::Held, "undone"));
        // Fixed the first way again afterwards: it stands again.
        let list = vec![fix("کلیه", "کلیه ها", "edit", true, 4, 400.0), fix("کلیه ها", "کلیه", "edit", false, 1, 300.0)];
        assert_eq!(scopes(&list)[0].0, Scope::Anywhere);
    }

    #[test]
    fn a_word_the_user_corrected_away_from_is_not_put_in_by_another_fix() {
        let list = vec![fix("یایث", "یاعسه", "edit", true, 1, 100.0), fix("یاعسه", "یا", "edit", false, 2, 200.0)];
        assert_eq!(scopes(&list)[0], (Scope::Held, "poisoned"));
    }

    #[test]
    fn common_and_unseen_fixes_stay_next_to_their_words() {
        let list = vec![
            fix("اینکه", "این که", "edit", true, 5, 100.0),
            fix("قضا", "غذا", "manual", true, 1, 100.0),
            fix("هومون", "هورمون", "edit", false, 3, 100.0),
            fix("هورونی", "هورمونی", "edit", false, 1, 100.0),
            fix("هورونی", "هورمونی", "edit", true, 1, 100.0),
        ];
        let s = scopes(&list);
        assert_eq!(s[0], (Scope::Context, "common"), "a very common word is never rewritten everywhere");
        assert_eq!(s[1].0, Scope::Anywhere, "a hand-typed fix between two real words");
        assert_eq!(s[2].0, Scope::Anywhere, "a mishearing seen three times");
        assert_eq!(s[3], (Scope::Context, "once"));
        assert_eq!(s[4].0, Scope::Anywhere, "pinned, and both words make sense");
    }

    #[test]
    fn swapping_one_real_word_for_another_needs_proof_before_it_applies_everywhere() {
        let list = vec![
            fix("طبق", "طب", "edit", true, 1, 100.0),
            fix("طبق", "طب", "edit", true, 3, 100.0),
            fix("طبق", "طب", "manual", true, 1, 100.0),
            fix("هومون", "هورمون", "edit", true, 1, 100.0),
        ];
        let s = scopes(&list);
        assert_eq!(s[0], (Scope::Verify, "realwords"), "pinned once is not proof: the model reads each place");
        assert_eq!(s[1].0, Scope::Anywhere, "made three times");
        assert_eq!(s[2].0, Scope::Anywhere, "typed in by hand");
        assert_eq!(s[3].0, Scope::Anywhere, "the wrong word is no word at all: a mishearing");
    }

    #[test]
    fn a_fix_the_user_switched_off_is_held_and_its_word_stays_out_of_the_hot_words() {
        let mut off = fix("قضا", "غذا", "manual", true, 1, 100.0);
        off["enabled"] = json!(false);
        let v = judge(&[off, fix("طعم", "طعمیاعسه", "manual", true, 1, 100.0)], Lexicon::get());
        assert_eq!((v[0].scope, v[0].why, v[0].hot), (Scope::Held, "off", false));
        assert!(v[1].hot, "typed in by hand: the user knows the word");
    }
}
