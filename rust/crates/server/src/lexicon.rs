//! The Persian word list the memory judge checks words against (`data/fa_words.txt.gz`, built by `scripts/build_fa_lexicon.py`
//! from spoken film-subtitle Persian: every spelling seen at least 20 times, most frequent first).
//!
//! Why it exists: a fix the user types in («یا» -> «یاعسه») is only as good as its right-hand side, and nothing else in the
//! studio knows whether a Persian string is a word. With this list the judge can say "«یاعسه» is not a word, «یا» is one of the
//! hundred most common" and refuse to rewrite every «یا» in every video (`learn::judge`).
//!
//! Words are compared in the studio's folded form (`learn::key`: Arabic yeh/kaf folded, marks and half-spaces dropped). The
//! list is read once, on first use, from the copy inside the binary.

use std::collections::HashMap;
use std::io::Read;
use std::sync::OnceLock;

use crate::learn::{key, splits};

static LIST: &[u8] = include_bytes!("../data/fa_words.txt.gz");

/// What the list says about one word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Word {
    /// A word people write (in the list, or a listed word plus a common ending: «قضاها»).
    Known,
    /// Persian letters that make no word the list knows («یاعسه»).
    Unknown,
    /// Not Persian text (digits, English, symbols) or a single letter: nothing to judge.
    Neutral,
}

pub struct Lexicon {
    /// Folded word -> place in the list (0 = the most frequent).
    rank: HashMap<Box<str>, u32>,
    /// The words with a place below this are "very common": a fix for one of them is never used everywhere.
    common: u32,
}

impl Lexicon {
    /// The list, read on first use.
    pub fn get() -> &'static Lexicon {
        static ONCE: OnceLock<Lexicon> = OnceLock::new();
        ONCE.get_or_init(|| Self::parse(&inflate(LIST)))
    }

    /// `#common=N` on the first line, then one word per line. A damaged list is an empty one: every Persian word then reads as
    /// unknown, so `Lexicon::is_empty` is how a caller knows the list cannot be trusted.
    fn parse(text: &str) -> Lexicon {
        let mut lines = text.lines();
        let common = lines.next().and_then(|l| l.strip_prefix("#common=")).and_then(|n| n.parse().ok()).unwrap_or(0);
        Lexicon { rank: lines.enumerate().map(|(i, w)| (w.into(), i as u32)).collect(), common }
    }

    pub fn is_empty(&self) -> bool {
        self.rank.is_empty()
    }

    /// Known, unknown or not Persian. A word with a common ending counts when its stem (three letters or more) is listed.
    pub fn word(&self, word: &str) -> Word {
        let k = key(word);
        if k.chars().count() < 2 || !k.chars().any(|c| ('\u{0600}'..='\u{06ff}').contains(&c)) {
            return Word::Neutral;
        }
        if self.rank.contains_key(k.as_str())
            || splits(&k).iter().any(|(stem, _)| stem.chars().count() >= 3 && self.rank.contains_key(stem.as_str()))
        {
            Word::Known
        } else {
            Word::Unknown
        }
    }

    /// Is this exact word among the very common ones (یا، که، اینکه، ولی ...)?
    pub fn common(&self, word: &str) -> bool {
        self.rank.get(key(word).as_str()).is_some_and(|&r| r < self.common)
    }
}

fn inflate(gz: &[u8]) -> String {
    let mut text = String::new();
    let _ = flate2::read::GzDecoder::new(gz).read_to_string(&mut text);
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_words_made_up_words_and_common_words() {
        let lex = Lexicon::get();
        assert!(!lex.is_empty());
        assert_eq!(lex.word("یا"), Word::Known);
        assert_eq!(lex.word("غذا"), Word::Known);
        assert_eq!(lex.word("غذاهایی"), Word::Known, "a listed word and a common ending");
        assert_eq!(lex.word("می\u{200c}گن"), Word::Known, "half-spaces do not matter");
        assert_eq!(lex.word("یاعسه"), Word::Unknown);
        assert_eq!(lex.word("یایث"), Word::Unknown);
        assert_eq!(lex.word("مشککرم"), Word::Unknown);
        assert_eq!(lex.word("2024"), Word::Neutral);
        assert_eq!(lex.word("MacBook"), Word::Neutral);
        assert!(lex.common("یا") && lex.common("اینکه") && lex.common("که"));
        assert!(!lex.common("غذا") && !lex.common("سردرد"));
    }
}
