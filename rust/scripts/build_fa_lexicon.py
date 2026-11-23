#!/usr/bin/env python3
"""Writes rust/crates/server/data/fa_words.txt.gz: the Persian word list the memory judge (src/lexicon.rs) checks words against.

Source: FrequencyWords by Hermit Dave (https://github.com/hermitdave/FrequencyWords, content/2018/fa/fa_full.txt), word counts
from the OpenSubtitles corpus, licence CC-BY-SA-4.0. It is spoken, film-subtitle Persian, which is the register the studio's
subtitles are written in. The list is not edited by hand.

What is kept: words made only of Persian letters, at least two letters long (plus «و»), seen at least MIN_COUNT times, with
letters folded exactly as the studio folds them (learn.rs `key`: Arabic yeh/kaf to Persian, marks and half-spaces dropped).
Counts of spellings that fold together are added up. Words are written most frequent first, one per line, after a header line
`#common=N`: the first N words are the very common ones (a fix must never rewrite those everywhere).

    python3 rust/scripts/build_fa_lexicon.py [fa_full.txt]      (downloads the list when no file is given)
"""
from __future__ import annotations

import gzip
import re
import sys
import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/fa/fa_full.txt"
OUT = Path(__file__).resolve().parents[1] / "crates" / "server" / "data" / "fa_words.txt.gz"
MIN_COUNT = 20      # seen this often in about 100 million words of subtitles: a word people really write
COMMON = 400        # the first this many words are "very common" (يا، که، رو، اینکه ...)
_FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا"})
_DROP = re.compile("[ً-ٰٟـۖ-ۭ‌‍‎‏]")
_LETTERS = re.compile(r"[ء-غف-يپچژکگی]+")


def fold(word: str) -> str:
    """The studio's comparable form of a word (learn.rs `key`)."""
    return _DROP.sub("", unicodedata.normalize("NFKC", word)).translate(_FOLD).lower()


def main() -> None:
    raw = Path(sys.argv[1]).read_text(encoding="utf-8") if len(sys.argv) > 1 else urllib.request.urlopen(URL, timeout=120).read().decode("utf-8")
    counts: Counter = Counter()
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        word = fold(parts[0])
        if _LETTERS.fullmatch(word) and (len(word) >= 2 or word == "و"):
            counts[word] += int(parts[1])
    words = [w for w, n in counts.most_common() if n >= MIN_COUNT]
    body = f"#common={COMMON}\n" + "\n".join(words) + "\n"
    OUT.write_bytes(gzip.compress(body.encode("utf-8"), 9, mtime=0))
    print(f"{len(words)} words, {len(body)} bytes, {OUT.stat().st_size} bytes gzipped -> {OUT}")


if __name__ == "__main__":
    main()
