# -*- coding: utf-8 -*-
"""Spoken Persian, as opposed to book Persian: what a model must be told so it keeps what was said.

A subtitle is a record of speech. Persian is written one way and spoken another, and a language model left to itself
"corrects" speech toward the written form («میشه» -> «می‌شود») or flags a spoken form as a mistake. Everything here exists to
stop that, in two forms:

* `SPOKEN` is a short reminder for a model that judges or fixes subtitles: the regular ways speech differs from writing, so
  none of them is taken for an error. It is short on purpose (it rides along with every question about a word).
* `WRITER` is for a model that writes Persian the presenter will publish under their own name (a title, a description):
  the habits that make a text read as written by a machine, and what a person does instead.

The rules are the regular ones of Tehran speech (the forms Iranian media use): final «ـَد» said «ـه» («می‌خوره»), «ـید» said
«ـین», «ـند» said «ـن», «است» said «ـه» and dropped after a participle («خورده»), «را» said «رو» or «ـو», «آن / ام» said
«ون / وم» («اون», «نون», «بادوم»), «ها» shortened to «ا» after a consonant («کتابا»), «یک» said «یه», a final «ـه» for
"the" («کتابه»), and the short stems of the commonest verbs («می‌رم», «می‌گم», «می‌دم», «میام», «می‌خوام», «می‌تونم», «می‌شه»).

`is_spoken_pair(a, b)` is the same knowledge for code: whether two words are one word in its written and its spoken form.
A stage uses it to throw away a "fix" that only changes the register, before any model is asked.
"""
from __future__ import annotations

import re
from typing import Tuple

SPOKEN = (
    "This is SPOKEN Persian written down exactly as it was said, not book Persian. These spoken forms are correct and must "
    "never be changed to the written form or counted as mistakes: «ـه» for «است» and for a verb's «ـَد» (خوبه، می‌خوره، می‌شه، "
    "می‌تونه), «ـن / ـین» for «ـند / ـید» (هستن، می‌گن، می‌دونین), «رو / ـو» for «را», «ون / وم» for «ان / ام» (اون، همون، "
    "می‌دونم، خونه), «ا» for «ها» (کتابا، اینا), «یه» for «یک», short verbs (می‌رم، می‌گم، می‌دم، میام، می‌خوام، بذار، "
    "واسه، دیگه، الان، آره، اگه، مگه، چی، کی). People also repeat a word, start a sentence again and leave one unfinished: "
    "that is how they said it."
)

WRITER = (
    "Write the way this person talks to their viewers, not the way a textbook or an advert is written. A person writes short "
    "sentences, one idea in each, with everyday words (use «خیلی» not «بسیار», «برای» or «واسه» not «جهت», «است / ـه» not "
    "«می‌باشد», «شد» not «گردید»). A person does not open with «در این ویدیو به بررسی ... می‌پردازیم», does not link "
    "sentences with «همچنین»، «علاوه بر این»، «در نهایت»، «لازم به ذکر است»، «شایان ذکر است», does not use phrases "
    "translated from English («نقش مهمی ایفا می‌کند»، «در دنیای امروز»، «سفری به»), does not list three things every time, "
    "does not praise the subject with empty words («شگفت‌انگیز»، «بی‌نظیر»، «جذاب») and does not end with a moral. Say the "
    "concrete thing the video says, in the words the presenter used for it."
)

_ZWNJ = "‌"
_STRIP = re.compile(r"[\s" + _ZWNJ + r".,،؛:!؟?«»\"'()\[\]…\-–—]")

# Written ending -> spoken ending, longest first. Each pair is tried on words of four letters or more, so «بند» and «چند»
# are never read as verbs.
_ENDINGS: Tuple[Tuple[str, str], ...] = (("ند", "ن"), ("ید", "ین"), ("ود", "ه"), ("هد", "ه"), ("د", "ه"), ("ها", "ا"), ("را", "رو"), ("است", "ه"))
# Whole words whose spoken form is not made by an ending.
_WORDS = {"را": "رو", "یک": "یه", "آن": "اون", "آنها": "اونا", "اینها": "اینا", "همان": "همون", "اگر": "اگه", "مگر": "مگه", "دیگر": "دیگه",
          "برای": "واسه", "چه": "چی", "خانه": "خونه", "نان": "نون", "آری": "آره", "بگذار": "بذار", "است": "ه", "هم": "م"}
# Stems of the commonest verbs: written -> spoken (می‌روم -> می‌رم, می‌گویم -> می‌گم ...).
_STEMS = (("توان", "تون"), ("خواه", "خوا"), ("گوی", "گ"), ("رو", "ر"), ("ده", "د"), ("آی", "ا"), ("شو", "ش"), ("دان", "دون"), ("خوان", "خون"), ("مان", "مون"), ("گذار", "ذار"))


def _bare(word: str) -> str:
    return _STRIP.sub("", word).replace("ي", "ی").replace("ك", "ک")


def spoken_forms(word: str) -> set:
    """Every spoken form the rules above give a written word (the word itself included)."""
    w = _bare(word)
    out = {w}
    if w in _WORDS:
        out.add(_WORDS[w])
    for written, spoken in _STEMS:
        for form in list(out):
            k = form.find(written)
            if 0 < k <= 3 and form[:k] in ("می", "نمی", "ب", "ن"):
                out.add(form[:k] + spoken + form[k + len(written):])
    for form in list(out):
        if len(form) >= 4:
            for written, spoken in _ENDINGS:
                if form.endswith(written):
                    out.add(form[: -len(written)] + spoken)
        out.add(form.replace("ان", "ون"))
        out.add(form.replace("ام", "وم"))
    return out


def is_spoken_pair(a: str, b: str) -> bool:
    """True when `a` and `b` are the same word, one written and one spoken («می‌شود» / «میشه», «آنها» / «اونا»), or the
    same word outright once punctuation and half-spaces are ignored."""
    x, y = _bare(a), _bare(b)
    if not x or not y:
        return False
    return x == y or y in spoken_forms(x) or x in spoken_forms(y)
