"""The language of the narration, as the prompts of Auto Edit see it.

Auto Edit was first written and measured on Persian videos, so its instructions to the AI model say "Persian" and teach with
Persian examples («ترش» for sour, «نمک نخورید» for "do not eat salt"). Those prompts are tuned and stay exactly as they are
for Persian. For any other language `adapt()` rewrites a prompt on its way to the model (brain.py calls it on every question):

    * "Persian" / "Farsi" become the language's name ("You proof-read the subtitles of a Persian talk" -> "... of a Spanish talk");
    * in instructions (`examples=False`), a bracket or a «quote» that holds Persian letters is an example for Persian speakers
      only and is taken out, and so is a whole sentence that still holds Persian letters after that (a Persian word list);
    * the text the model works on (`examples=True`: the subtitles themselves) only gets the name changed, never anything cut,
      because an Arabic or Urdu narration is written in the same letters.

    adapt("Copy the Persian word («ترش») exactly.", "es")  ->  "Copy the Spanish word exactly."
    adapt(anything, "fa")                                 ->  anything, unchanged

`FOREIGN` matches a letter of any script other than Latin: a picture prompt or an English translation containing one is
not English (it was used as "has Persian letters" before, and still catches those).
"""
from __future__ import annotations

import re

NAMES = {
    "en": "English", "fa": "Persian", "ar": "Arabic", "tr": "Turkish", "ru": "Russian", "fr": "French",
    "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese", "zh": "Chinese", "ja": "Japanese",
    "ko": "Korean", "hi": "Hindi", "ur": "Urdu", "id": "Indonesian", "vi": "Vietnamese", "th": "Thai",
    "nl": "Dutch", "pl": "Polish", "uk": "Ukrainian", "he": "Hebrew", "sv": "Swedish", "cs": "Czech",
    "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "ms": "Malay", "bn": "Bengali", "fil": "Filipino",
}

# Greek and Cyrillic up to Arabic, Indic, Thai, CJK, Hangul and the Arabic presentation forms: any letter that is not Latin.
FOREIGN = re.compile(r"[\u0370-\u1DFF\u1F00-\u1FFF\u2C00-\uD7FF\uF900-\uFDFF\uFE70-\uFEFF\uFF00-\uFFEF]")
_ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
_BRACKET = re.compile(r"\s*\((?:[^()]*?)\)")
_QUOTE = re.compile(r"«[^»]*»")
_NAME = re.compile(r"\b(?:Persian \(Farsi\)|Persian|Farsi)(?!\w)", re.IGNORECASE)


def code(language: str | None) -> str:
    return (language or "").split("-")[0].lower()


def is_persian(language: str | None) -> bool:
    return code(language) == "fa"


def name(language: str | None) -> str:
    """The language's English name ("Spanish"); "the narration's language" when it is not known."""
    return NAMES.get(code(language), "the narration's language")


def spoken(language: str | None) -> str:
    """For a language other than Persian, what persian_voice.SPOKEN says: the subtitles keep the speaker's spoken forms."""
    lang = name(language)
    return (f"This is SPOKEN {lang} written down exactly as it was said, not formal written {lang}: casual spoken forms, contractions "
            "and dialect words are correct and must never be changed to the written form or counted as mistakes. People also repeat a word, "
            "start a sentence again and leave one unfinished: that is how they said it.")


def adapt(text: str, language: str | None, examples: bool = False) -> str:
    """`text` as it should be asked for a narration in `language` (see the module notes). Unchanged for Persian, for an
    unknown or empty language (the caller did not say, so the old behaviour stands) and for text without the word Persian
    and without Persian letters."""
    if not text or is_persian(language) or not code(language):
        return text
    out = text
    if not examples:
        import persian_voice

        # The notes on how Persian is spoken and written are rules about Persian words: said in general for any other language.
        out = out.replace(persian_voice.SPOKEN, spoken(language)).replace(persian_voice.WRITER, "")
    language_name = name(language)
    out = _NAME.sub(lambda m: language_name.upper() if m.group(0).isupper() else language_name, out)
    if language_name[0] in "AEIOU":
        out = re.sub(rf"\b([Aa]) {language_name}\b", rf"\1n {language_name}", out)
    if examples or not _ARABIC_SCRIPT.search(out):
        return out
    out = _BRACKET.sub(lambda m: "" if _ARABIC_SCRIPT.search(m.group(0)) else m.group(0), out)
    parts = re.split(r"((?<=[.!?])\s+|\n)", out)
    # A sentence that is a list of Persian examples (three or more) means nothing without them: it goes. Fewer are cut out of it.
    parts = [p for p in parts if sum(1 for q in _QUOTE.findall(p) if _ARABIC_SCRIPT.search(q)) < 3]
    out = _QUOTE.sub(lambda m: "" if _ARABIC_SCRIPT.search(m.group(0)) else m.group(0), "".join(parts))
    if _ARABIC_SCRIPT.search(out):
        # What is left is a sentence built on Persian words (a list of Persian tastes or suffixes): drop it.
        parts = re.split(r"((?<=[.!?])\s+|\n)", out)
        out = "".join(p for p in parts if not _ARABIC_SCRIPT.search(p))
    out = re.sub(r"[ \t]+([,.;:)])", r"\1", out)
    out = re.sub(r"\(\s*[,;]?\s*\)", "", out)
    out = re.sub(r",\s*,", ",", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()
