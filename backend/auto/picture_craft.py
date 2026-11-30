"""How a picture editor chooses pictures for a talking-head tech video: the craft the director's models are taught.

These rules were written after reading three finished videos line by line (a graphics card review, a laptop that freezes
under load, an SSD upgrade) beside the pictures the model had chosen for them and what the user then deleted. What was
wrong with those pictures, in the order it hurt:

* vague subjects: "the hardware" drawn as one grey box on a white page; nobody can tell what it is;
* ideas drawn as things: "performance", "efficiency", "thermal throttling", "compatibility";
* pictures on the wrong line: "the fan" six seconds before the word, hung on a general word («دستگاه») of another sentence;
* things nobody said: a server rack in a sentence about SSD speed;
* the moments that mattered left bare: the error on screen a viewer recognises (a red line in a terminal), the people
  named (beginners, editors), the next video's subject.

`WHAT` says what earns a picture, `NAMING` how exact its subject must be, `LOOK` how the image prompt is written and
`EXAMPLES` shows the three lessons as they should have been done. director.py puts them into the planner's and the second
editor's instructions. They are plain text on purpose: improving the editor's eye means editing these sentences.

`SINCE` is when this craft replaced the old one. What the user deleted before then was a judgement of the old pictures
(lumps on white), not of their subjects, so profile.py and taste.py only count reviews made after it when they tell the
director what this user deletes.
"""
from __future__ import annotations

SINCE = 1791295785.0

WHAT = """WHAT EARNS A PICTURE (in this order; a video of one minute has 6 to 9)
a. The subject of the video the first time it is named, in the first sentence: the viewer must see the machine or the app the talk is about before the hook is over.
b. Every part of it that is named and cannot be seen from outside (die, heat pipes, controller, battery cells, the slot on the board): show it in a clean diagram or with the cover off.
c. Every state or result a person can be SEEN looking at (a cursor that lags, a red error line in a terminal, a benchmark chart, a fan spinning up, a screen going dark): show the screen or the machine showing it, never a symbol for it.
d. Every other device, part, cable or setting named beside the subject (the power brick, the thermal paste, the second monitor), and the subject of the NEXT video when the presenter announces it at the end.
e. People who are named (beginners, editors, gamers) doing the thing the sentence says: hands plugging a cable in, unscrewing a back cover, typing.
f. An amount or a way of doing, when hands can show it: "a little" is a short line of thermal paste between two fingers over the chip.
NEVER a picture for a quality or a process nobody can see: speed, performance, efficiency, compatibility, value, quality, balance, improvement,
throttling as a word, heating up as a word. When a sentence is only about such a word, it gets no picture.
NEVER a thing the sentence does not say. Read the line again: if the word for your picture is not in it, there is no picture."""

NAMING = """NAMING THE SUBJECT
- `keyword` is the Persian word that NAMES what the picture shows («فن» for the fan, «گرافیک» for the card), never a general word beside it
  («دستگاه», «سیستم», «قطعه», «چیز»). The picture appears when that word is said, so a keyword from another line puts the picture at the wrong second.
- `concept` names real, typical things, not the category. A category cannot be drawn: "the hardware" comes out as a grey box. Say what is on the desk,
  the way a shop or a teardown shows it:
    a laptop      -> "a thin laptop, lid open, keyboard backlit"       a graphics card -> "a graphics card, three fans on a metal heatsink"
    a terminal    -> "a black terminal window, one red error line"    a benchmark     -> "a bar chart on a monitor, two tall bars"
    an SSD        -> "an M.2 SSD held between two fingers"            a motherboard   -> "a motherboard, the M.2 slot empty and lit"
  A part is named exactly ("the fan and heat pipes under the back cover", "an M.2 SSD in its slot on the board"); a state by what is seen
  ("a frozen window with a spinning cursor", "a red error line under a command", "a temperature readout at 95 degrees")."""

LOOK = """THE IMAGE PROMPT (English, 25 to 45 words)
- Devices and parts: two to four named items or one part, FILLING the frame, on a dark desk or held by hands, seen from slightly above, cool soft light.
  Never one small object alone on an empty page.
- Screens: the screen is the picture, straight on, the interface or the chart large enough to read as a shape; no readable text invented.
- People: hands and a body from the shoulders down or seen from behind, doing one clear thing with one object; no face. People are
  fully and modestly dressed (long sleeves, loose clothes): never bare skin beyond the hands.
- Say what is IN the picture, item by item. Never write the abstract word, never "representing", "concept of", "showing that", "symbol".
- No text, no letters, no numbers, no faces."""

EXAMPLES = """HOW THREE REAL VIDEOS SHOULD BE DONE
Video "graphics card" (72 s):
  «کارت گرافیک» first line -> a graphics card, three fans on a heatsink (a) | «دمای بالا» -> a temperature readout on a monitoring panel (c)
  «فن‌ها … شروع می‌کنم» -> hands turning a fan on a card, LONG: the subject arrives (a) | «بنچمارک» -> a bar chart on a monitor, two tall bars (c)
  «درایور» -> a settings window with a list of versions (c) | «توان» power draw -> a power supply cable going into the card (b)
  «مانیتور بعدی» -> a monitor on a desk: the next video's subject (d)
  No picture: «کارایی» performance, «ارزش خرید» value for money, «بهینه» optimized, «داغ شدن» heating up as a word.
Video "freezes under load" (60 s):
  «هنگ می‌کنه» first line -> a frozen window with a spinning cursor (c) | «رم» -> two RAM sticks standing on a dark desk (a)
  «تسک منیجر» -> the task manager window, one row at 100 percent (c) | «فن» -> a laptop fan and heat pipes under the back cover (b)
  «خمیر حرارتی» thermal paste -> a short line of paste on a chip between two fingers (f) | «اس اس دی» -> an M.2 SSD between two fingers (d)
  No picture: «سرعت» speed, «کندی» slowness as a word, «مشکل» problem. Nobody said a server: no server.
Video "SSD upgrade" (48 s):
  «اس اس دی» -> an M.2 SSD held between two fingers (a) | «مادربرد» -> a motherboard, the M.2 slot empty and lit (b)
  «کابل ساتا» -> a SATA cable being plugged into a drive (e) | «ویندوز» -> a plain blue setup screen, no readable text (c)
  «مقدار کم» -> a short line of paste between two fingers over the chip (f)
  «مانیتور … ویدیو بعدی» -> a monitor on a desk: the next video's subject (d)"""


# ─────────────────────────────────────────────────────────────
# The same craft as code: the last word on every prompt
# ─────────────────────────────────────────────────────────────
import re
from typing import Set  # noqa: F401  (used below; kept beside the code that needs it)

# Things drawn as a medical illustration, not laid on a table.
_BODY = ("stomach", "liver", "gallbladder", "intestin", "digestive", "kidney", "heart", "lung", "brain", "nerv", "arter", "vein", "vessel", "bone", "muscle",
         "skin", "tooth", "teeth", "bladder", "pancreas", "spleen", "throat", "esophag", "oesophag", "colon", "joint", "spine", "skull", "cell", "bacteri",
         "virus", "microb", "germ", "anatom", "organ")
# Phrases of the instructions themselves, or of a picture of nothing: a prompt that has one was not written about its subject.
_EMPTY = ("two to four", "named items", "item by item", "representing", "concept of", "showing that", "symbol", "such as", "filling the frame on", "abstract")
# A concept that already shows the lack or the refusal needs no red cross on top of it.
_LACK = ("pushing", "push ", "away", "empty", "refus", "turning down", "declin", "without", "no appetite", "untouched")
_SMALL = {"with", "from", "into", "over", "under", "that", "this", "their", "some", "seen", "above", "between", "person", "hand", "hands", "bowl", "plate",
          "table", "clean", "human", "illustration", "medical", "small", "large", "wooden", "full"}


# How the things videos keep naming are shown as something a painter can draw. A model asked for "blood pressure" writes "blood pressure being regulated",
# which no one can paint; the editor shows the cuff. Each row: words that must ALL be in the concept (any order, as word
# beginnings), then what is painted and whether it is a thing or somebody doing or feeling something. The first row that
# fits wins, so the narrower rows come first.
SHOWN_AS = (
    # A tech video names these constantly and a model asked for "temperature" writes "temperature being regulated", which no one
    # can paint; the editor shows the readout, the window or the part. Narrow keys only, so nothing else matches by accident.
    (("temperature",), "a temperature readout on a monitoring panel", "object"),
    (("benchmark",), "a bar chart on a monitor, two tall bars", "object"),
    (("error",), "a red error line in a black terminal window", "object"),
    (("crash",), "a frozen window with a spinning cursor", "object"),
    (("frozen",), "a frozen window with a spinning cursor", "object"),
    (("driver",), "a settings window listing installed versions", "object"),
    (("graphics", "card"), "a graphics card, three fans on a metal heatsink", "object"),
    (("gpu",), "a graphics card, three fans on a metal heatsink", "object"),
    (("ssd",), "an M.2 SSD held between two fingers", "object"),
    (("ram",), "two RAM sticks standing on a dark desk", "object"),
    (("memory",), "two RAM sticks standing on a dark desk", "object"),
    (("motherboard",), "a motherboard on a dark desk, one slot empty and lit", "object"),
    (("fan",), "a laptop fan and heat pipes under the back cover", "object"),
    (("cooler",), "a laptop fan and heat pipes under the back cover", "object"),
    (("thermal", "paste"), "a short line of thermal paste on a chip between two fingers", "action"),
    (("blood", "pressure"), "a blood pressure cuff on an arm", "object"),
    (("heartburn",), "a hand on a burning chest", "action"),
    (("burning", "stomach"), "a hand on a burning chest", "action"),
    (("thirst",), "a hand reaching for a glass of water", "action"),
    (("headache",), "hands holding a head seen from behind", "action"),
    (("no", "appetite"), "a hand pushing a full plate away", "action"),
    (("lack", "appetite"), "a hand pushing a full plate away", "action"),
    (("feeling", "full"), "a hand pushing a full plate away", "action"),
    (("fullness",), "a hand pushing a full plate away", "action"),
    (("satiety",), "a hand pushing a full plate away", "action"),
    (("appetite",), "a hand with a spoon reaching into a full plate", "action"),
    (("fat", "accumul"), "a bathroom scale and a measuring tape on a wooden floor", "object"),
    (("body", "fat"), "a bathroom scale and a measuring tape on a wooden floor", "object"),
    (("belly",), "a bathroom scale and a measuring tape on a wooden floor", "object"),
    (("infection",), "bacteria seen under a magnifying glass", "object"),
    (("bile",), "human liver and gallbladder", "object"),
    (("clog",), "an artery narrowed by plaque", "object"),
    (("block", "arter"), "an artery narrowed by plaque", "object"),
    (("narrow", "arter"), "an artery narrowed by plaque", "object"),
    (("vessel",), "a human artery cut open to show the inside", "object"),
    (("vein",), "a human artery cut open to show the inside", "object"),
    (("arter",), "a human artery cut open to show the inside", "object"),
    (("nervous",), "human brain and nerves", "object"),
    (("nerve",), "human brain and nerves", "object"),
    (("digest",), "the human digestive system", "object"),
    (("stomach",), "the human stomach", "object"),
    (("small", "amount"), "a pinch of salt between two fingers over a plate", "action"),
    (("little", "amount"), "a pinch of salt between two fingers over a plate", "action"),
    (("pinch",), "a pinch of salt between two fingers over a plate", "action"),
)
_DESCRIBING = re.compile(r"\s*(?:\(|\bbeing\b|\bshowing\b|\brepresenting\b|\bto indicate\b|\bindicating\b|\bseen from\b|\bviewed\b|\bon a soft\b|\bcentred\b|\bcentered\b"
                         r"|\bsoft daylight\b|\bfilling\b|\bplaced on\b).*$", re.I)
# Words that make a concept a process or a quality (nobody can see it), and words that are only a category.
_UNSEEN = {"gesture", "gesturing", "gratitude", "thanks", "thanking", "greeting", "waving", "smiling", "losing", "loss", "moisture", "processed", "processing", "removed", "removal", "removing", "relaxing", "regulated", "regulating", "regulation", "controlled",
           "compatible", "compatibility", "temperament", "penetration", "penetrating", "stimulation", "stimulating", "warming", "drying", "nutritional", "nutrition",
           "accumulation", "absorption", "metabolism", "immunity", "energy", "toxins", "toxin", "function", "functions", "effect", "effects",
           # a tech video's own invisible words: the picture of "performance" is a bar chart at best, and a bar chart is only honest
           # when the line is about a measurement
           "performance", "efficiency", "speed", "throttling", "throttle", "optimized", "optimised", "optimization", "compatibility",
           "benefit", "durability", "quality", "value", "latency", "bandwidth", "balance"}
_SCREEN = {"button", "social", "follow", "subscribe", "screen", "website", "page", "logo", "comment", "notification", "app", "icon", "text", "word", "words", "letters"}
_PEOPLE = {"children", "child", "kids", "kid"}
_CATEGORY = {"fat", "fats", "portion", "portions", "typical", "small", "piece", "pieces", "common", "food", "foods", "item", "items", "variety", "various", "different", "thing", "things", "meal", "meals", "dish", "dishes", "something", "kind", "kinds",
             "type", "types", "taste", "tastes", "collection", "assortment", "salty", "sour", "sweet", "fatty", "bitter", "spicy", "healthy", "unhealthy",
             "hardware", "components", "gear", "device", "devices", "model", "models", "setup", "kit"}


# What stands on the table for a taste named without an example (an Iranian kitchen: the narration is Persian).
TYPICAL = (("salty", "pickled cucumbers, olives and salted nuts"), ("sour", "lemons, sour cherries and green plums"), ("sweet", "dates, honey and Persian sweets"),
           ("fatty", "butter, olive oil and walnuts"), ("bitter", "dark coffee beans and bitter greens"), ("spicy", "red chili peppers and black pepper"),
           ("hardware", "a graphics card, an SSD and a motherboard on a dark desk"), ("components", "a graphics card, an SSD and a motherboard on a dark desk"),
           ("gear", "a mechanical keyboard, a mouse and a monitor on a desk"), ("device", "a thin laptop next to a phone on a dark desk"))


def shown_as(concept: str, kind: str = "object") -> tuple:
    """`(concept, kind)` as the editor shows it: the row of `SHOWN_AS` the concept fits, else the concept with its trailing
    description cut off ("dates and honey filling a wooden bowl, soft daylight" -> "dates and honey"). A concept that lists
    things ("… and …") is never replaced by a row: "dates and honey for children with no appetite" is still dates and honey. A taste named without an example ("salty food") becomes
    the examples in `TYPICAL`."""
    text = concept.strip()
    words = re.findall(r"[a-z]+", text.lower())
    if " and " not in text.lower():
        for keys, shown, how in SHOWN_AS:
            if all(any(w.startswith(k) for w in words) for k in keys):
                return shown, how
    cut = _DESCRIBING.sub("", text).strip(" .,")
    cut = cut if len(cut) >= 3 else text
    # A bare category gets the typical examples an editor would put on the table.
    telling = {w for w in re.findall(r"[a-z]+", cut.lower()) if len(w) > 2 and w not in ("the", "and", "with", "for", "from")}
    if telling and telling <= _PEOPLE:
        return "children's hands holding fruit", "action"           # people alone are no picture: they are shown doing the plain thing
    if telling and telling <= _CATEGORY:
        for taste, examples in TYPICAL:
            if taste in telling:
                return examples, "object"
        if telling & {"tastes", "variety", "various", "different", "assortment", "collection"}:
            return "four bowls: lemon slices, dates, olives and walnuts", "object"
    return cut, kind


# English words a translation may use for what a picture of a body part shows.
_ALSO = {"liver": ("bile", "gall"), "gallbladder": ("bile", "gall"), "brain": ("nerv", "neur"), "artery": ("vessel", "vein", "vascul", "circul"), "digestive": ("digest", "gut", "bowel"),
         "stomach": ("gastr", "belly", "heartburn", "reflux", "burp"), "bacteria": ("infect", "germ", "microb"), "intestin": ("gut", "bowel", "digest")}


def is_body(concept: str) -> bool:
    """Whether the concept is an organ, a body system or what lives in it (drawn as a medical illustration)."""
    return any(k in concept.lower() for k in _BODY)


def spoken_of(concept: str, english: str) -> bool:
    """Whether the English meaning of the lines speaks of what the concept shows: they share a telling word (compared by its
    first five letters), or the lines use another word for it («صفرا» is translated "bile", the picture is the liver)."""
    said = english.lower()
    if not said.strip():
        return True             # no translation to check against: the word list and the models are taken at their word
    for w in re.findall(r"[a-z]{4,}", concept.lower()):
        if w in _SMALL or w in ("clean", "show", "inside", "open"):
            continue
        if w[:5] in said or any(alt in said for key, alts in _ALSO.items() if w.startswith(key[:5]) for alt in alts):
            return True
    return False


def unseen(concept: str) -> str:
    """Why a concept cannot be painted ("" when it can): it names a process or a quality, something drawn over it ("a red X"),
    or only a category with no example in it ("salty food", "a variety of different food items")."""
    words = re.findall(r"[a-z]+", concept.lower())
    hit = next((w for w in words if w in _UNSEEN), "")
    if hit:
        return f"'{concept}' is about «{hit}», which nobody can see"
    if re.search(r"red\W*x\b", concept.lower()) or "cross" in words or "crossed" in words:
        return f"'{concept}' draws a mark, not a thing"
    screen = next((w for w in words if w in _SCREEN), "")
    if screen:
        return f"'{concept}' is a screen with writing on it («{screen}»), which an image model cannot paint"
    telling = [w for w in words if len(w) > 2 and w not in ("the", "and", "with", "for", "from", "of")]
    if telling and all(w in _CATEGORY for w in telling):
        return f"'{concept}' is a category: name what is on the table"
    return ""


def _words(text: str) -> Set[str]:
    """The telling words of a concept or prompt, cut to their first five letters so plurals and endings compare equal."""
    return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _SMALL}


def shows_lack(concept: str) -> bool:
    """Whether the picture is itself the lack or the refusal ("a hand pushing a full plate away", "an empty glass")."""
    c = concept.lower()
    return any(k in c for k in _LACK)


def can_be_crossed(concept: str, kind: str) -> bool:
    """Whether a red cross over this picture says "do not": over a thing (a glass of soda), or over somebody eating, drinking or
    using one. A cross over a state ("a person looking unwell") or over a picture that already shows a lack says nothing."""
    if shows_lack(concept):
        return False
    return kind == "object" or any(k in concept.lower() for k in ("eat", "drink", "smok", "cook", "pour", "add", "tak", "us", "chew", "swallow", "sprinkl", "fry"))


def built_prompt(concept: str, kind: str) -> str:
    """An image prompt made from the concept alone, the way `LOOK` asks for it."""
    c = concept.strip().rstrip(".")
    c = c[0].lower() + c[1:] if c[:2] != c[:2].upper() else c
    if any(k in c.lower() for k in _BODY):
        thing = re.sub(r"^(a |an |the )?(clean |simple )?(medical |anatomical )?(illustration|diagram|drawing) of ", "", c, flags=re.I)
        return f"A clean medical illustration of {thing}, large and centred, on a soft plain light background, correct shape and natural colours, sharp detail"
    if kind == "action":
        return (f"{c[0].upper() + c[1:]}, seen from the shoulders down so no face is visible, modest loose long-sleeved clothes, one clear action with one object, "
                "at a wooden table, soft daylight, sharp focus")
    if " and " in c.lower() or "bowls" in c.lower():
        return f"{c[0].upper() + c[1:]}, together filling the frame, in simple bowls on a wooden table, seen from slightly above, soft daylight, sharp focus, rich natural colours"
    return f"{c[0].upper() + c[1:]}, large in the frame, on a wooden table, seen from slightly above, soft daylight, sharp focus, rich natural colours"


def prompt_for(concept: str, kind: str, written: str) -> str:
    """The prompt a picture is painted from. The model's own prompt stands when it is about the concept (it shares at least
    half of the concept's telling words) and has none of the empty phrases; otherwise one is built from the concept. A second
    editor that changes a concept and forgets the prompt, or a prompt that copies the instructions ("two to four named
    items"), used to paint a picture of something else."""
    want, have = _words(concept), _words(written)
    agrees = bool(want) and len(want & have) * 2 >= len(want)
    clean = len(written) >= 40 and not any(k in written.lower() for k in _EMPTY)
    return written if agrees and clean else built_prompt(concept, kind)


# ─────────────────────────────────────────────────────────────
# The editor's own word list: what is never left bare
# ─────────────────────────────────────────────────────────────
# Persian words (as they begin, half-spaces removed) that always give a picture, with what is shown. When the models leave a
# long stretch of the lesson bare although one of these is said in it, the code places the picture itself (director.fill_bare).
# In order of what earns a picture: organs, what a person can be seen having, foods and drinks, people. Spellings a speech
# recogniser writes for the same sound are listed too («سفرا» for «صفرا»).
LEXICON = (
    (("سوزشمعده", "سوزش"), "a hand on a burning chest", "action"),
    (("فشارخون", "فشار"), "a blood pressure cuff on an arm", "object"),
    (("گوارش", "هاضمه"), "the human digestive system", "object"),
    (("معده",), "the human stomach", "object"),
    (("کبد", "صفرا", "سفرا"), "human liver and gallbladder", "object"),
    (("کلیه",), "human kidneys", "object"),
    (("قلب",), "the human heart", "object"),
    (("عروق", "رگ"), "a human artery cut open to show the inside", "object"),
    (("مغز", "عصبی", "اعصاب"), "human brain and nerves", "object"),
    (("ریه",), "human lungs", "object"),
    (("روده",), "human intestines", "object"),
    (("عفونت", "میکروب", "باکتری"), "bacteria seen under a magnifying glass", "object"),
    (("تشنگی", "تشنه"), "a hand reaching for a glass of water", "action"),
    (("سردرد",), "hands holding a head seen from behind", "action"),
    (("سیری", "سیر"), "a hand pushing a full plate away", "action"),
    (("اشتها",), "a hand with a spoon reaching into a full plate", "action"),
    (("چاقی", "اضافهوزن"), "a bathroom scale and a measuring tape on a wooden floor", "object"),
    (("کودک", "بچه"), "children's hands holding fruit", "action"),
    (("مقدارکم", "کمیشوری", "یهکم"), "a pinch of salt between two fingers over a plate", "action"),
    (("شیرین",), "dates, honey and Persian sweets", "object"),
    (("ترش",), "lemons, sour cherries and green plums", "object"),
    (("شور",), "pickled cucumbers, olives and salted nuts", "object"),
    (("چرب",), "butter, olive oil and walnuts", "object"),
    (("تلخ",), "dark coffee beans and bitter greens", "object"),
    (("عسل",), "a jar of honey with a wooden honey dipper", "object"),
    (("لیمو",), "fresh lemons, one cut in half", "object"),
    (("سوپ",), "a steaming bowl of vegetable soup", "object"),
    (("نمک",), "a small wooden bowl of coarse salt with a spoon", "object"),
)


def lexicon_hits(words: list) -> list:
    """The pictures the word list gives for one line: `[(keyword, concept, kind)]`, in the order of `LEXICON`. `words` are the
    line's words as spoken (any punctuation and half-spaces are ignored); a two-word entry («فشار خون») is matched joined."""
    clean = [re.sub(r"[\u200c\s.,،؛:!؟?«»]", "", str(w)) for w in words]
    out = []
    for keys, concept, kind in LEXICON:
        for k, w in enumerate(clean):
            pair = w + clean[k + 1] if k + 1 < len(clean) else w
            if any(pair.startswith(key) and len(key) > len(w) or w.startswith(key) and len(w) - len(key) <= 4 and not (key == "چرب" and w.startswith("چربی")) for key in keys):
                out.append((str(words[k]), concept, kind))
                break
    return out
