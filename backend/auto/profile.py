"""The editor's memory of this user: how they speak, how their videos were edited, and what they changed afterwards.

One file, `memory/profile.json`, holds one entry per Auto Edit job (the "journal"). An entry is written in three steps:

1. `observe()` at the end of a job: what the video was (topic, length), how the presenter spoke in it (pace, pauses, the
   words they use most, how they open and close, how often they hesitate) and what the editor did (every picture with its
   kind and timing, the cuts by kind, zooms, highlighted words, music, sound effects).
2. `review()` when the user renders from the Review tab: the project as they left it is compared with the project the editor
   made (`diff`). Pictures deleted, moved, made longer or shorter; cuts put back and cuts added; highlighted words removed
   or added; subtitle style changed; music and sound-effect volume; the trim at both ends.
3. `summarise()` later, while nothing else needs the graphics card (`idle_tick`): the Auto Edit model writes a short account
   of the edit and of what the user changed, and up to four one-line lessons for the next edit.

Everything the stages read back is computed from those entries on demand, so one odd review never swings the next edit:
every rate is shrunk toward a sensible default as if `PRIOR` reviews with that default had been seen (the same idea as
taste.py, which still owns picture lengths and zoom counts).

    tighten_prefs()      how long a pause may be and how much of it stays; kinds of cut this user keeps putting back
    picture_prefs()      keep rate per kind / timing, how far they move pictures of each timing, concepts to avoid
    emphasis_density()   share of subtitles that get a big word, from the highlights they remove and add
    music_prefs()        volume and the styles they kept
    sfx_prefs()          sound-effect volume, or that they mute them
    style_prefs()        subtitle style fields they change the same way again and again
    lexicon()/hotwords() the presenter's own vocabulary, for the speech recogniser and the correcting model
    describe(who)        all of the above as plain sentences for a model's prompt ("director", "subtitles", "music", "kit")

Nothing here needs a model except `summarise`, so the rest is tested on made-up projects in backend/test_profile.py.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
MEMORY_FILE = ROOT / "memory" / "profile.json"
PRIOR = 4.0                 # every learned rate starts as if this many reviews with the default had been seen
MIN_EVIDENCE = 3            # fewer observations than this are never acted on
MAX_ENTRIES = 300
MAX_LESSONS = 40

_lock = threading.RLock()
_path: Path = MEMORY_FILE

# Words that say nothing about a person's vocabulary (they are in everybody's speech).
_COMMON = set("""و در به از که این را رو با برای تا هم یا اما ولی اگر اگه چون پس من تو او ما شما اونا اونها آنها ایشون خود خودش خودم هر همه هیچ یک یه دو سه
است هست نیست بود شد شده میشه میشود نمیشه باشه باشد کرد کنه کنیم کنید کنن کنند میکنه میکنم میکنیم میکنید میکنن داره دارم داریم دارید دارن دارند
بشه بشم باید نباید خیلی بسیار کمی چند چه چی چرا کجا کی چطور آیا نه بله آره خب حالا الان بعد قبل وقتی همین همون اون آن اینجا اونجا دیگه دیگر فقط حتی
مثل مثلا یعنی بین روی زیر توی داخل بدون درباره بر نیز هست هستن هستند بودن شدن کردن داشتن گفت میگه گفتن ها های تر ترین""".split())


def configure(path: Optional[Path]) -> None:
    """Point the memory at another file (tests); None puts it back."""
    global _path
    _path = Path(path) if path else MEMORY_FILE


def _key(word: str) -> str:
    import learn

    return learn.key(word)


def _load() -> Dict[str, Any]:
    try:
        data = json.loads(_path.read_text(encoding="utf-8"))
        return {"version": 1, "entries": dict(data.get("entries") or {}), "lessons": list(data.get("lessons") or [])}
    except (OSError, ValueError):
        return {"version": 1, "entries": {}, "lessons": []}


def _save(data: Dict[str, Any]) -> None:
    _path.parent.mkdir(parents=True, exist_ok=True)
    if len(data["entries"]) > MAX_ENTRIES:
        oldest = sorted(data["entries"], key=lambda k: data["entries"][k].get("at", 0))[: len(data["entries"]) - MAX_ENTRIES]
        for k in oldest:
            data["entries"].pop(k, None)
    data["lessons"] = data["lessons"][-MAX_LESSONS:]
    tmp = _path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(_path)


def entries() -> List[Dict[str, Any]]:
    """Every remembered video, oldest first."""
    with _lock:
        return sorted(_load()["entries"].values(), key=lambda e: e.get("at", 0))


def _median(values: List[float]) -> float:
    s = sorted(values)
    return 0.0 if not s else (s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2)


def shrunk_rate(hits: float, n: float, default: float, prior: float = PRIOR) -> float:
    """`hits` out of `n`, pulled toward `default` as if `prior` more observations at that rate had been made."""
    return (hits + default * prior) / (n + prior)


# ─────────────────────────────────────────────────────────────
# 1. What a finished job was
# ─────────────────────────────────────────────────────────────
def speech_stats(captions: List[Dict[str, Any]], tighten: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """How the presenter spoke: pace, sentence length, pauses, hesitations, their most used words and how they open and close.

    `captions` are the subtitles (source seconds). The pace is words per minute of *talking* (pauses of more than a second
    are not counted), the pause is the median silence between sentences (a sentence ends at its full stop or at a silence
    of 0.45 s), and the vocabulary leaves out the words everybody uses. `tighten` is the tighten step's report, for how often they hesitate.
    """
    words = [w for c in captions for w in c.get("words") or [] if str(w.get("text") or "").strip()]
    if len(words) < 5:
        return {"words": len(words)}
    gaps = [float(b["start"]) - float(a["end"]) for a, b in zip(words, words[1:])]
    talking = sum(float(w["end"]) - float(w["start"]) for w in words) + sum(g for g in gaps if 0 < g < 1.0)
    # A sentence ends at a full stop or question mark, or at a clear silence: some recognisers write almost no punctuation.
    ends = [k for k, w in enumerate(words) if str(w["text"]).rstrip()[-1:] in ".!؟?…" or (k < len(gaps) and gaps[k] >= 0.45) or k == len(words) - 1]
    lengths = [b - a for a, b in zip([-1] + ends, ends)] or [len(words)]
    between = [gaps[k] for k in ends if k < len(gaps) and gaps[k] > 0]
    vocab = Counter(k for k in (_key(str(w["text"])) for w in words) if len(k) >= 3 and k not in _COMMON)
    surface: Dict[str, str] = {}
    for w in words:
        surface.setdefault(_key(str(w["text"])), str(w["text"]).strip(" .،,؛:!؟?…"))
    minutes = max(0.05, (float(words[-1]["end"]) - float(words[0]["start"])) / 60.0)
    t = tighten or {}
    informal = sum(1 for w in words if re.search(r"(می‌?شه|می‌?کنه|می‌?گه|رو$|اینه|اونه|هستن$|ه$)", str(w["text"]).strip(" .،؟!")))
    return {
        "words": len(words), "wpm": round(len(words) / max(0.05, talking / 60.0)), # With no full stops and no clear silences the "sentences" are not sentences: 0 means not known.
        "sentence_words": round(sum(lengths) / len(lengths), 1) if sum(lengths) / len(lengths) <= 35 else 0.0,
        "sentence_pause": round(_median(between), 2) if between else 0.0, "phrase_pause": round(_median([g for g in gaps if 0.12 < g < 1.5]), 2),
        "fillers_per_min": round(float(t.get("fillers", 0)) / minutes, 2), "hiccups_per_min": round(float(t.get("hiccups", 0)) / minutes, 2),
        "retakes": int(t.get("retakes", 0)), "informal_share": round(informal / len(words), 2),
        "top_words": {surface[k]: n for k, n in vocab.most_common(40) if n >= 2},
        "opening": " ".join(str(w["text"]) for w in words[:10]), "closing": " ".join(str(w["text"]) for w in words[-10:]),
    }


def _picture_row(slot: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": slot.get("id"), "concept": str(slot.get("concept", ""))[:60], "kind": slot.get("kind", "object"), "timing": slot.get("timing", "on"),
            "strength": slot.get("strength", "idea"), "layout": slot.get("layout", "cutaway"), "stay": slot.get("stay", ""),
            "hold": slot.get("hold"), "keyword": str(slot.get("keyword", ""))[:40], "start": slot.get("start"), "end": slot.get("end")}


def observe(job_id: str, video: str, captions: List[Dict[str, Any]], report: Dict[str, Any], project: Dict[str, Any]) -> Dict[str, Any]:
    """Remember a finished job: the video, the speech and what the editor did. Returns the entry that was stored."""
    t = report.get("tighten") or {}
    edit = project.get("edit") or {}
    marked = [w for c in project.get("captions") or [] for w in c.get("words") or [] if w.get("is_important")]
    n_caps = len(project.get("captions") or [])
    music = next((x for x in project.get("tracks") or [] if x.get("id") == "music_auto"), None)
    sfx = next((x for x in project.get("tracks") or [] if x.get("id") == "sfx_auto"), None)
    entry = {
        "job": job_id, "video": Path(video).name, "at": round(time.time(), 1), "topic": str((report.get("transcript") or {}).get("topic") or "")[:200],
        "seconds": round(float(edit.get("trimEnd", 0)) - float(edit.get("trimStart", 0)) - sum(b - a for a, b in edit.get("cuts") or []), 1),
        "options": {k: (report.get("options") or {}).get(k) for k in ("framing_style", "image_flavor", "image_style", "music", "music_style", "sfx", "preset_id", "emphasis_density", "voice_focus")},
        "speech": speech_stats(captions, t),
        "auto": {
            "pictures": [_picture_row(s) for s in report.get("slots") or []],
            "zooms": len(edit.get("zooms") or []),
            "cuts": {k: int(t.get(k, 0)) for k in ("dead_air", "hiccups", "fillers", "stretches", "retakes")}, "cut_seconds": float(t.get("seconds", 0.0)),
            "cut_items": [{"kind": i["kind"], "start": i["start"], "end": i["end"], "removed": str(i.get("removed") or "")[:80]} for i in (t.get("items") or [])[:400]],
            "emphasis": {"words": len(marked), "captions": n_caps, "sample": [str(w.get("text", "")) for w in marked[:20]]},
            "music": {"style": (report.get("music") or {}).get("style", ""), "volume": music.get("volume")} if music else None,
            "sfx": {"volume": sfx.get("volume"), "count": (report.get("sfx") or {}).get("count", 0)} if sfx else None,
            "chapters": [c.get("title", "") for c in ((report.get("chapters") or {}).get("items") or [])],
        },
        "review": None, "summary": "", "lessons": [], "summarised": False,
    }
    with _lock:
        data = _load()
        old = data["entries"].get(job_id) or {}
        entry["review"] = old.get("review")            # a job rendered again keeps what the user already taught
        data["entries"][job_id] = entry
        _save(data)
    return entry


# ─────────────────────────────────────────────────────────────
# 2. What the user changed
# ─────────────────────────────────────────────────────────────
def _covered(a: float, b: float, ranges: List[Tuple[float, float]]) -> float:
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in ranges)


def _subtract(ranges: List[Tuple[float, float]], holes: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """The parts of `ranges` that no range in `holes` covers."""
    out: List[Tuple[float, float]] = []
    for a, b in ranges:
        pieces = [(a, b)]
        for x, y in holes:
            pieces = [p for s, e in pieces for p in ((s, min(e, x)), (max(s, y), e)) if p[1] - p[0] > 1e-6]
        out += pieces
    return out


STYLE_FIELDS = ("font_size", "important_font_size", "position_from_bottom_pct", "max_words_per_line", "outline_width", "font_family", "important_font_family")


def diff(auto: Dict[str, Any], final: Dict[str, Any], cut_items: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """What separates the project the editor made (`auto`) from the one the user rendered (`final`).

    Both are studio projects (captions, overlays, tracks, edit, preset). `cut_items` are the editor's cuts with their kinds
    (the tighten report), so a cut the user put back is counted under what it was. Returns plain counts and short lists:

        pictures   kept / deleted (with concept, kind, timing) / moved (seconds the start moved, hold ratio) / added by hand
        cuts       restored per kind, seconds and count added, the words inside the added cuts
        zooms      kept, removed, added
        emphasis   highlighted words removed and added
        words      how many subtitle words were re-written
        music/sfx  kept, muted, volume before and after
        trim       how far the start and the end moved
        style      subtitle style fields changed: {field: [before, after]}
    """
    a_edit, f_edit = auto.get("edit") or {}, final.get("edit") or {}
    out: Dict[str, Any] = {}

    # pictures
    f_over = {str(o.get("id")): o for o in final.get("overlays") or [] if o.get("id")}
    rows, deleted, moved = [], [], []
    for o in auto.get("overlays") or []:
        ai = o.get("ai") or {}
        if not ai or ai.get("stamp_of"):
            continue
        row = {"concept": str(ai.get("concept", ""))[:60], "kind": ai.get("kind", "object"), "timing": ai.get("timing", "on"), "strength": ai.get("strength", "idea"),
               "layout": ai.get("layout", "cutaway"), "kept": False}
        f = f_over.get(str(o.get("id")))
        if f is None:
            deleted.append(row["concept"])
        else:
            hold_a, hold_f = float(o["end"]) - float(o["start"]), float(f.get("end", o["end"])) - float(f.get("start", o["start"]))
            row.update(kept=True, shift=round(float(f.get("start", o["start"])) - float(o["start"]), 2), hold_ratio=round(hold_f / max(0.2, hold_a), 2),
                       final_layout="card" if float(f.get("scale", 100)) < 95 else "cutaway",
                       reprompted=bool((f.get("ai") or {}).get("prompt")) and (f.get("ai") or {}).get("prompt") != ai.get("prompt"))
            if abs(row["shift"]) >= 0.1 or abs(row["hold_ratio"] - 1) >= 0.1:
                moved.append({"concept": row["concept"], "shift": row["shift"], "hold_ratio": row["hold_ratio"]})
        rows.append(row)
    auto_ids = {str(o.get("id")) for o in auto.get("overlays") or []}
    out["pictures"] = {"rows": rows, "kept": sum(1 for r in rows if r["kept"]), "deleted": deleted, "moved": moved,
                       "added_by_hand": sum(1 for i, o in f_over.items() if i not in auto_ids and o.get("kind", "image") == "image")}

    # cuts
    a_cuts = [(float(a), float(b)) for a, b in a_edit.get("cuts") or []]
    f_cuts = [(float(a), float(b)) for a, b in f_edit.get("cuts") or []]
    restored: Counter = Counter()
    made: Counter = Counter()
    for i in cut_items or []:
        a, b = float(i["start"]), float(i["end"])
        kind = "pause" if i["kind"] in ("pause", "start", "end") else i["kind"]
        made[kind] += 1
        if b - a > 0.05 and _covered(a, b, f_cuts) < 0.5 * (b - a):
            restored[kind] += 1
    added = [(a, b) for a, b in _subtract(f_cuts, a_cuts) if b - a >= 0.15]
    words = [w for c in auto.get("captions") or [] for w in c.get("words") or []]
    cut_words = [str(w.get("text", "")) for w in words if any(a - 0.05 <= float(w["start"]) and float(w["end"]) <= b + 0.05 for a, b in added)]
    silent = [(a, b) for a, b in added if not any(float(w["start"]) < b and float(w["end"]) > a for w in words)]
    out["cuts"] = {"made": dict(made), "restored": dict(restored), "added": len(added), "added_seconds": round(sum(b - a for a, b in added), 2),
                   "added_in_silence": len(silent), "added_words": cut_words[:40]}

    # zooms
    a_z, f_z = a_edit.get("zooms") or [], f_edit.get("zooms") or []
    kept_z = sum(1 for z in a_z if any(abs(float(f.get("start", 0)) - float(z.get("start", 0))) < 1.0 for f in f_z))
    out["zooms"] = {"made": len(a_z), "kept": kept_z, "added": max(0, len(f_z) - kept_z)}

    # highlighted words and re-written words
    def marks(project: Dict[str, Any]) -> Dict[str, str]:
        return {str(w.get("id")): str(w.get("text", "")) for c in project.get("captions") or [] for w in c.get("words") or [] if w.get("is_important")}

    def texts(project: Dict[str, Any]) -> Dict[str, str]:
        return {str(w.get("id")): str(w.get("text", "")) for c in project.get("captions") or [] for w in c.get("words") or []}

    am, fm, at, ft = marks(auto), marks(final), texts(auto), texts(final)
    out["emphasis"] = {"made": len(am), "captions": len(auto.get("captions") or []), "removed": [t for i, t in am.items() if i in ft and i not in fm][:40],
                       "added": [t for i, t in fm.items() if i not in am][:40]}
    out["words"] = {"rewritten": sum(1 for i, t in at.items() if i in ft and _key(ft[i]) != _key(t)), "deleted": sum(1 for i in at if i not in ft),
                    "added": sum(1 for i in ft if i not in at)}

    # sound
    def track(project: Dict[str, Any], tid: str) -> Optional[Dict[str, Any]]:
        return next((x for x in project.get("tracks") or [] if x.get("id") == tid), None)

    for name, tid in (("music", "music_auto"), ("sfx", "sfx_auto")):
        a, f = track(auto, tid), track(final, tid)
        if a is not None:
            out[name] = {"kept": f is not None and not f.get("muted"), "volume_before": a.get("volume"), "volume_after": f.get("volume") if f else None,
                         "style": str(a.get("style") or a.get("name", ""))[:60]}
    out["music_added_by_hand"] = sum(1 for x in final.get("tracks") or [] if x.get("kind") == "music" and x.get("id") not in ("music_auto",))

    out["trim"] = {"start": round(float(f_edit.get("trimStart", 0)) - float(a_edit.get("trimStart", 0)), 2),
                   "end": round(float(f_edit.get("trimEnd", 0)) - float(a_edit.get("trimEnd", 0)), 2)}
    ap, fp = auto.get("preset") or {}, final.get("preset") or {}
    out["style"] = {k: [ap.get(k), fp.get(k)] for k in STYLE_FIELDS if k in fp and ap.get(k) != fp.get(k)}
    out["preset_id"] = str(fp.get("id") or "")
    return out


def review(job_id: str, auto: Dict[str, Any], final: Dict[str, Any], cut_items: Optional[List[Dict[str, Any]]] = None, pictures: bool = True) -> Dict[str, Any]:
    """Store what the user changed in a job's edit (replacing an earlier review of the same job) and mark it to be summarised again.
    `pictures` False leaves the pictures out of what is stored (a draft's pictures are not the editor's real work)."""
    changes = diff(auto, final, cut_items)
    if not pictures:
        changes["pictures"] = {"rows": [], "kept": 0, "deleted": [], "moved": [], "added_by_hand": 0}
    with _lock:
        data = _load()
        entry = data["entries"].setdefault(job_id, {"job": job_id, "video": Path(str(auto.get("video", ""))).name, "at": round(time.time(), 1), "auto": {}, "speech": {}})
        entry.update(review={**changes, "at": round(time.time(), 1)}, summarised=False)
        _save(data)
    return changes


def _reviews() -> List[Dict[str, Any]]:
    return [e["review"] for e in entries() if e.get("review")]


# ─────────────────────────────────────────────────────────────
# What the stages read back
# ─────────────────────────────────────────────────────────────
def tighten_prefs(reviews: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Pause handling for this user: `min_gap` (the shortest pause that is cut), `keep` (how much of it stays) and `avoid`
    (kinds of cut they put back at least half the time, over six or more of them).

    Putting pause cuts back means the edit was too tight: pauses are left longer. Adding cuts in silence means it was too
    loose: shorter pauses are cut and less of each stays. Both move slowly and stay inside 0.4 .. 0.9 s and 0.14 .. 0.4 s.
    """
    reviews = _reviews() if reviews is None else reviews
    made: Counter = Counter()
    back: Counter = Counter()
    added_silent = 0
    for r in reviews:
        c = r.get("cuts") or {}
        made.update(c.get("made") or {})
        back.update(c.get("restored") or {})
        added_silent += int(c.get("added_in_silence", 0))
    pauses = made.get("pause", 0)
    put_back = shrunk_rate(back.get("pause", 0), pauses, 0.03)                    # a few restored pauses are normal
    wanted_more = added_silent / (pauses + added_silent + PRIOR) if pauses + added_silent else 0.0
    lean = max(-1.0, min(1.0, (put_back - 0.03) * 4.0 - wanted_more * 3.0))        # > 0: looser, < 0: tighter
    out = {"min_gap": round(max(0.4, min(0.9, 0.6 + 0.25 * lean)), 2), "keep": round(max(0.14, min(0.4, 0.22 + 0.12 * lean)), 2), "avoid": [],
           "evidence": {"pauses": pauses, "restored": dict(back), "added_in_silence": added_silent}}
    for kind in ("filler", "stretch", "restart", "stutter", "retake"):
        if made.get(kind, 0) >= 6 and back.get(kind, 0) >= 0.5 * made[kind]:
            out["avoid"].append(kind)
    return out


def picture_prefs(reviews: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """How this user treats the editor's pictures.

        keep        share of pictures kept, overall (shrunk toward 0.85)
        by_kind     {kind: {"n", "keep"}} for object / action / negation / result
        by_timing   {timing: {"n", "keep", "shift"}}: `shift` is the median seconds they move the start of pictures of that timing
        density     how many pictures they want compared with the plan (0.6 .. 1.2): fewer when they delete, more when they add by hand
        avoid       concepts deleted in two or more videos and never kept
        liked       concepts kept untouched, most frequent first
    """
    if reviews is None:
        # Reviews of pictures chosen before the present craft judged those pictures, not this user's taste (picture_craft.SINCE).
        from . import picture_craft

        reviews = [r for r in _reviews() if float(r.get("at", 0)) >= picture_craft.SINCE]
    rows = [r for rv in reviews for r in (rv.get("pictures") or {}).get("rows") or []]
    kept = [r for r in rows if r.get("kept")]
    out: Dict[str, Any] = {"n": len(rows), "keep": round(shrunk_rate(len(kept), len(rows), 0.85), 3), "by_kind": {}, "by_timing": {}}
    for kind in sorted({r.get("kind", "object") for r in rows}):
        sub = [r for r in rows if r.get("kind", "object") == kind]
        out["by_kind"][kind] = {"n": len(sub), "keep": round(shrunk_rate(sum(1 for r in sub if r.get("kept")), len(sub), 0.85), 3)}
    for timing in sorted({r.get("timing", "on") for r in rows}):
        sub = [r for r in kept if r.get("timing", "on") == timing]
        shifts = [float(r.get("shift", 0.0)) for r in sub]
        shift = _median(shifts) * len(shifts) / (len(shifts) + PRIOR) if shifts else 0.0
        every = [r for r in rows if r.get("timing", "on") == timing]
        out["by_timing"][timing] = {"n": len(every), "keep": round(shrunk_rate(len(sub), len(every), 0.85), 3), "shift": round(max(-0.8, min(0.8, shift)), 2)}
    by_hand = sum(int((rv.get("pictures") or {}).get("added_by_hand", 0)) for rv in reviews)
    out["density"] = round(max(0.6, min(1.2, (out["keep"] / 0.85) * (1.0 + by_hand / (len(rows) + 3 * PRIOR)))), 3) if rows or by_hand else 1.0
    gone = Counter()
    for rv in reviews:
        gone.update({c.lower() for c in (rv.get("pictures") or {}).get("deleted") or [] if c})
    stayed = Counter(r["concept"].lower() for r in kept if r.get("concept"))
    out["avoid"] = sorted(c for c, n in gone.items() if n >= 2 and c not in stayed)
    out["liked"] = [c for c, _ in stayed.most_common(12)]
    out["by_hand"] = by_hand
    return out


def emphasis_density(default: float, reviews: Optional[List[Dict[str, Any]]] = None) -> float:
    """The share of subtitles that should get a big word: `default` scaled by how many highlights this user removes and adds."""
    reviews = _reviews() if reviews is None else reviews
    made = sum(int((r.get("emphasis") or {}).get("made", 0)) for r in reviews)
    removed = sum(len((r.get("emphasis") or {}).get("removed") or []) for r in reviews)
    added = sum(len((r.get("emphasis") or {}).get("added") or []) for r in reviews)
    if made + added < MIN_EVIDENCE:
        return default
    scale = (made - removed + added + 3 * PRIOR) / (made + 3 * PRIOR)
    return round(max(0.05, min(0.8, default * max(0.5, min(1.6, scale)))), 3)


def _volume(reviews: List[Dict[str, Any]], key: str, default: float) -> Tuple[float, float, int]:
    """(volume to use, share kept, how many seen) for the "music" or "sfx" track across reviews."""
    seen = [r[key] for r in reviews if r.get(key)]
    ratios = [math.log(float(s["volume_after"]) / float(s["volume_before"])) for s in seen
              if s.get("kept") and s.get("volume_before") and s.get("volume_after")]
    scale = math.exp(max(-1.0, min(1.0, sum(ratios) / (len(ratios) + PRIOR)))) if ratios else 1.0
    # Kept or not is a plain yes/no the user gives once per video, so it is believed sooner than a rate over many items (prior of 2).
    return round(default * scale, 3), shrunk_rate(sum(1 for s in seen if s.get("kept")), len(seen), 0.8, prior=2.0), len(seen)


def music_prefs(default_volume: float = 0.10, reviews: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Music volume (the default scaled by how they change it), the share of AI tracks they kept, and the styles kept and removed."""
    reviews = _reviews() if reviews is None else reviews
    volume, kept, n = _volume(reviews, "music", default_volume)
    liked = Counter(r["music"]["style"] for r in reviews if r.get("music") and r["music"].get("kept") and r["music"].get("style"))
    disliked = Counter(r["music"]["style"] for r in reviews if r.get("music") and not r["music"].get("kept") and r["music"].get("style"))
    return {"volume": max(0.02, min(0.5, volume)), "keep": round(kept, 3), "n": n, "liked": [s for s, _ in liked.most_common(4)],
            "disliked": [s for s, k in disliked.most_common(4) if k >= 2 and s not in liked]}


def sfx_prefs(default_volume: float = 0.5, reviews: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Sound-effect volume, and `off` when they muted or removed the effects in most of at least three reviews."""
    reviews = _reviews() if reviews is None else reviews
    volume, kept, n = _volume(reviews, "sfx", default_volume)
    return {"volume": max(0.1, min(1.0, volume)), "keep": round(kept, 3), "n": n, "off": n >= MIN_EVIDENCE and kept < 0.4}


def style_prefs(preset_id: str = "", reviews: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Subtitle style fields this user set to the same kind of value in two or more reviews: `{field: value}` (the latest value
    for names, the median for numbers). Only reviews of the same preset count when `preset_id` is given."""
    reviews = _reviews() if reviews is None else reviews
    seen: Dict[str, List[Any]] = {}
    for r in reviews:
        if preset_id and r.get("preset_id") and r["preset_id"] != preset_id:
            continue
        for k, pair in (r.get("style") or {}).items():
            if isinstance(pair, list) and len(pair) == 2 and pair[1] is not None:
                seen.setdefault(k, []).append(pair[1])
    out: Dict[str, Any] = {}
    for k, values in seen.items():
        if len(values) < 2:
            continue
        numbers = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        out[k] = round(_median(numbers), 1) if len(numbers) == len(values) else values[-1]
    return out


def trim_prefs(reviews: Optional[List[Dict[str, Any]]] = None) -> Dict[str, float]:
    """Seconds this user moves the start and the end of the video (median, shrunk, at most half a second either way)."""
    reviews = _reviews() if reviews is None else reviews
    out = {}
    for side in ("start", "end"):
        moves = [float((r.get("trim") or {}).get(side, 0.0)) for r in reviews if r.get("trim")]
        moves = [m for m in moves if abs(m) <= 3.0]             # a far bigger move is a decision about content, not a habit
        out[side] = round(max(-0.5, min(0.5, _median(moves) * len(moves) / (len(moves) + PRIOR))), 2) if moves else 0.0
    return out


def _believable(word: str, videos: int) -> bool:
    """May `word`, seen in `videos` different videos, be called a word this presenter uses? Never one the user has corrected away from.
    A word the Persian word list finds to be no word needs two videos: a mistake repeated through one video's subtitles looks like a
    favourite word to a counter. Words the list cannot judge (names, English) pass on the usual count."""
    import learn
    import wordlist

    if learn.key(word) in learn.known_wrong():
        return False
    seen = wordlist.look([word])
    return videos >= 2 or not (seen and word in seen["unknown"])


def speech(items: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """How this presenter speaks, over every remembered video: median pace and pauses, and the words they use in most videos."""
    items = entries() if items is None else items
    # The same recording edited several times is one video: only its latest edit counts, or its words would look like a habit.
    latest = {e.get("video") or e.get("job") or str(k): e for k, e in enumerate(items)}
    items = sorted(latest.values(), key=lambda e: e.get("at", 0))
    seen = [e["speech"] for e in items if (e.get("speech") or {}).get("words", 0) >= 30]
    if not seen:
        return {"videos": 0}
    count: Counter = Counter()
    videos: Counter = Counter()
    for s in seen:
        for w, n in (s.get("top_words") or {}).items():
            count[w] += int(n)
            videos[w] += 1
    words = sorted(count, key=lambda w: (videos[w], count[w]), reverse=True)
    med = lambda k: _median([float(s.get(k, 0)) for s in seen if s.get(k)] or [0.0])  # noqa: E731
    return {"videos": len(seen), "wpm": round(med("wpm")), "sentence_words": round(med("sentence_words"), 1), "sentence_pause": round(med("sentence_pause"), 2),
            "phrase_pause": round(med("phrase_pause"), 2), "fillers_per_min": round(med("fillers_per_min"), 2), "hiccups_per_min": round(med("hiccups_per_min"), 2),
            "informal_share": round(med("informal_share"), 2), "words": [w for w in words if (videos[w] >= 2 or count[w] >= 4) and _believable(w, videos[w])][:60],
            "openings": [s["opening"] for s in seen[-3:] if s.get("opening")], "closings": [s["closing"] for s in seen[-3:] if s.get("closing")],
            "topics": [e["topic"] for e in items[-8:] if e.get("topic")]}


def hotwords(limit: int = 30) -> List[str]:
    """The presenter's own words worth telling a speech recogniser about: longer words they say in several videos."""
    return [w for w in speech().get("words", []) if len(_key(w)) >= 4][:limit]


def lessons(limit: int = 6) -> List[str]:
    """The most recent one-line lessons drawn from reviewed edits (newest last), without repeats. Lessons drawn before the
    present picture craft (picture_craft.SINCE) are left out: they were about pictures that are no longer made that way."""
    from . import picture_craft

    with _lock:
        rows = [r for r in _load()["lessons"] if float(r.get("at", 0)) >= picture_craft.SINCE]
    out: List[str] = []
    for row in reversed(rows):
        text = str(row.get("text", "")).strip()
        if text and row.get("on", True) and all(_alike(text, o) < 0.7 for o in out):
            out.append(text)
        if len(out) >= limit:
            break
    return out[::-1]


def _alike(a: str, b: str) -> float:
    import difflib

    return difflib.SequenceMatcher(a=a.lower(), b=b.lower(), autojunk=False).ratio()


def describe(who: str) -> str:
    """What this memory says to one of the models, as a few plain sentences ("" when there is nothing worth saying yet).

    `who` is "director" (pictures and zooms), "subtitles" (the correcting model), "music", or "kit" (title and description).
    """
    sp = speech()
    lines: List[str] = []
    if who == "director":
        pp = picture_prefs()
        if pp["n"] >= MIN_EVIDENCE:
            for kind, row in pp["by_kind"].items():
                if row["n"] >= MIN_EVIDENCE and row["keep"] <= 0.5:
                    lines.append(f"They delete most `{kind}` pictures ({round((1 - row['keep']) * 100)}%): add one only when it is clearly the point of the line.")
                elif row["n"] >= MIN_EVIDENCE + 2 and row["keep"] >= 0.92:
                    lines.append(f"They keep almost every `{kind}` picture.")
            for timing, row in pp["by_timing"].items():
                if row["n"] >= MIN_EVIDENCE and abs(row["shift"]) >= 0.2:
                    lines.append(f"They move `{timing}` pictures about {abs(row['shift']):.1f}s {'earlier' if row['shift'] < 0 else 'later'}.")
            if pp["density"] <= 0.85:
                lines.append("They want fewer pictures than you plan: keep only the strongest.")
            elif pp["density"] >= 1.1:
                lines.append("They add pictures by hand: do not leave drawable words bare.")
            if pp["avoid"]:
                lines.append("They deleted these more than once, never show them: " + ", ".join(pp["avoid"][:10]) + ".")
        if sp.get("videos"):
            lines.append(f"The presenter speaks at about {sp['wpm']} words a minute" + (f" in sentences of about {sp['sentence_words']:.0f} words." if sp.get("sentence_words") else "."))
        learned = lessons()
        if learned:
            lines.append("Lessons from their earlier reviews: " + " ".join(f"({k + 1}) {t}" for k, t in enumerate(learned)))
    elif who == "subtitles":
        if sp.get("words"):
            lines.append("Words this speaker may say (names and subject words): " + "، ".join(sp["words"][:30]) + ". If a word is unclear and one of these sounds like it, it may be that one; never put one in where the sound does not match.")
        if sp.get("videos") and sp.get("informal_share", 0) >= 0.08:
            lines.append("They speak informal Persian («می‌شه», «رو»): keep spoken forms, do not rewrite them as written Persian.")
    elif who == "music":
        mp = music_prefs()
        if mp["liked"]:
            lines.append("Styles they kept before: " + ", ".join(mp["liked"]) + ".")
        if mp["disliked"]:
            lines.append("Styles they removed before: " + ", ".join(mp["disliked"]) + ".")
        if sp.get("videos"):
            lines.append(f"The presenter speaks at about {sp['wpm']} words a minute ({'fast' if sp['wpm'] >= 165 else 'calm' if sp['wpm'] <= 125 else 'a normal pace'}).")
    elif who == "kit":
        if sp.get("openings"):
            lines.append("How they usually open a video: «" + "» / «".join(sp["openings"][-2:]) + "».")
        if sp.get("topics"):
            lines.append("Their recent videos were about: " + "; ".join(sp["topics"][-5:]) + ".")
        if sp.get("videos"):
            lines.append("They speak " + ("informally" if sp.get("informal_share", 0) >= 0.08 else "formally") + ": write the title and description in the same voice.")
    return " ".join(lines)


# ─────────────────────────────────────────────────────────────
# 3. The written account, made while the studio is idle
# ─────────────────────────────────────────────────────────────
_SUMMARY_SCHEMA = {"type": "object", "properties": {"summary": {"type": "string", "maxLength": 700},
                                                    "lessons": {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 150}}},
                   "required": ["summary", "lessons"]}
_SUMMARY_SYSTEM = (
    "You keep the notebook of an automatic video editor. You are given the facts of one edit of a Persian talking-head video: what the editor did, and "
    "(when the user reviewed it) exactly what the user changed afterwards. Write `summary`: four to six plain English sentences that say what the video "
    "was about, how it was edited (cuts, pictures and what they showed, zooms, highlighted words, music) and what the user changed and what that says "
    "about their taste. Then `lessons`: up to four short instructions for the NEXT edit of a DIFFERENT video. A lesson is a general rule about a kind of "
    "thing, never about one named picture or one number from this video: \"Do not show pictures of abstract ideas such as extracts or essences.\" is a "
    "lesson; \"Do not include the picture of 'sour extract'.\" and \"Move the 'salty food' picture by -0.4 seconds.\" are not. Write lessons only about "
    "WHAT to show, cut or highlight (which kinds of pictures the user deletes or adds, which kinds of words they un-highlight, which kinds of cuts they "
    "put back). Do not write lessons about timing in seconds, lengths, volumes, font sizes or the trim: those are measured and applied separately. "
    "If the user changed nothing, did not review the edit, or the changes show no rule, `lessons` is an empty list. "
    "Never invent a number that is not in the facts."
)


def facts(entry: Dict[str, Any]) -> str:
    """One remembered job as the plain list of facts the summarising model reads."""
    a, s, r = entry.get("auto") or {}, entry.get("speech") or {}, entry.get("review")
    rows = [f"Video: {entry.get('video', '')}, {entry.get('seconds', 0):.0f} seconds after editing. Topic: {entry.get('topic') or 'unknown'}."]
    if s.get("words"):
        rows.append(f"Speech: {s['words']} words at {s.get('wpm', 0)} words a minute, sentences of about {s.get('sentence_words', 0)} words, "
                    f"{s.get('fillers_per_min', 0)} thinking sounds and {s.get('hiccups_per_min', 0)} hiccups a minute.")
    cuts = a.get("cuts") or {}
    rows.append(f"Editor's cuts: {cuts.get('dead_air', 0)} pauses, {cuts.get('fillers', 0)} thinking sounds, {cuts.get('hiccups', 0)} hiccups, "
                f"{cuts.get('retakes', 0)} first takes of a sentence said twice, {a.get('cut_seconds', 0):.0f} seconds removed in all.")
    pics = a.get("pictures") or []
    rows.append(f"Editor's pictures ({len(pics)}): " + "; ".join(f"{p['concept']} ({p['kind']}, {p['timing']}, {p.get('hold') or 0:.1f}s)" for p in pics[:30]) + ".")
    e = a.get("emphasis") or {}
    rows.append(f"Zooms: {a.get('zooms', 0)}. Highlighted words: {e.get('words', 0)} in {e.get('captions', 0)} subtitles. "
                f"Music: {(a.get('music') or {}).get('style') or 'none'}. Sound effects: {(a.get('sfx') or {}).get('count', 0)}.")
    if not r:
        rows.append("The user has not reviewed this edit.")
        return "\n".join(rows)
    p, c = r.get("pictures") or {}, r.get("cuts") or {}
    rows.append("USER CHANGES:")
    rows.append(f"- Pictures: kept {p.get('kept', 0)} of {len(p.get('rows') or [])}; deleted: {', '.join(p.get('deleted') or []) or 'none'}; added by hand: {p.get('added_by_hand', 0)}.")
    for m in (p.get("moved") or [])[:12]:
        rows.append(f"- Picture «{m['concept']}»: start moved {m['shift']:+.1f}s, length x{m['hold_ratio']:.2f}.")
    rows.append(f"- Cuts put back: {json.dumps(c.get('restored') or {})} of made {json.dumps(c.get('made') or {})}; cuts added: {c.get('added', 0)} "
                f"({c.get('added_seconds', 0)}s, {c.get('added_in_silence', 0)} of them in silence)" + (f", removing the words: {' '.join(c['added_words'][:20])}" if c.get("added_words") else "") + ".")
    z, em, w = r.get("zooms") or {}, r.get("emphasis") or {}, r.get("words") or {}
    rows.append(f"- Zooms: kept {z.get('kept', 0)} of {z.get('made', 0)}, added {z.get('added', 0)}.")
    rows.append(f"- Highlighted words removed: {'، '.join(em.get('removed') or []) or 'none'}; added: {'، '.join(em.get('added') or []) or 'none'}.")
    rows.append(f"- Subtitle words re-written: {w.get('rewritten', 0)}, deleted: {w.get('deleted', 0)}, added: {w.get('added', 0)}.")
    for name in ("music", "sfx"):
        if r.get(name):
            rows.append(f"- {name}: {'kept' if r[name].get('kept') else 'removed or muted'}, volume {r[name].get('volume_before')} -> {r[name].get('volume_after')}.")
    if r.get("style"):
        rows.append("- Subtitle style changed: " + ", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in r["style"].items()) + ".")
    t = r.get("trim") or {}
    if abs(t.get("start", 0)) >= 0.1 or abs(t.get("end", 0)) >= 0.1:
        rows.append(f"- Trim moved: start {t.get('start', 0):+.1f}s, end {t.get('end', 0):+.1f}s.")
    return "\n".join(rows)


def pending() -> List[str]:
    """Jobs whose account is not written yet (a review that arrived after the account makes the job pending again)."""
    return [e["job"] for e in entries() if not e.get("summarised") and (e.get("auto") or e.get("review"))]


def summarise(job_id: str, ask: Optional[Callable[[str, str, Dict[str, Any]], Optional[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """Write the account of one job and keep its lessons. `ask(system, user, schema)` answers with the parsed JSON (the Auto
    Edit model by default). Without an answer the entry stays pending, so it is tried again at the next idle moment."""
    with _lock:
        entry = _load()["entries"].get(job_id)
    if not entry:
        raise KeyError("Unknown job")
    if ask is None:
        from . import brain

        ask = lambda system, user, schema: brain.ask_json(system, user, schema, temperature=0.2, max_tokens=700, language="en")[0]  # noqa: E731
    data = ask(_SUMMARY_SYSTEM, facts(entry), _SUMMARY_SCHEMA)
    if not isinstance(data, dict) or not str(data.get("summary", "")).strip():
        return {"ok": False}
    summary = re.sub(r"\s+", " ", str(data["summary"])).strip()[:900]
    learned = [re.sub(r"\s+", " ", str(x)).strip()[:160] for x in (data.get("lessons") or []) if str(x).strip()][:4] if entry.get("review") else []
    with _lock:
        full = _load()
        e = full["entries"].get(job_id)
        if e is None:
            return {"ok": False}
        e.update(summary=summary, lessons=learned, summarised=True, summarised_at=round(time.time(), 1))
        full["lessons"] = [x for x in full["lessons"] if x.get("job") != job_id] + [{"text": t, "job": job_id, "at": round(time.time(), 1), "on": True} for t in learned]
        _save(full)
    return {"ok": True, "summary": summary, "lessons": learned}


def idle_tick(busy: Callable[[], bool], run: Callable[[Callable[[], None]], None], release: Optional[Callable[[], None]] = None, limit: int = 2) -> int:
    """Write up to `limit` pending accounts if nothing else is using the graphics card. `busy()` says whether a job or task
    holds it, `run(fn)` runs `fn` while holding it, `release()` frees the model afterwards. Returns how many were written."""
    todo = pending()[:limit]
    if not todo or busy():
        return 0
    done = [0]

    def work() -> None:
        for job_id in todo:
            try:
                if summarise(job_id).get("ok"):
                    done[0] += 1
            except Exception:
                continue

    run(work)
    if release and done[0]:
        release()
    return done[0]


def set_lesson(index_text: str, on: bool) -> bool:
    """Switch one lesson on or off by its text; False when there is no such lesson."""
    with _lock:
        data = _load()
        hit = [x for x in data["lessons"] if x.get("text") == index_text]
        for x in hit:
            x["on"] = bool(on)
        if hit:
            _save(data)
        return bool(hit)


def forget() -> None:
    """Empty the memory (the corrections in learn.py and the voice print are separate and stay)."""
    with _lock:
        _save({"version": 1, "entries": {}, "lessons": []})


def overview() -> Dict[str, Any]:
    """Everything the Memory card shows: the numbers each stage will use next time, the lessons and the journal."""
    items = entries()
    with _lock:
        all_lessons = _load()["lessons"]
    return {
        "videos": len(items), "reviewed": sum(1 for e in items if e.get("review")), "pending": len(pending()),
        "speech": speech(items), "tighten": tighten_prefs(), "pictures": picture_prefs(), "music": music_prefs(), "sfx": sfx_prefs(),
        "style": style_prefs(), "trim": trim_prefs(), "emphasis_density": emphasis_density(0.35),
        "lessons": [{"text": x.get("text", ""), "on": bool(x.get("on", True)), "job": x.get("job", "")} for x in all_lessons][-MAX_LESSONS:],
        "journal": [{"job": e["job"], "video": e.get("video", ""), "at": e.get("at"), "topic": e.get("topic", ""), "seconds": e.get("seconds"),
                     "summary": e.get("summary", ""), "reviewed": bool(e.get("review")), "pictures": len((e.get("auto") or {}).get("pictures") or []),
                     "deleted": ((e.get("review") or {}).get("pictures") or {}).get("deleted") or [], "lessons": e.get("lessons") or []} for e in items[::-1][:40]],
    }
