"""Making backgrounds: painting one from a description, and coming up with descriptions.

A background is a picture in the `backdrops` folder plus a small note beside it (`<id>.json`: the sentence it was painted
from, the seed, when). `paint()` adds one. `ideas()` produces the sentences to paint, three ways:

    from a description, same words     the one sentence, a different seed each time: the same room seen again
    from a description, reworded       the Auto Edit model writes the sentence out as several different rooms of the same kind
                                       (other furniture, other light, another corner), each then painted
    from the video                     no description at all: the model is told what the video is about (its topic and the
                                       account of the edit, when it was edited before), what the presenter's other videos were
                                       about, and which backgrounds they chose before, and proposes rooms that suit

The caller paints the ideas one at a time, so the user sees each arrive and can stop.

Every painted background gets the same closing instruction (`TAIL`): a wall seen from a seat at a desk, lit from the front,
nothing in it that competes with the presenter. It is painted at the largest size the model does well (768 x 1344), sharpened
four times over and brought down to 1080 x 1920; the slight softness the finished video shows is added later, at compositing
(`backdrop.fit_background`), so the stored picture stays sharp and the amount of blur stays a choice.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import backdrop

TAIL = (" Photograph of an empty room seen straight on at eye level from a seat at a desk, the back wall about two metres away, soft even daylight from the front, "
        "natural colours, calm and tidy, realistic, very high detail, sharp. No people, no text, no letters, no logos, no watermark.")
CHOSEN = backdrop.CACHE / "chosen.json"

_IDEA_SCHEMA = {
    "type": "object",
    "properties": {"rooms": {"type": "array", "minItems": 1, "maxItems": 8, "items": {
        "type": "object",
        "properties": {"name": {"type": "string", "maxLength": 30}, "scene": {"type": "string", "maxLength": 320}},
        "required": ["name", "scene"]}}},
    "required": ["rooms"],
}
_RULES = (
    " Each room: `name`, two or three plain English words; `scene`, one or two English sentences saying what is seen on the wall behind a person seated at a desk: "
    "the kind of room, the furniture and objects on or against the wall, the materials and colours, the light. Rooms a viewer finds calm and trustworthy, not busy. "
    "Never a person, an animal, a screen, or anything with writing on it. Make the rooms clearly different from one another."
)


def note_of(ident: str) -> Dict[str, Any]:
    """What is known about a library background (the sentence it was painted from ...), {} for one added by hand."""
    try:
        return json.loads((backdrop.LIBRARY / f"{ident}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def thumbnail(choice: str, width: int = 360) -> Optional[Path]:
    """A small JPEG of a library background (made once, kept in the cache), for the picker."""
    import cv2

    src = backdrop.find(choice)
    if not src:
        return None
    out = backdrop.CACHE / "thumbs" / f"{src.stem}_{int(src.stat().st_mtime)}_{width}.jpg"
    if not out.is_file():
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            return None
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.resize(img, (width, max(1, round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


def _ident(name: str) -> str:
    """A file name for a background called `name`, not used by another one ("reading corner" -> reading_corner, reading_corner_2)."""
    base = "_".join("".join(c if c.isalnum() else " " for c in name.lower()).split())[:36] or "room"
    ident, n = base, 1
    taken = {b["id"] for b in backdrop.library()}
    while ident in taken:
        n += 1
        ident = f"{base}_{n}"
    return ident


def paint(name: str, scene: str, seed: int = -1) -> Dict[str, str]:
    """Paint a new background and add it to the library. `scene` says what the room is ("a quiet reading corner with a green
    armchair"); how it is framed and lit is added here, the same for every background. Returns its library entry.

    Raises ValueError for an unusable description."""
    from ai import image as ai_image

    from . import assets

    scene = " ".join(scene.split())
    if len(scene) < 8:
        raise ValueError("Say in a sentence what the room looks like.")
    ident = _ident(name or scene[:30])
    backdrop.LIBRARY.mkdir(parents=True, exist_ok=True)
    seed = seed if seed >= 0 else int(time.time() * 1000) % 2_000_000_000
    made = ai_image.generate(scene.rstrip(".") + "." + TAIL, backdrop.CACHE / "painted", aspect="portrait", quality="ultra", seed=seed)
    target = backdrop.LIBRARY / f"{ident}.png"
    try:
        assets.upscale(Path(made["path"]), target, "photo", 1080)
    except Exception:
        import shutil

        shutil.copy(made["path"], target)
    Path(made["path"]).unlink(missing_ok=True)
    (backdrop.LIBRARY / f"{ident}.json").write_text(json.dumps({"scene": scene, "seed": seed, "made": int(time.time())}, ensure_ascii=False), encoding="utf-8")
    return {"id": ident, "name": ident.replace("_", " ").capitalize(), "path": str(target)}


def chose(ident: str) -> None:
    """Remember that an edit was made with this background (the next suggestions lean toward what gets chosen)."""
    try:
        counts = json.loads(CHOSEN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        counts = {}
    counts[ident] = int(counts.get(ident, 0)) + 1
    CHOSEN.parent.mkdir(parents=True, exist_ok=True)
    CHOSEN.write_text(json.dumps(counts, ensure_ascii=False), encoding="utf-8")


def favourites(limit: int = 4) -> List[str]:
    """The backgrounds chosen most often, as the sentences they were painted from (or their names)."""
    try:
        counts = json.loads(CHOSEN.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    top = sorted(counts.items(), key=lambda kv: -int(kv[1]))[:limit]
    return [note_of(i).get("scene") or i.replace("_", " ") for i, _ in top]


def context(video: Optional[Path]) -> str:
    """What the model is told when it proposes rooms without a description: this video's subject when it was edited before, what
    the presenter's other videos were about, and what they picked earlier. "" when nothing is known yet."""
    from . import profile

    rows = profile.entries()
    lines: List[str] = []
    if video is not None:
        stem = video.stem.removesuffix("_clean")
        mine = next((e for e in reversed(rows) if Path(str(e.get("video", ""))).stem.removesuffix("_clean") == stem), None)
        if mine:
            lines.append("This video: " + str(mine.get("summary") or mine.get("topic") or "")[:400])
    topics = [str(e.get("topic") or "") for e in rows[-6:] if e.get("topic")]
    if topics:
        lines.append("The presenter's recent videos were about: " + " | ".join(t[:120] for t in topics))
    liked = favourites()
    if liked:
        lines.append("Backgrounds the presenter chose before: " + " | ".join(liked))
    return "\n".join(line for line in lines if line.strip())


def ideas(count: int, text: str = "", vary: str = "both", video: Optional[Path] = None, language: str = "fa") -> Dict[str, Any]:
    """`count` rooms to paint: `{ideas: [{name, scene, seed}], note}`.

    With `text`: `vary` "seeds" repeats the sentence with different seeds, "words" has the model write it out as different rooms
    of the same kind (all painted with one seed, so only the words differ), "both" does both. Without `text` the rooms come from
    what is known about the video and the presenter (`context`). When the model does not answer, the sentence itself (or, with no
    sentence, a plain library) is used with different seeds and `note` says so."""
    from . import brain

    count = max(1, min(8, int(count)))
    text = " ".join(text.split())[:400]
    base = int(time.time()) % 1_000_000
    seeds = [base + 7919 * k for k in range(count)]
    if text and vary == "seeds":
        return {"ideas": [{"name": text[:28], "scene": text, "seed": s} for s in seeds], "note": ""}
    if text:
        system = ("You describe rooms to be painted as the background of a video of a person sitting at a desk and talking. The user says, in any language, what kind of "
                  f"background they want. Write {count} different rooms of exactly that kind: keep what they asked for, vary everything they left open." + _RULES)
        user = f"What they want: {text}"
    else:
        known = context(video)
        system = (f"You choose backgrounds for a video of a person sitting at a desk and talking to the camera. Propose {count} rooms that suit what the video is about "
                  "and the kind of videos this presenter makes: a room such a person would believably record in." + _RULES)
        user = known or "Nothing is known about the video yet: propose rooms that suit an educational talk."
    data, meta = brain.ask_json(system, user, _IDEA_SCHEMA, temperature=0.9, max_tokens=180 * count + 120, language=language)
    rooms = [(str(r.get("name", "")).strip(), " ".join(str(r.get("scene", "")).split())) for r in (data or {}).get("rooms", []) if isinstance(r, dict)]
    rooms = [(n or s[:28], s) for n, s in rooms if len(s) >= 12][:count]
    if not rooms:
        fallback = text or "A cozy home library with warm wooden bookshelves full of books, a small lamp and a green plant"
        return {"ideas": [{"name": fallback[:28], "scene": fallback, "seed": s} for s in seeds],
                "note": "The AI model did not answer" + (f" ({meta.get('error')})" if meta.get("error") else "") + ", so the same description is painted with different seeds."}
    same_seed = bool(text) and vary == "words"
    return {"ideas": [{"name": n, "scene": s, "seed": seeds[0] if same_seed else seeds[k]} for k, (n, s) in enumerate(rooms)], "note": ""}
