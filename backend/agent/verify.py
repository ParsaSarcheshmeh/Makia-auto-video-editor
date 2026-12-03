"""Checking a project after the agent changed it, and proving what really changed.

Three jobs, all of them read-only:

    check(project)                    structural problems the editor would trip on: zooms that overlap, a zoom or
                                      picture outside the kept part, a missing file, a volume off the fader.
    diff(before, after, claimed)      what actually moved, which claimed changes did not happen, and which changes
                                      happened that nobody asked for. The agent's reply is only trusted as far as
                                      this agrees with it.
    to_output / to_source             source seconds <-> finished-video seconds, agreeing with editor.Timing.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import ops

MAX_ISSUES = 40


def _timing(project: Dict[str, Any], duration: float = 0.0):
    """An `editor.Timing` for the project's edit, with the same fields the editor's own export uses."""
    from editor import Timing

    e = project.get("edit") or {}
    return Timing({"trim_start": e.get("trimStart", 0.0), "trim_end": e.get("trimEnd", 0.0), "cuts": e.get("cuts", []),
                   "speed": e.get("speed", 1.0), "freezes": e.get("freezes", []), "playback": e.get("playback", "normal")},
                  duration)


def check(project: Dict[str, Any], *, duration: float = 0.0, roots: Optional[List[str]] = None) -> Dict[str, Any]:
    """`{"ok": bool, "issues": [{"level": "error"|"warning", "code", "message", "at"?}]}`; never raises."""
    issues: List[Dict[str, Any]] = []

    def issue(level: str, code: str, message: str, at: Any = None) -> None:
        item = {"level": level, "code": code, "message": message}
        if at is not None:
            item["at"] = at
        issues.append(item)

    try:
        e = project.get("edit") if isinstance(project.get("edit"), dict) else {}
        d, lo, hi = ops.window(project, duration)
        if d and (lo < -0.01 or hi > d + 0.01):
            issue("error", "trim_outside_video", f"The kept part {ops._fmt(lo)}-{ops._fmt(hi)} s goes past the {ops._fmt(d)} s video")
        if hi - lo < 0.2:
            issue("error", "trim_too_short", "The kept part is shorter than 0.2 s")
        if hi <= lo:
            issue("error", "trim_inverted", "The trim ends before it starts")

        cuts = e.get("cuts") or []
        for n, cut in enumerate(cuts if isinstance(cuts, list) else [], 1):
            try:
                a, b = float(cut[0]), float(cut[1])
            except (TypeError, ValueError, IndexError, KeyError):
                issue("error", "cut_pair", f"Cut {n} is not a [start, end] pair")
                continue
            if not (math.isfinite(a) and math.isfinite(b)):
                issue("error", "cut_pair", f"Cut {n} has a time that is not a number")
        if isinstance(cuts, list) and cuts:
            from editor import _normalized_cuts

            _, removed = _normalized_cuts(cuts, lo, hi)
            if hi - lo - removed < 0.1:
                issue("error", "cuts_too_long", "The cuts leave less than 0.1 s of footage")

        zooms = [z for z in e.get("zooms") or [] if isinstance(z, dict)]
        ordered = sorted(zooms, key=lambda z: (float(z.get("start", 0)), float(z.get("end", 0))))
        for i, z in enumerate(ordered):
            a, b = float(z.get("start", 0)), float(z.get("end", 0))
            if b - a < 0.05:
                issue("error", "zoom_empty", f"A zoom from {ops._fmt(a)} to {ops._fmt(b)} s has no length", {"start": a, "end": b})
            if b > lo + 0.01 and a < hi - 0.01 and (a < lo - 0.01 or b > hi + 0.01):
                issue("warning", "zoom_outside_trim", f"A zoom at {ops._fmt(a)}-{ops._fmt(b)} s reaches outside the kept part", {"start": a, "end": b})
            elif b <= lo + 0.01 or a >= hi - 0.01:
                issue("warning", "zoom_outside_trim", f"A zoom at {ops._fmt(a)}-{ops._fmt(b)} s is outside the kept part {ops._fmt(lo)}-{ops._fmt(hi)} s and never shows",
                      {"start": a, "end": b})
            scale = float(z.get("scale", 1.0 + float(z.get("amount", 0.4))))
            if not ops.ZOOM_MIN <= scale <= ops.ZOOM_MAX:
                issue("error", "zoom_scale", f"A zoom scale of {scale:g}x is not allowed", {"start": a, "end": b})
            if i and a < float(ordered[i - 1].get("end", 0)) - 0.01:
                issue("error", "zoom_overlap", f"Zooms overlap at {ops._fmt(max(a, float(ordered[i - 1].get('start', 0))))} s",
                      {"start": a, "end": b})

        for c in project.get("captions") or []:
            if isinstance(c, dict) and float(c.get("end", 0)) <= float(c.get("start", 0)):
                issue("error", "caption_times", f"Caption '{c.get('id')}' ends before it starts")

        video = project.get("video") or ""
        if video and not ops.resolve_file(video, roots):
            issue("error", "video_missing_file", f"The video file is missing: {video}")
        for key in ("overlays", "tracks"):
            for item in project.get(key) or []:
                if not isinstance(item, dict):
                    continue
                raw = item.get("path") or ""
                if raw and not ops.resolve_file(raw, roots):
                    issue("error", f"{key[:-1]}_missing_file", f"A {'picture' if key == 'overlays' else 'sound'} file is missing: {raw}", item.get("id"))
                if key == "overlays" and raw and float(item.get("end", 0)) <= float(item.get("start", 0)):
                    issue("error", "overlay_times", f"Picture '{item.get('id')}' ends before it starts", item.get("id"))

        vol = e.get("volume", 1.0)
        try:
            v = float(vol)
        except (TypeError, ValueError):
            v = -1.0
        if not ops.VOLUME_MIN <= v <= ops.VOLUME_MAX:
            issue("error", "volume_range", f"Video volume {vol!r} is outside 0-2")
        for t in project.get("tracks") or []:
            if isinstance(t, dict) and t.get("volume") is not None:
                try:
                    tv = float(t["volume"])
                except (TypeError, ValueError):
                    tv = -1.0
                if not ops.MUSIC_MIN <= tv <= ops.MUSIC_MAX and tv != 0:
                    issue("error", "music_volume_range", f"Track '{t.get('id')}' volume {tv:g} is outside {ops.MUSIC_MIN}-{ops.MUSIC_MAX}")
    except Exception as exc:  # a damaged project must still give an answer, not take the turn down
        issue("error", "unreadable", f"The project could not be read: {exc}")
    errors = [i for i in issues if i["level"] == "error"]
    return {"ok": not errors, "issues": issues[:MAX_ISSUES], "errors": len(errors), "warnings": len(issues) - len(errors)}


# ─────────────────────────────────────────────────────────────
# Proving the changes
# ─────────────────────────────────────────────────────────────
# An operation and the change keys that prove it happened. A claimed op with no entry here (reads, looks, memory)
# changes nothing, so it is never asked to prove itself.
PROOFS: Dict[str, set] = {
    # The direction matters: an op that adds something is not proved by a change key that says something was removed,
    # which is how "I removed the zoom" used to be "proved" by a zoom that had just been added.
    "add_zoom": {"zoom", "zoom_added"},
    "remove_zoom": {"zoom_removed"},
    "scale_zooms": {"zoom", "zoom_added", "zoom_removed"},
    # A trim that cuts a zoom or a picture out of the kept part changes those too, and says so in its own keys.
    "set_trim": {"trim", "zoom", "zoom_added", "zoom_removed", "overlay", "overlay_removed"},
    "set_output": {"output", "canvas"},
    "cut_range": {"cuts"},
    "add_overlay": {"overlay"},
    "move_overlay": {"overlay_moved", "overlay"},
    "remove_overlay": {"overlay_removed"},
    "add_text": {"text"},
    "update_title": {"text"},
    "update_caption": {"caption"},
    "add_captions": {"caption"},
    "set_caption_style": {"style"},
    "set_music": {"music", "music_volume", "music_start"},
    "generate_music": {"music", "music_volume", "music_start", "music_unmuted"},
    "mute_music": {"music", "music_muted", "music_unmuted"},
    "set_volume": {"volume"},
    "set_look": {"look"},
    "set_speed": {"speed"},
    "set_clip_motion": {"clips"},
    "set_clip_look": {"clips"},
    "add_grade_range": {"fxRanges"},
    "update_grade_range": {"fxRanges"},
    "set_clip_transition": {"clips"},
    "set_clip_speed_ramp": {"clips"},
    "apply_principle": {"zoom", "zoom_added", "zoom_removed", "overlay", "overlay_removed", "text", "caption",
                        "music", "music_volume", "music_start", "music_muted", "trim", "volume", "style",
                        "font_size", "position", "output", "look"},
}

# Ops that change nothing (they read, look, remember or are computed: apply_principle's own ops are claimed one by one).
HELPERS = {"read_project", "read_captions", "render_preview", "look_at", "remember", "apply_principle", "move_overlay_style"}

# Change-key heads that name a family directly ("zoom_removed:zoom:1-2-0.4" is a zoom change).
_HEADS = {"edit.zooms": "zoom", "zoom_added": "zoom", "zoom_removed": "zoom", "overlay_moved": "overlay",
          "overlay_removed": "overlay", "text_moved": "text", "text_removed": "text", "zooms_dropped": "trim",
          "overlays_dropped": "trim", "caption_order": "caption", "overlay_order": "overlay", "text_order": "text",
          "music_order": "music"}
# "edit.<field>" change keys and the family they belong to when that is not the field name itself.
_FIELDS = {"trimStart": "trim", "trimEnd": "trim", "output": "output", "volume": "volume",
           "look": "look", "lookStrength": "look", "look_strength": "look"}
# The subtitle style's own fields: a claim like "font_size=70" is a claim about the style, whose change keys are
# "style.<field>" and "style=<id>".
_STYLE_FIELDS = {"font_size", "important_font_size", "position"}


def changed_paths(before: Dict[str, Any], after: Dict[str, Any]) -> List[str]:
    """Every leaf that differs, without the noise the renderer ignores (`url` follows `path`)."""
    return [p for p in ops._diff_paths(before, after) if not p.endswith(".url") and ".url[" not in p]


def _reordered(before: List[Any], after: List[Any]) -> bool:
    """True when the same ids are present on both sides but in another order (no item was added or removed)."""
    old = [str(item.get("id")) for item in before if isinstance(item, dict)]
    new = [str(item.get("id")) for item in after if isinstance(item, dict)]
    return old != new and len(old) == len(new) and set(old) == set(new)


def changed_keys(before: Dict[str, Any], after: Dict[str, Any]) -> List[str]:
    """Stable keys for everything that changed, whatever the order it was done in.

    Shapes: "zoom:10.0-13.0-0.4" (a zoom's new span and amount), "zoom_added:zoom:...", "zoom_removed:zoom:...",
    "overlay:<id>", "overlay_moved:<id>", "overlay_removed:<id>", "text:<id>", "caption:<id>:<field>",
    "music:<path>", "music_volume", "music_muted", "music_unmuted", "edit.<field>", "style=<id>", "style.<field>".
    """
    keys: List[str] = []
    reasons = ops._diff_paths(before, after)
    roots = {p.split(".", 1)[0].split("[", 1)[0] for p in reasons}
    b, a = before, after
    if "edit" in roots:
        be, ae = b.get("edit") or {}, a.get("edit") or {}
        keys += ["edit." + k for k in sorted(set(be) | set(ae), key=str)
                 if k != "zooms" and not ops._same(be.get(k), ae.get(k))]
        keys += _zoom_keys(be.get("zooms") or [], ae.get("zooms") or [])
    if "overlays" in roots:
        bo = {o.get("id"): o for o in b.get("overlays") or [] if isinstance(o, dict)}
        ao = {o.get("id"): o for o in a.get("overlays") or [] if isinstance(o, dict)}
        for i in sorted(set(bo) | set(ao), key=str):
            if i not in ao:
                keys.append(f"overlay_removed:{i}")
            elif i not in bo:
                keys.append(f"overlay:{i}")
            elif not ops._same(bo[i], ao[i]):
                keys.append(f"overlay_moved:{i}")
        if _reordered(b.get("overlays") or [], a.get("overlays") or []):
            keys.append("overlay_order")
    if "texts" in roots:
        bt = {t.get("id"): t for t in b.get("texts") or [] if isinstance(t, dict)}
        at = {t.get("id"): t for t in a.get("texts") or [] if isinstance(t, dict)}
        for i in sorted(set(bt) | set(at), key=str):
            if i not in at:
                keys.append(f"text_removed:{i}")
            elif i not in bt:
                keys.append(f"text:{i}")
            elif not ops._same(bt[i], at[i]):
                keys.append(f"text_moved:{i}")
        if _reordered(b.get("texts") or [], a.get("texts") or []):
            keys.append("text_order")
    if "captions" in roots:
        bc = {c.get("id"): c for c in b.get("captions") or [] if isinstance(c, dict)}
        ac = {c.get("id"): c for c in a.get("captions") or [] if isinstance(c, dict)}
        for i in sorted(set(bc) | set(ac), key=str):
            if i not in ac:
                keys.append(f"caption_removed:{i}")
            elif i not in bc:
                keys.append(f"caption:{i}")
            else:
                # Every field counts, not only the words and their times: a word-timing fix leaves text/start/end
                # untouched, and with no key for it the turn looked like it changed nothing and its project was
                # thrown away before Apply could see it.
                fields = sorted(set(bc[i]) | set(ac[i]), key=str)
                keys += [f"caption:{i}:{f}" for f in fields if not ops._same(bc[i].get(f), ac[i].get(f))]
        if _reordered(b.get("captions") or [], a.get("captions") or []):
            keys.append("caption_order")
    if "tracks" in roots:
        bt = {t.get("id"): t for t in b.get("tracks") or [] if isinstance(t, dict)}
        at = {t.get("id"): t for t in a.get("tracks") or [] if isinstance(t, dict)}
        for i in sorted(set(bt) | set(at), key=str):
            if i not in at:
                keys.append("music_removed")
            elif i not in bt or not ops._same(bt[i].get("path"), at[i].get("path")):
                keys.append(f"music:{at[i].get('path')}")
        for i in sorted(set(bt) & set(at)):
            if bool(bt[i].get("muted")) != bool(at[i].get("muted")):
                keys.append("music_muted" if at[i].get("muted") else "music_unmuted")
            keys += ["music_" + f for f in ("volume", "start", "trimIn", "duration") if not ops._same(bt[i].get(f), at[i].get(f))]
        if _reordered(b.get("tracks") or [], a.get("tracks") or []):
            keys.append("music_order")
    if "preset" in roots:
        bp, ap = b.get("preset") or {}, a.get("preset") or {}
        keys.append("style=" + str(ap.get("id") or ap.get("name") or "changed"))
        keys += ["style." + f for f in sorted(set(bp) | set(ap), key=str) if f != "id" and not ops._same(bp.get(f), ap.get(f))]
    for p in reasons:
        if p.split(".", 1)[0].split("[", 1)[0] not in {"edit", "overlays", "texts", "captions", "tracks", "preset", "video"}:
            keys.append(p)
    return keys


def _zoom_keys(bz: List[Any], az: List[Any]) -> List[str]:
    """Pairs old and new zooms up so "added", "removed" and "changed" are told apart.

    Zooms are kept sorted by start, so an insertion or a removal shifts every later zoom down or up the list;
    comparing by position would call all of them changed. A zoom equal to an old one at another position was moved
    by that shift and is not a change of its own.
    """
    gone = [z for z in bz if isinstance(z, dict)]
    fresh: List[Dict[str, Any]] = []
    for z in (z for z in az if isinstance(z, dict)):
        twin = next((g for g in gone if ops._same(g, z)), None)
        if twin is None:
            fresh.append(z)
        else:
            gone.remove(twin)
    keys: List[str] = []
    for z in list(fresh):
        # A new zoom whose span equals a removed one is that zoom with another amount.
        twin = next((g for g in gone if abs(float(g.get("start", 0)) - float(z.get("start", 0))) < 1e-6
                     and abs(float(g.get("end", 0)) - float(z.get("end", 0))) < 1e-6), None)
        if twin is not None:
            fresh.remove(z)
            gone.remove(twin)
            keys.append(ops._zoom_key(z))
    return keys + ["zoom_added:" + ops._zoom_key(z) for z in fresh] + ["zoom_removed:" + ops._zoom_key(z) for z in gone]


def _head(raw: str) -> str:
    """The family a change key or claim belongs to ("zoom_removed:zoom:1-2-0.4" -> "zoom", "edit.trimStart" -> "trim",
    "font_size=70" -> "style"). A family is what `PROOFS` is written in, so this is the one place that must know how
    every spelling of a thing is written down.

    A raw leaf path from a run_code script ("captions[0].text", "overlays[2].x") names the same families as the
    change keys the fixed ops return; without that mapping a script's edit was reported as "not applied".
    """
    head = raw.partition(":")[0].partition("=")[0]
    root = head.split("[", 1)[0].split(".", 1)[0]
    if root in ("captions", "overlays", "texts"):
        return {"captions": "caption", "overlays": "overlay", "texts": "text"}[root]
    if root == "tracks":
        return "music"
    if root == "preset":
        return "style"
    if head in _HEADS or head.startswith("style"):
        return _HEADS.get(head, "style")
    field = head[len("edit."):] if head.startswith("edit.") else head
    field = field.split(".", 1)[0].split("[", 1)[0]
    if field == "zooms":
        return "zoom"
    if field in _STYLE_FIELDS:
        return "style"
    return _FIELDS.get(field, field)


# The families that name one thing by id, and the word the claim uses for it.
_ITEM_FAMILIES = {"zoom": "zoom", "overlay": "overlay", "text": "text", "caption": "caption"}
# Every family any op can prove (the union of PROOFS' values), for telling a claim from a typo.
_FAMILIES = {family for families in PROOFS.values() for family in families}


# A change key's head -> the op that produces it, for claims given as keys instead of op names.
_KEY_OPS = {"zoom_added": "add_zoom", "zoom": "scale_zooms", "zoom_removed": "remove_zoom", "overlay": "add_overlay",
            "overlay_moved": "move_overlay", "overlay_removed": "remove_overlay", "text": "add_text", "text_moved": "update_title",
            "caption": "update_caption", "music": "set_music", "music_muted": "mute_music", "music_unmuted": "mute_music",
            "edit.volume": "set_volume", "edit.trimStart": "set_trim", "edit.trimEnd": "set_trim", "edit.output": "set_output"}


def _norm(name: str) -> str:
    """An operation name as this file compares it ("add_zoom", "Add Zoom" and "add zoom" are the same)."""
    return str(name).strip().lower().replace(" ", "_")


def _strip_head(rest: str) -> str:
    """`rest` without a leading change word, e.g. "zoom_removed:zoom:1-2-0.4" -> "zoom:1-2-0.4".

    Only known heads are stripped, so a plain "zoom:1-2-0.4" passes through unchanged and an overlay id that happens to
    contain an underscore is not touched.
    """
    head, sep, tail = rest.partition(":")
    if sep and (head in _KEY_OPS or head in _HEADS):
        return tail
    return rest


def _claim_parts(claim: str) -> Tuple[Optional[set], str, str]:
    """What a claim can prove: `(families, item, kind)`, or `(None, "", "")` for a claim that needs no proof.

    A claim is written by an op (`ops.py` returns exactly these strings) and is one of:

        add_zoom                         an op name, proving any change of that op's families
        remove_zoom:zoom:10-13-0.4       the same, aimed at one zoom, picture, title or caption
        zoom:10-13-0.4                   a change key word for word ("zoom_removed:zoom:...", "overlay_moved:<id>")
        music:<path>, music_muted        a change key that names its family and carries no item
        volume=0.4, font_size=70         a field and the value it was set to
        trim, output                     a family on its own

    `families` empty means the claim is not one this file understands, so nothing can prove it.
    """
    op, _, rest = claim.partition(":")
    op = _norm(op)
    if op in HELPERS:                       # reads, looks and memory change nothing
        return None, "", ""
    proves = PROOFS.get(op)
    if proves is not None:
        kind = {"update_caption": "caption", "add_captions": "caption", "add_text": "text", "update_title": "text", "remove_zoom": "zoom", "add_zoom": "zoom",
                "scale_zooms": "zoom", "move_overlay": "overlay", "remove_overlay": "overlay"}.get(op, "overlay")
        return proves, rest, kind
    family = _head(claim)                   # a change key or a field claim, not an op name
    if family not in _FAMILIES:
        return set(), "", ""
    kind = family if family in _ITEM_FAMILIES else ""
    return {family}, (rest if kind else ""), kind


def _claim_matches(claim: str, keys: List[str]) -> bool:
    """Did the project change in the way `claim` says?

    The claim picks the families that count (see `_claim_parts`) and, when it names one thing, that one item. It is
    deliberately not compared value by value: a later op in the same turn may soften what an earlier one set ("zoom
    2-4" then "breathing room"), and the change is still there. `check()` is what holds the values to their limits.
    """
    proves, rest, kind = _claim_parts(claim)
    if proves is None:
        return True
    if not proves or not any(_head(k) in proves for k in keys):
        return False
    rest = _strip_head(rest)
    head = _norm(rest.partition(":")[0])
    if head in _ITEM_FAMILIES:              # the claim itself says which kind of thing it aimed at
        if head != kind:
            return False
        rest = rest.partition(":")[2]
    if not rest or not kind:
        return True
    return any(_item_ok(f"{kind}:{rest}", k) for k in keys)


def _item_ok(want: str, key: str) -> bool:
    """Is `key` ("zoom_added:zoom:10.0-13.0-0.4", "overlay_removed:img_agent_1", "overlay:<id>") a change of the item
    `want` ("zoom:10-13-0.4", "overlay:img_agent_1")?

    A key may put a word before the kind ("zoom_added:", "overlay_removed:"), which itself names the op and carries the
    item ("overlay_removed:<id>"), or put a field after it ("caption:cap_1:text"). Numbers are compared as numbers, so
    "10-13-0.4" names the same span as "10.0-13.0-0.4".

    A zoom is named by its span alone: the amount is what the zoom does, not which zoom it is, and a later
    "scale_zooms" or "breathing room" in the same turn changes it while the zoom stays the one that was added.
    """
    kind, _, item = want.partition(":")
    bits = key.split(":")
    if bits[0] != kind:                    # an item carried by the op word itself: "overlay_removed:<id>"
        if len(bits) < 2:
            return False
        if bits[1] == kind:
            bits = bits[1:]                # "zoom_added:zoom:..." -> "zoom:..."
        elif bits[0].startswith(kind):
            bits = [kind, bits[1]]         # "overlay_removed:<id>" -> "overlay:<id>"
        else:
            return False
    if bits[0] != kind or len(bits) < 2:
        return False
    if not item:
        return True
    if kind == "caption":
        # A caption claim is its id, optionally followed by the field that moved ("cap_1" or
        # "cap_1:words"). The field is part of the item, not a number, so it needs its own comparison.
        need = item.split(":", 1)
        if bits[1] != need[0]:
            return False
        return len(need) == 1 or (len(bits) > 2 and bits[2] == need[1])
    have = _tokens(":".join(bits[1:]))     # "caption:cap_1:text" -> the id and the field after it
    need = _tokens(item)
    if kind == "zoom":
        need = need[:2]                    # the span names the zoom; the amount is a value that may move
    return have[:len(need)] == need


def _tokens(text: str) -> List[Any]:
    """The numbers in "10.0-13.0-0.4" (or any dashes) as comparable values; other text stays text."""
    out: List[Any] = []
    for piece in text.split("-"):
        try:
            out.append(round(float(piece), 3))
        except ValueError:
            out.append(piece)
    return out


def diff(before: Dict[str, Any], after: Dict[str, Any], claimed_ops: Optional[List[Any]] = None) -> Dict[str, Any]:
    """`{"changed", "not_applied", "unexpected", "leaf_paths"}`.

    `changed`     stable keys for what really moved (see `changed_keys`), independent of how it was done;
    `not_applied` claimed ops that the project shows no trace of: the model said it did something it did not;
    `unexpected`  change keys no claimed op explains: something moved that was not asked for.
    Either list being non-empty means the reply must not claim success on its own word.
    """
    claims = [str(c) for c in (claimed_ops or []) if c]
    changed = changed_keys(before, after)
    if not claims:
        return {"changed": changed, "not_applied": [], "unexpected": [], "leaf_paths": changed_paths(before, after)}
    # A claim written exactly as a change key the diff produced proves itself: the project shows that change. This is
    # how an edit outside the fixed ops' families (a script changing edit.playback, say) is still provable; hand-written
    # claims that are not in the diff fall through to the family rules, direction included.
    not_applied = [c for c in claims if c not in changed and not _claim_matches(c, changed)]
    unexpected = [k for k in changed if k not in claims and not any(_claim_matches(c, [k]) for c in claims)]
    return {"changed": changed, "not_applied": not_applied, "unexpected": unexpected, "leaf_paths": changed_paths(before, after)}


# ─────────────────────────────────────────────────────────────
# Time mapping (same clock as editor.Timing, plus the way back)
# ─────────────────────────────────────────────────────────────
def to_output(project: Dict[str, Any], t: float, duration: float = 0.0) -> float:
    """Source second -> second of the finished video (after trim, cuts, speed and freezes)."""
    return _timing(project, duration).map_time(float(t))


def to_source(project: Dict[str, Any], t: float, duration: float = 0.0) -> float:
    """Second of the finished video -> source second, the exact inverse of `to_output` on forward playback.

    `Timing.cuts` are trim-relative source ranges that were removed. A freeze shows one source frame for a while, so
    its hold is skipped first; after that the free source seconds are `t * speed`, and every cut already passed shifts
    the answer later by its length. A time inside a removed piece sits on the piece's start; past the end it clamps to
    the last kept source second. A reversed or boomerang video maps back as if it played forward.
    """
    tm = _timing(project, duration)
    t = max(0.0, float(t))
    for at, hold in reversed(tm.freezes):
        if t >= at + hold:
            t -= hold
        elif t >= at:
            t = at
    src = t * tm.speed
    for a, b in tm.cuts:
        if src + 1e-9 < a:
            break
        if src < b - 1e-9:
            src = a
            break
        src += b - a
    return _clamp(tm.start + src, tm.start, tm.end)


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)
