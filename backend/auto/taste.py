"""What this editor keeps, shortens and throws away: the director's learned taste.

After the user reviews an Auto Edit result and renders it, the frontend sends the pictures and zooms as they ended up
(`POST /api/auto/jobs/{id}/outcome`). `record()` lines them up against the plan the director made and stores, per job, one row
per decision: planned time range, final time range (or `None` when the picture was deleted), layout, strength.

`profile()` turns every stored row into a few numbers with an empirical-Bayes shrinkage: with few rows the numbers stay at
"no opinion" (1.0 / 0.0), and each extra row moves them toward what the user actually did, so one odd review never swings
the next edit:

    hold_scale     how long the user keeps pictures compared with the director's plan (geometric mean, 0.6 .. 1.6)
    start_shift    seconds the user moves a picture's start (median, shrunk, -1 .. 1)
    delete_rate    share of pictures thrown away, overall and per strength ("explicit" / "idea")
    cutaway_share  share of kept pictures that were full-screen

`zoom_scale()` does the same for the zooms (what share of them were kept). `describe()` writes the same thing as plain sentences for the director's prompt, and `scale_hold()` applies the hold scale
to a planned length. Nothing here needs a model, so it is tested on made-up reviews in backend/test_director.py.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import jobs

PRIOR = 4.0                 # a prior worth this many reviewed pictures: the bigger, the slower taste moves
MIN_EVIDENCE = 3            # fewer reviewed pictures than this are not mentioned to the model at all
_lock = threading.Lock()


def _dir() -> Path:
    d = jobs.JOBS_DIR / "outcomes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def record(job_id: str, slots: List[Dict[str, Any]], overlays: List[Dict[str, Any]], zooms_planned: Optional[List[Dict[str, Any]]] = None,
           zooms_final: Optional[List[Dict[str, Any]]] = None, to_timeline: Optional[Callable[[float], float]] = None) -> Dict[str, Any]:
    """Store what became of each planned picture. `overlays` is the final list (any overlay whose id matches a slot counts as kept).

    The plan is in seconds of the source file, the Review timeline in seconds after the trim and the cuts; `to_timeline` maps the
    first to the second (the identity when omitted), so planned and final times are compared in the same seconds.

    A job is stored once: sending the outcome again (the user renders twice) replaces the earlier row set, so the same
    review is never counted twice. Returns a short summary of what was stored.
    """
    final = {str(o.get("id")): o for o in overlays if o.get("id")}
    mapped = to_timeline or (lambda t: t)
    rows: List[Dict[str, Any]] = []
    for s in slots:
        o = final.get(str(s.get("id")))
        row: Dict[str, Any] = {"id": s.get("id"), "strength": s.get("strength", "idea"), "layout": s.get("layout", "cutaway"),
                               "planned": [mapped(float(s["start"])), mapped(float(s["end"]))], "final": None}
        if o is not None:
            row["final"] = [float(o.get("start", s["start"])), float(o.get("end", s["end"]))]
            row["final_layout"] = o.get("layout") or ("card" if float(o.get("scale", 100)) < 95 else "cutaway")
        rows.append(row)
    zrows = []
    if zooms_planned is not None and zooms_final is not None:
        for z in zooms_planned:
            kept = any(abs(float(f.get("start", 0)) - mapped(float(z["start"]))) < 1.0 for f in zooms_final)
            zrows.append({"planned": [mapped(float(z["start"])), mapped(float(z["end"]))], "kept": kept})
    safe = "".join(ch for ch in str(job_id) if ch.isalnum() or ch in "_-")[:80]
    if not safe:
        raise ValueError("A review needs a job id")
    target = _dir() / f"{safe}.json"
    with _lock:
        if target.is_file() and _unchanged(rows) and not _unchanged(json.loads(target.read_text(encoding="utf-8")).get("pictures", [])):
            # Rendering again without touching anything must not wipe what the user changed in the review before.
            return {"pictures": len(rows), "kept": sum(1 for r in rows if r["final"]), "zooms": len(zrows), "kept_earlier_review": True}
        target.write_text(json.dumps({"job": safe, "pictures": rows, "zooms": zrows}, ensure_ascii=False), encoding="utf-8")
    return {"pictures": len(rows), "kept": sum(1 for r in rows if r["final"]), "zooms": len(zrows)}


def forget(job_id: str) -> None:
    """Drop what was stored for one job (a draft's pictures and zooms are not counted)."""
    safe = "".join(ch for ch in str(job_id) if ch.isalnum() or ch in "_-")[:80]
    if safe:
        with _lock:
            (_dir() / f"{safe}.json").unlink(missing_ok=True)


def _unchanged(rows: List[Dict[str, Any]]) -> bool:
    """True when every picture is still there at the time the plan gave it (nothing was shortened, moved or deleted)."""
    return all(r.get("final") and abs(r["final"][0] - r["planned"][0]) < 0.05 and abs(r["final"][1] - r["planned"][1]) < 0.05 for r in rows)


def _stored(key: str, since: float = 0.0) -> List[Dict[str, Any]]:
    """Every stored row of one kind; with `since`, only from reviews saved at or after that time."""
    out: List[Dict[str, Any]] = []
    with _lock:
        files = sorted(_dir().glob("*.json"))
    for f in files:
        try:
            if since and f.stat().st_mtime < since:
                continue
            out += json.loads(f.read_text(encoding="utf-8")).get(key, [])
        except (OSError, ValueError):
            continue
    return out


def _rows() -> List[Dict[str, Any]]:
    """The reviewed pictures that count. Pictures chosen before the present craft (picture_craft.SINCE) were deleted and moved
    for what they were, vague and mistimed, so they say nothing about how this user treats the pictures made now."""
    from . import picture_craft

    return _stored("pictures", picture_craft.SINCE)


def zoom_scale(zrows: Optional[List[Dict[str, Any]]] = None) -> float:
    """How much framing change this user wants compared with the plan (1.0 = as planned): their kept share of zooms, shrunk toward
    the 85% a decent plan keeps, as a ratio limited to 0.55 .. 1.2. Fewer zooms kept means longer shots next time."""
    zrows = _stored("zooms") if zrows is None else zrows
    if len(zrows) < MIN_EVIDENCE:
        return 1.0
    kept = sum(1 for r in zrows if r.get("kept"))
    rate = (kept + 0.85 * PRIOR) / (len(zrows) + PRIOR)
    return round(max(0.55, min(1.2, rate / 0.85)), 3)


def _shrunk_mean(values: List[float], prior: float = PRIOR) -> float:
    """Mean of `values` pulled toward 0 as if `prior` extra observations of 0 were seen."""
    return sum(values) / (len(values) + prior) if values else 0.0


def _median(values: List[float]) -> float:
    s = sorted(values)
    return 0.0 if not s else (s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2)


def profile(rows: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """The learned numbers (see the module docstring). `rows` defaults to every stored review."""
    rows = _rows() if rows is None else rows
    kept = [r for r in rows if r.get("final")]
    logs = []
    shifts = []
    for r in kept:
        p0, p1 = r["planned"]
        f0, f1 = r["final"]
        if p1 - p0 > 0.5 and f1 - f0 > 0.3:
            logs.append(math.log((f1 - f0) / (p1 - p0)))
            shifts.append(f0 - p0)
    scale = math.exp(max(-0.5, min(0.5, _shrunk_mean(logs))))
    shift = max(-1.0, min(1.0, _median(shifts) * len(shifts) / (len(shifts) + PRIOR))) if shifts else 0.0

    def rate(sub: List[Dict[str, Any]]) -> float:
        # Shrunk toward 0.15, the rate of deletions we would expect from a decent plan.
        gone = sum(1 for r in sub if not r.get("final"))
        return (gone + 0.15 * PRIOR) / (len(sub) + PRIOR)

    cut = [r for r in kept if (r.get("final_layout") or r.get("layout")) == "cutaway"]
    return {
        "n": len(rows), "kept": len(kept), "hold_scale": round(scale, 3), "start_shift": round(shift, 2),
        "delete_rate": round(rate(rows), 3),
        "delete_rate_by": {k: round(rate([r for r in rows if r.get("strength") == k]), 3) for k in ("explicit", "idea")},
        "n_by": {k: sum(1 for r in rows if r.get("strength") == k) for k in ("explicit", "idea")},
        "cutaway_share": round((len(cut) + 1) / (len(kept) + 2), 3),
    }


def scale_hold(seconds: float, prof: Optional[Dict[str, Any]] = None) -> float:
    """A planned picture length corrected by how long this editor really keeps pictures."""
    prof = profile() if prof is None else prof
    return seconds * (prof["hold_scale"] if prof.get("n", 0) >= MIN_EVIDENCE else 1.0)


def describe(prof: Optional[Dict[str, Any]] = None) -> str:
    """The profile as sentences for the director's prompt ("" when there is too little to say)."""
    prof = profile() if prof is None else prof
    if prof["n"] < MIN_EVIDENCE:
        return ""
    lines: List[str] = []
    s = prof["hold_scale"]
    if s <= 0.88:
        lines.append(f"They usually keep pictures about {round((1 - s) * 100)}% shorter than you plan: end a picture as soon as the idea is said.")
    elif s >= 1.14:
        lines.append(f"They usually keep pictures about {round((s - 1) * 100)}% longer than you plan: let the picture stay a little after the idea.")
    if prof["start_shift"] <= -0.3:
        lines.append("They move pictures earlier: show the picture just before the word is said.")
    elif prof["start_shift"] >= 0.3:
        lines.append("They move pictures later: show the picture just after the word is said.")
    for kind, label in (("idea", "symbolic"), ("explicit", "concrete")):
        if prof["n_by"][kind] >= MIN_EVIDENCE and prof["delete_rate_by"][kind] >= 0.4:
            lines.append(f"They delete {round(prof['delete_rate_by'][kind] * 100)}% of the {label} pictures: only add one when it clearly helps.")
        elif prof["n_by"][kind] >= MIN_EVIDENCE and prof["delete_rate_by"][kind] <= 0.08 and prof["delete_rate"] < 0.2:
            lines.append(f"They keep nearly every {label} picture: do not be shy with them.")
    if prof["kept"] >= MIN_EVIDENCE and prof["cutaway_share"] >= 0.8:
        lines.append("They prefer full-screen pictures.")
    elif prof["kept"] >= MIN_EVIDENCE and prof["cutaway_share"] <= 0.2:
        lines.append("They prefer small pictures over the presenter (card layout).")
    return " ".join(lines)
