# -*- coding: utf-8 -*-
"""wordlist.py — is this Persian text a word? Asks the Rust server, which holds the studio's Persian word list.

The list (rust/crates/server/src/lexicon.rs, built from spoken film-subtitle Persian) lives only in the Rust server; this
module is the helper's way to use it. `look(words)` returns which of the words are Persian letters that make no word the
list knows («یاعسه»), and which are among the very common ones («یا»). Why: a fix, a lesson or a "word this speaker uses
often" built from one mistaken edit must not be believed just because it was written down (see judge.rs).

The answer is remembered per word. When the server cannot be asked (tests that run the helper alone, a server that is
starting) `look` returns None, and every caller must then carry on as if the list had no opinion: nothing is flagged.
"""
from __future__ import annotations

import os
from typing import Dict, Iterable, Optional, Set

import httpx

_known: Dict[str, Dict[str, bool]] = {}      # word -> {"unknown": bool, "common": bool}
_LIMIT = 20000


def look(words: Iterable[str]) -> Optional[Dict[str, Set[str]]]:
    """`{"unknown": {...}, "common": {...}}` for `words` (each set holds the words themselves), or None when the server
    cannot be asked or its list could not be read."""
    wanted = {w for w in (str(x).strip() for x in words) if w}
    fresh = sorted(w for w in wanted if w not in _known)
    if fresh:
        port, key = os.environ.get("VIDEOSTUDIO_PUBLIC_PORT", ""), os.environ.get("VIDEOSTUDIO_INTERNAL_KEY", "")
        if not (port and key):
            return None
        try:
            reply = httpx.post(f"http://127.0.0.1:{port}/internal/memory/words", headers={"x-videostudio-key": key}, trust_env=False, timeout=10.0,
                               json={"words": fresh})
            data = reply.json() if reply.status_code == 200 else None
        except Exception:  # noqa: BLE001 - the word list is a help; its absence must never stop a job
            return None
        if not isinstance(data, dict) or data.get("empty"):
            return None
        if len(_known) > _LIMIT:
            _known.clear()
        unknown, common = set(data.get("unknown") or []), set(data.get("common") or [])
        for w in fresh:
            _known[w] = {"unknown": w in unknown, "common": w in common}
    return {"unknown": {w for w in wanted if _known.get(w, {}).get("unknown")}, "common": {w for w in wanted if _known.get(w, {}).get("common")}}
