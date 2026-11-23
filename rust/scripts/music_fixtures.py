#!/usr/bin/env python3
"""Writes rust/crates/server/data/test_music_fixtures.json: sample Openverse and ccMixter answers (shaped like the real
APIs, with the awkward cases: missing fields, http links, wrong hosts, too short or long tracks, no-derivatives licences,
odd durations) together with backend/music_library.py's own parse of each. The Rust unit test in music.rs must give the
same results, so the two parsers stay identical without needing the network.

    python3 rust/scripts/music_fixtures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
import music_library as ml  # noqa: E402


class Fake:
    def __init__(self, data):
        self.data, self.status_code = data, 200

    def json(self):
        return self.data

    def raise_for_status(self):
        pass


def ov(**kw):
    base = {"id": "a1b2", "title": "Morning Light", "creator": "Ana", "duration": 185000, "url": "https://prod-1.storage.jamendo.com/x.mp3",
            "foreign_landing_url": "https://www.jamendo.com/track/1", "license": "by", "license_version": "4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/", "attribution": "\"Morning Light\" by Ana is licensed under CC BY 4.0.",
            "source": "jamendo", "genres": ["pop", "acoustic", "happy", "folk"], "thumbnail": "https://api.openverse.org/t.jpg"}
    base.update(kw)
    return {k: v for k, v in base.items() if v is not ...}


openverse_answers = [
    ("music", {"results": [ov(), ov(id=7, title="T" * 200, creator=None, license="cc0", license_version=None, genres=None),
                           ov(id="short", duration=5000), ov(id="long", duration=30 * 60 * 1000), ov(id="nodur", duration=None),
                           ov(id="http", url="http://prod-1.storage.jamendo.com/x.mp3"), ov(id="evil", url="https://evil.example/x.mp3"),
                           ov(id="nc", license="by-nc-sa", license_version="3.0", attribution=None, source=None, thumbnail=""),
                           ov(id="pdm", license="pdm", title="", url="https://upload.wikimedia.org/a.ogg", duration=61234)]}),
    ("sfx", {"results": [ov(id="s1", duration=900, url="https://cdn.freesound.org/previews/1.mp3", source="freesound"), ov(id="s2", duration=0)]}),
    ("music", {"results": []}),
    ("music", {}),
]

cc = lambda **kw: {**{"upload_id": 42, "upload_name": "Calm River", "user_name": "zep", "license_url": "http://creativecommons.org/licenses/by/3.0/",
                      "license_name": "Attribution (3.0)", "file_page_url": "http://ccmixter.org/files/zep/42",
                      "files": [{"download_url": "http://ccmixter.org/content/zep/zep_-_Calm_River.mp3", "file_format_info": {"ps": "3:25"}}]}, **kw}
ccmixter_answers = [
    ("personal", [cc(), cc(upload_id=1, license_url="http://creativecommons.org/publicdomain/zero/1.0/", license_name=None),
                  cc(upload_id=2, license_url="http://creativecommons.org/licenses/by-nc-nd/3.0/"),
                  cc(upload_id=3, license_url="http://creativecommons.org/licenses/by-nc/3.0/", files=[{"download_url": "http://ccmixter.org/a.MP3", "file_format_info": {"ps": "1:02:03"}}]),
                  cc(upload_id=4, files=[{"download_url": "http://ccmixter.org/a.flac"}]),
                  cc(upload_id=5, files=[{"download_url": "https://other.org/a.mp3"}]),
                  cc(upload_id=6, license_url="", upload_name=None, user_name="", files=[{"download_url": "http://ccmixter.org/b.mp3", "file_format_info": {}}])]),
    ("any", [cc(upload_id=7, license_url="http://creativecommons.org/licenses/by-nc/3.0/"), cc(upload_id=8)]),
]

out = {"openverse": [], "ccmixter": [], "slug": []}
for kind, answer in openverse_answers:
    ml._get = lambda url, a=answer: Fake(a)
    out["openverse"].append({"kind": kind, "answer": answer, "python": ml._openverse("x", kind, 1, "personal")})
for usage, answer in ccmixter_answers:
    ml._get = lambda url, a=answer: Fake(a)
    out["ccmixter"].append({"usage": usage, "answer": answer, "python": ml._ccmixter("x", 1, usage)})
import re  # noqa: E402
for title in ["Calm River (Remix)", "", "___", "سلام world!", "a" * 60]:
    out["slug"].append([title, re.sub(r"[^A-Za-z0-9]+", "_", title or "track").strip("_")[:40] or "track"])
dest = ROOT / "rust" / "crates" / "server" / "data" / "test_music_fixtures.json"
dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"wrote {dest} ({sum(len(c['python']) for c in out['openverse'] + out['ccmixter'])} parsed items)")
