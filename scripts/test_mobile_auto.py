#!/usr/bin/env python3
"""Exercise opt-in and request isolation for real Studio Auto Edit ingress, with no installed models."""
from pathlib import Path
import shutil
import sys
import tempfile

from test_mobile_remote import run

AUTO = "/api/mobile/v1/auto"
UNKNOWN = "a" * 32


def disabled(req, post, multipart, fixture, health):
    assert "auto_edit" not in health["capabilities"], health
    post(f"{AUTO}/prepare", {"video_path": UNKNOWN + ".mp4"}, expect=404)
    req("GET", f"{AUTO}/{UNKNOWN}", expect=404)
    req("GET", f"{AUTO}/options", expect=404)


def enabled(req, post, multipart, fixture, health):
    assert "auto_edit" in health["capabilities"], health
    assert health["auto_edit_ready"] is False, health
    req("GET", f"{AUTO}/{UNKNOWN}", auth=None, expect=401)
    req("POST", f"{AUTO}/prepare", auth=None, expect=401)
    req("GET", f"{AUTO}/options", auth=None, expect=401)
    req("GET", f"{AUTO}/options", expect=503)
    req("GET", "/api/auto/jobs", expect=404)
    req("GET", "/api/auto/memory", expect=404)
    req("GET", "/internal/mobile/auto", expect=404)
    req("GET", f"{AUTO}/{UNKNOWN}", expect=404)
    req("GET", f"{AUTO}/{UNKNOWN}/review", expect=404)
    req("HEAD", f"{AUTO}/{UNKNOWN}/assets/output", expect=404)
    req("DELETE", f"{AUTO}/{UNKNOWN}", auth=None, expect=401)
    req("DELETE", f"{AUTO}/{UNKNOWN}", expect=404)
    post(f"{AUTO}/{UNKNOWN}/export", {}, expect=404)

    # The user cannot upload while no model is ready. Seed only this disposable
    # test host's isolated storage to check start and option validation fences.
    ref = "1" * 32 + ".mp4"
    destination = fixture.parent / "studio" / "remote-edit" / "uploads"
    shutil.copyfile(fixture, destination / ref)
    post(f"{AUTO}/prepare", {"video_path": ref, "options": {"owner_override": True}}, expect=422)
    post(f"{AUTO}/prepare", {"video_path": ref, "options": {"light": {"key": 2}}}, expect=422)
    post(f"{AUTO}/prepare", {"video_path": "file:///tmp/owner.mp4", "options": {}}, expect=422)
    post(f"{AUTO}/prepare", {"video_path": ref, "options": {"language": "en"}}, expect=503)


def main():
    binary = Path(sys.argv[1]).resolve(strict=True)
    for auto_edit, checks in ((False, disabled), (True, enabled)):
        with tempfile.TemporaryDirectory(prefix="makia-mobile-auto-") as work:
            run(binary, Path(work), control_test=checks, auto_edit=auto_edit)
    print("PASS: desktop Auto Edit opt-in, scoped auth, owner isolation, and no-model gate")


if __name__ == "__main__":
    main()
