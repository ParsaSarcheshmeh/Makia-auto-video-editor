#!/usr/bin/env python3
"""Check opted-in Makia control over HTTPS without downloading models or using a GPU."""
import json
from pathlib import Path
import sys
import tempfile

from test_mobile_remote import run

MODELS = "/api/mobile/v1/models"
INSTALL = MODELS + "/gemma-4-e2b-qat/install"
CHAT = "/api/mobile/v1/chat"


def check(req, post, multipart, fixture, health):
    assert health["control_api_version"] == 1, health
    assert health["assistant_ready"] is False, health
    assert {"assistant", "model_catalog", "compression_presets"}.issubset(health["capabilities"]), health
    assert "model_install" not in health["capabilities"], health

    sample_chat = {
        "message": "Trim the first half second.",
        "duration_seconds": 2.0,
        "trim_start": 0,
        "trim_end": 2.0,
        "speed": 1.0,
        "rotate": 0,
        "mute": False,
    }
    req("GET", MODELS, auth=None, expect=401)
    req("POST", CHAT, data=json.dumps(sample_chat),
        extra={"Content-Type": "application/json"}, auth=None, expect=401)
    req("POST", INSTALL, auth=None, expect=401)
    resp, raw = req("GET", MODELS)
    assert resp.getheader("Cache-Control") == "no-store"
    models = json.loads(raw)["models"]
    assert isinstance(models, list) and 0 < len(models) <= 32
    ids = {m["id"] for m in models}
    assert "gemma-4-e2b-qat" in ids and len(ids) == len(models)
    for model in models:
        assert {"id", "label", "status", "detail"}.issubset(model)
        assert set(model) <= {"id", "label", "status", "detail", "done_bytes", "total_bytes"}, model.keys()

    req("POST", INSTALL, expect=404)
    req("POST", MODELS + "/unknown/install", expect=404)
    req("POST", "/api/ai/providers", expect=404)
    req("POST", "/api/setup/install", expect=404)
    req("POST", "/api/load-local", expect=404)
    req("GET", "/api/drafts", expect=404)

    body, headers = multipart("fixture.mp4", fixture.read_bytes())
    req("POST", "/api/upload", data=body, extra=headers, expect=503)
    post("/api/edit/export", {"video_path": "0" * 32 + ".mp4"}, expect=503)
    post(CHAT, sample_chat, expect=503)
    print("PASS: opted-in HTTPS control, scoped auth, guarded model catalog, disabled install, and no-model edit lock")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="makia-mobile-control-") as tmp:
        run(Path(sys.argv[1]).resolve(strict=True), Path(tmp), control_test=check)
