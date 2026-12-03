"""Unit/fixture checks; real model execution additionally requires the native Linux sandbox."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import mobile_adapter as adapter, mobile_runner as runner


class MobileAdapter(unittest.TestCase):
    ID = "1" * 32
    CLIP = "2" * 32 + ".mp4"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "remote-edit"
        self.job = self.base / "auto" / self.ID
        self.uploads = self.base / "uploads"
        for path in (self.base, self.base / "auto", self.job, self.uploads):
            path.mkdir(mode=0o700)
        root = patch.object(adapter, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        active = patch.object(adapter, "_active", None)
        active.start()
        self.addCleanup(active.stop)

    def test_disabled_and_prerequisite_errors_are_sanitized(self):
        with patch.dict(os.environ, {adapter.FLAG: "0"}):
            self.assertEqual(adapter.dispatch("prepare", {}), {"ready": False, "reason": "disabled"})
        with patch.dict(os.environ, {adapter.FLAG: "1"}), patch.object(adapter, "_namespace_ready", return_value=False):
            self.assertEqual(adapter.dispatch("prepare", {}), {"ready": False, "reason": "private_namespace_unavailable"})
            with self.assertRaises(adapter.Problem) as bad:
                adapter.dispatch("prepare", {"options": {"preset_id": "/owner/private.json"}})
            self.assertEqual(bad.exception.status, 422)
            self.assertNotIn("/owner/", str(bad.exception))

    def test_scope_rejects_external_symlink_and_noncanonical_job(self):
        outside = self.root / "private.mp4"
        outside.write_bytes(b"fixture")
        (self.uploads / self.CLIP).symlink_to(outside)
        with self.assertRaises(adapter.Problem):
            adapter._source(self.uploads, self.CLIP)
        other = self.base / "auto" / ("3" * 32)
        other.symlink_to(self.job, target_is_directory=True)
        for key in (other.name, "../outside", "A" * 32, "owner_job"):
            with self.assertRaises(adapter.Problem) as bad:
                adapter._paths(key)
            self.assertEqual(bad.exception.status, 404)

    def test_retry_checks_exact_upload_and_export_gate(self):
        clip = self.uploads / self.CLIP
        clip.write_bytes(b"media")
        adapter._write(self.job / "adapter.json", {"job_id": self.ID, "clip_id": self.CLIP, "status": "error",
                                                 "identity": [0, 0, 0, 0], "options": {}})
        with patch.dict(os.environ, {adapter.FLAG: "1"}):
            self.assertTrue(adapter.dispatch("status", {"job_id": self.ID})["can_retry"])
            for route in ("export", "review", "retry"):
                with self.assertRaises(adapter.Problem) as failure:
                    adapter.dispatch(route, {"job_id": self.ID})
                self.assertEqual(failure.exception.status, 409)
            adapter._write(self.job / "adapter.json", {"job_id": self.ID, "status": "done"})
            (self.job / "result.mp4").write_bytes(b"\x00\x00\x00\x14ftypisom")
            self.assertEqual(adapter.dispatch("export", {"job_id": self.ID})["size_bytes"], 12)
            self.assertTrue(adapter.dispatch("status", {"job_id": self.ID})["can_export"])

    def test_actual_review_shape_has_times_no_document_or_private_assets(self):
        project = {
            "video": "/owner/SECRET.mp4",
            "captions": [{"start": 0.2, "end": 1, "text": "سلام\u202e دنیا", "model": "owner-secret"}] * 35,
            "edit": {"cuts": [[1, 2.2], [3, 4], [8, 9]]},
            "overlays": [
                {"start": 4, "end": 6, "kind": "image", "name": "AI picture: garden", "path": "/owner/a.png"},
                {"start": 6, "end": 7, "kind": "image", "name": "/owner/PRIVATE.png", "url": "http://private/a.png"},
            ],
        }
        report = {
            "tighten": {"items": [{"start": 1, "end": 2.2, "kind": "pause"},
                                  {"start": 3, "end": 3.4, "kind": "restart"},
                                  {"start": 3.4, "end": 4, "kind": "stutter"}]},
            "flags": [{"kind": "image", "t": 4.2, "reason": "/owner/execution.log"}],
            "kit": {"titles": ["Test headline"], "thumbnail": {"path": "/owner/art.jpg"}},
        }
        public = runner.review_projection(self.ID, project, report, 10.23)
        self.assertEqual([cut["kind"] for cut in public["cuts"]], ["pause", "mixed", "cut"])
        self.assertEqual(public["flags"], [{"kind": "image", "t": 4.2}])
        self.assertEqual(public["overlays"], [{"start": 4, "end": 6, "kind": "image", "label": "AI picture: garden"},
                                              {"start": 6, "end": 7, "kind": "image"}])
        self.assertEqual((len(public["captions"]), public["captions_total"]), (30, 35))
        self.assertEqual(public["time_base"], "source")
        self.assertNotIn("/owner/", json.dumps(public))
        self.assertNotIn("http://", json.dumps(public))
        self.assertNotIn("\u202e", public["captions"][0]["text"])
        self.assertEqual(runner.sanitize_review(self.ID, public), public)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_prepare_normalizes_real_local_video(self):
        source, normalized = self.root / "fixture.mp4", self.root / "normalized.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=green:s=320x240:r=15",
             "-f", "lavfi", "-i", "sine=frequency=440", "-t", "1", "-metadata", "comment=ignore-me",
             "-c:v", "libx264", "-threads", "2", "-c:a", "aac", str(source)],
            check=True, timeout=10,
        )
        result = runner.normalize(source, ".mp4", normalized)
        self.assertEqual((result["width"], result["height"], result["video_codec"]), (320, 240, "h264"))
        self.assertAlmostEqual(result["duration"], 1, delta=0.2)
        self.assertNotIn(b"ignore-me", normalized.read_bytes())
        with self.assertRaises(subprocess.CalledProcessError):
            runner.normalize(source, ".mkv", self.root / "wrong-container.mp4")


if __name__ == "__main__":
    unittest.main()
