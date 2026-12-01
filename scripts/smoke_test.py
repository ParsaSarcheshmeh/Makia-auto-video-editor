#!/usr/bin/env python3
"""Exercise the running studio with generated media in a disposable checkout or installation."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

import httpx
from websockets.sync.client import connect


def run_job(client, route, body):
    """Read one terminal progress event for the exact job this request started."""
    task = uuid4().hex
    url = f"{str(client.base_url).replace('http://', 'ws://', 1).rstrip('/')}/ws/progress/{task}"
    with connect(url, open_timeout=10) as progress:
        response = client.post(route, json={**body, "task_id": task})
        response.raise_for_status()
        assert response.json()["task_id"] == task
        while True:
            message = json.loads(progress.recv(timeout=180))
            if message.get("stage") == "error":
                raise RuntimeError(message.get("error", message))
            if message.get("stage") == "completed":
                return message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--whisper-model", help="Also transcribe speech using this installed Whisper size")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, httpx.Client(base_url=args.url, timeout=30, trust_env=False) as client:
        client.get("/").raise_for_status()
        client.get("/api/health").raise_for_status()
        assistant = client.get("/api/agent/health")
        assistant.raise_for_status()
        assert "route" in assistant.json(), assistant.text
        source = Path(tmp) / "studio-test.mp4"
        audio = (
            "flite=text=The quick brown fox jumps over the lazy dog:voice=slt,apad"
            if args.whisper_model else "sine=frequency=440:sample_rate=48000"
        )
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24",
            "-f", "lavfi", "-i", audio, "-t", "4", "-c:v", "libx264", "-c:a", "aac", str(source),
        ], check=True)
        with source.open("rb") as data:
            response = client.post("/api/upload", files={"file": (source.name, data, "video/mp4")})
        response.raise_for_status()
        video = response.json()["file_path"]
        prefix = client.get("/api/media/stream", params={"path": video}, headers={"Range": "bytes=0-31"})
        assert prefix.status_code == 206 and len(prefix.content) == 32, prefix
        project = {"trimStart": 0.5, "trimEnd": 2.5}
        saved = client.post("/api/drafts", json={"name": "Release smoke test", "video_path": video, "project": project})
        saved.raise_for_status()
        draft = client.get(f"/api/drafts/{saved.json()['id']}")
        draft.raise_for_status()
        assert draft.json()["project"] == project and draft.json()["missing"] == [], draft.json()
        if args.whisper_model:
            transcript = run_job(client, "/api/transcribe", {
                "video_path": video, "model_size": args.whisper_model, "language": "en", "ai_normalize": False,
            })["result"]
            assert transcript["engine"]["kind"] == "local" and transcript["captions"], transcript["engine"]
            print(f"Local Whisper produced {len(transcript['captions'])} caption segments")
        result = run_job(client, "/api/edit/export", {
            "video_path": video, "trim_start": 0.5, "trim_end": 2.5,
            "clips": [
                {"path": video, "start": 0, "src_in": 0, "src_out": 1.5},
                {"path": video, "start": 1.5, "src_in": 2, "src_out": 3.5,
                 "transition": {"type": "dissolve", "duration": 0.4}},
            ],
            "texts": [{"text": "Hello from Makia", "start": 0, "end": 1.5}],
        })
        export_name = Path(result["output_path"]).name
        downloaded = client.get(f"/api/output/{export_name}")
        downloaded.raise_for_status()
        exported = Path(tmp) / "export.mp4"
        exported.write_bytes(downloaded.content)
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "stream=codec_name:format=duration", "-of", "json", str(exported),
        ]))
        assert {s["codec_name"] for s in probe["streams"]} == {"h264", "aac"}, probe
        assert abs(float(probe["format"]["duration"]) - 2) < 0.15, probe
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(exported), "-f", "null", "-"], check=True)
        print("Upload, ranged playback, draft save and reload, and trimmed MP4 download with title and dissolve passed")


if __name__ == "__main__":
    main()
