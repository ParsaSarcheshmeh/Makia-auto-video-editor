#!/usr/bin/env python3
"""Exercise the actual mobile server with a local TLS proxy and generated video."""
import http.client
import http.server
import json
import os
from pathlib import Path
import re
import secrets
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse


def choose_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run(binary, work, *, control_test=None, auto_edit=False):
    root = work / "studio"
    (root / "backend").mkdir(parents=True)
    (root / "backend" / "worker.py").touch()
    owner, mobile = choose_port(), choose_port()
    while owner == mobile:
        mobile = choose_port()
    token = secrets.token_hex(32)
    key = work / "token"
    key.write_text(token + "\n", encoding="ascii")
    key.chmod(0o600)
    env = os.environ | {
        "VIDEOSTUDIO_ROOT": str(root),
        "HOST": "127.0.0.1",
        "PORT": str(owner),
        "VIDEOSTUDIO_REMOTE_PORT": str(mobile),
        "VIDEOSTUDIO_REMOTE_TOKEN_FILE": str(key),
        "VIDEOSTUDIO_REMOTE_CONTROL": "1" if control_test else "0",
        "VIDEOSTUDIO_REMOTE_MODEL_INSTALL": "0",
        "VIDEOSTUDIO_REMOTE_AUTO_EDIT": "1" if auto_edit else "0",
    }

    class Proxy(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def forward(self):
            if self.path == "/fixture-spoof":
                self.path = "/api/health"
                proto = "http"
            else:
                proto = "https"
            excluded = {"connection", "host", "x-forwarded-proto"}
            h = {k: v for k, v in self.headers.items() if k.lower() not in excluded}
            h["X-Forwarded-Proto"] = proto
            payload = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            upstream = http.client.HTTPConnection("127.0.0.1", mobile, timeout=12)
            try:
                upstream.request(self.command, self.path, body=payload or None, headers=h)
                result = upstream.getresponse()
                content = result.read()
                self.send_response(result.status)
                for k, v in result.getheaders():
                    if k.lower() in {"content-type", "content-range", "cache-control"}:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(content)
            finally:
                upstream.close()

        do_GET = do_POST = do_HEAD = do_DELETE = forward

    pem, cert = work / "key.pem", work / "cert.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-noenc", "-days", "1",
         "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
         "-keyout", str(pem), "-out", str(cert)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    upstream_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    upstream_tls.load_cert_chain(cert, pem)
    server.socket = upstream_tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client_tls = ssl.create_default_context(cafile=str(cert))

    def req(method, path, *, data=None, extra=None, auth=token, plain_port=None, expect=200):
        if plain_port is None:
            conn = http.client.HTTPSConnection("localhost", server.server_port, context=client_tls, timeout=15)
        else:
            conn = http.client.HTTPConnection("127.0.0.1", plain_port, timeout=12)
        headers = dict(extra or {})
        if auth is not None:
            headers["Authorization"] = "Bearer " + auth
        try:
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == expect, (method, path, expect, resp.status, raw[:240])
            return resp, raw
        finally:
            conn.close()

    def post(path, data, expect=200):
        body = req("POST", path, data=json.dumps(data),
                   extra={"Content-Type": "application/json"}, expect=expect)[1]
        return json.loads(body) if expect < 300 else None

    def multipart(name, data):
        boundary = "MakiaRemoteTest"
        return (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
            "Content-Type: video/mp4\r\n\r\n".encode()
            + data + f"\r\n--{boundary}--\r\n".encode()
        ), {"Content-Type": f"multipart/form-data; boundary={boundary}"}

    fixture = work / "fixture.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25",
                    "-f", "lavfi", "-i", "sine=frequency=690", "-t", "2.0", "-c:v", "libx264", "-threads", "2",
                    "-c:a", "aac", str(fixture)], check=True)
    forbidden_bind = subprocess.run([str(binary), "--no-python"], env=env | {"HOST": "0.0.0.0"},
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
    assert forbidden_bind.returncode != 0 and b"loopback" in forbidden_bind.stderr
    process = subprocess.Popen([str(binary), "--no-python"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            try:
                owner_result = json.loads(req("GET", "/api/health", auth=None, plain_port=owner)[1])
                assert "remote_editing" not in owner_result
                break
            except OSError:
                if process.poll() is not None:
                    raise RuntimeError(process.communicate()[1].decode(errors="replace"))
                time.sleep(.05)
        else:
            raise RuntimeError("server did not start")

        req("GET", "/api/health", plain_port=mobile, expect=403)
        req("GET", "/fixture-spoof", extra={"X-Forwarded-Proto": "https"}, expect=403)
        req("GET", "/api/health", auth=None, expect=401)
        req("GET", "/api/health", auth=secrets.token_hex(32), expect=401)
        resp, health = req("GET", "/api/health")
        assert resp.getheader("Cache-Control") == "no-store"
        assert json.loads(health)["remote_api_version"] == 1
        req("GET", "/api/share/settings", expect=404)
        req("GET", "/api/ai/models", expect=404)
        req("GET", "/api/tasks/unknown", expect=404)
        if control_test is not None:
            control_test(req, post, multipart, fixture, json.loads(health))
            return
        req("GET", "/api/mobile/v1/models", expect=404)
        req("GET", "/api/media/stream?path=/etc/passwd", expect=403)
        post("/api/media/info", {"path": str(fixture)}, expect=403)
        body, headers = multipart("fake.mp4", b"not a video")
        req("POST", "/api/upload", data=body, extra=headers, expect=415)
        assert not list((root / "remote-edit" / "uploads").iterdir())

        # Verify the aggregate quota counts previous files and denies before accepting the next upload.
        bulky = root / "remote-edit" / "uploads" / "sparse-test-only"
        with bulky.open("wb") as f:
            f.truncate(8 * 1024**3)
        body, headers = multipart("fixture.mp4", fixture.read_bytes())
        req("POST", "/api/upload", data=body, extra=headers, expect=507)
        bulky.unlink()
        assert len(body) > 8192
        uploaded = json.loads(req("POST", "/api/upload", data=body, extra=headers)[1])
        ref = uploaded["file_path"]
        assert re.fullmatch(r"[a-f0-9]{32}\.mp4", ref)
        assert uploaded["size_bytes"] == fixture.stat().st_size
        info = post("/api/media/info", {"path": ref})
        assert info["width"] == 320 and info["height"] == 240 and info["has_audio"]
        post("/api/edit/export", {"video_path": ref, "rotate": 42}, expect=422)
        post("/api/edit/export", {"video_path": ref, "task_id": "provided-by-client"}, expect=422)
        post("/api/edit/export", {"video_path": ref, "compression": "lossless"}, expect=422)
        job = post("/api/edit/export", {"video_path": ref, "trim_start": .2, "trim_end": 1.4,
                                        "rotate": 90, "speed": 1.5, "mute": True, "compression": "compact"})
        for _ in range(100):
            result = json.loads(req("GET", "/api/tasks/" + job["task_id"])[1])
            if result["done"]:
                assert result["stage"] == "completed", result
                break
            time.sleep(.1)
        else:
            raise RuntimeError("export did not finish")
        assert result["output_path"] == job["output_path"]
        path = "/api/media/stream?" + urllib.parse.urlencode({"path": result["output_path"]})
        req("GET", path, auth=None, expect=401)
        response, chunk = req("GET", path, extra={"Range": "bytes=0-31"}, expect=206)
        assert len(chunk) == 32 and response.getheader("Content-Range").startswith("bytes 0-31/")
        rendered = work / "rendered.mp4"
        rendered.write_bytes(req("GET", path)[1])
        assert rendered.stat().st_size == result["size_bytes"]
        metadata = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                                                      "-of", "json", str(rendered)]))
        assert len(metadata["streams"]) == 1 and metadata["streams"][0]["codec_name"] == "h264"
        assert (metadata["streams"][0]["width"], metadata["streams"][0]["height"]) == (240, 320)
        assert abs(float(metadata["format"]["duration"]) - .8) < .15
        print("PASS: TLS ingress, auth and route isolation, quota, upload/probe, trim/rotate/speed/mute, job polling, and range MP4 download")
    finally:
        process.terminate()
        try:
            process.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="makia-mobile-") as tmp:
        run(Path(sys.argv[1]).resolve(strict=True), Path(tmp))
