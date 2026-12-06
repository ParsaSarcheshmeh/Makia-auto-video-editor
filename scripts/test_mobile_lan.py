#!/usr/bin/env python3
"""Exercise the one-click desktop pairing path: persistent token, direct TLS, and certificate pinning."""
from __future__ import annotations

import http.client
import json
import os
import random
import shutil
import ssl
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit


def port() -> int:
    return random.randrange(18000, 28000)


def http_json(port_number: int, method: str, path: str, body: object | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port_number, timeout=5)
    payload = None if body is None else json.dumps(body).encode()
    conn.request(method, path, body=payload, headers={"Content-Type": "application/json"} if payload else {})
    response = conn.getresponse()
    data = json.loads(response.read() or b"{}")
    status = response.status
    conn.close()
    return status, data


def main() -> None:
    binary = Path(__import__("sys").argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="makia-mobile-lan-") as raw:
        work = Path(raw)
        root = work / "studio"
        (root / "backend").mkdir(parents=True)
        (root / "backend" / "worker.py").touch()
        owner_port, pair_port = port(), port()
        while pair_port == owner_port:
            pair_port = port()
        pair_dir = work / "pairing"
        env = os.environ | {
            "VIDEOSTUDIO_ROOT": str(root),
            "VIDEOSTUDIO_PAIR_DIR": str(pair_dir),
            "VIDEOSTUDIO_PAIR_PORT": str(pair_port),
            "HOST": "127.0.0.1",
            "PORT": str(owner_port),
        }
        process = subprocess.Popen([str(binary), "--no-python"], cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.time() + 20
            while time.time() < deadline:
                try:
                    status, health = http_json(owner_port, "GET", "/api/health")
                    if status == 200 and health.get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            else:
                raise AssertionError("desktop server did not start")

            status, started = http_json(owner_port, "POST", "/api/pair/start", {})
            assert status == 200 and started["reachable"], started
            status, app = http_json(owner_port, "GET", "/api/pair/app")
            assert status == 200 and app["available"], app
            assert app["origin"].startswith("https://") and app["pin"] and len(app["pin"]) == 64, app
            assert f"&f={app['pin']}" in app["payload"], app["payload"]
            assert len(app["token"]) == 64

            origin = urlsplit(app["origin"])
            cert = pair_dir / "app-cert.pem"
            context = ssl.create_default_context(cafile=str(cert))
            conn = http.client.HTTPSConnection(origin.hostname, origin.port, context=context, timeout=8)
            conn.request("GET", "/api/health", headers={"Authorization": f"Bearer {app['token']}"})
            response = conn.getresponse()
            health = json.loads(response.read())
            assert response.status == 200 and health["remote_editing"] and "auto_edit" in health["capabilities"], health
            conn.close()

            try:
                untrusted = ssl.create_default_context()
                conn = http.client.HTTPSConnection(origin.hostname, origin.port, context=untrusted, timeout=5)
                conn.request("GET", "/api/health")
                conn.getresponse()
            except (ssl.SSLError, OSError):
                pass
            else:
                raise AssertionError("a self-signed listener accepted a client without its pinned certificate")

            saved = app["token"]
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=8)
            process = subprocess.Popen([str(binary), "--no-python"], cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            deadline = time.time() + 20
            while time.time() < deadline:
                try:
                    status, _ = http_json(owner_port, "GET", "/api/health")
                    if status == 200:
                        break
                except OSError:
                    pass
                time.sleep(0.1)
            status, after_restart = http_json(owner_port, "GET", "/api/pair/app")
            assert status == 200 and after_restart["token"] == saved, after_restart
            print("PASS: one-click LAN pairing, direct pinned HTTPS, token persistence, and trust failure")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    process.kill()
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
