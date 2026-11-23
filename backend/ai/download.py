"""Resumable model downloads with live progress.

Why not just `curl`: big model files fail halfway on flaky links (proxies reset
connections). Each file here is written to `<name>.part`, resumed with an HTTP
Range request after any error, and renamed to its final name only once the size
matches what the server announced, so a half-downloaded model is never mistaken
for a complete one.

URLs only ever come from the catalog (never from the browser), so this cannot
be used to fetch arbitrary addresses.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

ALLOWED_HOSTS = ("huggingface.co", "github.com", "githubusercontent.com", "hf.co")

# job id -> state. Read by the progress endpoint, written by the worker thread.
_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()
_MAX_ATTEMPTS = 60


def _host_ok(url: str) -> bool:
    try:
        host = httpx.URL(url).host
    except Exception:
        return False
    return url.startswith("https://") and any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS)


def _remote_size(client: httpx.Client, url: str) -> int:
    """Total size of the file, asked with a 1-byte range (works with redirects)."""
    resp = client.get(url, headers={"Range": "bytes=0-0"}, follow_redirects=True)
    if resp.status_code == 206:
        return int(resp.headers.get("content-range", "0/0").rsplit("/", 1)[-1])
    resp.raise_for_status()
    return int(resp.headers.get("content-length", 0))


def _fetch_one(client: httpx.Client, url: str, dest: Path, job: Dict[str, Any], size: int) -> None:
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        job["done_bytes"] += size
        return
    if dest.exists() and not part.exists():
        dest.replace(part)  # a cut-off copy under the final name: resume it instead of starting over
    attempts = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        job["done_bytes"] = job["base_done"] + have
        if size and have >= size:
            break
        if job["cancel"]:
            raise InterruptedError("cancelled")
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with client.stream("GET", url, headers=headers, follow_redirects=True) as resp:
                if resp.status_code == 416:  # we already have everything
                    break
                resp.raise_for_status()
                if have and resp.status_code != 206:  # server ignored Range: start over
                    have = 0
                    job["done_bytes"] = job["base_done"]
                mode = "ab" if have else "wb"
                with open(part, mode) as fh:
                    for chunk in resp.iter_bytes(1 << 20):
                        if job["cancel"]:
                            raise InterruptedError("cancelled")
                        fh.write(chunk)
                        job["done_bytes"] += len(chunk)
                        _tick(job)
        except InterruptedError:
            raise
        except Exception as exc:  # network hiccup: loop and resume from the .part size
            attempts += 1
            if attempts >= _MAX_ATTEMPTS:
                raise RuntimeError(f"gave up after {attempts} retries: {exc}")
            time.sleep(min(10, 1 + attempts))
            continue
        if not size:
            break
    if size and part.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: got {part.stat().st_size} bytes, expected {size}")
    part.replace(dest)


def _tick(job: Dict[str, Any]) -> None:
    now = time.time()
    if now - job["_t"] >= 1.0:
        job["speed"] = (job["done_bytes"] - job["_b"]) / (now - job["_t"])
        job["_t"], job["_b"] = now, job["done_bytes"]


def start(job_id: str, files: List[Tuple[str, Path]], after: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Begin (or join) a download of `files` = [(url, destination), ...].

    `after`, if given, runs once every file is complete (used to unpack
    archives); an exception there marks the job as failed.
    """
    with _lock:
        existing = _jobs.get(job_id)
        if existing and existing["state"] in ("queued", "running", "installing"):
            return public(existing)
        job: Dict[str, Any] = {
            "id": job_id, "state": "queued", "files": [d.name for _, d in files],
            "total_bytes": 0, "done_bytes": 0, "base_done": 0, "speed": 0.0,
            "error": "", "cancel": False, "_t": time.time(), "_b": 0,
        }
        _jobs[job_id] = job
    for url, _ in files:
        if not _host_ok(url):
            job.update(state="error", error="Download address is not allowed")
            return public(job)
    threading.Thread(target=_run, args=(job, files, after), daemon=True).start()
    return public(job)


def _run(job: Dict[str, Any], files: List[Tuple[str, Path]], after: Optional[Callable[[], None]] = None) -> None:
    job["state"] = "running"
    try:
        with httpx.Client(timeout=httpx.Timeout(30.0, read=60.0), trust_env=True) as client:
            sizes: List[int] = []
            for url, dest in files:
                done = dest.exists() and not dest.with_name(dest.name + ".part").exists()
                sizes.append(dest.stat().st_size if done else _remote_size(client, url))
            job["total_bytes"] = sum(sizes)
            for (url, dest), size in zip(files, sizes):
                job["base_done"] = job["done_bytes"]
                _fetch_one(client, url, dest, job, size)
        if after:
            job["state"] = "installing"
            after()
        job["state"] = "done"
        job["done_bytes"] = job["total_bytes"]
    except InterruptedError:
        job["state"] = "cancelled"
    except Exception as exc:
        job.update(state="error", error=str(exc)[:300])


def start_command(job_id: str, script: str, *, cwd: Path, env: Optional[Dict[str, str]] = None,
                  after: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Run a bash `script` as a job that shows up like a download (for things built on this computer, ai/tools.py).

    The script reports its steps with lines "@@step <n> <what it does>"; the highest n so far over the number of such lines
    in the script is the percent shown, and the text becomes the job's message. Every other line goes to a log kept in the job
    (the last 40 lines) so a failure can be read in the AI Models tab. Cancel stops the whole process group."""
    import os
    import re
    import signal
    import subprocess

    with _lock:
        existing = _jobs.get(job_id)
        if existing and existing["state"] in ("queued", "running", "installing"):
            return public(existing)
        job: Dict[str, Any] = {"id": job_id, "state": "running", "files": [], "total_bytes": 0, "done_bytes": 0, "base_done": 0, "speed": 0.0,
                               "error": "", "cancel": False, "_t": time.time(), "_b": 0, "message": "starting", "log": [], "steps": 0, "step": 0}
        _jobs[job_id] = job
    job["steps"] = max(1, len(re.findall(r"^echo \"@@step ", script, flags=re.M)))

    def run() -> None:
        try:
            proc = subprocess.Popen(["bash", "-c", "set -euo pipefail\n" + script], cwd=str(cwd), env={**os.environ, **(env or {})},
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
            for line in proc.stdout or []:
                line = line.rstrip()
                if job["cancel"]:
                    os.killpg(proc.pid, signal.SIGTERM)
                    break
                step = re.match(r"@@step (\d+) (.*)", line)
                if step:
                    job["step"], job["message"] = int(step.group(1)) - 1, step.group(2)
                elif line:
                    job["log"] = (job["log"] + [line[:300]])[-40:]
            code = proc.wait()
            if job["cancel"]:
                job["state"] = "cancelled"
                return
            if code != 0:
                tail = " | ".join(job["log"][-3:])
                raise RuntimeError(f"stopped with code {code}: {tail}")
            job["step"] = job["steps"]
            if after:
                job["state"] = "installing"
                after()
            job["state"], job["message"] = "done", "done"
        except Exception as exc:
            job.update(state="error", error=str(exc)[:400])

    threading.Thread(target=run, daemon=True).start()
    return public(job)


def cancel(job_id: str) -> None:
    with _lock:
        if job_id in _jobs:
            _jobs[job_id]["cancel"] = True


def get(job_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        job = _jobs.get(job_id)
        return public(job) if job else None


def active() -> List[Dict[str, Any]]:
    with _lock:
        return [public(j) for j in _jobs.values()]


def public(job: Dict[str, Any]) -> Dict[str, Any]:
    total = job["total_bytes"] or 1
    out = {
        "id": job["id"], "state": job["state"], "files": job["files"],
        "total_bytes": job["total_bytes"], "done_bytes": job["done_bytes"],
        "percent": round(min(100.0, job["done_bytes"] / total * 100), 1) if job["total_bytes"] else 0.0,
        "speed": int(job["speed"]), "error": job["error"],
    }
    if "steps" in job:          # a build (start_command): the steps stand in for bytes
        out.update(percent=round(100.0 * job["step"] / job["steps"], 1), message=job["message"], log=job["log"][-12:], build=True)
    return out
