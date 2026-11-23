#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
worker.py — the studio's Python side, run by the Rust server as a helper over pipes (no port, no web server).

The Rust server (rust/crates/server) is the only server: it takes every request, answers most of them itself and hands
the rest (Auto Edit, transcription, the AI features, the kids corner) to this process. It starts it as

    <python> backend/worker.py

and talks to it through stdin and stdout with small binary frames. Each frame is

    1 byte type | 4 bytes request id (big-endian) | 4 bytes length (big-endian) | `length` bytes

From Rust:  HEAD (1)   JSON {method, path, query, headers: [[name, value]...], client: [ip, port], server: [ip, port]}
            BODY (2)   a piece of the request body
            END  (3)   the request body is complete
            GONE (4)   the browser went away: the request sees `http.disconnect`
To Rust:    HEAD (11)  JSON {status, headers: [[name, value]...]}
            BODY (12)  a piece of the answer
            END  (13)  the answer is complete
            PROGRESS (20)  JSON {task_id, data}: a progress message for /ws/progress (request id 0)
            READY (21)     the app has started and takes requests (request id 0)

Each request is handed to the same FastAPI app `backend/api.py` builds, through the ASGI interface (what uvicorn would
do with a socket), so validation, errors and answers are exactly the app's own. Requests run side by side: a long
answer (a server-sent event stream, an image) never holds up the next one.

Stdout belongs to the frames. Before anything else is imported, the real stdout pipe is kept aside and file descriptor
1 is pointed at stderr, so a `print()` anywhere in the backend, or ffmpeg started by it, writes to the log instead of
into the middle of a frame.

Stopping: end of stdin (the Rust server is gone) or one SIGINT (the server stopping, Ctrl+C in a terminal). The app's
shutdown runs, then the process exits normally so the `atexit` hooks stop the model engines (llama-server and friends).
"""
import json
import logging
import os
import signal
import struct
import sys
import threading
from pathlib import Path

# The same CUDA 12 library path set-up server.py does: LD_LIBRARY_PATH is read only when a process starts, so re-exec
# once with it in place (exec keeps the stdin/stdout pipes).
cuda12 = Path.home() / ".local" / "bin" / "cuda_v12"
if cuda12.exists() and os.environ.get("_CUDA12_REEXEC") != "1":
    cur_ld = os.environ.get("LD_LIBRARY_PATH", "")
    if str(cuda12) not in cur_ld.split(os.pathsep):
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in (str(cuda12), "/opt/cuda/lib64", cur_ld) if p)
        os.environ["_CUDA12_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable, *sys.argv])

# Keep the pipes, then send fd 1 to the log and give children an empty stdin.
_IN = os.dup(0)
_OUT = os.dup(1)
os.dup2(2, 1)
_null = os.open(os.devnull, os.O_RDONLY)
os.dup2(_null, 0)
os.close(_null)
sys.stdout = os.fdopen(1, "w", buffering=1, encoding="utf-8", errors="replace", closefd=False)

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import asyncio  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
log = logging.getLogger("videostudio.worker")

HEAD, BODY, END, GONE = 1, 2, 3, 4
R_HEAD, R_BODY, R_END, R_PROGRESS, R_READY = 11, 12, 13, 20, 21
_FRAME = struct.Struct(">BII")
# Answers are cut into pieces of at most this size, so one big file never blocks the pipe for long.
_PIECE = 1 << 20

_write_lock = threading.Lock()


def send_frame(kind: int, rid: int, payload: bytes = b"") -> None:
    """Writes one frame to Rust. Safe from any thread: the lock keeps frames whole."""
    data = _FRAME.pack(kind, rid, len(payload)) + payload
    with _write_lock:
        view = memoryview(data)
        while view:
            n = os.write(_OUT, view)
            view = view[n:]


def send_progress(task_id: str, data: dict) -> None:
    """Called by api.sync_broadcast (from worker threads): one progress message to the page, through Rust."""
    send_frame(R_PROGRESS, 0, json.dumps({"task_id": task_id, "data": data}, default=str).encode())


def _read_exact(n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(_IN, n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


class Request:
    """One request in flight: its body pieces as they arrive, and whether the browser is still there."""

    def __init__(self) -> None:
        self.pieces: asyncio.Queue = asyncio.Queue()
        self.gone = asyncio.Event()


def build_scope(head: dict, state: dict) -> dict:
    path = head.get("path") or "/"
    query = head.get("query") or ""
    client = head.get("client") or ["127.0.0.1", 0]
    server = head.get("server") or ["127.0.0.1", 8000]
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": head.get("method", "GET"),
        "scheme": "http",
        "path": path,
        "raw_path": head.get("raw_path", path).encode("latin-1", "replace"),
        "query_string": query.encode("latin-1", "replace"),
        "root_path": "",
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1", "replace")) for k, v in head.get("headers", [])],
        "client": (client[0], int(client[1])),
        "server": (server[0], int(server[1])),
        "state": dict(state),
    }


async def handle(app, rid: int, head: dict, req: Request, state: dict, requests: dict) -> None:
    """Runs one request through the app and streams its answer back as frames."""
    started = False
    finished = False
    body_done = False

    async def receive() -> dict:
        nonlocal body_done
        if not body_done:
            piece = await req.pieces.get()
            if piece is None:
                body_done = True
                return {"type": "http.request", "body": b"", "more_body": False}
            return {"type": "http.request", "body": piece, "more_body": True}
        # The body was read: the next message is the browser leaving (or the answer ending, see below).
        await req.gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal started, finished
        kind = message["type"]
        if kind == "http.response.start":
            started = True
            headers = [[k.decode("latin-1"), v.decode("latin-1")] for k, v in message.get("headers", [])]
            send_frame(R_HEAD, rid, json.dumps({"status": message["status"], "headers": headers}).encode())
        elif kind == "http.response.body":
            if req.gone.is_set():
                # Starlette stops a stream when it sees the disconnect; anything after that has nowhere to go.
                return
            body = message.get("body", b"")
            for at in range(0, len(body), _PIECE):
                send_frame(R_BODY, rid, body[at:at + _PIECE])
            if not message.get("more_body", False):
                finished = True
                send_frame(R_END, rid)

    try:
        await app(build_scope(head, state), receive, send)
    except Exception:  # noqa: BLE001 - one broken request must not stop the worker
        log.exception("request %s %s failed", head.get("method"), head.get("path"))
    finally:
        if not started:
            send_frame(R_HEAD, rid, json.dumps({"status": 500, "headers": [["content-type", "text/plain; charset=utf-8"]]}).encode())
            send_frame(R_BODY, rid, b"Internal Server Error")
        if not finished:
            send_frame(R_END, rid)
        req.gone.set()
        requests.pop(rid, None)


async def lifespan(app, state: dict, stop: asyncio.Event) -> None:
    """Runs the app's startup, waits for `stop`, then runs its shutdown (the ASGI lifespan protocol)."""
    inbox: asyncio.Queue = asyncio.Queue()
    started = asyncio.Event()
    done = asyncio.Event()

    async def receive() -> dict:
        return await inbox.get()

    async def send(message: dict) -> None:
        if message["type"].startswith("lifespan.startup"):
            if message["type"].endswith("failed"):
                log.error("the app did not start: %s", message.get("message", ""))
            started.set()
        elif message["type"].startswith("lifespan.shutdown"):
            done.set()

    task = asyncio.create_task(app({"type": "lifespan", "asgi": {"version": "3.0"}, "state": state}, receive, send))
    await inbox.put({"type": "lifespan.startup"})
    await started.wait()
    send_frame(R_READY, 0)
    await stop.wait()
    await inbox.put({"type": "lifespan.shutdown"})
    try:
        await asyncio.wait_for(done.wait(), timeout=10)
    except asyncio.TimeoutError:
        log.warning("the app's shutdown took longer than 10 s")
    task.cancel()


async def main() -> None:
    from ai import tools

    tools.activate()  # an ffmpeg downloaded in the AI Models tab goes first on PATH, before anything runs it

    import api

    api.set_progress_sink(send_progress)
    app = api.app

    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    state: dict = {}
    requests: dict[int, Request] = {}
    tasks: set[asyncio.Task] = set()

    def on_frame(kind: int, rid: int, payload: bytes) -> None:
        # Runs on the event loop (handed over by the reader thread).
        if kind == HEAD:
            if stop.is_set():
                send_frame(R_HEAD, rid, json.dumps({"status": 503, "headers": [["content-type", "application/json"]]}).encode())
                send_frame(R_BODY, rid, b'{"detail":"The studio is stopping"}')
                send_frame(R_END, rid)
                return
            req = Request()
            requests[rid] = req
            task = loop.create_task(handle(app, rid, json.loads(payload), req, state, requests))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        elif kind == BODY and rid in requests:
            requests[rid].pieces.put_nowait(payload)
        elif kind == END and rid in requests:
            requests[rid].pieces.put_nowait(None)
        elif kind == GONE and rid in requests:
            requests[rid].gone.set()

    def reader() -> None:
        # A plain thread with blocking reads: the simplest way to read a pipe that also works on every platform.
        while True:
            head = _read_exact(_FRAME.size)
            if head is None:
                break
            kind, rid, length = _FRAME.unpack(head)
            payload = _read_exact(length) if length else b""
            if payload is None:
                break
            loop.call_soon_threadsafe(on_frame, kind, rid, payload)
        log.info("the Rust server closed the pipe; stopping")
        loop.call_soon_threadsafe(stop.set)

    threading.Thread(target=reader, daemon=True, name="worker-pipe").start()
    loop.add_signal_handler(signal.SIGINT, stop.set)
    loop.add_signal_handler(signal.SIGTERM, stop.set)

    life = asyncio.create_task(lifespan(app, state, stop))
    await stop.wait()
    # Requests still running get a few seconds to finish, as uvicorn gave them.
    if tasks:
        await asyncio.wait(set(tasks), timeout=5)
    await life


if __name__ == "__main__":
    asyncio.run(main())
    # A normal exit runs the atexit hooks that stop the model engines; daemon threads (jobs) end with the process.
    sys.exit(0)
