#!/usr/bin/env python3
"""Exercise the default studio launch through a real terminal and check server ownership."""

import errno
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import struct
import subprocess
import sys
import termios
import time
from urllib import request


def check(launcher: Path) -> None:
    """Start from the console, verify the real health endpoint, then quit and check that it closed."""
    port = int(os.environ["PORT"])
    url = f"http://127.0.0.1:{port}/api/health"
    client = request.build_opener(request.ProxyHandler({}))

    def healthy() -> bool:
        try:
            with client.open(url, timeout=0.5) as response:
                return json.load(response).get("service") == "videostudio-ai"
        except (OSError, ValueError):
            return False

    assert not healthy(), "Smoke test needs a port without a running studio"
    terminal, child_terminal = pty.openpty()
    try:
        fcntl.ioctl(child_terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 26, 100, 0, 0))
        process = subprocess.Popen([str(launcher)], stdin=child_terminal, stdout=child_terminal, stderr=child_terminal,
                                   env={**os.environ, "TERM": "xterm", "NO_COLOR": "1",
                                        "VIDEOSTUDIO_CPU_INFERENCE": "1"})
    except BaseException:
        os.close(terminal)
        raise
    finally:
        os.close(child_terminal)

    transcript = bytearray()

    def read_terminal() -> None:
        if select.select([terminal], [], [], 0.2)[0]:
            try:
                transcript.extend(os.read(terminal, 8192))
            except OSError as exc:
                if exc.errno != errno.EIO:
                    raise

    def wait_for(predicate, description: str) -> None:
        deadline = time.monotonic() + 45
        while not predicate():
            if process.poll() is not None or time.monotonic() >= deadline:
                raise AssertionError(f"{description}\n{transcript.decode(errors='replace')}")
            read_terminal()

    try:
        wait_for(lambda: b"Offline" in transcript, "The default console did not open")
        os.write(terminal, b"2")
        wait_for(lambda: b"Managed server output" in transcript, "The Activity view did not open")
        os.write(terminal, b"\r")
        wait_for(healthy, "The studio did not start")
        os.write(terminal, b"q")
        assert process.wait(timeout=15) == 0, "The console quit with an error"
        assert not healthy(), "The server stayed up after its console quit"
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
        os.close(terminal)


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
    print("Default console launch, Activity view, server startup and shutdown passed.")
