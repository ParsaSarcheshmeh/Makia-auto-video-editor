#!/usr/bin/env python3
"""Interactive console for the local video studio on Linux and WSL."""

import curses
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("Studio", "Activity", "Setup")
SPINNER = "|/-\\"

# Keep remote text and subprocess output from writing terminal control sequences.
def visible(value, width):
    out = []
    for char in str(value):
        if not char.isprintable():
            continue
        cells = 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
        width -= cells
        if width < 0:
            break
        out.append(char)
    return "".join(out)


class Studio:
    """Owns only the process it starts. An already-running server is monitored as external."""

    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.port = port
        self.process = None
        self.online = None
        self.started_at = None
        self.stopping = None
        self.cpu = os.getenv("VIDEOSTUDIO_CPU_INFERENCE") == "1"
        self.message = "Enter starts the studio. The browser workspace opens with O."
        self.logs = deque(maxlen=400)
        self.lock = threading.Lock()
        self.closed = threading.Event()
        threading.Thread(target=self.probe, daemon=True).start()

    def probe(self):
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while not self.closed.is_set():
            try:
                with client.open(self.url + "/api/health", timeout=0.45) as response:
                    self.online = json.loads(response.read(4096)).get("service") == "videostudio-ai"
            except (OSError, ValueError, AttributeError):
                self.online = False
            self.closed.wait(0.7)

    def capture(self, stream):
        with stream:
            while line := stream.readline(4096):
                with self.lock:
                    self.logs.append(line.rstrip())

    def start(self):
        if self.online is None:
            self.message = "Checking the port. Try again in a moment."
        elif self.online or self.process is not None:
            self.message = "A studio is already running or starting."
        else:
            env = {**os.environ, "HOST": "127.0.0.1", "PORT": str(self.port)}
            if self.cpu:
                env.update(VIDEOSTUDIO_CPU_INFERENCE="1", VIDEOSTUDIO_SOFTWARE_ONLY="1")
            else:
                env.pop("VIDEOSTUDIO_CPU_INFERENCE", None)
                env.pop("VIDEOSTUDIO_SOFTWARE_ONLY", None)
            try:
                self.process = subprocess.Popen(
                    [str(ROOT / "run.sh"), "--serve"], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    errors="replace", start_new_session=True,
                )
            except OSError as exc:
                self.message = f"Could not start: {exc}"
                return
            self.started_at = time.monotonic()
            threading.Thread(target=self.capture, args=(self.process.stdout,), daemon=True).start()
            self.message = "Starting local server. Activity shows startup output."

    def send(self, sig):
        try:
            os.killpg(self.process.pid, sig)
        except ProcessLookupError:
            pass

    def stop(self):
        if self.process is None:
            self.message = "Only a server started by this console can be stopped here."
        elif self.stopping is None:
            self.send(signal.SIGTERM)
            self.stopping = time.monotonic() + 8
            self.message = "Stopping the managed server."

    def tick(self):
        if self.process is None:
            return
        result = self.process.poll()
        if result is not None:
            self.message = "Server stopped." if self.stopping else f"Server exited ({result}). See Activity."
            self.process = self.stopping = self.started_at = None
        elif self.stopping and time.monotonic() >= self.stopping:
            self.send(signal.SIGKILL)

    def close(self):
        self.closed.set()
        if self.process is not None:
            self.send(signal.SIGTERM)
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.send(signal.SIGKILL)
                self.process.wait()

    def toggle_cpu(self):
        self.cpu = not self.cpu
        self.message = "Hardware selection updated for the next managed start."

    def open_browser(self):
        if not self.online:
            self.message = "Start the studio and wait for it to be online."
            return
        windows = shutil.which("rundll32.exe") if os.getenv("WSL_DISTRO_NAME") else None
        opener = shutil.which("xdg-open")
        command = [windows, "url.dll,FileProtocolHandler", self.url] if windows else [opener, self.url]
        if command[0]:
            try:
                subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.message = f"Opening {self.url}"
                return
            except OSError:
                pass
        self.message = f"Open {self.url} in your browser."


def dashboard(screen, studio):
    """Draw three keyboard and mouse navigable views with a fixed key bar."""
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    screen.timeout(125)
    curses.mousemask(curses.BUTTON1_CLICKED)
    pink = green = dim = surface = 0
    if curses.has_colors() and "NO_COLOR" not in os.environ:
        curses.start_color()
        try:
            curses.use_default_colors()
            curses.init_pair(1, 205 if curses.COLORS >= 256 else curses.COLOR_MAGENTA, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_CYAN, -1)
            pink, green, dim = (curses.color_pair(i) for i in (1, 2, 3))
            if curses.COLORS >= 256:
                curses.init_pair(4, 253, 235)
                surface = curses.color_pair(4)
        except curses.error:
            pass
    page = offset = 0
    while True:
        studio.tick()
        height, width = screen.getmaxyx()
        screen.erase()

        def put(row, col, value, style=0):
            if 0 <= row < height and col < width - 1:
                screen.addstr(row, col, visible(value, width - col - 1), style)

        bold = curses.A_BOLD
        put(1, 2, "MAKIA  /  VIDEO STUDIO", pink | bold)
        if width >= 62:
            platform = "Windows / WSL" if os.getenv("WSL_DISTRO_NAME") else "Linux"
            put(1, width - len(platform) - 3, platform, dim)
        if height < 14 or width < 42:
            put(3, 2, "Resize to at least 42 x 14.")
            put(5, 2, "Q  Quit")
        else:
            for index, name in enumerate(PAGES):
                put(3, 2 + index * 12, f" {index + 1} {name} ", curses.A_REVERSE | bold if page == index else dim)
            put(4, 2, "-" * (width - 4), dim)
            busy = studio.stopping or (studio.process and not studio.online) or studio.online is None
            if busy:
                status = "Stopping" if studio.stopping else "Starting" if studio.process else "Checking"
                mark = SPINNER[int(time.monotonic() * 8) % len(SPINNER)]
                put(6, 2, f"{mark}  {status}", pink | bold)
            elif studio.online:
                owner = "managed session" if studio.process else "existing session"
                put(6, 2, f"*  Online  /  {owner}", green | bold)
            else:
                put(6, 2, "o  Offline", bold)

            if page == 0:
                put(7, 5, studio.url, dim)
                if width >= 62 and studio.started_at is not None:
                    elapsed = int(time.monotonic() - studio.started_at)
                    duration = f"{elapsed // 60:02d}:{elapsed % 60:02d}"
                    put(7, width - 18, f"Session {duration}", dim)
                put(9, 2, "  Session hardware".ljust(width - 4), surface | bold)
                put(10, 4, "CPU inference and software encoding" if studio.cpu else "Automatic hardware selection")
                put(11, 4, "C changes the profile for your next start.", dim)
                if height >= 19:
                    put(13, 2, "  Workspace".ljust(width - 4), surface | bold)
                    put(14, 4, "Open the editing workspace in your browser.")
                    put(15, 4, "Activity shows live output from this session.", dim)
            elif page == 1:
                with studio.lock:
                    lines = list(studio.logs)
                rows = max(0, height - 11)
                offset = min(offset, max(0, len(lines) - rows))
                end = len(lines) - offset
                for index, line in enumerate(lines[max(0, end - rows):end]):
                    put(8 + index, 2, line)
                if not lines:
                    put(8, 2, "Managed server output will appear here.", dim)
                elif offset:
                    put(7, 2, f"{offset} lines below  /  End follows live output", dim)
            else:
                server = any((ROOT / path).is_file() for path in ("bin/videostudio", "rust/target/release/videostudio"))
                frontend = (ROOT / "frontend/dist/index.html").is_file()
                ffmpeg = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
                put(8, 2, f"{'Ready' if server else 'Missing'}  Studio server")
                put(9, 2, f"{'Ready' if frontend else 'Missing'}  Browser workspace")
                put(10, 2, f"{'Found' if ffmpeg else 'Not on PATH'}  FFmpeg and ffprobe")
                put(11, 2, "Manage local models in the browser's AI Models tab.", dim)

            put(height - 2, 2, studio.message, dim)
            # Keep all controls visible on narrow panes and use the same positions for mouse hit testing.
            actions = ("Enter Start", "S Stop", "O Open", "C CPU", "Q Quit")
            if width < 49:
                actions = ("RET Start", "S Stop", "O Open", "C CPU", "Q Quit")
            left = 2
            for action in actions:
                put(height - 1, left, action, pink | bold)
                left += len(action) + 2
        screen.refresh()
        key = screen.getch()
        if key in (ord("q"), ord("Q"), 27):
            return
        if key in (ord("1"), ord("2"), ord("3")):
            page = key - ord("1")
        elif key in (9, curses.KEY_RIGHT, curses.KEY_LEFT, curses.KEY_BTAB):
            page = (page + (-1 if key in (curses.KEY_LEFT, curses.KEY_BTAB) else 1)) % len(PAGES)
        elif key == curses.KEY_MOUSE:
            try:
                _, x, y, _, buttons = curses.getmouse()
                if buttons & curses.BUTTON1_CLICKED and height >= 14 and width >= 42:
                    if y == 3 and 2 <= x < 38:
                        page = (x - 2) // 12
                    elif y == height - 1:
                        left = 2
                        callbacks = (studio.start, studio.stop, studio.open_browser, studio.toggle_cpu)
                        for index, action in enumerate(actions):
                            if left <= x < left + len(action):
                                if index == len(callbacks):
                                    return
                                callbacks[index]()
                                break
                            left += len(action) + 2
            except curses.error:
                pass
        elif key in (10, 13, curses.KEY_ENTER):
            studio.start()
        elif key in (ord("s"), ord("S")):
            studio.stop()
        elif key in (ord("o"), ord("O")):
            studio.open_browser()
        elif key in (ord("c"), ord("C")):
            studio.toggle_cpu()
        elif page == 1:
            if key in (curses.KEY_UP, curses.KEY_PPAGE):
                offset += 1 if key == curses.KEY_UP else max(1, height - 11)
            elif key in (curses.KEY_DOWN, curses.KEY_NPAGE):
                offset = max(0, offset - (1 if key == curses.KEY_DOWN else max(1, height - 11)))
            elif key == curses.KEY_END:
                offset = 0


def quit_on_signal(_signum, _frame):
    """Use the same cleanup when the terminal window closes as when Q is pressed."""
    raise KeyboardInterrupt


def main():
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        sys.exit("Open the studio console in an interactive terminal.")
    try:
        port = int(os.getenv("PORT", "8000"))
        if not 1 <= port <= 65535:
            raise ValueError
    except ValueError:
        sys.exit("PORT must be a number from 1 to 65535.")
    studio = Studio(port)
    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, quit_on_signal)
    try:
        curses.wrapper(dashboard, studio)
    except KeyboardInterrupt:
        pass
    except curses.error:
        sys.exit("This terminal could not display the studio console. Use an xterm-compatible terminal.")
    finally:
        studio.close()


if __name__ == "__main__":
    main()
