"""Starting and stopping the local AI engines.

The GPU here is small (8 GB, part of it used by the desktop), so the rule is:
**one heavy model in VRAM at a time.** Three kinds of engine share the card:

    llama-server   chat / vision models (one process, swapped between models)
    ace-server     music (one process, stopped when idle)
    sd-server      images (one process for a run of pictures; sd-cli, one process per picture, when it is missing)
    faster-whisper speech to text, living inside this Python process

`free_gpu()` is called before any of them starts: it stops the others and
empties the Whisper cache. llama.cpp then sizes itself with `--fit on` to
whatever VRAM is free at that moment, putting the rest (for a mixture-of-experts
model: the experts) in system RAM.

A request that is using a llama model "holds" it (`LlamaManager.use`), and a
swap to another model waits until no request holds the current one, so a model
is never killed in the middle of an answer.
"""
from __future__ import annotations

import atexit
import contextlib
import logging
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx

from . import catalog, machine, store

log = logging.getLogger("videostudio.ai.runtimes")

ROOT = Path(__file__).resolve().parents[2]
ENGINES = ROOT / "engines"
LOG_DIR = ROOT / "cache" / "ai_logs"


class EngineError(RuntimeError):
    """An engine could not start; the message is shown to the user."""


# Held while an engine is being swapped or started. Starting one engine stops
# the others, so two engines starting at once would otherwise wait on each
# other's locks forever; taking this one first gives them a single order.
_swap_lock = threading.RLock()


# ─────────────────────────────────────────────────────────────
# Finding the engine programs
# ─────────────────────────────────────────────────────────────
_llama_bin: Optional[str] = None
_llama_checked = False


_gpu_seen: Dict[str, bool] = {}


def _has_gpu_device(binary: str) -> bool:
    """Does this llama-server build see a GPU? (A CPU-only build lists none.)

    Asking starts the program and initialises the graphics driver, which takes a good fraction of a second, and the AI tab
    asks for the engines' state every few seconds; so the answer is remembered per program until `forget_llama_bin`."""
    if binary not in _gpu_seen:
        try:
            env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
            out = subprocess.run([binary, "--list-devices"], capture_output=True, text=True, timeout=60, env=env)
            text = out.stdout + out.stderr
            _gpu_seen[binary] = "CUDA" in text or "Vulkan" in text or "ROCm" in text
        except Exception:
            return False
    return _gpu_seen[binary]


def llama_server_bin() -> Optional[str]:
    """The llama-server to use: LLAMA_SERVER_BIN, else the first that sees the GPU.

    Several builds can exist (a package on PATH built for CPU, a CUDA build in
    ~/llama.cpp). Picking by PATH order would silently run every model on the
    CPU, so each candidate is asked for its devices once and the first with a
    GPU wins; a CPU-only build is the last resort.
    """
    global _llama_bin, _llama_checked
    if _llama_checked:
        return _llama_bin
    candidates: List[str] = []
    downloaded = sorted(ENGINES.glob("llama/*/llama-server"))       # the build the AI Models tab downloads (ai/tools.py)
    for c in (os.environ.get("LLAMA_SERVER_BIN"),
              str(Path.home() / "llama.cpp" / "build" / "bin" / "llama-server"),
              *(str(p) for p in downloaded),
              shutil.which("llama-server"),
              str(Path.home() / ".local" / "bin" / "llama-server")):
        if c and Path(c).is_file() and c not in candidates:
            candidates.append(c)
    from .machine import cpu_inference
    first = candidates[0] if candidates else None
    chosen = first if cpu_inference() else next((c for c in candidates if _has_gpu_device(c)), first)
    _llama_bin, _llama_checked = chosen, True
    return chosen


def forget_llama_bin() -> None:
    """Look for llama-server again on the next use (after the engine was downloaded)."""
    global _llama_bin, _llama_checked
    _llama_bin, _llama_checked = None, False
    _gpu_seen.clear()


def ace_server_bin() -> Optional[str]:
    p = ENGINES / "acestep.cpp" / "build" / "ace-server"
    return str(p) if p.is_file() else None


def audiocpp_cli_bin() -> Optional[str]:
    """audio.cpp's command-line program (YuE2 music). The build folder is named after the backend it was built for."""
    for build in ("linux-cuda-release", "linux-cuda-relwithdebinfo", "linux-cpu-release", "release", "debug"):
        p = ENGINES / "audio.cpp" / "build" / build / "bin" / "audiocpp_cli"
        if p.is_file():
            return str(p)
    return None


def sd_cli_bin() -> Optional[str]:
    p = ENGINES / "sd.cpp" / "build" / "bin" / "sd-cli"
    return str(p) if p.is_file() else None


def sd_server_bin() -> Optional[str]:
    """The picture engine as a server (built beside sd-cli): it keeps the model loaded between pictures."""
    p = ENGINES / "sd.cpp" / "build" / "bin" / "sd-server"
    return str(p) if p.is_file() else None


def engines_status() -> Dict[str, Any]:
    llama = llama_server_bin()
    return {
        "llama": {"path": llama, "gpu": bool(llama and _has_gpu_device(llama))},
        "acestep": {"path": ace_server_bin()},
        "audiocpp": {"path": audiocpp_cli_bin()},
        "sd": {"path": sd_cli_bin()},
        "ffmpeg": {"path": shutil.which("ffmpeg")},
    }


def _child_env() -> Dict[str, str]:
    """Environment for engine children.

    The studio exports a CUDA 12 compat folder first on LD_LIBRARY_PATH for
    CTranslate2; llama.cpp and the ggml engines are built against CUDA 13 and
    must not see it.

    `OWNER_ENV` records which studio process started this engine, so a later run
    can tell a leftover server from one the running studio is using.
    """
    env = dict(os.environ)
    # Neither the CUDA 12 compat folder nor the CUDA 12 libraries pip put in the studio's Python (for Whisper) may reach an
    # engine: a downloaded llama.cpp brings its own CUDA runtime beside it.
    ld = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and "cuda_v12" not in p and "/site-packages/nvidia/" not in p]
    env["LD_LIBRARY_PATH"] = ":".join(ld)
    env[OWNER_ENV] = str(os.getpid())
    env.pop("_CUDA12_REEXEC", None)
    return env


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _tail(path: Path, lines: int = 12) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except Exception:
        return ""


# ─────────────────────────────────────────────────────────────
# Cleaning up engines left behind by an earlier run
# ─────────────────────────────────────────────────────────────
OWNER_ENV = "VIDEOSTUDIO_ENGINE_OWNER"


def _alive(pid: int) -> bool:
    return Path(f"/proc/{pid}").exists()


def _owner_of(proc_dir: Path) -> int:
    """Which studio process started this engine, or 0 when it did not say."""
    try:
        env = proc_dir.joinpath("environ").read_bytes().decode(errors="replace").split("\0")
    except Exception:
        return 0
    for item in env:
        if item.startswith(OWNER_ENV + "="):
            try:
                return int(item.split("=", 1)[1])
            except ValueError:
                return 0
    return 0


def _engine_binaries() -> set:
    """The engine programs this build would start, resolved to full paths."""
    out = set()
    for finder in (llama_server_bin, ace_server_bin, sd_server_bin):
        try:
            found = finder()
        except Exception:
            found = None
        if found:
            with contextlib.suppress(Exception):
                out.add(str(Path(found).resolve()))
    return out


def _kill_engine(pid: int) -> None:
    """Stop an engine the way `ManagedServer.stop` stops one it owns."""
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            return
    for _ in range(20):
        if not _alive(pid):
            return
        time.sleep(0.25)
    with contextlib.suppress(Exception):
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    with contextlib.suppress(Exception):
        os.kill(pid, signal.SIGKILL)


def reap_orphans() -> List[str]:
    """Stop engine servers left running by an earlier run of the studio.

    Engines are started in their own session so a crash does not take them down
    and the next request can reuse them. The other side of that is that a studio
    which was closed, or killed, leaves them behind: they keep their share of
    VRAM indefinitely, and the next run opens on a card it cannot fit a model
    into. Here is where that is cleaned up.

    Only the engine programs this build would start are considered, and one whose
    owner is still alive is left alone, so a second copy of the studio running
    beside this one keeps its models. Engines started before the owner marker
    existed have none and are treated as leftovers.

    Returns one line per server stopped, for the log.
    """
    binaries = _engine_binaries()
    if not binaries:
        return []
    tracked = {os.getpid()}
    for manager in (llama, ace):
        proc = getattr(manager, "proc", None)
        if proc is not None:
            tracked.add(proc.pid)

    stopped: List[str] = []
    try:
        entries = list(Path("/proc").iterdir())
    except Exception:
        return []
    for proc_dir in entries:
        if not proc_dir.name.isdigit():
            continue
        pid = int(proc_dir.name)
        if pid in tracked:
            continue
        try:
            argv = [a for a in proc_dir.joinpath("cmdline").read_bytes()
                    .decode(errors="replace").split("\0") if a]
            if not argv:
                continue
            exe = str(Path(argv[0]).resolve())
        except Exception:
            continue
        if exe not in binaries:
            continue
        owner = _owner_of(proc_dir)
        if owner and owner != os.getpid() and _alive(owner):
            continue                      # another studio is still using this one
        stopped.append("pid %d: %s" % (pid, " ".join(argv)[:160]))
        _kill_engine(pid)
    return stopped


# ─────────────────────────────────────────────────────────────
# A server process we start, watch and stop
# ─────────────────────────────────────────────────────────────
class ManagedServer:
    """One child HTTP server (llama-server or ace-server) with an idle timer."""

    name = "server"
    health_path = "/health"
    boot_timeout = 240.0
    idle_cap = 0.0                      # seconds; when set, the server never idles longer than this whatever "keep loaded" says

    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None
        self.port = 0
        self.key: Any = None            # what is loaded (model id, mode ...)
        self.last_used = 0.0
        self.inflight = 0
        self.cond = threading.Condition()
        self.log = LOG_DIR / f"{self.name}.log"
        threading.Thread(target=self._reaper, daemon=True).start()

    # -- subclasses -------------------------------------------------
    def command(self, key: Any, port: int) -> List[str]:  # pragma: no cover - abstract
        raise NotImplementedError

    # -- lifecycle --------------------------------------------------
    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def crash_reason(self) -> str:
        """A readable cause when the process died on its own (read from its log)."""
        text = _tail(self.log, 60)
        if "out of memory" in text.lower():
            return "ran out of video memory. Close other GPU programs, make the music shorter, or press 'Free GPU memory' and try again."
        return "stopped unexpectedly (details are in cache/ai_logs/%s.log)." % self.name

    def _start(self, key: Any) -> None:
        free_gpu(keep=self.name)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.port = _free_port()
        cmd = self.command(key, self.port)
        logfh = open(self.log, "w")
        self.proc = subprocess.Popen(cmd, stdout=logfh, stderr=subprocess.STDOUT, env=_child_env(), start_new_session=True)
        self.key = key
        deadline = time.time() + self.boot_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                tail = _tail(self.log)
                self.proc = None
                raise EngineError(f"{self.name} stopped while starting:\n{tail}")
            try:
                if httpx.get(self.base + self.health_path, timeout=2.0).status_code == 200:
                    self.last_used = time.time()
                    return
            except Exception:
                pass
            time.sleep(0.5)
        self.stop()
        raise EngineError(f"{self.name} did not become ready in {int(self.boot_timeout)} s")

    def stop(self) -> None:
        proc, self.proc, self.key = self.proc, None, None
        if proc and proc.poll() is None:
            with contextlib.suppress(Exception):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    os.killpg(proc.pid, signal.SIGKILL)

    def matches(self, key: Any) -> bool:
        """Is the loaded server good enough for `key`? (Subclasses may relax this.)"""
        return self.alive() and self.key == key

    @contextlib.contextmanager
    def use(self, key: Any) -> Iterator[str]:
        """Hold the server loaded with `key` for the duration of the block.

        If a different key is loaded, wait until nobody holds it, then swap.
        """
        fast = False
        with self.cond:
            if self.matches(key):
                self.inflight += 1
                fast = True
        if not fast:
            with _swap_lock, self.cond:
                while True:
                    if self.matches(key):
                        break
                    if self.inflight == 0:
                        self.stop()
                        self._start(key)
                        break
                    self.cond.wait(timeout=1.0)
                self.inflight += 1
        try:
            yield self.base
        finally:
            with self.cond:
                self.inflight -= 1
                self.last_used = time.time()
                if self.inflight == 0 and store.get_prefs().get("keep_alive_min", 5) == 0:
                    self.stop()
                self.cond.notify_all()

    def release(self) -> None:
        """Stop now if nobody is using it (called when the GPU is needed elsewhere)."""
        with self.cond:
            deadline = time.time() + 120
            while self.inflight and time.time() < deadline:
                self.cond.wait(timeout=1.0)
            self.stop()

    def _reaper(self) -> None:
        while True:
            time.sleep(20)
            try:
                minutes = int(store.get_prefs().get("keep_alive_min", 5))
                with self.cond:
                    idle = time.time() - self.last_used
                    limit = min(minutes * 60, self.idle_cap) if self.idle_cap and minutes > 0 else self.idle_cap or minutes * 60
                    if self.alive() and self.inflight == 0 and limit > 0 and idle > limit:
                        self.stop()
            except Exception:
                pass

    def status(self) -> Dict[str, Any]:
        return {"running": self.alive(), "loaded": self.key if self.alive() else None, "port": self.port if self.alive() else 0}


def _slot_args(opts: Dict[str, Any]) -> List[str]:
    """How many requests the server answers at once. With more than one slot they share one context (`-kvu`): the same video
    memory as a single slot, and the card works on all the waiting answers in each step instead of on one. Measured with
    Gemma 4 E4B NVFP4 on an RTX 5070 laptop: 97 tokens a second for one request, 308 in total for four at once. The requests
    that are in the server together must fit the context together (see auto/brain.py `together`)."""
    slots = max(1, int(opts.get("slots", 1)))
    return ["-np", str(slots), "-kvu"] if slots > 1 else ["-np", "1"]


# What a llama-server writes when it ran out of memory while starting.
_MEMORY_FAILURES = ("out of memory", "cudamalloc failed", "failed to allocate", "unable to allocate", "outofdevicememory",
                    "bad_alloc", "not enough memory", "cuda error: out of memory")


def memory_failure(text: str) -> bool:
    """Does an engine's failure message say it ran out of memory (so another try with more room can work)?"""
    low = text.lower()
    return any(m in low for m in _MEMORY_FAILURES)


def launch_plan(model_id: str, vision: bool, min_ctx: int, attempt: int, fit_target: int = 0,
                keep_vram: int = 0) -> Optional[Dict[str, Any]]:
    """Ask the Rust server where this model's weights should go in the memory that is free right now.

    It reads the model's own header (is it a mixture-of-experts model? how big are its experts?) and the free video
    memory and RAM, and answers `{ctx, args, plan}`: the context to use and the llama-server flags that follow from the
    placement (`ai/placement.rs`). `attempt` > 0 is a retry after a start that ran out of memory. None when the server
    cannot be asked (scripts and tests that run this module alone): the caller then launches as it always did.
    `fit_target` (MiB) asks for a wider margin of video memory to be left free than the studio's own 700, for a program
    that keeps a voice or another model on the card beside this one. `keep_vram` (MiB) is the part of the studio engines'
    video memory that stays on the card (a voice that is not sent away), so it is not counted as free.
    """
    port, key = os.environ.get("VIDEOSTUDIO_PUBLIC_PORT", ""), os.environ.get("VIDEOSTUDIO_INTERNAL_KEY", "")
    if not (port and key):
        return None
    try:
        reply = httpx.post(f"http://127.0.0.1:{port}/internal/ai/launch-plan", headers={"x-videostudio-key": key}, trust_env=False, timeout=15.0,
                           json={"id": model_id, "vision": vision, "min_ctx": min_ctx, "attempt": attempt,
                                 **({"fit_target": fit_target} if fit_target > 0 else {}),
                                 **({"keep_vram": keep_vram} if keep_vram > 0 else {})})
        data = reply.json() if reply.status_code == 200 else None
    except Exception as exc:  # noqa: BLE001 - the plan is an improvement; a launch must not depend on it
        log.warning("no launch plan for %s: %s", model_id, exc)
        return None
    return data if isinstance(data, dict) and data.get("ok") else None


_flags_cache: Dict[str, frozenset] = {}


def server_flags(binary: str) -> frozenset:
    """Which of the placement flags this llama-server build knows: `fit` (sizes the placement itself) and `load-mode`
    (read the weights into RAM or memory-map them). Older builds know neither, so they are given explicit layer counts
    (`-ngl`, `--n-cpu-moe`) and `--no-mmap` instead. Asked once per program (`--help`) and remembered."""
    if binary not in _flags_cache:
        found = set()
        try:
            help_text = subprocess.run([binary, "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30,
                                       env=_child_env()).stdout
        except Exception:  # noqa: BLE001 - a program that cannot say takes the flags the studio always used
            help_text = "--fit --load-mode"
        for name in ("fit", "load-mode", "no-mmproj-offload"):
            if f"--{name}" in help_text:
                found.add(name)
        _flags_cache[binary] = frozenset(found)
    return _flags_cache[binary]


def with_flags(cmd: List[str], args: List[str]) -> List[str]:
    """`cmd` with each `--flag value` pair of `args` set: an existing pair of the same flag is replaced, else appended."""
    out = list(cmd)
    for i in range(0, len(args) - 1, 2):
        flag, value = args[i], args[i + 1]
        if flag in out:
            at = out.index(flag)
            out[at + 1:at + 2] = [value]
        else:
            out += [flag, value]
    return out


def llama_command(model_id: str, vision: bool, min_ctx: int, attempt: int, port: int, slots: Optional[int] = None,
                  fit_target: int = 0, keep_vram: int = 0) -> Tuple[List[str], int, Optional[Dict[str, Any]]]:
    """The llama-server command line for `model_id` on the memory that is free right now: `(command, context, plan)`.

    This is the one place that decides how a chat model is started, so every program that runs a model of the studio's
    library gets the same settings the studio itself uses: the catalog entry's own options (context, thinking, speculative
    draft head, slots), the placement that follows from the model's header and the free video memory and RAM (`launch_plan`:
    mixture-of-experts models keep their experts in RAM, dense ones some layers), and the flags an older llama-server build
    needs instead of `--fit`. `vision` loads the projector too; `attempt` > 0 is a retry after a start that ran out of
    memory; `slots` replaces the entry's own number of simultaneous requests; `fit_target` leaves at least that many MiB of
    the card free (the placement and the command both follow it); `keep_vram` is video memory of other engines that stays
    taken (see `launch_plan`). `plan` is what the AI tab shows (None when the
    Rust server could not be asked). Raises EngineError when the model or the program is missing."""
    entry = catalog.get(model_id)
    binary = llama_server_bin()
    if not entry or not binary:
        raise EngineError("llama.cpp (llama-server) is not installed")
    if not catalog.is_installed(entry):
        raise EngineError(f"Model '{entry['name']}' is not downloaded yet")
    files = catalog.paths(entry)
    if "model" not in files:
        raise EngineError(f"'{entry['name']}' has no model file listed in the catalog")
    opts = {**entry.get("llama", {}), **({"slots": slots} if slots else {})}
    planned = launch_plan(model_id, bool(vision and "mmproj" in files), min_ctx, attempt, fit_target, keep_vram)
    plan = (planned or {}).get("plan")
    ctx = int((planned or {}).get("ctx") or max(int(opts.get("ctx", 8192)), min_ctx))
    cmd = [
        binary, "-m", str(files["model"]), "--host", "127.0.0.1", "--port", str(port),
        "--jinja", "--no-webui", "-c", str(ctx), *_slot_args(opts),
        "--fit", "on", "--fit-target", str(max(700, fit_target)),
        # think: False = never, True = always, "request" = off unless a request asks (chat_template_kwargs.enable_thinking).
        "-rea", "auto" if opts.get("think") == "request" else "on" if opts.get("think") else "off",
        "--alias", model_id,
    ]
    if vision and "mmproj" in files:
        cmd += ["--mmproj", str(files["mmproj"])]
    if "draft" in files and files["draft"].is_file():
        # A draft head guesses the next few tokens and the model checks them in one pass: the same text, sooner
        # (Gemma E4B NVFP4 measured 75 -> 100 tokens/s). More than 3 guesses at once made schema answers run long.
        cmd += ["--spec-type", str(opts.get("spec", "draft-mtp")), "-md", str(files["draft"]), "--spec-draft-n-max", "3"]
    from .machine import cpu_inference
    if cpu_inference():
        at = cmd.index("--fit")
        cmd[at:at + 4] = ["-ngl", "0"]
        if "--mmproj" in cmd and "no-mmproj-offload" in server_flags(binary):
            cmd.append("--no-mmproj-offload")
        return cmd, ctx, plan
    flags = server_flags(binary)
    if planned and "fit" not in flags:
        # An older build cannot size the placement: say it in layers. Its `--fit` pair is taken out of the command.
        at = cmd.index("--fit")
        del cmd[at:at + 4]
        return with_flags(cmd, list(planned.get("explicit") or [])), ctx, plan
    extra = list((planned or {}).get("args") or [])
    if "load-mode" not in flags:
        extra = [a for pair in zip(extra[::2], extra[1::2]) for a in (pair if pair[0] != "--load-mode" else ())]
        if (plan or {}).get("load_mode") == "none":
            cmd.append("--no-mmap")
    return with_flags(cmd, extra), ctx, plan


class LlamaManager(ManagedServer):
    """llama-server holding one GGUF model (optionally with its vision projector).

    The key is `(model id, vision, context)`: a server loaded with vision and a long context also answers text-only and
    shorter requests, so it is kept rather than restarted. How the weights are placed in video memory and RAM is decided
    per start from the memory free at that moment (`launch_plan`); a start that runs out of memory is tried again with
    more room (see `_start`).
    """

    name = "llama"

    def __init__(self) -> None:
        super().__init__()
        self.attempt = 0
        self.ctx = 0                                    # the context the running server was started with
        self.plan: Optional[Dict[str, Any]] = None      # what the last start was told about the placement, for the AI tab

    def command(self, key: Any, port: int) -> List[str]:
        model_id, vision = key[0], key[1]
        min_ctx = key[2] if len(key) > 2 else 0
        cmd, self.ctx, self.plan = llama_command(model_id, bool(vision), min_ctx, self.attempt, port)
        return cmd

    def _start(self, key: Any) -> None:
        """Start, and when the engine runs out of memory try again with a wider margin and a smaller context, twice."""
        for attempt in range(3):
            self.attempt = attempt
            try:
                super()._start(key)
                return
            except EngineError as exc:
                if attempt == 2 or not memory_failure(str(exc)):
                    raise
                log.warning("%s ran out of memory (attempt %d); trying again with more room", key[0], attempt + 1)
        self.attempt = 0

    def matches(self, key: Any) -> bool:
        """A server loaded with vision can also answer text-only requests, and one with a long context shorter ones."""
        if not self.alive() or not self.key:
            return False
        if key == self.key:                 # the very request this server was started for, even if memory forced a smaller context
            return True
        want_id, want_vision = key[0], key[1]
        return self.key[0] == want_id and (self.key[1] or not want_vision) and (key[2] if len(key) > 2 else 0) <= self.ctx

    @contextlib.contextmanager
    def run(self, model_id: str, vision: bool = False, min_ctx: int = 0) -> Iterator[str]:
        """`with llama.run(id) as base_url:` gives the OpenAI-style /v1 root."""
        with self.use((model_id, vision, min_ctx)) as base:
            yield base + "/v1"

    def status(self) -> Dict[str, Any]:
        return {**super().status(), "plan": self.plan if self.alive() else None}


def vae_chunk_for(free_mb: float) -> int:
    """VAE tile size (latent frames) that is safe with `free_mb` of video memory."""
    return 1024 if free_mb > 12000 else 512 if free_mb > 7000 else 256 if free_mb > 3500 else 128


class AceManager(ManagedServer):
    """ace-server for music generation."""

    name = "acestep"
    boot_timeout = 120.0

    def command(self, key: Any, port: int) -> List[str]:
        binary = ace_server_bin()
        if not binary:
            raise EngineError("Install the ACE-Step music engine in AI Models before generating a soundtrack.")
        # The VAE turns the finished sound into audio. It works in tiles of this
        # many latent frames (1 frame = 40 ms); a bigger tile needs far more
        # video memory, and a whole 30 s clip overflowed a card that the desktop
        # already shares. So the tile is sized from the memory free right now.
        chunk = vae_chunk_for(machine.profile().get("vram_free_mb", 0))
        command = [binary, "--models", str(catalog.MODELS_DIR / "acestep"), "--host", "127.0.0.1", "--port", str(port),
                   "--vae-chunk", str(chunk), "--vae-overlap", str(max(16, min(64, chunk // 4)))]
        if os.getenv("VIDEOSTUDIO_CPU_INFERENCE") == "1":
            command += ["--device", "CPU"]
        return command


class SdManager(ManagedServer):
    """sd-server holding the picture model, so a run of pictures loads it once.

    The key is the whole command line (model files, size, sampler), built by ai/image.py: a picture that needs anything else
    restarts the server. Its weights wait in ordinary memory between pictures (about 10 GB for Qwen-Image), which is why it is
    stopped after a short idle time even when "keep models loaded" is long.
    """

    name = "sd"
    health_path = "/sdapi/v1/options"
    boot_timeout = 120.0
    idle_cap = 90.0

    def command(self, key: Any, port: int) -> List[str]:
        return [*key, "--listen-ip", "127.0.0.1", "--listen-port", str(port)]


llama = LlamaManager()
ace = AceManager()
sd = SdManager()


# ─────────────────────────────────────────────────────────────
# Sharing the GPU
# ─────────────────────────────────────────────────────────────
# Small models that use the card only while no engine does (the person model of auto/backdrop.py). Each entry is a function
# that takes its model off the card and returns when the memory is free; `free_gpu` calls them all, so an engine that is
# about to start always finds the card without them.
card_guests: List[Any] = []


def card_in_use() -> bool:
    """Is a chat, music or image engine running (loaded on the card, whether or not it is answering right now)?"""
    return llama.alive() or ace.alive() or sd.alive()


def free_gpu(keep: Optional[str] = None) -> None:
    """Make room in VRAM: stop every local engine except `keep`, and send the guests off the card."""
    for leave in list(card_guests):
        try:
            leave()
        except Exception:  # noqa: BLE001 - a guest that cannot leave must not stop an engine from starting
            pass
    if keep != "llama":
        llama.release()
    if keep != "acestep":
        ace.release()
    if keep != "sd":
        sd.release()
    if keep != "whisper":
        release_whisper()


def release_whisper() -> None:
    """Drop cached Whisper models so their VRAM is returned."""
    try:
        from transcriber import VideoTranscriber
        with VideoTranscriber._MODEL_CACHE_LOCK:
            VideoTranscriber._MODEL_CACHE.clear()
        import gc
        gc.collect()
    except Exception:
        pass


def status() -> Dict[str, Any]:
    return {"llama": llama.status(), "acestep": ace.status(), "sd": sd.status(), "engines": engines_status()}


def stop_all() -> None:
    llama.stop()
    ace.stop()
    sd.stop()


# Engines run in their own session (so a Ctrl+C in the terminal does not kill a model mid-answer), which also means they outlive this
# process. Stopping them on every normal exit (the server shutting down, a script ending) keeps them from holding video memory;
# a hard kill is still cleaned up by `reap_orphans()` the next time the server starts.
atexit.register(stop_all)
