"""Running a short Python script the assistant wrote, inside bubblewrap.

The assistant gets a `run_code` tool for edits the fixed tools cannot express: a rhythm of keyframes computed
from the words, the same change applied to every caption, a combination nobody made a tool for. That is real
code execution, so it runs the way an untrusted program should:

    * bubblewrap gives it its own PID, IPC, UTS and network namespaces, so it cannot reach the network or other
      processes, and the studio cannot be signalled from inside;
    * the filesystem is read-only, and only two folders are visible at all: the studio's Python (`.venv`, so the
      edit functions can be imported) and `backend/`. The user's videos, drafts, settings and home folder are not
      mounted, so a script cannot read or change anything outside the project it was handed;
    * a 20 s wall-clock limit, a 25 s CPU limit and a 2 GiB address-space limit stop a runaway loop.

The contract with the script is small on purpose: it gets `project` (the open project as a dict), `ops` (the
pure edit functions from agent.ops, each returning `(project, summary, changed)`), plus `copy` and `json`. It
edits `project` or assigns a new dict to it; whatever that name holds at the end is sent back as JSON. Nothing
it prints reaches the editor; prints come back with the result so the model can debug its own script.

Without bubblewrap the tool refuses to run: `exec()` in the studio process would be a hole straight through
every check in ops.py, which is deliberately built so that no model-supplied string can become a filter graph.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

BACKEND = Path(__file__).resolve().parents[1]
TIMEOUT = 20.0
MAX_CODE = 20000
MAX_OUTPUT = 16_000_000
MAX_PRINTS = 4000
MARKER = "@@VS_PROJECT@@"

# Runs inside the sandbox. Reads one JSON envelope from stdin, runs the code, writes the result after `MARKER` on
# stdout. The marker lets the parent read stdout and stderr together with a cap: warnings from a library before the
# marker are ignored instead of breaking the answer. The user's prints are captured so the JSON stays clean.
RUNNER = r'''
import json, resource, sys, traceback

try:
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (25, 25))
except Exception:
    pass

sys.path.insert(0, sys.argv[1])
import agent.ops as ops
import inspect as _inspect

# A model exploring the module can hand inspect a __future__ feature or another object with no source file; the raw
# TypeError taught it nothing and filled the chat with a traceback. Point it at the supported way instead.
_real_getsource = _inspect.getsource
def _safe_getsource(obj):
    try:
        return _real_getsource(obj)
    except Exception:
        return "<source not available inside the sandbox; call api() for the editor functions>"
_inspect.getsource = _safe_getsource

envelope = json.load(sys.stdin)
captured = []
real_stdout = sys.stdout

class Sink:
    def write(self, text):
        captured.append(str(text))
        return len(text)
    def flush(self):
        pass

namespace = {"project": envelope["project"], "ops": ops, "copy": __import__("copy"), "json": json,
             "api": ops.api_listing}
sys.stdout = Sink()
try:
    exec(compile(envelope["code"], "<assistant script>", "exec"), namespace)
    result = namespace.get("project")
    # `project = ops.add_zoom(...)` leaves the ops tuple in `project`. Only a tuple is unwrapped: a list is a real
    # value (a script that ended with `project = project["captions"]` must not be mistaken for a project).
    if isinstance(result, tuple) and result and isinstance(result[0], dict):
        result = result[0]
    if not isinstance(result, dict):
        raise TypeError("the script must leave a dict in `project`")
    out = {"ok": True, "project": result, "prints": "".join(captured)[-4000:]}
    json.dumps(out, allow_nan=False)     # refuse NaN/Infinity here, with a clear reason, instead of failing in the studio
except BaseException:
    detail = traceback.format_exc()
    lines = [line.strip() for line in detail.strip().splitlines() if line.strip()]
    out = {"ok": False, "error": (lines[-1] if lines else "The script failed.")[:400],
           "detail": detail[-4000:], "prints": "".join(captured)[-4000:]}
finally:
    sys.stdout = real_stdout
real_stdout.write("\n" + "@@VS_PROJECT@@" + json.dumps(out) + "\n")
real_stdout.flush()
'''


def _bwrap() -> str:
    return shutil.which("bwrap") or ""


_AVAILABLE: Optional[bool] = None


def _set_available() -> bool:
    """Probe once whether bubblewrap can really make a namespace here, not merely whether its program exists."""
    global _AVAILABLE
    if _AVAILABLE is None:
        if not _bwrap():
            _AVAILABLE = False
        else:
            probed = _run("pass", {"video": "", "captions": [], "overlays": [], "texts": [], "tracks": [], "edit": {}}, 10)
            _AVAILABLE = bool(probed.get("ok"))
    return _AVAILABLE


def available() -> bool:
    """Whether code can run safely here. False on a machine without bubblewrap or with user namespaces blocked.

    Ubuntu 23.10 and later can forbid unprivileged user namespaces through AppArmor even with bubblewrap installed;
    checking the program alone would promise a feature that fails on every call. The probe runs once per process.
    """
    return _set_available()


def _read_capped(proc: "subprocess.Popen[bytes]", timeout: float) -> Dict[str, Any]:
    """Read the child's merged output up to `MAX_OUTPUT` bytes, enforce the deadline, then kill it if needed."""
    out = bytearray()
    deadline = time.monotonic() + timeout
    fd = proc.stdout.fileno()
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            proc.kill()
            proc.wait()
            return {"error": f"The script ran longer than {timeout:.0f} s and was stopped."}
        try:
            ready, _, _ = select.select([fd], [], [], left)
        except (OSError, ValueError):
            break
        if not ready:
            proc.kill()
            proc.wait()
            return {"error": f"The script ran longer than {timeout:.0f} s and was stopped."}
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        out += chunk
        if len(out) > MAX_OUTPUT:
            proc.kill()
            proc.wait()
            return {"error": "The script returned far more data than a project should hold; nothing was kept."}
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    return {"data": bytes(out)}


def run(code: Any, project: Dict[str, Any], *, timeout: float = TIMEOUT) -> Dict[str, Any]:
    """Run `code` against `project` and return `{"ok", "project"?, "prints"?, "error"?, "detail"?}`. Never raises."""
    try:
        if not _set_available():
            return {"ok": False, "error": "Running code needs bubblewrap with working user namespaces on this computer. "
                                          "Install the bubblewrap package or allow unprivileged user namespaces; the fixed tools still work."}
        return _run(code, project, timeout)
    except Exception as exc:                 # a tool must come back as text, not take the agent's turn down
        return {"ok": False, "error": f"The sandbox failed: {type(exc).__name__}: {exc}"}


def _run(code: Any, project: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    if not isinstance(code, str) or not code.strip():
        return {"ok": False, "error": "Write the Python script first."}
    if len(code) > MAX_CODE:
        return {"ok": False, "error": f"The script is longer than {MAX_CODE} characters; split it into smaller edits."}
    bwrap = _bwrap()
    if not bwrap:
        return {"ok": False, "error": "Running code needs bubblewrap on this computer. Install the `bubblewrap` package, "
                                      "or use the fixed tools for this edit."}
    prefix, base = Path(sys.prefix), Path(sys.base_prefix)
    mounts = ["--ro-bind", str(prefix), str(prefix)]
    if base != prefix and str(base) != "/usr":       # /usr is already mounted above
        mounts[0:0] = ["--ro-bind-try", str(base), str(base)]
    command = [
        bwrap, "--unshare-all", "--die-with-parent", "--new-session",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind-try", "/lib", "/lib",
        "--ro-bind-try", "/lib64", "/lib64",
        "--ro-bind-try", "/bin", "/bin",
        "--ro-bind-try", "/sbin", "/sbin",
        *mounts,
        "--ro-bind", str(BACKEND), str(BACKEND),
        "--dev", "/dev", "--size", "67108864", "--tmpfs", "/dev/shm", "--remount-ro", "/dev",
        "--proc", "/proc", "--size", "67108864", "--tmpfs", "/tmp",
        "--remount-ro", "/",
        "--chdir", "/tmp",
        "--clearenv",
        "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
        "--setenv", "HOME", "/tmp",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        # numpy's OpenBLAS tries to start one thread per core; inside the user namespace that fails and aborts the
        # process. The edit functions only touch small lists and dicts, so one thread is all they need.
        "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--setenv", "OMP_NUM_THREADS", "1",
        "--setenv", "MKL_NUM_THREADS", "1",
        "--setenv", "NUMEXPR_NUM_THREADS", "1",
        sys.executable, "-I", "-B", "-c", RUNNER, str(BACKEND),
    ]
    envelope = json.dumps({"code": code, "project": project}).encode()
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as exc:
        return {"ok": False, "error": f"The sandbox could not start: {exc}"}

    def feed() -> None:
        try:
            proc.stdin.write(envelope)
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    threading.Thread(target=feed, daemon=True).start()
    read = _read_capped(proc, timeout)
    if "error" in read:
        return {"ok": False, "error": read["error"]}
    text = read["data"].decode("utf-8", "replace")
    at = text.rfind(MARKER)
    if at < 0:
        return {"ok": False, "error": "The script ended without returning a project. " + text[-1000:].strip()}
    try:
        result = json.loads(text[at + len(MARKER):])
    except ValueError:
        return {"ok": False, "error": "The script's answer could not be read. " + text[at + len(MARKER):][-800:].strip()}
    if not isinstance(result, dict):
        return {"ok": False, "error": "The script returned something that is not a project."}
    if not result.get("ok"):
        out = {"ok": False, "error": str(result.get("error") or "The script failed.")[:400],
               "prints": result.get("prints") or ""}
        if result.get("detail"):
            out["detail"] = str(result["detail"])[-4000:]
        return out
    if not isinstance(result.get("project"), dict):
        return {"ok": False, "error": "The script must leave the project as a dict."}
    return {"ok": True, "project": result["project"], "prints": str(result.get("prints") or "")[:MAX_PRINTS]}
