"""Local-only mobile chat. No configured provider fallback, tools, or filesystem inputs."""
import json
import os
import subprocess
import threading
from functools import lru_cache

from . import catalog, clients, runtimes

_MODEL = "gemma-4-e2b-qat"
_SLOT = threading.Lock()
_ENGINE_CHECK = threading.Lock()
_KEYS = ("trim_start", "trim_end", "speed", "rotate", "mute")
_SCHEMA = {
    "type": "object", "required": ["reply", "action"], "additionalProperties": False,
    "properties": {
        "reply": {"type": "string"},
        "action": {"anyOf": [{"type": "null"}, {
            "type": "object", "additionalProperties": False, "required": ["type", *_KEYS],
            "properties": {"type": {"const": "edit"}, "trim_start": {"type": "number"},
                           "trim_end": {"type": "number"}, "speed": {"enum": [0.5, 1, 1.5, 2]},
                           "rotate": {"enum": [0, 90, 180, 270]}, "mute": {"type": "boolean"}},
        }]},
    },
}


class Busy(Exception):
    pass


class NotReady(Exception):
    pass


@lru_cache(maxsize=4)
def _check_engine(binary, identity):
    # Called once per executable identity. Discard engine output rather than logging it for a phone.
    # Use exactly the local runtime's normal environment; do not take paths or options from chat.
    try:
        return subprocess.run([binary, "--version"], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=2, check=False, env=runtimes._child_env()).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _engine_available():
    # Bound concurrent cold probes after a server starts or the owner changes runtimes.
    if not _ENGINE_CHECK.acquire(blocking=False):
        return False
    try:
        binary = runtimes.llama_server_bin()
        if not binary or not os.access(binary, os.X_OK):
            return False
        info = os.stat(binary)
        return _check_engine(binary, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    except OSError:
        return False
    finally:
        _ENGINE_CHECK.release()


def ready(model_id):
    if model_id != _MODEL:
        return False
    entry = catalog.get(_MODEL)
    return bool(entry and catalog.is_installed(entry) and _engine_available())


def answer(body):
    if not _SLOT.acquire(blocking=False):
        raise Busy()
    try:
        if not ready(body.get("model_id")):
            raise NotReady()
        clip = {"duration_seconds": body["duration_seconds"], **{key: body[key] for key in _KEYS}}
        messages = [
            {"role": "system", "content": (
                "You are Makia Auto Video Mobile's local editing assistant. Answer in the user's language. "
                "Return JSON with a short reply and action. For general questions or unsupported tasks action is null. "
                "Only propose an edit if the user asks for one and the clip is nonempty. For an edit provide type edit, "
                "trim_start and trim_end in clip seconds (at least 0.05 apart and inside duration), speed chosen from "
                "0.5, 1, 1.5, 2, rotate chosen from 0,90,180,270, and boolean mute. Preserve any unspecified setting. "
                "Never invent media content or claim to inspect the clip. No tools, filesystem, uploading or export actions. "
                "The user must review and apply changes; do not say that an edit was already applied."
            )},
            {"role": "user", "content": json.dumps({"clip": clip, "message": body["message"]}, ensure_ascii=False)},
        ]
        with runtimes.llama.run(_MODEL) as url:
            text = clients.chat(clients.Conn(url, local=True, timeout=45), "local", messages,
                                temperature=0.15, max_tokens=320, json_schema=_SCHEMA)
        result = json.loads(text)
        if not isinstance(result, dict):
            raise ValueError("not an assistant reply")
        return result
    finally:
        _SLOT.release()
