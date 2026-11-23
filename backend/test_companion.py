"""Checks for the bridge the video studio offers MakiaChat (companion/api.py): what "free the card" may stop, and what
the launch request asks of the library. No engine is started: the managers are replaced by recorders.

Run: /home/parsa/video-subtitle-ai/venv/bin/python3 backend/test_companion.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ai import runtimes  # noqa: E402
from companion import api, library  # noqa: E402


class Recorder:
    """Stands in for a ManagedServer: alive, idle, and writes down that it was stopped."""

    def __init__(self, inflight: int = 0) -> None:
        self.inflight = inflight
        self.stopped = 0
        self.cond = runtimes.llama.cond

    def alive(self) -> bool:
        return True

    def stop(self) -> None:
        self.stopped += 1


def _with(llama: Recorder, sd: Recorder, ace: Recorder, job: bool, paint: bool) -> List[str]:
    """Run `_free_idle_engines` with the engines replaced and the card held by a job or a picture (or neither)."""
    saved = (runtimes.llama, runtimes.sd, runtimes.ace, api.auto_jobs.gpu_busy, api.runtimes.release_whisper)
    runtimes.llama, runtimes.sd, runtimes.ace = llama, sd, ace
    api.auto_jobs.gpu_busy = lambda: job
    api.runtimes.release_whisper = lambda: None
    held = paint and api._paint_lock.acquire(blocking=False)
    try:
        return api._free_idle_engines()
    finally:
        if held:
            api._paint_lock.release()
        runtimes.llama, runtimes.sd, runtimes.ace, api.auto_jobs.gpu_busy, api.runtimes.release_whisper = saved


def test_a_job_keeps_its_engines_between_two_questions() -> None:
    llama, sd, ace = Recorder(), Recorder(), Recorder()
    assert _with(llama, sd, ace, job=True, paint=False) == ["job"]
    assert (llama.stopped, sd.stopped, ace.stopped) == (0, 0, 0)        # an idle engine of a running job is not "idle"


def test_a_painting_picture_keeps_its_engine_too() -> None:
    llama, sd, ace = Recorder(), Recorder(), Recorder()
    assert _with(llama, sd, ace, job=True, paint=True) == ["picture"]
    assert (llama.stopped, sd.stopped, ace.stopped) == (0, 0, 0)


def test_idle_engines_leave_when_nothing_owns_the_card() -> None:
    llama, sd, ace = Recorder(), Recorder(), Recorder()
    assert _with(llama, sd, ace, job=False, paint=False) == []
    assert (llama.stopped, sd.stopped, ace.stopped) == (1, 1, 1)


def test_an_engine_answering_right_now_is_left_and_reported() -> None:
    llama, sd, ace = Recorder(inflight=1), Recorder(), Recorder()
    assert _with(llama, sd, ace, job=False, paint=False) == ["llama"]
    assert (llama.stopped, sd.stopped, ace.stopped) == (0, 1, 1)


def test_the_launch_request_carries_vision_to_the_library() -> None:
    seen: List[Any] = []
    saved = (library.pick_context, library.runtimes.llama_command, library.catalog.get, library.is_chat_model, library.describe, library._room)
    library.pick_context = lambda model_id, want, fit, vision=False: (seen.append(("ctx", vision)) or 16384, None)
    library.runtimes.llama_command = lambda model_id, vision, *a, **k: (seen.append(("cmd", vision)) or ["llama-server"], 16384, {"mode": "gpu"})
    library.catalog.get = lambda model_id: {"id": model_id, "name": "m"}
    library.is_chat_model = lambda entry: True
    library.describe = lambda entry, plan: {"id": entry["id"]}
    library._room = lambda fit: (fit, 0)
    try:
        library.launch("m", 8090, 0, 16384, 4, 1100, True)
        library.launch("m", 8090, 0, 16384, 4, 1100)
    finally:
        (library.pick_context, library.runtimes.llama_command, library.catalog.get, library.is_chat_model, library.describe, library._room) = saved
    assert seen == [("ctx", True), ("cmd", True), ("ctx", False), ("cmd", False)]
    assert api.LaunchBody(id="m", port=8090, vision=True).vision is True and api.LaunchBody(id="m", port=8090).vision is False


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print("ok  ", name)
    print(f"{len(tests)} passed")
