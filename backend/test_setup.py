#!/usr/bin/env python3
"""Checks for the one-press setup: engine archives, builds on this computer, the per-machine choices and the setup queue.

Nothing is downloaded: archives are made here in a temporary folder and the catalog is pointed at it. Run:
    python3 backend/test_setup.py
"""
from __future__ import annotations

import io
import os
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from ai import catalog, download, machine, runtimes, setup, tools  # noqa: E402


def _wait(job_id: str, limit: float = 30.0) -> dict:
    end = time.time() + limit
    while time.time() < end:
        job = download.get(job_id)
        if job and job["state"] not in ("queued", "running", "installing"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"{job_id} did not finish")


def _tar(path: Path, members: dict, links: dict | None = None) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            tf.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tf.addfile(info)


def test_music_setup_chooses_independent_ace_engine_and_small_model() -> None:
    with patch.object(machine, "profile", return_value={"vram_total_mb": 4096}):
        extras = setup._ids("en")["extras"]
    assert "music-engine" in extras and "acestep-turbo-lite" in extras
    assert "acestep-turbo" not in extras and "yue-music-engine" not in extras
    assert catalog.get("music-engine")["check"] == "engines/acestep.cpp/build/ace-server"
    with patch.object(runtimes, "ace_server_bin", return_value="/test/ace-server"), patch.dict(os.environ, {"VIDEOSTUDIO_CPU_INFERENCE": "1"}):
        assert runtimes.ace.command("music", 18739)[-2:] == ["--device", "CPU"]


def test_unpack_and_remove() -> None:
    """A tar.gz and a zip engine unpack into their folder, programs become runnable, a plain file of the same entry stays,
    and only a folder the studio unpacked is deleted again."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = catalog.ROOT, catalog.MODELS_DIR
        catalog.ROOT, catalog.MODELS_DIR = root, root / "models" / "ai"
        try:
            (catalog.MODELS_DIR / "_archives").mkdir(parents=True)
            _tar(catalog.MODELS_DIR / "_archives" / "eng.tar.gz", {"eng-1/bin/eng": b"#!/bin/sh\necho hi\n", "eng-1/lib/libx.so.1": b"x"},
                 links={"eng-1/lib/libx.so": "libx.so.1"})
            (catalog.MODELS_DIR / "m").mkdir()
            (catalog.MODELS_DIR / "m" / "model.bin").write_bytes(b"m" * 10)
            entry = {"id": "t-eng", "name": "t", "extract_to": "engines/eng", "binaries": ["eng"],
                     "check": ["engines/eng/*/bin/eng", "models/ai/m/model.bin"],
                     "files": [{"role": "archive", "path": "_archives/eng.tar.gz", "url": "", "size_gb": 0.0, "alt": ""},
                               {"role": "model", "path": "m/model.bin", "url": "", "size_gb": 0.0, "alt": ""}]}
            catalog._unpack(entry)
            program = root / "engines/eng/eng-1/bin/eng"
            assert program.is_file() and program.stat().st_mode & 0o111
            assert (root / "engines/eng/eng-1/lib/libx.so").is_symlink()
            assert catalog.is_installed(entry) and not (catalog.MODELS_DIR / "_archives/eng.tar.gz").exists()
            assert (catalog.MODELS_DIR / "m/model.bin").is_file()

            buf = catalog.MODELS_DIR / "_archives" / "z.zip"
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("sd-cli", "#!/bin/sh\n")
            z = {"id": "t-zip", "name": "z", "extract_to": "engines/sd/build/bin", "binaries": ["sd-cli"], "check": "engines/sd/build/bin/sd-cli",
                 "files": [{"role": "archive", "path": "_archives/z.zip", "url": "", "size_gb": 0.0, "alt": ""}]}
            catalog._unpack(z)
            assert catalog.is_installed(z)

            # remove(): our folder goes, a hand-built one (no mark) stays
            real_get = catalog.get
            catalog.get = lambda i: {"t-eng": entry, "t-zip": z}.get(i)
            try:
                (root / "engines/sd/build/bin" / catalog.OWN_MARK).unlink()
                catalog.remove("t-zip")
                assert (root / "engines/sd/build/bin/sd-cli").is_file()
                catalog.remove("t-eng")
                assert not (root / "engines/eng").exists()
            finally:
                catalog.get = real_get
        finally:
            catalog.ROOT, catalog.MODELS_DIR = old


def test_unsafe_archives_are_refused() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = catalog.ROOT, catalog.MODELS_DIR
        catalog.ROOT, catalog.MODELS_DIR = root, root / "models" / "ai"
        try:
            (catalog.MODELS_DIR / "_archives").mkdir(parents=True)
            for n, (members, links) in enumerate((({"../escape": b"x"}, None), ({"ok": b"x"}, {"link": "../../../etc/passwd"}))):
                _tar(catalog.MODELS_DIR / "_archives" / f"bad{n}.tar.gz", members, links)
                bad = {"id": "bad", "name": "bad", "extract_to": "engines/bad", "check": "engines/bad/ok",
                       "files": [{"role": "archive", "path": f"_archives/bad{n}.tar.gz", "url": "", "size_gb": 0.0, "alt": ""}]}
                try:
                    catalog._unpack(bad)
                except RuntimeError as exc:
                    assert "unsafe" in str(exc)
                else:
                    raise AssertionError("an archive that escapes its folder was unpacked")
            assert not (root / "escape").exists() and not (root / "engines" / "escape").exists()
        finally:
            catalog.ROOT, catalog.MODELS_DIR = old


def test_build_jobs() -> None:
    """A build reports its steps as percent and message, keeps a log, fails with the log's last lines and can be cancelled."""
    with tempfile.TemporaryDirectory() as tmp:
        done = []
        job = download.start_command("t-build", 'echo "@@step 1 first"\necho working\necho "@@step 2 second"\necho more\n', cwd=Path(tmp),
                                     after=lambda: done.append(1))
        assert job["build"]
        job = _wait("t-build")
        assert job["state"] == "done" and job["percent"] == 100.0 and "working" in job["log"] and done == [1], job
        bad = _wait(download.start_command("t-bad", 'echo "@@step 1 only"\necho "it broke"\nexit 3\n', cwd=Path(tmp))["id"])
        assert bad["state"] == "error" and "it broke" in bad["error"] and "code 3" in bad["error"]
        download.start_command("t-long", 'echo "@@step 1 waiting"\nwhile true; do echo tick; sleep 0.05; done\n', cwd=Path(tmp))
        time.sleep(0.3)
        download.cancel("t-long")
        assert _wait("t-long")["state"] == "cancelled"
        # A build needs its programs: missing ones are named with how to get them, before anything runs.
        entry = {"id": "t-needs", "name": "Thing", "build": "true\n", "needs": ["surely-not-a-program-xyz"], "files": [], "check": "nothing/here"}
        assert tools.missing_needs(entry) == ["surely-not-a-program-xyz"]
        real_get = catalog.get
        catalog.get = lambda i: entry if i == "t-needs" else real_get(i)
        try:
            catalog.install("t-needs")
        except ValueError as exc:
            assert "surely-not-a-program-xyz" in str(exc)
        else:
            raise AssertionError("a build without its programs was started")
        finally:
            catalog.get = real_get


def test_cpu_profile_ignores_available_gpu() -> None:
    from ai import runtimes
    from transcriber import VideoTranscriber

    entry = {"id": "test", "llama": {}}
    with patch.dict(os.environ, {"VIDEOSTUDIO_CPU_INFERENCE": "1"}), \
            patch.object(catalog, "get", return_value=entry), \
            patch.object(catalog, "is_installed", return_value=True), \
            patch.object(catalog, "paths", return_value={"model": Path("model.gguf"), "mmproj": Path("projector.gguf")}), \
            patch.object(runtimes, "llama_server_bin", return_value="llama-server"), \
            patch.object(runtimes, "launch_plan", return_value={"ctx": 4096}), \
            patch.object(runtimes, "server_flags", return_value={"no-mmproj-offload"}):
        assert VideoTranscriber().device == "cpu"
        assert not machine.any_gpu()
        assert machine._gpu()["vram_total_mb"] == 0
        cmd, ctx, _ = runtimes.llama_command("test", True, 0, 0, 8001)
        assert ctx == 4096 and "--fit" not in cmd
        assert cmd[cmd.index("-ngl") + 1] == "0" and "--no-mmproj-offload" in cmd


def test_engines_follow_the_machine() -> None:
    real = machine.cuda_driver_version, machine.any_gpu
    try:
        machine.cuda_driver_version, machine.any_gpu = (lambda: 13.4), (lambda: True)
        urls = [f["url"] for f in tools._llama()["files"]]
        assert len(urls) == 2 and all("cuda-13.4" in u for u in urls) and any("cudart" in u for u in urls)
        machine.cuda_driver_version = lambda: 13.0
        assert "cuda-12.8" in tools._llama()["files"][0]["url"]
        machine.cuda_driver_version = lambda: 12.9
        assert all("cuda-12.8" in f["url"] for f in tools._llama()["files"])
        machine.cuda_driver_version = lambda: 0.0
        assert [f["url"].endswith("vulkan-x64.tar.gz") for f in tools._llama()["files"]] == [True]
        assert tools._sd()["files"][0]["url"].endswith("-vulkan.zip")
        machine.any_gpu = lambda: False
        assert tools._sd()["files"][0]["url"].endswith("x86_64.zip")
        assert tools._llama()["files"][0]["path"].endswith("llama-cpu.tar.gz")
    finally:
        machine.cuda_driver_version, machine.any_gpu = real
    for entry in tools.entries():
        for f in entry["files"]:
            assert download._host_ok(f["url"]), f["url"]


def test_setup_plan_and_queue() -> None:
    plan = setup.plan("fa")
    ids = [i["id"] for i in plan["essentials"]]
    assert "llama-engine" in ids and "shenava-koochik" in ids and "deepfilternet3" in ids
    assert any(i.startswith("gemma-4-") for i in ids)
    assert "shenava-koochik" not in [i["id"] for i in setup.plan("en")["essentials"]]
    assert all(i["why"] for i in plan["essentials"] + plan["extras"])
    # The queue works through ids one at a time and records failures without stopping.
    calls = []
    real = catalog.install, setup._installed, catalog.get
    try:
        catalog.get = lambda i: {"id": i, "name": i, "files": [], "size_gb": 0.0}
        setup._installed = lambda e: False

        def fake_install(model_id):
            calls.append(model_id)
            if model_id == "b":
                raise ValueError("needs cmake")
            return {}
        catalog.install = fake_install
        real_all = catalog.all_entries
        catalog.all_entries = lambda: [{"id": x} for x in "abc"]
        setup.install(["a", "b", "c", "zzz-unknown"])
        end = time.time() + 5
        while setup._queue and time.time() < end:
            time.sleep(0.05)
        catalog.all_entries = real_all
        assert calls == ["a", "b", "c"] and setup._failed == {"b": "needs cmake"}, (calls, setup._failed)
    finally:
        catalog.install, setup._installed, catalog.get = real
        setup._failed.clear()


def test_no_secrets_ship_with_the_studio() -> None:
    """The installer packs backend/ and frontend/src as they are, so no key or private server may be written in them: those
    belong in ai_settings.json (this user's own, never packed) or the environment."""
    import re
    root = BACKEND.parent
    key = re.compile(r"""["'](sk|vs|hf)[-_][A-Za-z0-9_-]{16,}["']""")
    # A public address written into the code (home-network examples such as 192.168.1.50 are fine).
    private_host = re.compile(r"https?://(?!127\.|0\.0\.0\.0|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)\d{1,3}(\.\d{1,3}){3}")
    found = []
    for folder, pattern in ((root / "backend", "*.py"), (root / "frontend" / "src", "*.ts*")):
        for f in folder.rglob(pattern):
            if "__pycache__" in f.parts or f.name == "test_setup.py":
                continue
            text = f.read_text(encoding="utf-8", errors="ignore")
            found += [f"{f.relative_to(root)}: key" for _ in key.finditer(text)]
            found += [f"{f.relative_to(root)}: {m.group(0)}" for m in private_host.finditer(text)]
    assert not found, f"secrets or private servers in shipped code: {found}"


def main() -> None:
    test_no_secrets_ship_with_the_studio()
    test_unpack_and_remove()
    test_unsafe_archives_are_refused()
    test_build_jobs()
    test_cpu_profile_ignores_available_gpu()
    test_engines_follow_the_machine()
    test_setup_plan_and_queue()
    print("setup checks passed")


if __name__ == "__main__":
    main()
