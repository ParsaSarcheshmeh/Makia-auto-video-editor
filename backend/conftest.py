"""Generate media fixtures for pytest runs without depending on a user's uploads."""

import subprocess

import pytest


@pytest.fixture(scope="session")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("studio-media") / "clip.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x568:rate=30:duration=6",
        "-f", "lavfi", "-i", "sine=f=300:d=6,volume='if(between(t,2,3.5),0,1)':eval=frame",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path),
    ], check=True)
    return path


@pytest.fixture(scope="session")
def video(clip):
    return clip
