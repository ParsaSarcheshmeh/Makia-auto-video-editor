"""Checks for removing other people's voices (auto/voice_focus.py). No model: streams and voiceprints are scripted.

Run: python3 backend/test_voice_focus.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auto import voice_focus as vf  # noqa: E402
from auto.options import Options  # noqa: E402


def tone(freq: float, seconds: float, rate: int, level: float = 0.2) -> np.ndarray:
    return (level * np.sin(2 * np.pi * freq * np.arange(int(seconds * rate)) / rate)).astype(np.float32)


def test_windows_cover_everything_once_they_overlap() -> None:
    spans = vf.windows(int(10.3 * vf.RATE))
    assert spans[0][0] == 0 and spans[-1][1] == int(10.3 * vf.RATE)
    assert all(b - a <= int(vf.WINDOW * vf.RATE) + vf.RATE for a, b in spans)
    assert all(nxt[0] == a + int((vf.WINDOW - vf.OVERLAP) * vf.RATE) for (a, _), nxt in zip(spans, spans[1:]))
    assert all(b - a >= vf.RATE for a, b in spans)                    # no window too short to separate
    assert vf.windows(vf.RATE // 2) == [(0, vf.RATE // 2)]


def test_the_presenter_is_the_voice_of_the_louder_streams() -> None:
    """Two voices as two directions; the presenter is louder in four windows of five, somebody else in one."""
    me, other = np.array([1, 0, 0], dtype=np.float32), np.array([0, 1, 0], dtype=np.float32)
    prints = [(me, other), (other, me), (me, other), (me, None), (other, me)]
    energy = [(9.0, 1.0), (1.0, 8.0), (7.0, 2.0), (6.0, 0.0), (9.0, 2.0)]          # last window: the other person is the loud one
    ref = vf.find_presenter(prints, energy)
    assert float(ref @ me) > 0.95 and float(ref @ other) < 0.3
    assert vf.find_presenter(prints, energy, known=other) is other                # a taught voice always wins
    assert vf.find_presenter([(None, None)], [(0.0, 0.0)]) is None


def test_the_mask_follows_who_is_louder_where() -> None:
    """The presenter at 500 Hz, somebody else at 3 kHz: the mask is near 1 at one and near 0 at the other."""
    target, rest = tone(500, 1.0, vf.RATE), tone(3000, 1.0, vf.RATE)
    m = vf.mask(target, rest)
    assert m.shape[1] == 321 and m[30:60, 20].mean() > 0.95 and m[30:60, 120].mean() < 0.05      # 25 Hz bins: 500 Hz is 20, 3 kHz is 120


def test_carving_keeps_the_presenter_and_turns_the_rest_down() -> None:
    full = tone(500, 1.0, vf.FULL) + tone(3000, 1.0, vf.FULL) + tone(12000, 1.0, vf.FULL, 0.05)
    out = vf.carve(full, vf.mask(tone(500, 1.0, vf.RATE), tone(3000, 1.0, vf.RATE)))
    assert len(out) == len(full)
    spec = np.abs(np.fft.rfft(out[12000:36000]))
    was = np.abs(np.fft.rfft(full[12000:36000]))
    level = lambda s, hz: 20 * np.log10(s[int(hz * 0.5)] + 1e-9)                 # 24000 samples at 48 kHz: 2 Hz bins
    assert abs(level(spec, 500) - level(was, 500)) < 1.0                          # the presenter is untouched
    assert level(spec, 3000) - level(was, 3000) < -25                             # the other voice is far down
    silent = vf.carve(full, np.zeros((200, 321), dtype=np.float32))               # a window with nobody we want
    assert 20 * np.log10(np.abs(silent[12000:36000]).max() / np.abs(full[12000:36000]).max()) < vf.FLOOR_DB + 3


def test_the_spectrum_round_trip_is_exact() -> None:
    x = np.random.default_rng(3).standard_normal(48000).astype(np.float32) * 0.1
    y = vf._istft(vf._stft(x, 1920, 480), 1920, 480, len(x))
    assert np.abs(x - y).max() < 1e-4


def test_the_option_is_checked() -> None:
    assert Options().voice_focus == "auto"
    assert Options.from_dict({"voice_focus": "thorough"}).voice_focus == "thorough"
    assert Options.from_dict({"voice_focus": "nonsense"}).voice_focus == "auto"


def main() -> None:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("voice focus checks passed")


if __name__ == "__main__":
    main()
