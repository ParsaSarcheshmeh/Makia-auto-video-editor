# -*- coding: utf-8 -*-
"""
acoustics.py — what the sound of a recording looks like, frame by frame.

The tidy tools (tidy.py) need to know more than the transcript says: Whisper puts a word's start earlier than the sound really
begins, drops "umm" and "emm" completely or hides them inside a word that is far too long, and has no idea where a pause
really is. This module reads the sound itself. The audio is cut into 10 ms steps (each looked at through a 40 ms window) and
for each step it measures:

  db        how loud it is (dB of the average power)
  voicing   how clearly it is a voice with a pitch (0..1), from the autocorrelation of the window
  f0        the pitch in Hz (0 where there is none)
  mel       the shape of the sound (24 mel bands, log scale), which says which vowel or consonant it is
  flux      how fast that shape is changing. Speech changes all the time, a held "mmm" hardly at all.

`steady_runs` then finds the stretches that are loud, voiced, held at one pitch and one shape: the signature of "umm", "emm",
"eee" and a drawn-out "و". Whether such a stretch is a filler or the long vowel of a real word is decided by the caller from the
words (see tidy.fillers_in).

Everything is numpy on plain arrays, so it is tested on synthetic sound in backend/test_tidy.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

RATE = 16000
HOP = 160          # 10 ms
WIN = 640          # 40 ms
NFFT = 2048
STEP = HOP / RATE
CENTRE = WIN / RATE / 2   # a step's measurement is centred 20 ms after its first sample
F0_LO, F0_HI = 70.0, 400.0
BANDS = 24


@dataclass
class Frames:
    """Measurements for every 10 ms step of a recording (all arrays have one entry per step)."""
    db: np.ndarray
    voicing: np.ndarray
    f0: np.ndarray
    flux: np.ndarray
    mel: np.ndarray

    @property
    def n(self) -> int:
        return len(self.db)

    def at(self, seconds: float) -> int:
        return int(max(0, min(self.n - 1, round((seconds - CENTRE) / STEP))))


def _mel_filters() -> np.ndarray:
    """A bank of BANDS triangular filters between 80 Hz and 6 kHz, laid out on the mel scale, for the NFFT//2+1 spectrum bins."""
    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    edges = mel_to_hz(np.linspace(hz_to_mel(np.array(80.0)), hz_to_mel(np.array(6000.0)), BANDS + 2))
    bins = np.fft.rfftfreq(NFFT, 1.0 / RATE)
    bank = np.zeros((BANDS, len(bins)), dtype=np.float32)
    for b in range(BANDS):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        up = (bins - lo) / max(1e-6, mid - lo)
        down = (hi - bins) / max(1e-6, hi - mid)
        bank[b] = np.clip(np.minimum(up, down), 0.0, 1.0)
    return bank


_BANK = _mel_filters()
_WINDOW = np.hanning(WIN).astype(np.float32)
_LAG_LO = int(RATE / F0_HI)
_LAG_HI = int(RATE / F0_LO)


def analyse(audio: np.ndarray) -> Frames:
    """Measure a mono 16 kHz recording. About 100 steps per second; long files are done in blocks so memory stays small."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < WIN:
        z = np.zeros(0, dtype=np.float32)
        return Frames(z, z, z, z, np.zeros((0, BANDS), dtype=np.float32))
    n = 1 + (len(audio) - WIN) // HOP
    db = np.empty(n, dtype=np.float32)
    voicing = np.zeros(n, dtype=np.float32)
    f0 = np.zeros(n, dtype=np.float32)
    mel = np.empty((n, BANDS), dtype=np.float32)
    block = 2048
    for s in range(0, n, block):
        e = min(n, s + block)
        idx = (np.arange(s, e)[:, None] * HOP) + np.arange(WIN)[None, :]
        frames = audio[idx]
        db[s:e] = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
        centred = (frames - frames.mean(axis=1, keepdims=True)) * _WINDOW
        spec = np.fft.rfft(centred, NFFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel[s:e] = np.log10(power @ _BANK.T + 1e-6)
        ac = np.fft.irfft(power, NFFT, axis=1)[:, : _LAG_HI + 2]
        ac = ac / (ac[:, :1] + 1e-9)
        window = ac[:, _LAG_LO:_LAG_HI + 1]
        lag = np.argmax(window, axis=1)
        peak = window[np.arange(len(window)), lag]
        voicing[s:e] = np.clip(peak, 0.0, 1.0)
        k = lag + _LAG_LO
        # Parabolic interpolation gives the pitch to a fraction of a lag instead of whole steps.
        a = ac[np.arange(len(ac)), np.clip(k - 1, 0, ac.shape[1] - 1)]
        c = ac[np.arange(len(ac)), np.clip(k + 1, 0, ac.shape[1] - 1)]
        b = peak
        denom = a - 2 * b + c
        shift = 0.5 * (a - c) / np.where(np.abs(denom) > 1e-9, denom, 1.0)
        shift = np.where(np.abs(denom) > 1e-9, shift, 0.0)
        f0[s:e] = RATE / (k + np.clip(shift, -1, 1))
    f0[voicing < 0.3] = 0.0
    # Flux: distance of each step's shape from the one 30 ms before it (a steady sound hardly moves in 30 ms).
    flux = np.zeros(n, dtype=np.float32)
    if n > 3:
        flux[3:] = np.sqrt(np.mean((mel[3:] - mel[:-3]) ** 2, axis=1))
        flux[:3] = flux[3]
    return Frames(db=db, voicing=voicing, f0=f0, flux=flux, mel=mel)


def speech_level(fr: Frames) -> float:
    """How loud the speaker talks, in dB: the 85th percentile of the steps that clearly are a voice."""
    voiced = fr.db[fr.voicing > 0.6]
    if len(voiced) < 20:
        return float(np.percentile(fr.db, 90)) if fr.n else -60.0
    return float(np.percentile(voiced, 85))


def speech_flux(fr: Frames) -> float:
    """How fast ordinary speech changes shape: the median flux of the loud voiced steps (a held sound is far below it)."""
    level = speech_level(fr)
    pick = (fr.voicing > 0.6) & (fr.db > level - 12)
    return float(np.median(fr.flux[pick])) if pick.sum() > 20 else float(np.median(fr.flux)) if fr.n else 1.0


def steady_runs(fr: Frames, min_len: float = 0.2, max_jump: float = 1.3, loudness: float = 18.0, calm: float = 0.55) -> List[Tuple[float, float]]:
    """Stretches (seconds) that are loud, voiced, held on one pitch and one shape: "umm", "emm", "eee", a drawn-out vowel.

    A step counts when it is voiced (voicing 0.55+), within `loudness` dB of the speaker's level and its shape is changing at
    less than `calm` times the speed of ordinary speech. Steps join into a run while the pitch moves less than `max_jump`
    semitones from one step to the next; a gap of up to 30 ms is bridged. Runs shorter than `min_len` seconds are dropped.
    """
    if fr.n == 0:
        return []
    level = speech_level(fr)
    # Ordinary speech changes shape at about 0.5 per 30 ms; the bounds keep the test sane when a recording is mostly one held sound.
    calm_flux = float(np.clip(speech_flux(fr) * calm, 0.12, 0.4))
    ok = (fr.voicing >= 0.55) & (fr.db >= level - loudness) & (fr.flux <= calm_flux) & (fr.f0 > 0)
    st = np.zeros(fr.n, dtype=np.float32)
    st[ok] = 12.0 * np.log2(fr.f0[ok] / 100.0)
    runs: List[Tuple[int, int]] = []
    start = None
    last = -10
    for i in range(fr.n):
        if not ok[i]:
            continue
        if start is None:
            start, last = i, i
            continue
        near = i - last <= 4 and abs(st[i] - st[last]) <= max_jump * max(1, i - last)
        if near:
            last = i
        else:
            runs.append((start, last))
            start, last = i, i
    if start is not None:
        runs.append((start, last))
    out = []
    for a, b in runs:
        length = (b - a + 1) * STEP
        if length >= min_len and _held(st[a:b + 1][ok[a:b + 1]]):
            out.append((round(a * STEP + CENTRE - STEP / 2, 3), round(b * STEP + CENTRE + STEP / 2, 3)))
    return out


def _held(semitones: np.ndarray) -> bool:
    """Whether a pitch track stays near one note: after removing a slow drift its wobble is under a semitone and a half."""
    if len(semitones) < 8:
        return False
    x = np.arange(len(semitones), dtype=np.float32)
    slope, offset = np.polyfit(x, semitones, 1)
    residual = semitones - (slope * x + offset)
    return bool(np.std(residual) <= 0.75 and (semitones.max() - semitones.min()) <= 5.0)


def active_mask(fr: Frames, margin: float = 12.0) -> np.ndarray:
    """True for the steps with sound that is not just the room: louder than the noise floor by `margin` dB, or clearly voiced."""
    if fr.n == 0:
        return np.zeros(0, dtype=bool)
    floor = float(np.percentile(fr.db, 8))
    level = speech_level(fr)
    thr = min(max(floor + margin, level - 26.0), level - 14.0)
    return (fr.db >= thr) | ((fr.voicing > 0.65) & (fr.db >= thr - 6.0))


def valley(fr: Frames, seconds: float, radius: float, lo: float, hi: float) -> float:
    """The quietest moment within `radius` seconds of `seconds`, kept inside [lo, hi]. A cut made there lands in the stillest spot,
    where nothing is half-said and nothing clicks."""
    a = fr.at(max(lo, seconds - radius))
    b = fr.at(min(hi, seconds + radius))
    if b <= a or fr.n == 0:
        return seconds
    k = a + int(np.argmin(fr.db[a:b + 1]))
    return round(max(lo, min(hi, k * STEP + CENTRE)), 3)
