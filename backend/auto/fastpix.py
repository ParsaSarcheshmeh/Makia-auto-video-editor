"""The per-pixel arithmetic of BG Replace and Relight, compiled.

Changing the room and the light touches every pixel of every frame. Written with numpy, each step (multiply, find the
brightness, divide, clip ...) walks the whole frame and writes a new frame-sized array of floats: about twenty such walks a
frame, and what limits them is not the processor's speed but how fast memory can be read and written, the very thing the
person model running beside them needs. Here each job is one walk over the frame: read a pixel, do all the arithmetic on it,
write the result. The numbers are the same as the numpy versions give (float32 throughout; a pixel may differ by one grey
level where a rounding falls the other way), and those versions stay in backdrop.py and relight.py as the description of what
is computed and as what the tests compare against.

    mix(frame, keep, plate, background, gain)     the frame over a new background (backdrop.compose)
    light(frame, gain, add)                       the frame with a light's gain and added light on it (relight.apply)

The functions are compiled the first time they are called (a second or two, once: the result is kept on disk beside this
file) and release Python's lock while they run, so several frames are worked on at once. `READY` is False when numba is not
installed; the callers then use their numpy versions.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import float32 as f32, njit

    READY = True
except Exception:  # noqa: BLE001 - any trouble importing the compiler means: do it the numpy way
    READY = False

if READY:
    @njit(nogil=True, cache=True)
    def mix(frame, keep, plate, background, gain):  # type: ignore[no-untyped-def]
        """`frame` (uint8 H x W x 3) over `background` (same) by `keep` (float32 H x W, 0..1). Where a pixel is partly the
        thing and partly the old wall, the wall's share (`plate`, float32 H x W x 3, times `gain`: how this frame was exposed)
        is taken out before the new background is mixed in. Returns a new uint8 frame."""
        h, w = keep.shape
        out = np.empty_like(frame)
        one, zero, top = f32(1.0), f32(0.0), f32(255.0)
        for y in range(h):
            for x in range(w):
                a = keep[y, x]
                if a >= f32(0.995):
                    for c in range(3):
                        out[y, x, c] = frame[y, x, c]
                elif a <= f32(0.005):
                    for c in range(3):
                        out[y, x, c] = background[y, x, c]
                else:
                    rest = one - a
                    for c in range(3):
                        thing = (f32(frame[y, x, c]) - rest * gain * plate[y, x, c]) / max(a, f32(0.05))
                        thing = min(max(thing, zero), top)
                        out[y, x, c] = np.uint8(min(max(a * thing + rest * f32(background[y, x, c]), zero), top))
        return out

    @njit(nogil=True, cache=True)
    def light(frame, gain, add, added):  # type: ignore[no-untyped-def]
        """`frame * gain (+ add * 255)` with the two finishing rules of relight.apply: colour grows only half as far (in
        stops) as brightness where the light brightens, and above 200 the way to white is taken ever more slowly. `gain` and
        `add` are float32 H x W x 3 at the frame's size; `added` False skips `add`. Returns a new uint8 frame."""
        h, w = frame.shape[:2]
        out = np.empty_like(frame)
        wb, wg, wr = f32(0.114), f32(0.587), f32(0.299)
        one, zero, top, knee, span = f32(1.0), f32(0.0), f32(255.0), f32(200.0), f32(55.0)
        for y in range(h):
            for x in range(w):
                b, g, r = f32(frame[y, x, 0]), f32(frame[y, x, 1]), f32(frame[y, x, 2])
                ob, og, orr = b * gain[y, x, 0], g * gain[y, x, 1], r * gain[y, x, 2]
                before = b * wb + g * wg + r * wr
                after = ob * wb + og * wg + orr * wr
                lift = max(after / max(before, one), one)
                k = one / np.sqrt(lift)
                for c in range(3):
                    v = ob if c == 0 else og if c == 1 else orr
                    v = after + (v - after) * k
                    if added:
                        v += add[y, x, c] * top
                    if v > knee:
                        v = knee + span * (one - np.exp(-(v - knee) / span))
                    out[y, x, c] = np.uint8(min(max(v, zero), top))
        return out
