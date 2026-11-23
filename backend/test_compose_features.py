#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Checks for what the video tracks can do beyond cutting: tracks above the main one, blend modes, masks, keyframes, speed
ramps and blending transitions (compose.py, masks.py). Each one renders a small clip with ffmpeg and looks at real pixels
and sound. No model or graphics card needed.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import compose  # noqa: E402
import masks  # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="compose_features_"))
W, H = 180, 320


def solid(name: str, colour: str, seconds: float = 6.0, sound: bool = True) -> Path:
    path = TMP / name
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={colour}:s={W}x{H}:d={seconds}:r=30"]
    if sound:
        cmd += ["-f", "lavfi", "-i", f"sine=f=440:d={seconds}", "-c:a", "aac"]
    cmd += ["-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)]
    subprocess.run(cmd, check=True)
    return path


def still(name: str, colour: str) -> Path:
    path = TMP / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={colour}:s=100x100", "-frames:v", "1", str(path)], check=True)
    return path


def clip(path: Path, start: float, src_in: float, src_out: float, **extra: Any) -> Dict[str, Any]:
    return {"kind": "video", "path": str(path), "start": start, "src_in": src_in, "src_out": src_out, "speed": 1, "reverse": False, "volume": 1, "muted": False, "fade_in": 0,
            "fade_out": 0, "transform": {}, "filters": {}, "look": "none", **extra}


def picture(path: Path, start: float, seconds: float, **extra: Any) -> Dict[str, Any]:
    return {"kind": "image", "path": str(path), "start": start, "src_in": 0, "src_out": seconds, "transform": {}, **extra}


def render(clips: List[Dict[str, Any]], name: str) -> Path:
    out = TMP / f"{name}.mkv"
    compose.compose_main(clips, out)
    return out


def seconds(path: Path) -> float:
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout)


def frame(path: Path, t: float) -> np.ndarray:
    """The picture at second `t` as an H x W x 3 array of RGB."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1", "-vf", f"scale={W}:{H},format=rgb24", "-f", "rawvideo", "-"], capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3).astype(float)


def centre(img: np.ndarray) -> np.ndarray:
    return img[H // 2 - 4 : H // 2 + 4, W // 2 - 4 : W // 2 + 4].reshape(-1, 3).mean(axis=0)


def corner(img: np.ndarray) -> np.ndarray:
    return img[4:12, 4:12].reshape(-1, 3).mean(axis=0)


def red_box(img: np.ndarray) -> Tuple[float, float, float]:
    """Centre x, centre y (% of the frame) and width (px) of the red area."""
    m = (img[:, :, 0] > 150) & (img[:, :, 1] < 80) & (img[:, :, 2] < 80)
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return -1.0, -1.0, 0.0
    return xs.mean() / W * 100, ys.mean() / H * 100, float(xs.max() - xs.min() + 1)


def level(path: Path, t0: float, t1: float) -> float:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(path), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True).stdout
    return float(np.abs(np.frombuffer(raw, dtype=np.int16)).mean())


def test_ramp_arithmetic_matches_the_editor() -> None:
    c = {"kind": "video", "src_in": 0, "src_out": 10, "speed": 1, "reverse": False, "curve": [{"at": 0, "speed": 1}, {"at": 1, "speed": 3}]}
    parts = compose.chunks_of(c)
    assert len(parts) == 16 and abs(sum(p["hi"] - p["lo"] for p in parts) - 10) < 1e-9
    assert abs(compose.clip_length(c) - sum(p["length"] for p in parts)) < 1e-12
    # the same number the editor's motion.test.ts reads for this ramp
    assert abs(compose.clip_length(c) - 5.4902) < 0.0005, compose.clip_length(c)
    back = compose.chunks_of({**c, "reverse": True})
    assert back[0]["hi"] == 10 and abs(back[-1]["lo"]) < 1e-9
    assert compose.curve_at(c["curve"], 0.5) == 2.0
    keys = [(0.0, 20.0, "linear"), (4.0, 80.0, "linear")]
    assert abs(compose.value_at(keys, 2.0, 0) - 50) < 1e-9 and compose.value_at([], 2.0, 7) == 7
    assert abs(compose.value_at([(0, 0, "in"), (2, 100, "linear")], 1.0, 0) - 25) < 1e-9


def test_speed_ramp_changes_the_length_and_keeps_the_sound() -> None:
    v = solid("ramp.mp4", "blue", 8)
    flat = clip(v, 0, 0, 8, curve=[{"at": 0, "speed": 4}, {"at": 1, "speed": 4}])
    out = render([flat], "ramp_flat")
    assert abs(seconds(out) - 2.0) < 0.2, seconds(out)
    assert level(out, 0.2, 1.8) > 300
    ramp = clip(v, 0, 0, 8, curve=[{"at": 0, "speed": 0.5}, {"at": 0.5, "speed": 0.5}, {"at": 1, "speed": 4}])
    out = render([ramp], "ramp_shape")
    assert abs(seconds(out) - compose.clip_length(ramp)) < 0.3, (seconds(out), compose.clip_length(ramp))
    # a ramp on a backwards clip and next to another clip
    both = render([clip(v, 0, 0, 4, curve=[{"at": 0, "speed": 2}, {"at": 1, "speed": 1}], reverse=True), clip(v, 3, 0, 2)], "ramp_two")
    assert abs(seconds(both) - (compose.clip_length(clip(v, 0, 0, 4, curve=[{"at": 0, "speed": 2}, {"at": 1, "speed": 1}])) + 2)) < 0.3


def test_keyframes_move_scale_and_fade_a_picture() -> None:
    red = still("red.png", "red")
    bg = solid("blue.mp4", "blue", 4)
    move = picture(red, 0, 2, transform={"scale": 0.4}, keyframes={"x": [{"t": 0, "v": 20, "ease": "linear"}, {"t": 2, "v": 80, "ease": "linear"}]})
    out = render([clip(bg, 0, 0, 4), {**move, "track": 1}], "kf_move")
    x0 = red_box(frame(out, 0.1))
    x1 = red_box(frame(out, 1.0))
    x2 = red_box(frame(out, 1.9))
    assert abs(x0[0] - 23) < 6 and abs(x1[0] - 50) < 6 and abs(x2[0] - 77) < 6, (x0, x1, x2)
    assert abs(x1[1] - 50) < 5
    assert red_box(frame(out, 3.0))[0] < 0, "the picture is gone after its last second"
    grow = picture(red, 0, 2, keyframes={"scale": [{"t": 0, "v": 0.3, "ease": "linear"}, {"t": 2, "v": 1.0, "ease": "linear"}]})
    out = render([clip(bg, 0, 0, 4), {**grow, "track": 1}], "kf_scale")
    assert red_box(frame(out, 1.9))[2] > red_box(frame(out, 0.1))[2] * 2.2
    fade = picture(red, 0, 2, keyframes={"opacity": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 2, "v": 1, "ease": "linear"}]})
    out = render([clip(bg, 0, 0, 4), {**fade, "track": 1}], "kf_opacity")
    early, late = centre(frame(out, 0.1)), centre(frame(out, 1.9))
    assert early[2] > 200 and early[0] < 60, early
    assert late[0] > 200 and late[2] < 70, late
    turn = picture(red, 0, 2, transform={"scale": 0.5}, keyframes={"rotation": [{"t": 0, "v": 0, "ease": "linear"}, {"t": 2, "v": 45, "ease": "linear"}]})
    out = render([clip(bg, 0, 0, 4), {**turn, "track": 1}], "kf_rotate")
    assert red_box(frame(out, 1.9))[2] > red_box(frame(out, 0.05))[2] * 1.2, "a square turned 45 degrees is wider"


def test_main_clip_keyframes_without_layers() -> None:
    v = solid("kfmain.mp4", "red", 4)
    c = clip(v, 0, 0, 4, transform={"scale": 0.5}, keyframes={"x": [{"t": 0, "v": 25, "ease": "linear"}, {"t": 4, "v": 75, "ease": "linear"}]})
    out = render([c], "kf_main")
    assert abs(red_box(frame(out, 0.1))[0] - 27) < 8 and abs(red_box(frame(out, 3.8))[0] - 73) < 8


def test_a_second_track_lies_over_the_first_and_makes_sound() -> None:
    bg = solid("bg.mp4", "blue", 5, sound=False)
    red = still("red2.png", "red")
    sound = solid("tone.mp4", "black", 5, sound=True)
    over = {**picture(red, 1.0, 2.0, transform={"scale": 0.5}), "track": 1}
    music = {**clip(sound, 2.0, 0, 2), "track": 2, "transform": {"scale": 0.2, "x": 90, "y": 10}}
    out = render([clip(bg, 0, 0, 5), over, music], "layers")
    assert abs(seconds(out) - 5.0) < 0.2
    assert centre(frame(out, 0.4))[2] > 200, "before the picture: blue"
    assert centre(frame(out, 1.5))[0] > 200, "during it: red"
    assert centre(frame(out, 3.6))[2] > 200, "after it: blue again"
    assert level(out, 2.2, 3.8) > 300 and level(out, 0.2, 1.8) < 5, "a layer's own sound joins the mix only while it plays"
    longer = {**picture(red, 4.0, 3.0, transform={"scale": 0.5}), "track": 1}
    out = render([clip(bg, 0, 0, 2), longer], "layers_longer")
    assert abs(seconds(out) - 7.0) < 0.25, "the video lasts until the last clip on any track ends"
    assert centre(frame(out, 3.0)).max() < 15, "main track gap is black"


def test_blend_modes() -> None:
    bg = solid("bgb.mp4", "blue", 4, sound=False)
    red = still("redb.png", "red")
    base = [clip(bg, 0, 0, 4)]
    cases = {"multiply": lambda p: p.max() < 40, "screen": lambda p: p[0] > 220 and p[2] > 220 and p[1] < 40, "add": lambda p: p[0] > 220 and p[2] > 220, "difference": lambda p: p[0] > 220 and p[2] > 220 and p[1] < 40}
    for mode, ok in cases.items():
        out = render(base + [{**picture(red, 0, 4, transform={"scale": 0.6}), "track": 1, "blend": mode}], f"blend_{mode}")
        mid, edge = centre(frame(out, 2.0)), corner(frame(out, 2.0))
        assert ok(mid), (mode, mid)
        assert edge[2] > 200 and edge[0] < 40, (mode, "the part of the frame the layer does not cover is untouched", edge)
    half = render(base + [{**picture(red, 0, 4, transform={"scale": 0.6, "opacity": 0.5}), "track": 1}], "opacity_half")
    mid = centre(frame(half, 2.0))
    assert 90 < mid[0] < 170 and 90 < mid[2] < 170, mid


def test_masks() -> None:
    v = solid("m.mp4", "red", 3, sound=False)
    circle = clip(v, 0, 0, 3, mask={"shape": "circle", "x": 50, "y": 50, "w": 50, "h": 50, "feather": 0})
    out = render([circle], "mask_circle")
    assert centre(frame(out, 1.0))[0] > 200 and corner(frame(out, 1.0)).max() < 20
    inverted = clip(v, 0, 0, 3, mask={"shape": "circle", "x": 50, "y": 50, "w": 50, "h": 50, "feather": 0, "invert": True})
    out = render([inverted], "mask_inverted")
    assert centre(frame(out, 1.0)).max() < 20 and corner(frame(out, 1.0))[0] > 200
    half = clip(v, 0, 0, 3, mask={"shape": "linear", "x": 50, "y": 50, "rotation": 0, "feather": 0})
    out = render([half], "mask_linear")
    img = frame(out, 1.0)
    assert img[H // 4, W // 2][0] > 200 and img[3 * H // 4, W // 2].max() < 20, "a line mask shows one side only"
    soft = clip(v, 0, 0, 3, mask={"shape": "circle", "x": 50, "y": 50, "w": 60, "h": 60, "feather": 30})
    img = frame(render([soft], "mask_soft"), 1.0)
    row = img[H // 2, :, 0]
    assert 40 < row[W // 2 - int(0.3 * W) + 8] < 230 or 40 < row[W // 2 + int(0.3 * W) - 8] < 230, "a feathered edge is neither fully on nor fully off"
    masked_layer = {**picture(still("redm.png", "red"), 0, 3, mask={"shape": "rect", "x": 50, "y": 50, "w": 50, "h": 100, "feather": 0, "radius": 0}), "track": 1}
    out = render([clip(solid("bm.mp4", "blue", 3, sound=False), 0, 0, 3), masked_layer], "mask_layer")
    left = frame(out, 1.0)[H // 2, 10]
    assert left[2] > 200 and centre(frame(out, 1.0))[0] > 200


def test_mask_pictures() -> None:
    for shape in masks.SHAPES:
        a = masks.alpha({"shape": shape, "x": 50, "y": 50, "w": 60, "h": 60, "feather": 0}, 120, 120)
        assert a.shape == (120, 120) and a.dtype == np.uint8
        assert set(np.unique(a)).issubset(set(range(256)))
        inv = masks.alpha({"shape": shape, "x": 50, "y": 50, "w": 60, "h": 60, "feather": 0, "invert": True}, 120, 120)
        assert np.abs(a.astype(int) + inv.astype(int) - 255).max() <= 1, shape
        assert a.max() == 255 and a.min() == 0, shape
    circle = masks.alpha({"shape": "circle", "w": 50, "h": 50, "feather": 0}, 200, 200)
    assert abs((circle > 127).sum() - np.pi * 50 * 50) / (np.pi * 2500) < 0.03
    png = masks.png({"shape": "heart"}, 64, 64)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert masks.fitted_size(1080, 1920, 180, 320) == (180, 320) and masks.fitted_size(100, 100, 180, 320) == (180, 180)
    soft = masks.alpha({"shape": "circle", "w": 50, "h": 50, "feather": 20}, 200, 200)
    assert ((soft > 5) & (soft < 250)).sum() > ((circle > 5) & (circle < 250)).sum() * 5


def test_blending_transitions_overlap_the_two_clips() -> None:
    red = solid("tr_red.mp4", "red", 6)
    green = solid("tr_green.mp4", "0x00c000", 6)
    junction = [clip(red, 0, 0, 3), clip(green, 3, 0, 3, transition={"type": "dissolve", "duration": 1.0})]
    out = render(junction, "dissolve")
    assert abs(seconds(out) - 6.0) < 0.2, seconds(out)
    before, middle, after = centre(frame(out, 2.2)), centre(frame(out, 3.0)), centre(frame(out, 3.8))
    assert before[0] > 200 and before[1] < 40, before
    assert after[1] > 150 and after[0] < 40, after
    assert 70 < middle[0] < 190 and 60 < middle[1] < 130, ("halfway the two are mixed", middle)
    assert level(out, 2.0, 4.0) > 300, "the sound carries through the dissolve"
    for kind in ("wipe_left", "fade_black", "circle_open", "slide_left", "pixelize"):
        wiped = render([clip(red, 0, 0, 3), clip(green, 3, 0, 3, transition={"type": kind, "duration": 1.0})], f"tr_{kind}")
        assert abs(seconds(wiped) - 6.0) < 0.2, (kind, seconds(wiped))
    whole = render([clip(red, 0, 0, 6), clip(green, 6, 0, 6, transition={"type": "dissolve", "duration": 1.0})], "dissolve_no_handles")
    assert abs(seconds(whole) - 12.0) < 0.25, "a cut with no spare media on either side holds the first and last picture"
    three = render([clip(red, 0, 0, 2), clip(green, 2, 0, 2, transition={"type": "dissolve", "duration": 0.6}), clip(red, 4, 0, 2, transition={"type": "wipe_right", "duration": 0.6})], "chain")
    assert abs(seconds(three) - 6.0) < 0.25
    older = render([clip(red, 0, 0, 2), clip(green, 2, 0, 2, transition={"type": "flash", "duration": 0.4})], "flash")
    assert abs(seconds(older) - 4.0) < 0.2, "the short effects still work"


def test_pieces_joined_on_the_main_track_do_not_click() -> None:
    """Two pieces of one tone cut apart and put back to back meet at different phases; the join must not jump."""
    import numpy as np

    src = solid("tone.mp4", "blue", seconds=4.0)
    out = render([clip(src, 0.0, 0.0, 1.003), clip(src, 1.003, 1.5, 2.2), clip(src, 1.703, 2.9, 3.6)], "seams")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vn", "-ac", "1", "-ar", "44100", "-f", "f32le", "-"], capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.float32)
    assert abs(len(x) / 44100 - 2.4) < 0.1, len(x) / 44100
    assert float(np.max(np.abs(np.diff(x)))) < 0.04, "a click where two pieces were joined"


def main() -> None:
    try:
        test_ramp_arithmetic_matches_the_editor()
        test_mask_pictures()
        test_speed_ramp_changes_the_length_and_keeps_the_sound()
        test_keyframes_move_scale_and_fade_a_picture()
        test_main_clip_keyframes_without_layers()
        test_a_second_track_lies_over_the_first_and_makes_sound()
        test_blend_modes()
        test_masks()
        test_blending_transitions_overlap_the_two_clips()
        test_pieces_joined_on_the_main_track_do_not_click()
        print("compose feature checks passed")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
