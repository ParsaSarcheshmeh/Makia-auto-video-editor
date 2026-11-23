"""Custom effect nodes: build your own look from small, safe building blocks.

An effect is a list of nodes, applied in order:

    [{"type": "bloom", "params": {"amount": 0.6, "radius": 30}},
     {"type": "duotone", "params": {"shadow": "#1b1b3a", "highlight": "#ffb86b"}}]

Why nodes and not free-form ffmpeg text: the list can come from a person
dragging sliders *or* from an AI model, and neither may inject arbitrary
filter strings. Every node here has a fixed set of named parameters with a
range; anything unknown is dropped and every number is clamped, so whatever
comes in, the generated filter graph is one of these known shapes.

Each node compiles to one graph segment `[in]...[out]` so nodes that need two
branches (glow = a blurred copy blended over the original) fit the same shape
as one-line filters.

`segments(nodes, current_label, ...)` returns `(segments, new_label)` for the
editor's filter_complex. `catalog()` describes the nodes for the UI.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Tuple

_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")

# name -> (min, max, default, label)
Param = Tuple[float, float, float, str]


def _clamp(value: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return max(lo, min(hi, v))


def _rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# ─────────────────────────────────────────────────────────────
# Node compilers: (p, i, o, u) -> one graph segment string
#   p = clean params, i = input label, o = output label, u = unique suffix
# ─────────────────────────────────────────────────────────────
def _glow(p: Dict[str, Any], i: str, o: str, u: str, tint: str = "") -> str:
    """Keep the bright parts, blur them, blend back with `screen`: a soft halo."""
    extra = f",{tint}" if tint else ""
    return (
        f"[{i}]split[g{u}a][g{u}b];"
        f"[g{u}b]curves=all='0/0 0.5/0 1/1',gblur=sigma={p['radius']:.1f}{extra}[g{u}c];"
        f"[g{u}a][g{u}c]blend=all_mode=screen:all_opacity={p['amount']:.3f}[{o}]"
    )


def _bloom(p, i, o, u):
    return _glow(p, i, o, u)


def _halation(p, i, o, u):
    return _glow(p, i, o, u, tint="colorchannelmixer=rr=1.0:gg=0.22:bb=0.04")


def _chromatic(p, i, o, u):
    s = int(round(p["amount"]))
    return f"[{i}]rgbashift=rh={s}:bh={-s}[{o}]"


def _duotone(p, i, o, u):
    (rs, gs, bs), (rh, gh, bh) = _rgb(p["shadow"]), _rgb(p["highlight"])
    gray = "colorchannelmixer=.299:.587:.114:0:.299:.587:.114:0:.299:.587:.114"
    lut = f"lutrgb=r='{rs}+({rh}-{rs})*val/255':g='{gs}+({gh}-{gs})*val/255':b='{bs}+({bh}-{bs})*val/255'"
    if p["amount"] >= 0.995:
        return f"[{i}]{gray},{lut}[{o}]"
    return (f"[{i}]split[d{u}a][d{u}b];[d{u}b]{gray},{lut}[d{u}c];"
            f"[d{u}a][d{u}c]blend=all_mode=normal:all_opacity={p['amount']:.3f}[{o}]")


def _split_tone(p, i, o, u):
    def shift(hex_color: str) -> List[float]:
        r, g, b = _rgb(hex_color)
        return [max(-1.0, min(1.0, (c / 255 - 0.5) * 2 * p["amount"] * 0.6)) for c in (r, g, b)]
    srs, sgs, sbs = shift(p["shadow"])
    srh, sgh, sbh = shift(p["highlight"])
    return (f"[{i}]colorbalance=rs={srs:.3f}:gs={sgs:.3f}:bs={sbs:.3f}:rh={srh:.3f}:gh={sgh:.3f}:bh={sbh:.3f}[{o}]")


def _letterbox(p, i, o, u):
    bar = f"max(0\\,(ih-iw/{p['ratio']:.3f})/2)"
    return (f"[{i}]drawbox=x=0:y=0:w=iw:h={bar}:color=black:t=fill,"
            f"drawbox=x=0:y=ih-{bar}:w=iw:h={bar}:color=black:t=fill[{o}]")


def _color_pop(p, i, o, u):
    r, g, b = _rgb(p["color"])
    return f"[{i}]colorhold=color=0x{r:02x}{g:02x}{b:02x}:similarity={p['tolerance']:.3f}:blend={p['softness']:.3f}[{o}]"


def _scanlines(p, i, o, u):
    return f"[{i}]drawgrid=w=iw:h={int(p['spacing'])}:t=1:c=black@{0.55 * p['strength']:.3f}[{o}]"


def _lens(p, i, o, u):
    k = -0.35 * p["strength"]
    return f"[{i}]lenscorrection=k1={k:.3f}:k2={k * 0.3:.3f}[{o}]"


def _echo(p, i, o, u):
    n = int(p["frames"])
    weights = " ".join(f"{p['decay'] ** k:.3f}" for k in range(n))
    return f"[{i}]tmix=frames={n}:weights='{weights}'[{o}]"


def _tone_curve(p, i, o, u):
    c, lift = p["contrast"], p["lift"]
    pts = [(0.0, 0.16 * lift), (0.25, 0.25 - 0.1 * c), (0.75, 0.75 + 0.1 * c), (1.0, 1.0 - 0.06 * lift)]
    curve = " ".join(f"{x:.3f}/{max(0.0, min(1.0, y)):.3f}" for x, y in pts)
    return f"[{i}]curves=all='{curve}'[{o}]"


def _clarity(p, i, o, u):
    return f"[{i}]unsharp=13:13:{1.6 * p['amount']:.2f}:13:13:0[{o}]"


NODES: Dict[str, Dict[str, Any]] = {
    "bloom": {"name": "Bloom", "group": "Light", "hint": "Soft glow around bright areas",
              "params": {"amount": (0.0, 1.0, 0.5, "Glow"), "radius": (4, 60, 24, "Spread")}, "build": _bloom},
    "halation": {"name": "Halation", "group": "Light", "hint": "Warm red film glow",
                 "params": {"amount": (0.0, 1.0, 0.5, "Glow"), "radius": (4, 60, 22, "Spread")}, "build": _halation},
    "chromatic": {"name": "Chromatic aberration", "group": "Lens", "hint": "Red/blue fringes like a cheap lens",
                  "params": {"amount": (0, 12, 3, "Shift (px)")}, "build": _chromatic},
    "lens": {"name": "Lens bulge / pinch", "group": "Lens", "hint": "Fisheye bulge (+) or pinch (-)",
             "params": {"strength": (-1.0, 1.0, 0.4, "Strength")}, "build": _lens},
    "duotone": {"name": "Duotone", "group": "Colour", "hint": "Two colours: one for shadows, one for light",
                "params": {"shadow": ("color", "#1b1b3a"), "highlight": ("color", "#ffb86b"), "amount": (0.0, 1.0, 1.0, "Mix")}, "build": _duotone},
    "split_tone": {"name": "Split tone", "group": "Colour", "hint": "Tint shadows and highlights separately",
                   "params": {"shadow": ("color", "#2a4d8f"), "highlight": ("color", "#f2a65a"), "amount": (0.0, 1.0, 0.6, "Strength")}, "build": _split_tone},
    "color_pop": {"name": "Colour pop", "group": "Colour", "hint": "Keep one colour, everything else black and white",
                  "params": {"color": ("color", "#e63946"), "tolerance": (0.05, 0.5, 0.2, "Range"), "softness": (0.0, 0.5, 0.1, "Softness")}, "build": _color_pop},
    "tone_curve": {"name": "Tone curve", "group": "Colour", "hint": "Contrast S-curve and faded blacks",
                   "params": {"contrast": (-1.0, 1.0, 0.4, "Contrast"), "lift": (0.0, 1.0, 0.2, "Matte fade")}, "build": _tone_curve},
    "clarity": {"name": "Clarity", "group": "Detail", "hint": "Local contrast, makes texture pop",
                "params": {"amount": (0.0, 1.0, 0.5, "Amount")}, "build": _clarity},
    "letterbox": {"name": "Cinema bars", "group": "Frame", "hint": "Black bars for a widescreen film look",
                  "params": {"ratio": (1.78, 3.0, 2.39, "Aspect ratio")}, "build": _letterbox},
    "scanlines": {"name": "Scanlines", "group": "Retro", "hint": "CRT / old TV lines",
                  "params": {"strength": (0.0, 1.0, 0.6, "Strength"), "spacing": (2, 8, 3, "Line spacing")}, "build": _scanlines},
    "echo": {"name": "Motion echo", "group": "Motion", "hint": "Ghost trails behind moving things",
             "params": {"frames": (2, 8, 4, "Trail length"), "decay": (0.3, 0.9, 0.6, "Fade")}, "build": _echo},
}


def clean(nodes: Any, limit: int = 8) -> List[Dict[str, Any]]:
    """Validate a node list: unknown types dropped, every value clamped/checked."""
    out: List[Dict[str, Any]] = []
    for node in (nodes or [])[:limit] if isinstance(nodes, list) else []:
        spec = NODES.get(str(node.get("type", ""))) if isinstance(node, dict) else None
        if not spec:
            continue
        given = node.get("params") if isinstance(node.get("params"), dict) else {}
        params: Dict[str, Any] = {}
        for name, rule in spec["params"].items():
            if rule[0] == "color":
                value = str(given.get(name, rule[1]))
                params[name] = value if _HEX.match(value) else rule[1]
            else:
                lo, hi, default, _ = rule
                params[name] = _clamp(given.get(name, default), lo, hi, default)
        out.append({"type": node["type"], "params": params})
    return out


def segments(nodes: Any, current: str, width: int = 0, height: int = 0) -> Tuple[List[str], str]:
    """Compile nodes into filter_complex segments. Returns (segments, last label)."""
    segs: List[str] = []
    for k, node in enumerate(clean(nodes)):
        out = f"cfx{k}"
        segs.append(NODES[node["type"]]["build"](node["params"], current, out, str(k)))
        current = out
    return segs, current


def catalog() -> List[Dict[str, Any]]:
    """Nodes for the UI, with parameter ranges."""
    items = []
    for node_id, spec in NODES.items():
        params = []
        for name, rule in spec["params"].items():
            if rule[0] == "color":
                params.append({"id": name, "type": "color", "default": rule[1]})
            else:
                params.append({"id": name, "type": "number", "min": rule[0], "max": rule[1], "default": rule[2], "label": rule[3]})
        items.append({"id": node_id, "name": spec["name"], "group": spec["group"], "hint": spec["hint"], "params": params})
    return items
