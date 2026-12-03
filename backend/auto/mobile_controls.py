"""Versioned allowlist for Mobile's remote desktop Auto Edit form.

The desktop's permissive Options.from_dict() is not the network trust boundary.
Only fields advertised below are accepted; defaults and effective edits still
belong to the desktop pipeline. This module starts no worker or model.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
import re
from typing import Any

from .lang import NAMES
from .options import Options

MAX_OPTIONS_BYTES = 8 * 1024
_DEFAULTS = Options().to_dict()
# Matches the vetted desktop UI language selector, not arbitrary locale or prompt text.
_LANGUAGE_CODES = "fa en ar tr ru fr de es it pt zh ja ko hi ur id vi th nl pl uk".split()
# Matches the pipeline's ai.music.MOODS, asserted by the parity test.
_MUSIC_CHOICES = (
    ("auto", "Automatically choose"),
    ("chill_lofi", "Chill lo-fi"), ("calm_ambient", "Calm ambient"),
    ("catchy_pop", "Catchy pop"), ("happy_acoustic", "Happy acoustic"),
    ("cinematic_epic", "Cinematic epic"), ("sad_piano", "Sad piano"),
    ("corporate", "Upbeat corporate"), ("edm", "Energetic EDM"), ("trap", "Dark trap beat"),
    ("jazz_cafe", "Jazz cafe"), ("synthwave", "Synthwave"), ("suspense", "Tense suspense"),
    ("travel_vlog", "Travel vlog"), ("workout", "Workout energy"), ("romantic", "Romantic"),
    ("playful", "Playful & cute"), ("boom_bap", "Boom-bap hip hop"),
    ("nature_meditation", "Meditation"), ("persian_folk", "Persian folk (experimental)"),
)
_HEX = re.compile(r"#[0-9a-fA-F]{6}", re.ASCII)
_LIGHT = {"key": "relight", "value": "custom"}
_UNAVAILABLE = (
    {"key": "preset_id", "label": "Subtitle style preset",
     "reason": "Custom preset IDs belong to the owner's Studio library. Mobile uses the Studio default."},
    {"key": "bg_replace", "label": "Replace background",
     "reason": "Mobile does not have a reviewed, owner-allowlisted backdrop catalog."},
    {"key": "backdrop", "label": "Backdrop image",
     "reason": "Owner-private backdrop IDs are not exposed or accepted on Mobile."},
    {"key": "backdrop_blur", "label": "Backdrop blur",
     "reason": "Available only with an allowlisted replacement backdrop."},
)


def _control(key: str, label: str, group: str, kind: str, default: Any = None, **extra: Any) -> dict[str, Any]:
    return {"key": key, "label": label, "group": group, "kind": kind,
            "default": _DEFAULTS[key] if default is None else default, **extra}


def _boolean(key: str, label: str, group: str, **extra: Any) -> dict[str, Any]:
    return _control(key, label, group, "boolean", **extra)


def _number(key: str, label: str, group: str, lo: float, hi: float, step: float,
            *, integer: bool = False, default: Any = None, **extra: Any) -> dict[str, Any]:
    return _control(key, label, group, "integer" if integer else "number", default=default,
                    min=lo, max=hi, step=step, **extra)


def _choices(key: str, label: str, group: str, values: Any, **extra: Any) -> dict[str, Any]:
    choices = [{"value": value, "label": title} for value, title in values]
    return _control(key, label, group, "enum", choices=choices, **extra)


_CONTROLS = (
    _choices("language", "Spoken language", "Language", ((code, NAMES[code]) for code in _LANGUAGE_CODES)),
    _boolean("language_auto", "Detect spoken language", "Language"),
    _choices("denoise", "Noise reduction", "Sound",
             (("ai", "AI"), ("rnnoise", "RNNoise"), ("classic", "Classic"), ("off", "Off"))),
    _number("target_lufs", "Target loudness (LUFS)", "Sound", -24, -9, 0.5),
    _choices("voice_focus", "Isolate the narrator", "Sound",
             (("off", "Off"), ("auto", "Automatic"), ("thorough", "Thorough"))),
    _boolean("two_pass", "Two-pass transcription", "Subtitles"),
    _boolean("ai_correct", "Correct misheard words", "Subtitles"),
    _boolean("listen_check", "Recheck uncertain lines", "Subtitles"),
    _number("emphasis_density", "Highlighted caption share", "Subtitles", 0.05, 0.8, 0.01),
    _boolean("images", "Insert illustrations or pictures", "Pictures"),
    _number("image_min_gap", "Minimum picture gap (seconds)", "Pictures", 4, 60, 1),
    _number("image_max_gap", "Maximum picture gap (seconds)", "Pictures", 6, 120, 1,
            help="The pipeline raises this to at least two seconds above the minimum picture gap."),
    _boolean("director", "Use the picture director", "Pictures"),
    _choices("director_think", "Director thinking time", "Pictures",
             (("off", "Off"), ("light", "Light"), ("normal", "Normal"), ("deep", "Deep"))),
    _number("image_max_hold", "Maximum directed picture hold (seconds)", "Pictures", 3, 30, 0.5),
    _number("image_seconds", "Picture hold without director (seconds)", "Pictures", 2, 10, 0.5),
    _choices("image_style", "Picture layout", "Pictures",
             (("auto", "Automatic"), ("cutaway", "Full-screen cutaway"), ("card", "Top-half card"))),
    _choices("image_quality", "Picture quality", "Pictures",
             (("draft", "Draft (512 px)"), ("standard", "Standard (768 px)"), ("high", "High (1024 px)"))),
    _number("image_retries", "Picture remake limit", "Pictures", 0, 4, 1, integer=True),
    _choices("image_flavor", "Picture style", "Pictures",
             (("illustration", "Illustration"), ("photo", "Photo"), ("infographic", "Infographic"),
              ("watercolor", "Watercolor"))),
    _boolean("image_motion", "Slow picture motion", "Pictures"),
    _boolean("lettering", "Typeset words on pictures", "Pictures"),
    _boolean("zooms", "Add emphasis zooms", "Editing"),
    _boolean("framing", "Reframe the presenter", "Editing"),
    _choices("framing_style", "Framing style", "Editing",
             (("calm", "Calm"), ("balanced", "Balanced"), ("dynamic", "Dynamic"))),
    _boolean("fade_out", "Fade out picture and sound", "Editing"),
    _boolean("chapters", "Write chapter titles", "Editing"),
    _boolean("trim_dead_air", "Trim dead air", "Editing"),
    _boolean("watch", "Watch for unusable footage", "Editing"),
    _boolean("tighten", "Cut dead air and mistakes inside", "Editing"),
    _boolean("sfx", "Add sound effects", "Editing"),
    _boolean("kit", "Create publishing kit", "Editing"),
    _choices("relight", "Presenter lighting", "Lighting",
             (("off", "Off"), ("auto", "Automatic"), ("custom", "Custom"))),
    # Only these explicitly bounded leaves are public; an arbitrary `light` object is not.
    _number("light.exposure", "Exposure (stops)", "Lighting", -1, 1, 0.05, default=0.0, requires=_LIGHT),
    _number("light.warmth", "Warmth", "Lighting", -1, 1, 0.05, default=0.0, requires=_LIGHT),
    _number("light.shadows", "Shadow fill", "Lighting", 0, 1, 0.05, default=0.0, requires=_LIGHT),
    _number("light.key", "Key light strength", "Lighting", 0, 1.5, 0.05, default=0.0, requires=_LIGHT),
    _number("light.azimuth", "Key light direction (degrees)", "Lighting", -180, 180, 1,
            default=0.0, requires=_LIGHT),
    _number("light.height", "Key light height (degrees)", "Lighting", -60, 85, 1,
            default=25.0, requires=_LIGHT),
    _number("light.rim", "Rim light strength", "Lighting", 0, 1.5, 0.05, default=0.0, requires=_LIGHT),
    _number("light.background", "Background exposure", "Lighting", -1, 1, 0.05,
            default=0.0, requires=_LIGHT),
    _control("light.key_colour", "Key light color", "Lighting", "color", default="#FFFFFF", requires=_LIGHT),
    _control("light.rim_colour", "Rim light color", "Lighting", "color", default="#FFFFFF", requires=_LIGHT),
    _boolean("music", "Generate background music", "Music"),
    _choices("music_style", "Music style", "Music", _MUSIC_CHOICES),
    _number("music_volume", "Music volume relative to voice", "Music", 0.02, 0.5, 0.01),
    _choices("quality", "Final video quality", "Output",
             (("standard", "Standard"), ("high", "Sharpen and denoise"), ("max", "AI upscale"))),
    _boolean("draft", "Run a quick draft", "Output"),
    _boolean("fresh", "Ignore previous computed results", "Output"),
)
_BY_KEY = {item["key"]: item for item in _CONTROLS}
_ENUM_VALUES = {key: frozenset(choice["value"] for choice in item["choices"])
                for key, item in _BY_KEY.items() if item["kind"] == "enum"}


def schema() -> dict[str, Any]:
    """Public form metadata with no mutable references or owner-private data."""
    return {"schema": 1, "controls": deepcopy(list(_CONTROLS)), "unavailable": deepcopy(list(_UNAVAILABLE))}


def validate_options(raw: Any) -> dict[str, Any]:
    """Strictly validate primitive wire fields, then translate to desktop Options kwargs.

    Missing values stay missing so the desktop remains in control of defaults.
    Inactive relight leaves are validated, but discarded just like desktop.
    """
    if type(raw) is not dict or len(raw) > len(_BY_KEY):
        raise ValueError("Auto Edit options must be an object of supported controls.")
    options: dict[str, Any] = {}
    light: dict[str, Any] = {}
    for key, value in raw.items():
        spec = _BY_KEY.get(key) if type(key) is str else None
        if spec is None:
            raise ValueError("Unsupported Auto Edit control.")
        kind = spec["kind"]
        if kind == "boolean":
            valid = type(value) is bool
        elif kind == "enum":
            valid = type(value) is str and value in _ENUM_VALUES[key]
        elif kind in {"integer", "number"}:
            valid = (type(value) is int or (kind == "number" and type(value) is float and math.isfinite(value)))
            valid = valid and spec["min"] <= value <= spec["max"]
        elif kind == "color":
            valid = type(value) is str and _HEX.fullmatch(value) is not None
        else:
            raise RuntimeError("Invalid Auto Edit control declaration.")
        if not valid:
            # Key is trusted registry data. Never reflect supplied values or unknown keys.
            raise ValueError(f"Invalid value for Auto Edit control '{key}'.")
        if key.startswith("light."):
            light[key[6:]] = value.upper() if kind == "color" else value
        else:
            options[key] = value
    if light and options.get("relight") == "custom":
        options["light"] = light
    return options


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Repeated Auto Edit control.")
        result[name] = value
    return result


def _reject_constant(_: str) -> Any:
    raise ValueError("Auto Edit options require finite numbers.")


def parse_options(body: bytes) -> dict[str, Any]:
    """Parse raw, bounded UTF-8 network input before any duplicate keys can disappear."""
    if type(body) is not bytes or len(body) > MAX_OPTIONS_BYTES:
        raise ValueError("Auto Edit options must fit in 8 KiB.")
    try:
        raw = json.loads(body.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject_constant)
    except (ValueError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid Auto Edit JSON.") from exc
    return validate_options(raw)
