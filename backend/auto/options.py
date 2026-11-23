"""What the user can ask Auto Edit for.

`Options.from_dict()` is the only way options enter the pipeline: it ignores
unknown keys, coerces types and clamps every number to a safe range, so the
rest of the code can trust the values and never re-validate.

Defaults describe the target video: a talking-head lesson, 1-2 minutes, where
the voice matters most. So: noise removal on, a picture where the director finds one useful, a few
big highlighted words, gentle zooms, no music, no extra enhancement.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Dict


def _num(value: Any, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(value)))
    except (TypeError, ValueError):
        return default


def _pick(value: Any, allowed: tuple, default: str) -> str:
    return value if value in allowed else default


@dataclass
class Options:
    language: str = "fa"
    language_auto: bool = False          # hear the language in the video first; `language` is kept when it cannot tell
    # sound
    denoise: str = "ai"                  # ai | rnnoise | classic | off
    target_lufs: float = -16.0
    voice_focus: str = "auto"            # off | auto | thorough: take other people's voices out (auto/voice_focus.py)
    # subtitles
    two_pass: bool = True                # second Whisper pass biased with the topic's own words
    ai_correct: bool = True              # language model fixes mis-heard words
    listen_check: bool = True            # the model listens to uncertain lines again
    preset_id: str = ""                  # "" = the studio's current/default subtitle style
    emphasis_density: float = 0.35       # share of captions that get one big word
    # pictures
    images: bool = True
    image_min_gap: float = 10.0          # seconds between pictures (lower bound)
    image_max_gap: float = 25.0          # ... and upper bound; extra pictures are added where something is referenced
    director: bool = True                # the model decides every picture's moment, length and layout, thinking before each (director.py)
    director_think: str = "light"        # off | light | normal | deep: how long the planner and the Persian checker may think (director.PLAN_THINK / CHECK_THINK)
    image_max_hold: float = 6.0          # the longest a picture may stay (director): pictures should leave before they lose relevance
    image_seconds: float = 4.0           # how long each picture stays when the director is off
    image_style: str = "auto"            # auto (the director picks per picture) | cutaway (full screen) | card (top half)
    image_quality: str = "standard"      # draft 512 | standard 768 | high 1024 long side
    image_retries: int = 2               # remakes per picture when the judge says no
    image_flavor: str = "illustration"   # illustration | photo | infographic | watercolor
    # edit
    zooms: bool = True
    framing: bool = True                 # change the framing every few seconds (wide / push-in), timed to cuts and pictures (framing.py)
    framing_style: str = "balanced"      # calm | balanced | dynamic
    fade_out: bool = True                # end the video with a short fade of picture and sound
    chapters: bool = True                # name the parts of the lesson (for the description / a chapter list)
    trim_dead_air: bool = True
    watch: bool = True                   # look at the picture for moments the presenter is not presenting (auto/watch.py); needs a video model
    tighten: bool = True                 # cut dead air and hiccups inside the lesson (manual/tidy.py)
    sfx: bool = True                     # a whoosh as a picture arrives, a pop on a highlighted word, a thud on a "do not" mark (sfx.py)
    kit: bool = True                     # titles, a description, tags and a thumbnail to publish with (kit.py)
    bg_replace: bool = False             # the master switch of BG Replace: off means the room is never replaced, whatever `backdrop` says
    backdrop: str = ""                   # a picture to put behind the presenter instead of the wall: an id from the `backdrops` folder, or "" to keep the room (backdrop.py)
    backdrop_blur: float = 1.6           # how far out of focus the new background is drawn: 0 sharp, 1.6 a little soft (the presenter is what is in focus), 4 very soft
    draft: bool = False                  # a quick first look: see `drafted()`
    image_motion: bool = True            # still pictures drift slowly in or out while they are shown (render.picture_push)
    lettering: bool = True               # words and numbers a picture needs (a date, a price, a sign) are set by code on a blank the image model leaves (lettering.py)
    relight: str = "off"                 # off | auto (measure the video and choose the light) | custom (use `light`)  (relight.py)
    light: Dict[str, Any] = field(default_factory=dict)      # the relight settings for "custom": key strength, direction, colours, shadow fill ...
    fresh: bool = False                  # do every stage again, ignoring results kept from earlier runs of this video (stagecache.py)
    music: bool = False
    music_style: str = "auto"            # auto = the model picks one that suits the topic
    music_volume: float = 0.10           # relative to the voice; ducked under speech
    # picture quality
    quality: str = "standard"            # standard | high (adaptive sharpen/denoise) | max (+ AI upscale)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any] | None) -> "Options":
        raw = raw or {}
        base = cls()
        known = {f.name for f in fields(cls)}
        o = cls(**{k: v for k, v in raw.items() if k in known})
        o.language = str(o.language or "fa")[:8]
        o.denoise = _pick(o.denoise, ("ai", "rnnoise", "classic", "off"), base.denoise)
        o.target_lufs = _num(o.target_lufs, -24, -9, base.target_lufs)
        o.emphasis_density = _num(o.emphasis_density, 0.05, 0.8, base.emphasis_density)
        o.image_min_gap = _num(o.image_min_gap, 4, 60, base.image_min_gap)
        o.image_max_gap = max(o.image_min_gap + 2, _num(o.image_max_gap, 6, 120, base.image_max_gap))
        o.image_seconds = _num(o.image_seconds, 2, 10, base.image_seconds)
        o.image_max_hold = _num(o.image_max_hold, 3, 30, base.image_max_hold)
        o.director_think = _pick(o.director_think, ("off", "light", "normal", "deep"), base.director_think)
        o.image_style = _pick(o.image_style, ("auto", "cutaway", "card"), base.image_style)
        o.image_quality = _pick(o.image_quality, ("draft", "standard", "high"), base.image_quality)
        o.image_retries = int(_num(o.image_retries, 0, 4, base.image_retries))
        o.image_flavor = _pick(o.image_flavor, ("illustration", "photo", "infographic", "watercolor"), base.image_flavor)
        o.music_style = str(o.music_style or "auto")[:40]
        o.music_volume = _num(o.music_volume, 0.02, 0.5, base.music_volume)
        o.voice_focus = _pick(o.voice_focus, ("off", "auto", "thorough"), base.voice_focus)
        o.framing_style = _pick(o.framing_style, ("calm", "balanced", "dynamic"), base.framing_style)
        o.quality = _pick(o.quality, ("standard", "high", "max"), base.quality)
        for name in ("two_pass", "ai_correct", "listen_check", "images", "director", "zooms", "framing", "fade_out", "chapters", "trim_dead_air", "watch", "tighten", "music", "sfx", "kit", "fresh", "lettering", "image_motion", "draft"):
            setattr(o, name, bool(getattr(o, name)))
        o.preset_id = str(o.preset_id or "")[:80]
        o.relight = _pick(o.relight, ("off", "auto", "custom"), base.relight)
        from . import relight as relight_rules

        o.light = relight_rules.clean(o.light) if o.relight == "custom" else {}
        o.backdrop_blur = _num(o.backdrop_blur, 0, 5, base.backdrop_blur)
        o.backdrop = "".join(c for c in str(o.backdrop or "") if c.isalnum() or c in "_-")[:60]      # a name in the backdrops folder, never a path
        # Options saved before the switch existed carry only `backdrop`: a chosen picture then meant "on". When the switch is
        # sent it decides alone, so turning it off really keeps the room even though the last chosen picture is remembered.
        o.bg_replace = bool(o.bg_replace) if "bg_replace" in raw else bool(o.backdrop)
        if not o.bg_replace:
            o.backdrop = ""
        return o

    def drafted(self) -> "Options":
        """These options as a draft runs them (the same object when `draft` is off).

        A draft is for looking at the cuts, the subtitles and where pictures would go before paying for the finish. What
        decides the cuts and the subtitles runs in full, so the real run finds all of it done (stagecache.py). What only
        polishes is left out: the planner does not think before each step, a picture is painted once and not sent back,
        the room, the light and the colour are left as filmed, and no title, description or thumbnail is written."""
        if not self.draft:
            return self
        return replace(self, director_think="off", image_retries=0, bg_replace=False, backdrop="", relight="off", light={}, quality="standard", kit=False, music=False)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
