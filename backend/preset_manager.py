#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
preset_manager.py — Management for 180+ subtitle visual & animation presets.
Organized by category: Viral Shorts, Gaming, Clean, Neon, Cinematic, Minimal, Colorful.
Supports importing, exporting, and saving custom user presets.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

PRESETS_DIR = Path(__file__).resolve().parent.parent / "presets"
DEFAULT_PRESETS_FILE = PRESETS_DIR / "default_presets.json"
USER_PRESETS_FILE = PRESETS_DIR / "user_presets.json"


@dataclass
class SubtitlePreset:
    id: str
    name: str
    category: str = "custom"              # "viral" | "clean" | "neon" | "gaming" | "cinematic" | "minimal" | "colorful" | "custom"
    description: str = ""
    font_family: str = "Vazirmatn"        # "Vazirmatn" | "Lalezar" | "Anton" | "Bebas Neue" | "Montserrat" | "Inter" | "Poppins"
    font_weight: str = "Bold"             # "Regular" | "Medium" | "SemiBold" | "Bold" | "Black"
    font_size: float = 58.0
    important_font_family: str = "Lalezar"
    important_font_weight: str = "Black"
    important_font_size: float = 62.0
    text_transform: str = "none"          # "none" | "uppercase" | "capitalize"
    primary_color: str = "#FFFFFF"
    active_color: str = "#FFE600"
    important_color: str = "#FF3355"
    outline_width: float = 4.0
    outline_color: str = "#000000"
    shadow_size: float = 4.0
    shadow_color: str = "#000000"
    glow_color: Optional[str] = None
    # Shifting Box / Pill Highlighter
    box_enabled: bool = True
    box_color: str = "#FFE600"
    box_active_text_color: str = "#000000"
    box_important_color: str = "#FF3355"
    box_opacity: float = 1.0
    box_corner_radius: float = 8.0
    box_padding_x: float = 20.0
    box_padding_y: float = 12.0
    # Animation settings
    animation_type: str = "shifting_box"  # "shifting_box" | "bouncy_pop" | "karaoke_fill" | "hormozi_flash" | "mrbeast" | "ali_abdaal" | "neon_glow" | "underline" | "typewriter" | "tilt_3d" | "cinematic" | "pastel" | "comic" | "glow_wave" | "single_word"
    pop_scale: float = 1.14
    pop_duration: float = 0.13
    # Emoji settings
    emoji_enabled: bool = True
    emoji_position: str = "above"         # "above" | "inline" | "badge"
    emoji_animation: str = "pop"          # "pop" | "wiggle" | "float" | "static"
    # Layout & Position
    position_from_bottom_pct: float = 13.0
    horizontal_align: str = "center"      # "center" | "left" | "right"
    line_spacing: float = 1.30
    word_spacing: float = 18.0
    max_words_per_line: int = 4
    is_custom: bool = False


ANIMATION_STYLES = [
    ("shifting_box", "Shifting Pill", "Smooth animated highlight box follows active speech", "viral", True),
    ("bouncy_pop", "Bouncy Pop", "Dynamic spring scale popup on every spoken word", "viral", False),
    ("karaoke_fill", "Karaoke Wave", "Progressive smooth color fill as words are pronounced", "colorful", False),
    ("hormozi_flash", "Hormozi Impact", "High-velocity bold uppercase flash with vibrant box", "viral", True),
    ("mrbeast", "MrBeast Explosive", "Thick outlines, explosive colors, and bouncing emojis", "gaming", False),
    ("ali_abdaal", "Abdaal Minimal", "Clean translucent dark glass pill, calm typography", "clean", True),
    ("neon_glow", "Cyber Neon", "Pulsing neon outer glow with futuristic tech aesthetic", "neon", False),
    ("underline", "Laser Underline", "Animated neon underline tracer shoots under active word", "clean", False),
    ("typewriter", "Typewriter Snap", "Crisp typewriter snap-in entry with mono feel", "minimal", False),
    ("tilt_3d", "3D Kinetic Tilt", "Playful 3D angle tilt animation on active words", "gaming", False),
    ("cinematic", "Widescreen Cinema", "Golden letterbox typography for dramatic storytelling", "cinematic", False),
    ("pastel", "Pastel Soft Badge", "Muted pastel rounded card badges with cozy aesthetic", "minimal", True),
    ("comic", "Comic Book Bubbly", "Playful tilted comic look with heavy cartoon borders", "colorful", False),
    ("glow_wave", "Luminescent Wave", "Soft radial gradient wave sweeping across the phrase", "neon", False),
    ("single_word", "Rapid Flash (RSVP)", "Fast 1-word centered flash for maximum retention", "viral", True),
]

COLOR_THEMES = [
    ("solar_yellow", "Solar Yellow", "#FFFFFF", "#FFE600", "#FF3355", "#FFE600", "#000000", "#000000"),
    ("toxic_emerald", "Toxic Emerald", "#FFFFFF", "#00FF66", "#FFDE00", "#00FF66", "#000000", "#000000"),
    ("cyber_cyan", "Cyber Cyan", "#FFFFFF", "#00F0FF", "#FF007F", "#00F0FF", "#000000", "#000000"),
    ("fiery_coral", "Fiery Coral", "#FFFFFF", "#FF3366", "#FFD700", "#FF3366", "#FFFFFF", "#000000"),
    ("electric_violet", "Electric Violet", "#FFFFFF", "#A855F7", "#EC4899", "#A855F7", "#FFFFFF", "#000000"),
    ("sunset_orange", "Sunset Orange", "#FFFFFF", "#FB923C", "#E11D48", "#FB923C", "#000000", "#000000"),
    ("clean_studio", "Clean Studio", "#FFFFFF", "#FFFFFF", "#FFE600", "#18181B", "#FFFFFF", "#000000"),
    ("high_contrast_mono", "High Contrast", "#FFFFFF", "#FFFFFF", "#FACC15", "#000000", "#FFFFFF", "#000000"),
    ("golden_luxury", "Golden Luxury", "#FFFBEB", "#F59E0B", "#DC2626", "#F59E0B", "#000000", "#78350F"),
    ("nordic_ice", "Nordic Ice", "#F0F9FF", "#38BDF8", "#F43F5E", "#38BDF8", "#000000", "#0C4A6E"),
    ("crimson_ruby", "Crimson Ruby", "#FFFFFF", "#EF4444", "#F59E0B", "#EF4444", "#FFFFFF", "#000000"),
    ("deep_charcoal", "Deep Slate", "#F8FAFC", "#94A3B8", "#38BDF8", "#334155", "#FFFFFF", "#0F172A"),
]


def generate_180_presets() -> List[SubtitlePreset]:
    """Programmatically generate 180 comprehensive curated presets."""
    presets = []

    for anim_id, anim_name, anim_desc, cat, def_box in ANIMATION_STYLES:
        for col_id, col_name, prim, act, imp, box_col, box_txt, out_col in COLOR_THEMES:
            p_id = f"{anim_id}_{col_id}"
            full_name = f"{anim_name} • {col_name}"

            # Select appropriate default font
            font = "Vazirmatn"
            if anim_id in ("mrbeast", "comic"):
                font = "Anton"
            elif anim_id in ("hormozi_flash", "single_word"):
                font = "Bebas Neue"
            elif anim_id in ("ali_abdaal", "cinematic"):
                font = "Montserrat"

            # Custom outline & shadow logic per animation
            outline_w = 4.5 if anim_id in ("mrbeast", "hormozi_flash", "comic") else 3.5
            shadow_s = 4.0 if anim_id in ("mrbeast", "tilt_3d") else (0.0 if anim_id == "ali_abdaal" else 3.0)

            # Glow
            glow = act if anim_id in ("neon_glow", "glow_wave") else None

            # Box radius
            radius = 16.0 if anim_id in ("ali_abdaal", "pastel") else (8.0 if anim_id == "shifting_box" else 4.0)
            box_op = 0.85 if anim_id == "ali_abdaal" else 1.0

            preset = SubtitlePreset(
                id=p_id,
                name=full_name,
                category=cat,
                description=anim_desc,
                font_family=font,
                font_weight="Black" if anim_id in ("mrbeast", "hormozi_flash") else "Bold",
                font_size=60.0 if anim_id in ("mrbeast", "hormozi_flash", "single_word") else 56.0,
                important_font_family="Lalezar",
                important_font_weight="Black",
                important_font_size=64.0 if anim_id in ("mrbeast", "hormozi_flash") else 60.0,
                text_transform="uppercase" if anim_id in ("hormozi_flash", "single_word") else "none",
                primary_color=prim,
                active_color=act,
                important_color=imp,
                outline_width=outline_w,
                outline_color=out_col,
                shadow_size=shadow_s,
                shadow_color=out_col,
                glow_color=glow,
                box_enabled=def_box,
                box_color=box_col,
                box_active_text_color=box_txt,
                box_important_color=imp,
                box_opacity=box_op,
                box_corner_radius=radius,
                box_padding_x=22.0 if anim_id == "ali_abdaal" else 18.0,
                box_padding_y=12.0,
                animation_type=anim_id,
                pop_scale=1.20 if anim_id in ("bouncy_pop", "mrbeast") else 1.12,
                pop_duration=0.14,
                emoji_enabled=True,
                emoji_position="above",
                emoji_animation="pop",
                position_from_bottom_pct=13.0,
                horizontal_align="center",
                line_spacing=1.30,
                word_spacing=18.0,
                max_words_per_line=3 if anim_id in ("hormozi_flash", "mrbeast") else 4,
                is_custom=False
            )
            presets.append(preset)

    # Display-face variants: the whole line is Lalezar, and important words
    # stay Lalezar but larger so the emphasis still reads.
    for anim_id, anim_name, anim_desc, cat, def_box in ANIMATION_STYLES:
        if anim_id not in ("shifting_box", "hormozi_flash", "bouncy_pop", "mrbeast", "single_word", "comic"):
            continue
        for col_id, col_name, prim, act, imp, box_col, box_txt, out_col in COLOR_THEMES:
            if col_id not in ("solar_yellow", "fiery_coral", "crimson_ruby", "sunset_orange", "golden_luxury", "toxic_emerald"):
                continue
            presets.append(SubtitlePreset(
                id=f"lalezar_{anim_id}_{col_id}",
                name=f"Lalezar {anim_name} • {col_name}",
                category=cat,
                description=f"{anim_desc}. Important words use the Lalezar display face.",
                font_family="Lalezar",
                font_weight="Regular",
                font_size=62.0,
                important_font_family="Lalezar",
                important_font_weight="Regular",
                important_font_size=74.0,
                text_transform="none",
                primary_color=prim,
                active_color=act,
                important_color=imp,
                outline_width=5.0,
                outline_color=out_col,
                shadow_size=3.0,
                shadow_color=out_col,
                glow_color=None,
                box_enabled=def_box,
                box_color=box_col,
                box_active_text_color=box_txt,
                box_important_color=imp,
                box_opacity=1.0,
                box_corner_radius=10.0,
                box_padding_x=20.0,
                box_padding_y=10.0,
                animation_type=anim_id,
                pop_scale=1.18,
                pop_duration=0.14,
                emoji_enabled=True,
                emoji_position="above",
                emoji_animation="pop",
                position_from_bottom_pct=13.0,
                horizontal_align="center",
                line_spacing=1.25,
                word_spacing=16.0,
                max_words_per_line=3,
                is_custom=False,
            ))

    return presets


def _coerce_preset_value(value: Any, default: Any) -> Any:
    """Coerce a stored preset value to the type of its canonical default."""
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(default, int):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default
    if isinstance(default, float):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
    # str fields, including Optional[str] fields defaulting to None
    if value is None:
        return default
    return str(value)


class PresetManager:
    """Loads, saves, and filters subtitle presets."""

    def __init__(self):
        PRESETS_DIR.mkdir(parents=True, exist_ok=True)
        self._ensure_defaults()

    def _ensure_defaults(self) -> None:
        if not DEFAULT_PRESETS_FILE.exists():
            presets = generate_180_presets()
            data = [asdict(p) for p in presets]
            with open(DEFAULT_PRESETS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        if not USER_PRESETS_FILE.exists():
            with open(USER_PRESETS_FILE, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)

    def get_all_presets(self) -> List[Dict[str, Any]]:
        """Return all built-in and custom presets."""
        self._ensure_defaults()
        try:
            stat = DEFAULT_PRESETS_FILE.stat()
            cached = getattr(self, "_builtin_cache", None)
            if cached and cached[0] == (stat.st_mtime_ns, stat.st_size):
                builtin = cached[1]
            else:
                with open(DEFAULT_PRESETS_FILE, "r", encoding="utf-8") as f:
                    builtin = json.load(f)
                self._builtin_cache = ((stat.st_mtime_ns, stat.st_size), builtin)
        except Exception:
            with open(DEFAULT_PRESETS_FILE, "r", encoding="utf-8") as f:
                builtin = json.load(f)

        custom = []
        if USER_PRESETS_FILE.exists():
            try:
                with open(USER_PRESETS_FILE, "r", encoding="utf-8") as f:
                    custom = json.load(f)
            except Exception:
                custom = []

        return custom + builtin

    def get_preset_by_id(self, preset_id: str) -> Optional[Dict[str, Any]]:
        clean_id = str(preset_id).strip()
        all_p = self.get_all_presets()
        return next((p for p in all_p if str(p.get("id")) == clean_id), None)

    def save_custom_preset(self, preset_data: Dict[str, Any]) -> Dict[str, Any]:
        """Save a new user-customized preset, merged over a complete default template."""
        # The SubtitlePreset dataclass holds the complete canonical field set
        # (matching the frontend SubtitlePreset interface). Partial payloads are
        # filled from it so every stored preset is complete and correctly typed.
        defaults = asdict(SubtitlePreset(id="", name=""))
        merged: Dict[str, Any] = {
            key: _coerce_preset_value(preset_data.get(key, default), default)
            for key, default in defaults.items()
        }
        # Unknown extra keys pass through after the required, typed set.
        for key, value in preset_data.items():
            if key not in merged:
                merged[key] = value

        if preset_data.get("id"):
            merged["id"] = str(preset_data["id"]).strip()
        else:
            merged["id"] = f"custom_{int(time.time()*1000)}"
        merged["is_custom"] = True

        presets = []
        if USER_PRESETS_FILE.exists():
            try:
                with open(USER_PRESETS_FILE, "r", encoding="utf-8") as f:
                    presets = json.load(f)
            except Exception:
                presets = []

        # Replace if exists, else prepend
        idx = next((i for i, p in enumerate(presets) if str(p.get("id")) == merged["id"]), None)
        if idx is not None:
            presets[idx] = merged
        else:
            presets.insert(0, merged)

        tmp_file = USER_PRESETS_FILE.with_suffix(".tmp")
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(presets, f, ensure_ascii=False, indent=2)
        tmp_file.replace(USER_PRESETS_FILE)

        return merged

    def delete_custom_preset(self, preset_id: str) -> bool:
        clean_id = str(preset_id).strip()
        if not USER_PRESETS_FILE.exists():
            return False
        try:
            with open(USER_PRESETS_FILE, "r", encoding="utf-8") as f:
                presets = json.load(f)
        except (json.JSONDecodeError, OSError):
            return False
        filtered = [p for p in presets if str(p.get("id")) != clean_id]
        if len(filtered) < len(presets):
            tmp_file = USER_PRESETS_FILE.with_suffix(".tmp")
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(filtered, f, ensure_ascii=False, indent=2)
            tmp_file.replace(USER_PRESETS_FILE)
            return True
        return False
