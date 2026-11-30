#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
emoji_engine.py — Contextual emoji detection and attachment engine.
Maps Persian and English keywords to vibrant emojis, with category catalogs
and auto-detection capabilities for video captions.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

# Curated bilingual dictionary mapping stems / keywords to emojis
EMOJI_KEYWORD_MAP: Dict[str, str] = {
    # Wealth, Money, Business
    "پول": "💰", "میلیون": "💵", "میلیارد": "🤑", "دلار": "💵", "تومان": "💸", "سود": "📈",
    "سرمایه": "💎", "ثروت": "👑", "طلا": "🥇", "خرید": "🛍️", "فروش": "🏷️", "کار": "💼",
    "شغل": "👔", "تجارت": "🏢", "قرارداد": "📝", "مشتری": "🤝",
    "money": "💰", "cash": "💵", "dollar": "💵", "profit": "📈", "rich": "🤑",
    "gold": "🥇", "wealth": "👑", "crypto": "🪙", "bitcoin": "🪙", "business": "💼",

    # Emotion, Fire, Excitement, Energy
    "آتش": "🔥", "داغ": "🔥", "بمب": "💣", "عالی": "✨", "خفن": "⚡", "بهترین": "⭐",
    "قدرت": "💪", "عشق": "❤️", "قلب": "❤️", "دوست": "🫂", "خنده": "😂", "شوخی": "🤣",
    "گریه": "😭", "غم": "💔", "غمگین": "😢", "شادی": "🥳", "جشن": "🎉", "مبارک": "🎊",
    "تعجب": "😱", "عجیب": "🤯", "ترس": "😨", "خشم": "😡", "عصبی": "🤬",
    "fire": "🔥", "lit": "🔥", "bomb": "💣", "awesome": "✨", "cool": "😎", "love": "❤️",
    "heart": "❤️", "laugh": "😂", "cry": "😭", "sad": "😢", "party": "🎉", "happy": "🥳",
    "shock": "😱", "mindblown": "🤯", "angry": "😡", "insane": "🤪",

    # Success, Growth, Targets, Tech
    "موفقیت": "🏆", "پیروزی": "✌️", "هدف": "🎯", "رشد": "🚀", "پیشرفت": "📈", "برنده": "🥇",
    "قهرمان": "🏆", "راز": "🤫", "رمز": "🔑", "کلید": "🔑", "مغز": "🧠", "هوش": "💡",
    "فکر": "💡", "ایده": "💡", "تمرکز": "🎯", "انگیزه": "⚡", "زمان": "⏳", "ساعت": "⏰",
    "سرعت": "⚡", "ماشین": "🚗", "موتور": "🏍️", "هواپیما": "✈️", "تلفن": "📱", "موبایل": "📱",
    "کامپیوتر": "💻", "اینترنت": "🌐", "ویدیو": "📹", "دوربین": "📸", "موزیک": "🎵", "آهنگ": "🎶",
    "success": "🏆", "win": "🥇", "winner": "🏆", "target": "🎯", "goal": "🎯", "rocket": "🚀",
    "growth": "📈", "secret": "🤫", "key": "🔑", "brain": "🧠", "idea": "💡", "smart": "💡",
    "focus": "🎯", "time": "⏳", "clock": "⏰", "speed": "⚡", "car": "🚗", "phone": "📱",
    "laptop": "💻", "code": "💻", "video": "📹", "music": "🎵",

    # Tech, hardware and software: a tech video should never be short of the plain ones
    "کد": "💻", "برنامه": "🧩", "برنامه‌نویسی": "⌨️", "سرور": "🖥️", "دیتابیس": "🗄️", "باگ": "🐛",
    "آپدیت": "🔄", "درایور": "⚙️", "پردازنده": "🧠", "گرافیک": "🎮", "رم": "🧱", "هارد": "💾",
    "اس‌اس‌دی": "💾", "مانیتور": "🖥️", "کیبورد": "⌨️", "اینترنت": "🌐", "شبکه": "🔌", "بنچمارک": "📊",
    "هنگ": "🥶", "دمای": "🌡️", "فن": "🌀", "ریلیز": "🚀", "تست": "🧪", "امنیت": "🔒", "هک": "🕵️",
    "code": "💻", "program": "🧩", "programming": "⌨️", "server": "🖥️", "database": "🗄️", "bug": "🐛",
    "update": "🔄", "driver": "⚙️", "cpu": "🧠", "gpu": "🎮", "ram": "🧱", "ssd": "💾", "nvme": "💾",
    "monitor": "🖥️", "keyboard": "⌨️", "internet": "🌐", "network": "🔌", "benchmark": "📊", "crash": "🥶",
    "temperature": "🌡️", "fan": "🌀", "release": "🚀", "security": "🔒", "hack": "🕵️", "linux": "🐧",
    "windows": "🪟", "docker": "🐳", "git": "🌿",

    # Health, Food, Nature, Earth
    "سلامت": "🥗", "ورزش": "🏋️", "غذا": "🍕", "قهوه": "☕", "چای": "🍵", "آب": "💧",
    "زمین": "🌍", "ایران": "🇮🇷", "طبیعت": "🌿", "خواب": "😴", "بیدار": "☀️", "شب": "🌙",
    "روز": "☀️", "نگاه": "👀", "دیدن": "👁️", "شنیدن": "👂", "حرف": "🗣️",
    "health": "🥗", "gym": "🏋️", "food": "🍕", "coffee": "☕", "tea": "🍵", "water": "💧",
    "earth": "🌍", "nature": "🌿", "sleep": "😴", "sun": "☀️", "moon": "🌙", "eyes": "👀",
}

# Categorized emoji catalog for the frontend picker
EMOJI_CATEGORIES = [
    {
        "id": "hype",
        "name": "Hype & Viral",
        "emojis": ["🔥", "⚡", "💥", "💣", "✨", "🚀", "🤯", "😱", "💯", "🏆", "👑", "⭐", "🎉", "🎊"]
    },
    {
        "id": "wealth",
        "name": "Money & Success",
        "emojis": ["💰", "💵", "💸", "🤑", "💎", "📈", "🥇", "🥈", "🔑", "🎯", "💼", "🏢", "🤝", "🏷️"]
    },
    {
        "id": "emotions",
        "name": "Faces & Moods",
        "emojis": ["😂", "🤣", "😎", "😍", "🥳", "🤫", "🤔", "😭", "😢", "😡", "🤬", "🥺", "🥶", "🤢"]
    },
    {
        "id": "gestures",
        "name": "Gestures & Body",
        "emojis": ["👋", "👍", "👎", "✌️", "🤞", "👊", "👏", "🙌", "💪", "🧠", "👀", "❤️", "💔", "🔥"]
    },
    {
        "id": "objects",
        "name": "Objects & Media",
        "emojis": ["📱", "💻", "🎥", "📸", "💡", "⏰", "⏳", "🚗", "✈️", "🎵", "☕", "🍕", "🌍", "🇮🇷"]
    }
]


def clean_word(word: str) -> str:
    """Strip punctuation and normalize Persian/English word."""
    w = re.sub(r"[^\w\s\u0600-\u06FF]", "", word).strip().lower()
    # Normalize common Persian characters
    w = w.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "ه")
    return w


def detect_emoji_for_word(word_text: str) -> Optional[str]:
    """Find the best matching emoji for a given word, if any."""
    cleaned = clean_word(word_text)
    if not cleaned:
        return None

    # Exact match
    if cleaned in EMOJI_KEYWORD_MAP:
        return EMOJI_KEYWORD_MAP[cleaned]

    # Prefix / Suffix match for Persian stems only. ASCII keywords must
    # match exactly (after cleaning) so short stems cannot hit unrelated words
    # ("lit" in "quality", "win" in "window", "key" in "monkey").
    for k, emoji in EMOJI_KEYWORD_MAP.items():
        if len(k) >= 3 and re.search(r"[\u0600-\u06FF]", k):
            if cleaned.startswith(k) or cleaned.endswith(k) or (len(cleaned) >= 4 and (k.startswith(cleaned) or k.endswith(cleaned))):
                return emoji

    return None


def annotate_words_with_emojis(words: List[Dict[str, Any]], max_emojis_per_caption: int = 1) -> List[Dict[str, Any]]:
    """Automatically attach contextual emojis to prominent words in a caption."""
    assigned = 0
    updated_words = []

    for w in words:
        w_copy = dict(w)
        # Don't overwrite manually set emoji
        if not w_copy.get("emoji") and assigned < max_emojis_per_caption:
            cand = detect_emoji_for_word(w_copy.get("text", ""))
            if cand:
                w_copy["emoji"] = cand
                w_copy["is_important"] = True  # Auto-highlight words that have emojis
                assigned += 1
        updated_words.append(w_copy)

    return updated_words
