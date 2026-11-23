"""How much the Auto Edit model is asked, and how far its answers are trusted, by how capable it is.

The stages were first measured on Gemma 4 E4B, whose answers to a yes/no question about a word move from run to run and which loses
its place in a long text. A 12B model's answers hold still and it reads a whole passage, so it can be trusted at a lower bar and
spared work that only a small model needs. Two tiers keep both honest:

    small   Gemma 4 E2B / E4B and anything of that size: the numbers measured on E4B
    large   a 9B+ local model (Gemma 4 12B is the default) or a hosted model

`of_brain()` picks the tier of the model the "autoedit" task is routed to. A stage reads its numbers from the `Tier`, never from a
model's name, so a new model needs a line here at most. Each field says what it changes and, for the large tier, what was measured.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from ai import router

LARGE_PARAMS_B = 9.0          # a local model at least this big (billions of parameters, from its GGUF header) is "large"


@dataclass(frozen=True)
class Tier:
    name: str
    # A fix from the user's memory is dropped for one place when the model finds the word that is already there right (at least
    # `veto_old`) and the fix's word clearly worse (by `veto_gap` or more). Both numbers are probabilities from the yes/no readout.
    veto_old: float
    veto_gap: float
    # Reasoning tokens for translating the narration line by line (director.gloss); None keeps the caller's budget. The 12B translates
    # the 38 lines of a real lesson as well without thinking (45 s and 509 tokens, against 128 s and 1442 tokens: same meanings, a few
    # different words), so it is told not to. The step that marks what to show and which lines are negated does need the thinking
    # (without it the 12B pictured «قرص‌های مسکن نیست», "are not painkillers", as a plain mention), so that budget is left as it is.
    gloss_think: Optional[int] = None
    # The fix's word is dropped for a place when the model finds it clearly wrong (under `veto_new`) while the word that is there is
    # more likely right: a fix must never make the sentence worse, even where the model is unsure of the old word (the fix
    # «نمی‌دن» -> «نمیدم» was judged 0.0, the word it replaces 0.2-0.4). None switches this check off.
    veto_new: Optional[float] = None
    # A fix of a swap between two real words (`verify` in learn.py) is used at a place only when the model approves it: the fix's
    # word judged right at least `approve_new` and ahead of the word that is there by `approve_lead`.
    approve_new: float = 0.6
    approve_lead: float = 0.3


# (E4B) its readouts swing between runs: only a clear, confident "no" overrules the user's own fix, and a swap of real words needs a
# near-certain "yes"
SMALL = Tier("small", veto_old=0.7, veto_gap=0.5, approve_new=0.85, approve_lead=0.5)
# Measured on 269 real places where a learned fix would fire (the 12B, think off): the fixes the judge lets through everywhere (27 places)
# were never vetoed (p of the word that is there 0.0-0.2, of the fix 0.8-1.0); the fixes it holds back or limits were refused where the
# old word was judged right (0.9+) and the new one wrong (0.0-0.25).
LARGE = Tier("large", veto_old=0.5, veto_gap=0.3, gloss_think=0, veto_new=0.1)


def of_entry(entry: Optional[Dict[str, Any]]) -> Tier:
    """The tier of a model (a catalog entry; None means a model on the network, which is trusted like a large one)."""
    if not entry:
        return LARGE
    facts = entry.get("abilities") or {}
    params = float((facts.get("active_b") if facts.get("moe") else facts.get("params_b")) or 0.0)
    if not params:
        # curated entries carry no header facts: the size of the model file stands in (a 4-bit 9B+ model is 5 GB or more)
        params = LARGE_PARAMS_B if float(entry.get("size_gb") or 0.0) >= 5.5 and not entry.get("moe") else 4.0
    return LARGE if params >= LARGE_PARAMS_B else SMALL


def of_brain(language: Optional[str] = "fa") -> Tier:
    """The tier of the model Auto Edit thinks with right now (the "autoedit" route)."""
    try:
        target = router.resolve("autoedit", language)
    except router.NoRoute:
        return SMALL
    return of_entry(target.entry) if target.kind == "local" else LARGE
