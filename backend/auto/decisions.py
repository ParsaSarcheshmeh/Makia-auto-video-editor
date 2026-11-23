"""Typed decisions with probabilities, and the ledger that remembers them.

A *decision* is a question with a few options answered by the small model's
log-probabilities (see `ai.clients.choice_probs`), not by free text. That gives
every check a number the code can threshold, and the number is meaningful:
0.97 and 0.55 are very different situations.

`Decision.verdict()` turns probabilities into one of three outcomes:

    "yes"/"no" (or the winning option)   confident: act on it
    "unsure"                             the middle band: do not guess; keep the
                                         safe default and flag the item for the
                                         Review tab

The `Ledger` records every decision of a job in `decisions.jsonl`, with room for
the human's later action (accepted, regenerated, deleted, edited). That file is
the training data for calibrating the thresholds to the user's taste.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

UNSURE_LOW, UNSURE_HIGH = 0.35, 0.65     # yes/no probabilities inside this band are "unsure"
MIN_MARGIN = 0.2                          # a multi-way winner must beat the runner-up by this much


@dataclass
class Decision:
    kind: str                              # e.g. "image.matches", "subtitle.word"
    subject: str                           # what it was about: an image id, a caption id ...
    question: str
    options: List[str]
    probs: List[float]
    note: str = ""                         # short context for humans reading the report
    at: float = field(default_factory=time.time)

    @property
    def best(self) -> int:
        return max(range(len(self.probs)), key=lambda i: self.probs[i])

    @property
    def p(self) -> float:
        return self.probs[self.best]

    @property
    def margin(self) -> float:
        ordered = sorted(self.probs, reverse=True)
        return ordered[0] - (ordered[1] if len(ordered) > 1 else 0.0)

    def p_yes(self) -> float:
        """Probability of the first option, for yes/no questions."""
        return self.probs[0]

    def verdict(self) -> str:
        """The winning option's text, or "unsure" when the model is not decisive enough to act on."""
        if len(self.options) == 2:
            return self.options[self.best] if not (UNSURE_LOW <= self.probs[0] <= UNSURE_HIGH) else "unsure"
        return self.options[self.best] if self.margin >= MIN_MARGIN else "unsure"

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "subject": self.subject, "question": self.question, "options": self.options,
                "probs": [round(p, 4) for p in self.probs], "verdict": self.verdict(), "note": self.note, "at": round(self.at, 1)}


class Ledger:
    """Thread-safe list of decisions for one job; `save()` writes decisions.jsonl."""

    def __init__(self) -> None:
        self.items: List[Decision] = []
        self._lock = threading.Lock()

    def add(self, decision: Decision) -> Decision:
        with self._lock:
            self.items.append(decision)
        return decision

    def unsure(self) -> List[Decision]:
        return [d for d in self.items if d.verdict() == "unsure"]

    def save(self, path: Path) -> None:
        with self._lock:
            lines = [json.dumps(d.to_dict(), ensure_ascii=False) for d in self.items]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def summary(self) -> Dict[str, Any]:
        kinds: Dict[str, Dict[str, int]] = {}
        for d in self.items:
            row = kinds.setdefault(d.kind, {"count": 0, "unsure": 0})
            row["count"] += 1
            row["unsure"] += d.verdict() == "unsure"
        return {"total": len(self.items), "unsure": len(self.unsure()), "kinds": kinds}
