"""The one small model Auto Edit thinks with.

Every stage asks it through `ask()` / `ask_json()`; which model answers comes
from the "autoedit" task route (AI Models tab), so a bigger model or a provider
can be swapped in without touching the stages. The default is Gemma 4 E2B QAT:
2.3B effective parameters, sees pictures, hears speech, writes Persian.

Two rules keep a 2B model reliable:

* **Schemas, not prose.** Every call that returns data passes a JSON schema,
  which llama.cpp turns into a grammar, so the reply always parses.
* **One language at a time.** The prompts were written for Persian narration; every question passes through
  `lang.adapt` with the job's language, so a Spanish video is asked about Spanish (Persian is asked as written).
* **Never trust, always gate.** Callers treat the reply as a *proposal* and
  check it against code (timestamps, word matches, phonetic similarity, size
  limits) before using it.

`ask_json()` returns `None` instead of raising when the model is unavailable or
answers badly, so a stage can fall back to its rule-based result and the job
carries on; the caller records that in the report.
"""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ai import catalog, clients, llm, router, runtimes

from . import lang
from .decisions import Decision, Ledger

log = logging.getLogger("videostudio.auto.brain")

TASK = "autoedit"
PLAN_TASK = "plan"


def available(language: str = "fa") -> Dict[str, Any]:
    """Which model would answer, or why none can (shown in the UI before a job starts)."""
    return router.describe(TASK, language)


def label(language: str = "fa") -> str:
    info = router.describe(TASK, language)
    return info.get("label", "") if info.get("ok") else ""


def slots(task: str = TASK, language: Optional[str] = "fa") -> int:
    """How many questions the model behind `task` answers at once (catalog entry, `llama.slots`); 1 for a provider on the
    network (its limits are not ours to guess) or when no model is set up."""
    try:
        target = router.resolve(task, language)
    except router.NoRoute:
        return 1
    return max(1, int(((target.entry or {}).get("llama") or {}).get("slots", 1))) if target.kind == "local" else 1


def together(ask_one: Callable[[Any], Any], items: Iterable[Any], at_once: int = 0) -> List[Any]:
    """`[ask_one(item) for item in items]`, with several of the questions in the model at the same time.

    For questions that do not depend on each other's answers (is this word right? does this picture match? translate this
    block): the card computes the waiting answers in the same steps, so four questions take little longer than one. The
    answers come back in the order of `items`, and whatever one question raises is raised here, as in the plain loop.
    `at_once` caps how many are in the model together, for questions with long prompts: the slots share one context
    (12k tokens), so about three thousand tokens each when four are in. A model that still has to be loaded is loaded
    once: whoever asks first starts it and the others wait for it (runtimes `use`)."""
    items = list(items)
    n = min(len(items), slots(), at_once or 99)
    if n <= 1:
        return [ask_one(item) for item in items]
    with ThreadPoolExecutor(n) as pool:
        return list(pool.map(ask_one, items))


def deaf(language: str = "fa") -> bool:
    """Is the model behind Auto Edit a local one that cannot take sound as input (a 12B Gemma, a Qwen, any model whose projector
    has no audio encoder)? Questions that need to hear then are not sent: the stage that asked carries on without the answer,
    exactly as when the model is not available."""
    try:
        target = router.resolve(TASK, language)
    except router.NoRoute:
        return False
    return target.kind == "local" and bool(target.entry) and not catalog.hears(target.entry)


def ask(system: str, user: str, *, images: Optional[List[bytes]] = None, audios: Optional[List[bytes]] = None,
        temperature: float = 0.1, max_tokens: int = 1200, language: str = "fa") -> Optional[str]:
    if audios and deaf(language):
        log.info("the Auto Edit model cannot hear: skipping a question about sound")
        return None
    system, user = lang.adapt(system, language), lang.adapt(user, language, examples=True)
    try:
        return llm.complete(TASK, system, user, language=language, images=images, audios=audios,
                            temperature=temperature, max_tokens=max_tokens, vision=True).text
    except (router.NoRoute, clients.ProviderCallError, runtimes.EngineError) as exc:
        log.warning("brain unavailable: %s", exc)
        return None


def ask_json(system: str, user: str, schema: Dict[str, Any], *, images: Optional[List[bytes]] = None,
             audios: Optional[List[bytes]] = None, temperature: float = 0.1, max_tokens: int = 1500,
             language: str = "fa", think: int = 0) -> Tuple[Optional[Any], Dict[str, Any]]:
    """Returns (parsed JSON or None, meta). `meta["error"]` says why it is None.

    `think` lets the model reason first (at most that many tokens); `meta["reasoning"]` then holds its thoughts.
    """
    if audios and deaf(language):
        return None, {"error": "the Auto Edit model cannot hear"}
    system, user = lang.adapt(system, language), lang.adapt(user, language, examples=True)
    try:
        data, meta = llm.complete_json(TASK, system, user, language=language, images=images, audios=audios,
                                       schema=schema, temperature=temperature, max_tokens=max_tokens, vision=True, think=think)
        return data, meta
    except (router.NoRoute, clients.ProviderCallError, runtimes.EngineError) as exc:
        log.warning("brain call failed: %s", exc)
        return None, {"error": str(exc)}


def planner_info() -> Dict[str, Any]:
    """Which model would plan (asked with no language: it plans, `TASK`'s model reads and writes the Persian)."""
    return router.describe(PLAN_TASK, None)


def planner_label() -> str:
    info = planner_info()
    return info.get("label", "") if info.get("ok") else ""


def plan_json(system: str, user: str, schema: Dict[str, Any], *, temperature: float = 0.3, max_tokens: int = 1500, think: int = 0,
              language: str = "fa") -> Tuple[Optional[Any], Dict[str, Any]]:
    """Like `ask_json` but answered by the planning model (LFM2.5 8B-A1B when installed): the director's decisions and reviews.

    The planner gets no language, so the router does not skip it for lacking Persian; the prompts hand it Persian text only to
    point at (line numbers, a trigger word copied from a line) while Gemma does the reading and writing elsewhere. When the planner
    fails or is not installed the Gemma brain takes over, so a job never stops because of the planner.
    """
    system, user = lang.adapt(system, language), lang.adapt(user, language, examples=True)
    try:
        data, meta = llm.complete_json(PLAN_TASK, system, user, language=None, schema=schema, temperature=temperature, max_tokens=max_tokens, think=think)
        if data is not None:
            return data, {**meta, "planner": meta.get("label", "")}
    except (router.NoRoute, clients.ProviderCallError, runtimes.EngineError) as exc:
        log.warning("planner failed (%s): falling back to the Auto Edit brain", exc)
    data, meta = ask_json(system, user, schema, temperature=temperature, max_tokens=max_tokens, language=language, think=think)
    return data, {**meta, "planner": meta.get("label", "") + " (fallback)"}


def decide(kind: str, subject: str, state: str, question: str, options: List[str], *, ledger: Optional[Ledger] = None,
           images: Optional[List[bytes]] = None, audios: Optional[List[bytes]] = None, language: str = "fa",
           note: str = "") -> Optional[Decision]:
    """Ask a typed question; returns a Decision with probabilities, or None if the model is unavailable.

    Always pass `ledger` so the decision is recorded for the report and for later calibration.
    """
    if audios and deaf(language):
        return None
    state, question = lang.adapt(state, language, examples=True), lang.adapt(question, language, examples=True)
    try:
        probs, _ = llm.decide(TASK, state, question, options, language=language, images=images, audios=audios, vision=True)
    except (router.NoRoute, clients.ProviderCallError, runtimes.EngineError, ValueError) as exc:
        log.warning("decision failed (%s): %s", kind, exc)
        return None
    decision = Decision(kind=kind, subject=subject, question=question, options=options, probs=probs, note=note)
    if ledger is not None:
        ledger.add(decision)
    return decision


def yes_no(kind: str, subject: str, state: str, question: str, **kw: Any) -> Optional[Decision]:
    """A yes/no decision; `.p_yes()` is the probability of yes."""
    return decide(kind, subject, state, question, ["yes", "no"], **kw)
