"""Chat helpers every text feature uses: ask a task's model, get text or JSON.

    reply = llm.complete("emphasis", system, user, language="en", schema=SCHEMA)
    reply.text / reply.meta   # meta says which model answered, for the UI

`complete_json` additionally parses the answer, retrying once with a stricter
reminder when a small model wraps JSON in chatter. If the first choice fails
(engine could not start, provider down) the task's *fallback* provider, if the
user configured one, is tried before giving up.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from . import clients, router, runtimes


@dataclass
class Reply:
    text: str
    meta: Dict[str, Any]
    reasoning: str = ""             # what the model thought before answering (empty unless `think` was asked for)


def _messages(system: str, user: str, images: Optional[List[bytes]], audios: Optional[List[bytes]] = None) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append(clients.media_message(user, images, audios) if (images or audios) else {"role": "user", "content": user})
    return msgs


def _run(target: router.Target, system: str, user: str, *, images, audios=None, schema, json_mode,
         temperature, max_tokens, model_override, vision: bool = False, think: int = 0) -> Reply:
    vision = vision or bool(images) or bool(audios)
    trace: List[str] = []
    with target.session(vision=vision) as conn:
        model = model_override or (target.model if target.kind == "provider" else (target.entry or {}).get("id", "local"))
        text = clients.chat(
            conn, model, _messages(system, user, images, audios),
            temperature=temperature, max_tokens=max_tokens,
            json_schema=schema, json_mode=json_mode, sampling=target.sampling, think=think, trace=trace,
        )
    return Reply(text=text, meta=target.meta(), reasoning="\n".join(trace))


def complete(
    task: str,
    system: str,
    user: str,
    *,
    language: Optional[str] = None,
    images: Optional[List[bytes]] = None,
    audios: Optional[List[bytes]] = None,
    schema: Optional[Dict[str, Any]] = None,
    json_mode: bool = False,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    model_override: str = "",
    vision: bool = False,
    think: int = 0,
    target: Optional[router.Target] = None,
) -> Reply:
    """Ask the routed model. An explicit target pins the request to that model without provider fallback."""
    selected = target or router.resolve(task, language)
    kwargs = dict(images=images, audios=audios, schema=schema, json_mode=json_mode, temperature=temperature,
                  max_tokens=max_tokens, model_override=model_override, vision=vision, think=think)
    try:
        return _run(selected, system, user, **kwargs)
    except (clients.ProviderCallError, runtimes.EngineError):
        if target is not None:
            raise
        fallback = router.fallback_target(task)
        if fallback is None or fallback.label == selected.label:
            raise
        return _run(fallback, system, user, **kwargs)


def complete_json(task: str, system: str, user: str, **kwargs: Any) -> tuple[Any, Dict[str, Any]]:
    """Like `complete`, but returns (parsed JSON, meta). One retry on bad JSON. With `think`, `meta["reasoning"]` holds the thoughts."""
    kwargs.setdefault("json_mode", True)
    reply = complete(task, system, user, **kwargs)
    try:
        return clients.parse_json_loose(reply.text), {**reply.meta, "reasoning": reply.reasoning}
    except ValueError:
        retry = complete(
            task, system + "\nReply with ONLY valid JSON. No prose, no code fences.", user, **kwargs,
        )
        try:
            return clients.parse_json_loose(retry.text), {**retry.meta, "reasoning": retry.reasoning}
        except ValueError as exc:
            raise clients.ProviderCallError(
                f"{retry.meta.get('label', 'The model')} did not return valid JSON. Try again or pick a stronger model."
            ) from exc


_LETTERS = "ABCDEFGHIJKLMNOP"
_DECIDE_SYSTEM = "You are a careful decision model. Judge only what you are shown. Answer with the letter of the best option and nothing else."


def decide(task: str, state: str, question: str, options: List[str], *, language: Optional[str] = None,
           images: Optional[List[bytes]] = None, audios: Optional[List[bytes]] = None,
           system: str = _DECIDE_SYSTEM, vision: bool = False) -> tuple[List[float], Dict[str, Any]]:
    """A typed decision: `(probability per option, meta)`. See `clients.choice_probs`.

    `state` is what to judge, `question` what to decide, `options` 2-16 short phrases. A yes/no
    question is just `options=["yes", "no"]`; probabilities sum to 1.
    """
    if not 2 <= len(options) <= len(_LETTERS):
        raise ValueError("A decision needs between 2 and 16 options")
    letters = _LETTERS[:len(options)]
    listing = "\n".join(f"{letter}) {option}" for letter, option in zip(letters, options))
    user = f"{state}\n\nQuestion: {question}\n{listing}\nAnswer with one letter."
    target = router.resolve(task, language)

    def run(t: router.Target) -> tuple[List[float], Dict[str, Any]]:
        with t.session(vision=vision or bool(images) or bool(audios)) as conn:
            model = t.model if t.kind == "provider" else (t.entry or {}).get("id", "local")
            probs = clients.choice_probs(conn, model, _messages(system, user, images, audios), letters, sampling=t.sampling)
        return probs, t.meta()

    try:
        return run(target)
    except (clients.ProviderCallError, runtimes.EngineError):
        fallback = router.fallback_target(task)
        if fallback is None or fallback.label == target.label:
            raise
        return run(fallback)


def complete_tools(
    task: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    *,
    tool_choice: Any = "auto",
    language: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    model_override: str = "",
    vision: bool = False,
    target: Optional[router.Target] = None,
) -> clients.ChatTurn:
    """One chat turn with function tools, routed like `complete`.

    `messages` is the whole conversation so far (system first when there is one). Returns the `ChatTurn`:
    `.text`, `.tool_calls`, `.finish_reason`, and `.meta` (which model answered). The fallback provider is used
    when the first choice fails, exactly as in `complete`.
    """
    selected = target or router.resolve(task, language)

    def run(t: router.Target) -> clients.ChatTurn:
        with t.session(vision=vision) as conn:
            model = model_override or (t.model if t.kind == "provider" else (t.entry or {}).get("id", "local"))
            trace: List[str] = []
            turn = clients.chat_tools(conn, model, messages, tools, tool_choice=tool_choice, temperature=temperature,
                                      max_tokens=max_tokens, sampling=t.sampling, trace=trace)
        turn.meta = {**t.meta(), **turn.meta, "reasoning": "\n".join(trace)}
        return turn

    try:
        return run(selected)
    except (clients.ProviderCallError, runtimes.EngineError):
        if target is not None:
            raise
        fallback = router.fallback_target(task)
        if fallback is None or fallback.label == selected.label:
            raise
        return run(fallback)
