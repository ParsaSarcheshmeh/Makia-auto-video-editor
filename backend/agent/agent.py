"""One conversation turn: the bounded tool loop, the final check, and the answer.

`run()` sends the user's message to the agent model with the tool catalog, runs every tool call it asks for
(each on a copy of the project, kept only when the project check passes), feeds the results back, and repeats for
at most MAX_ROUNDS rounds. Then one more request is made with `tool_choice="none"`: the model may only write text,
and that text must agree with what the tools really did:

    every change it claims (a tool call it names or "from 10 to 13" style times) must match `verify.diff`; a
    claimed change with no trace is "not applied" and the reply is replaced with an honest one.

The result is a plain dict (JSON-safe):
    reply       what to show the user
    ops         the tool calls that changed the project, in order, with summaries
    after       the resulting project (unchanged when nothing was applied)
    verification {shape: verify.check, diff: verify.diff against the open project, model?: its answer}
    model       which model answered
    seconds     how long the turn took
"""
from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ai import clients, llm, router

from . import looks, memory, prompt, tools, verify

MAX_ROUNDS = 6
MAX_TOKENS = 1600

Chat = Callable[..., clients.ChatTurn]
_llm_chat: Chat = llm.complete_tools          # the seam tests replace


class AgentError(RuntimeError):
    """The turn could not be taken; the message is safe to show."""


def run(project: Dict[str, Any], duration: float, video_path: Any, message: str, *, history: Optional[List[Dict[str, Any]]] = None,
        with_frame: bool = False, root: Optional[Path] = None, turn_id: Optional[str] = None,
        roots: Optional[List[str]] = None, chat: Optional[Chat] = None) -> Dict[str, Any]:
    """Take one turn on `project` (never modified). See the module note for the result."""
    started = time.time()
    chat = chat or _llm_chat
    msg = str(message or "").strip()
    if not msg:
        raise AgentError("Write a message first")
    base = copy.deepcopy(project or {})
    if video_path:
        base["video"] = str(Path(str(video_path)).expanduser().resolve())
    duration = float(duration or 0.0)
    frames: List[bytes] = []
    notes: List[str] = []
    whole = looks.of(msg)
    if whole:
        notes.append(f"The message asks for a whole-video pass with no concrete change; the words point at the "
                     f"{looks.LOOKS[whole]['label'].lower()} look. Call plan_edit, then apply_look with that look.")
    if with_frame:
        frame = None
        if base.get("video"):
            video = Path(str(base["video"]))
            head = verify._timing(base, duration).start
            frame = tools.frame_jpeg(video, head, max_side=640)
        if frame:
            frames.append(frame)
            notes.append("The attached picture is the first frame of the kept part.")
        else:
            notes.append("The frame could not be read, so no picture is attached.")

    mem_text = ""
    try:
        mem_text = memory.as_prompt(base.get("video"), root=root)
    except Exception:
        mem_text = ""
    system = prompt.build(base, duration=duration, memory_text=mem_text, with_frame=bool(frames), notes=notes)

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system}]
    for item in (history or [])[-12:]:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant") and item.get("content"):
            messages.append({"role": item["role"], "content": str(item["content"])[:4000]})
    user_msg: Dict[str, Any] = {"role": "user", "content": msg}
    if frames:
        user_msg = clients.media_message(msg, frames)
    messages.append(user_msg)

    ctx = tools.Turn(project=copy.deepcopy(base), duration=duration, roots=roots,
                     remember=(lambda text, kind: memory.remember(base.get("video"), text, root=root)))
    op_log: List[Dict[str, Any]] = []
    model = ""
    reasoning = ""
    reply = ""
    finish = ""
    for round_no in range(1, MAX_ROUNDS + 1):
        try:
            turn = chat("agent", messages, tools.schemas(), vision=True)
        except router.NoRoute as exc:
            raise AgentError(str(exc))
        except (clients.ProviderCallError, RuntimeError) as exc:
            raise AgentError(str(exc))
        model = (turn.meta or {}).get("label") or (turn.meta or {}).get("model") or model
        reasoning = (turn.meta or {}).get("reasoning") or reasoning
        if not turn.tool_calls:
            reply, finish = turn.text, turn.finish_reason
            break
        messages.append(turn.message())
        results: List[Dict[str, Any]] = []
        for call in turn.tool_calls:
            before = ctx.project
            result = tools.call(call["name"], call["arguments"], ctx)
            content = dict(result)
            images_here: List[bytes] = []
            if call["name"] == "look_at" and result.get("ok"):
                # the picture goes into a separate user message, so the model sees it as an image, not as text
                images_here = [ctx.look_images[result["image"]]]
                content.pop("image", None)
            if call["name"] == "read_captions" and result.get("captions") is not None:
                content["captions"] = result["captions"][:80]      # long lists are cut; the digest still describes all
            if result.get("ok") and ctx.project is not before:
                proof = verify.diff(before, ctx.project, [])
                op_log.append({"tool": call["name"], "ok": True, "summary": result.get("summary", ""),
                               "changed": proof["changed"], "arguments": _args(call["arguments"])})
                content["changed"] = proof["changed"]
            elif not result.get("ok"):
                op_log.append({"tool": call["name"], "ok": False, "error": result.get("error", ""),
                               "arguments": _args(call["arguments"])})
            results.append((call, content, images_here))
        for call, content, images_here in results:
            messages.append(clients.tool_result(call["id"], content, call["name"]))
            if images_here:
                messages.append(clients.media_message(f"Picture from look_at ({call['id']}):", images_here))
    if not reply.strip():
        reply = _fallback_reply(ctx, base)

    # The final check: text only, then compare what it claims with what really changed. A claim is the change key the
    # tool call actually produced ("zoom_removed:zoom:2-4-0.5"), not the tool's name: a name alone proves nothing about
    # direction (an add would "prove" a removed) and nothing about which picture or sentence it was.
    claimed = [key for c in op_log if c["ok"] for key in (c.get("changed") or [])]
    try:
        final_turn = chat("agent", messages + [{"role": "user", "content": FINAL_ASK}], tools.schemas(), tool_choice="none", vision=True)
        if final_turn.text.strip():
            reply = final_turn.text.strip()
        model = (final_turn.meta or {}).get("label") or model
    except Exception:
        pass
    # A whole-video request with nothing done: the small model sometimes answers such a request with a plan in words
    # and no tool call at all, and the person is left with the same video. The look is fixed by `looks.of`, so it is
    # applied here instead, through the same tool path (so it is checked and its change keys are proven), and the reply
    # says what happened. A question ("how would you edit this?") is left to the model.
    auto = ""
    if whole and not any(c["ok"] for c in op_log) and not _a_question(msg):
        done = tools.call("apply_look", json.dumps({"look": whole}), ctx)
        if done.get("ok"):
            op_log.append({"tool": "apply_look", "ok": True, "summary": done.get("summary", ""),
                           "changed": done.get("changed") or [], "arguments": {"look": whole}})
            auto = str(done.get("summary") or "")
            claimed = claimed + list(done.get("changed") or [])
            reply = auto or reply
        else:
            op_log.append({"tool": "apply_look", "ok": False, "error": done.get("error", ""), "arguments": {"look": whole}})

    spans = _time_claims(reply, base)
    proof = verify.diff(base, ctx.project, claimed + spans)
    honest = _honest_reply(reply, proof, base, ctx.project,
                           summaries=[c["summary"] for c in op_log if c["ok"] and c.get("summary")])
    honest = _preview_truth(honest, bool(ctx.renders))
    final = {"pass": "tool_choice=none", "claimed": claimed + spans, "draft": reply,
             "accepted": honest == reply, "not_applied": proof["not_applied"], "unexpected": proof["unexpected"],
             "preview": bool(ctx.renders)}
    if honest != reply:
        reply = honest
    if ctx.project is not base and proof["changed"]:
        try:
            memory.acceptance(base.get("video"), msg, "; ".join(c["summary"] for c in op_log if c["ok"]), root=root)
        except Exception:
            pass
    return {"reply": reply, "ops": op_log, "after": ctx.project if proof["changed"] else base,
            "verification": {"shape": verify.check(ctx.project, duration=duration, roots=roots), "diff": proof, "model": final},
            "model": model, "seconds": round(time.time() - started, 2), "trace": ctx.trace,
            "reasoning": reasoning}


FINAL_ASK = ("Now reply to the user in one or two short sentences. Call no tools. Say only what you actually changed "
             "(with times) and anything you could not do. If nothing was changed, say so plainly. A zoom lasts a few "
             "seconds: give it its own times, never one span that covers the whole video or several sentences.")


# Ways a request asks about an edit instead of asking for one; those are left to the model's answer.
_QUESTION = re.compile(r"^\s*(how|what|which|why|who|could|would|can|should|چطور|چگونه|چی|چرا|کدوم|کدام|آیا)\b", re.I)


def _a_question(message: str) -> bool:
    """True when the message asks about an edit rather than asking for one."""
    text = str(message or "").strip()
    return "?" in text or "؟" in text or bool(_QUESTION.match(text))


def _args(raw: Any) -> Dict[str, Any]:
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def _fallback_reply(ctx: tools.Turn, base: Dict[str, Any]) -> str:
    changes = [t for t in ctx.trace if t.get("ok") and t.get("summary")]
    if changes:
        return "; ".join(t["summary"] for t in changes[-4:])
    return "Nothing changed."


# Persian and Arabic-Indic digits, and the Persian decimal and thousands marks, read as the numbers the reply means:
# "۲٫۵ تا ۵ ثانیه" is 2.5 to 5, and \\d in Python matches those digits anyway, which would split ۲٫۴ into "۲" alone.
_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬", "01234567890123456789.,")


def _ascii_numbers(text: str) -> str:
    """The reply with Persian digits and separators written the way the number patterns here read them."""
    return text.translate(_FA_DIGITS)


_TIME_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds|ثانیه|ثانیه‌ها)?\s*"
    r"(?:to|until|up to|till|تا|الی|-|–|—)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds|ثانیه)?\b", re.I)

# Where one report ends and the next begins inside a sentence: a list of times, and the conjunctions that join two
# different edits in one breath.
_CLAUSE = re.compile(r"[,;،؛]|\s+(?:and|but|then|plus|و)\s+", re.I)

# Words that make a sentence about zooming at all; without one of these a time pair is about something else.
_ZOOM_WORDS = re.compile(r"zoom|close-?up|پرش|زوم|نزدیک", re.I)

# Words that make a span a report of a zoom being taken away rather than put there.
_REMOVING_WORDS = re.compile(r"remov|delet|drop|took out|take out|cut out|حذف|برداشتم|پاک", re.I)

# Words that make a sentence a report of something done. Spans are only read out of such a reply: "we have 1 to 2 zooms"
# is a count, "I added a zoom from 1 to 2 s" is a claim, and the difference is the verb, not the numbers.
_CHANGED_WORDS = re.compile(
    r"add|put|set|insert|appl|moved?|remov|delet|cut|trim|shorten|lengthen|chang|adjust|softened|stronger|"
    r"گذاشتم|اضافه|حذف|تغییر|ملایم|کوتاه|بلند|بریدم|زدودم|کم|زیاد|قرار دادم|دادم", re.I)


def _time_claims(text: str, base: Dict[str, Any]) -> List[str]:
    """Spans in the reply that say a zoom was put there or taken away ("a zoom from 10 to 13 seconds").

    Read one sentence at a time, and only from a sentence that talks about a zoom and reports something done: "the
    trim now runs from 0.5 to 7.5 s" and "there are 1 to 2 zooms" are reports about other things, and turning their
    numbers into zoom claims is what made honest replies look like lies.

    A span that names a zoom the project already had is not a claim that one was added — there the reply is reminding
    the user what is on the timeline ("the zooms at 0.4-3.2 and 4.2-7.6 are softer now"). The span has to match that
    zoom, not merely touch it: "a zoom from 2 to 4" over an old zoom at 1-3 is a new zoom, and a claim to check.
    """
    text = _ascii_numbers(str(text or ""))
    if re.search(r"nothing (was )?changed|did not change|no changes|nothing to change", text, re.I):
        return []
    had = [(float(z.get("start", 0)), float(z.get("end", 0)))
           for z in (base.get("edit") or {}).get("zooms") or [] if isinstance(z, dict)]
    out = []
    for sentence in re.split(r"(?<=[.!?؛;\n])\s+", text):
        if not _ZOOM_WORDS.search(sentence) or not _CHANGED_WORDS.search(sentence):
            continue
        # One clause at a time: "trimmed to 0.1-18.2 s and added four zooms 0.4-3.2 s" talks about a zoom, but the
        # first span belongs to the trim, and pairing them made an honest answer look like a lie.
        for clause in _CLAUSE.split(sentence):
            if not _ZOOM_WORDS.search(clause) or not _CHANGED_WORDS.search(clause):
                continue
            for a, b in _TIME_RE.findall(clause):
                fa, fb = float(a), float(b)
                if fb - fa < 0.2 or fb > 60 * 60 * 24:
                    continue
                if any(abs(za - fa) < 0.05 and abs(zb - fb) < 0.05 for za, zb in had):
                    continue
                how = "remove_zoom" if _REMOVING_WORDS.search(clause) else "add_zoom"
                claim = f"{how}:zoom:{fa:g}-{fb:g}"
                if claim not in out:
                    out.append(claim)
    return out


def _honest_reply(reply: str, proof: Dict[str, Any], base: Dict[str, Any], after: Dict[str, Any],
                  summaries: Optional[List[str]] = None) -> str:
    """The reply, unless it claims changes that did not happen: then a plain account of what really changed.

    `summaries` are the tools' own one-line accounts of what went in; when they are given, the replacement reads like
    an editor's note ("What I did: Cinematic look: kept 0.1-18.2 s, 4 zooms.") instead of counting change keys, which
    is what a person asking for a good edit should get back.
    """
    if not proof["not_applied"] and not proof["unexpected"]:
        return reply
    if reply and not proof["changed"] and re.search(r"nothing|no changes|did not|didn't|could not|couldn't|cannot|can't", reply, re.I):
        return reply
    if not proof["changed"]:
        return "Nothing was changed in the project."
    if summaries:
        done = "What I did: " + "; ".join(x.rstrip(" .") for x in summaries[:3]) + "."
        if proof["not_applied"]:
            done += " I left out the part of the description the project does not show."
        return done
    fresh = [z for z in (after.get("edit") or {}).get("zooms") or []
             if not any(_same_zoom(z, b) for b in (base.get("edit") or {}).get("zooms") or [])]
    parts = []
    if fresh:
        parts.append("added a zoom from " + _num(fresh[0].get("start")) + " s to " + _num(fresh[0].get("end")) + " s")
    others = [k for k in proof["changed"] if not k.startswith("zoom")]
    if others:
        parts.append(f"changed {len(others)} other thing{'s' if len(others) != 1 else ''} in the project")
    done = ("I " + " and ".join(parts) + ".") if parts else "I made some changes to the project."
    if proof["not_applied"]:
        done += f" Not everything the reply described was done ({len(proof['not_applied'])} claimed change(s) left no trace)."
    return done


def _same_zoom(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return abs(float(a.get("start", 0)) - float(b.get("start", 0))) < 1e-6 and abs(float(a.get("end", 0)) - float(b.get("end", 0))) < 1e-6


# A clause that says a file was written for the person to watch. Project diffs cannot catch these: a preview is a
# throwaway file, not a project change. Both sides are named — a writing word and the thing written — so a plain
# report ("the preview shows the zoom at 2 s", "I made the video faster") is not read as a claim.
_CLAIMS_FILE = re.compile(
    r"\bpreview\b[^.]{0,40}\b(rendered|ready|saved|written|created|generated|produced|exported|available|here|below|attached)\b"
    r"|\b(rendered|created|generated|produced|exported|wrote|saved)\b[^.]{0,30}\b(preview|mp4|video)\b"
    r"|\b(here|below)\b[^.]{0,20}\bpreview\b"
    r"|پیش.?نمایش[^.]{0,40}(آماده|ساختم|ساخته|تولید|گرفتم|گرفته|ذخیره|اینجا|ببین|فرستادم|بفرست|آپلود)"
    r"|(ساختم|تولید کردم|گرفتم|ذخیره کردم)[^.]{0,25}پیش.?نمایش", re.I)
# The project's own render or subtitle settings ("the preview settings are saved", "تنظیمات پیش‌نمایش"): a setting is
# not a file, and those sentences are true whatever this turn did.
_SETTINGS = re.compile(r"\bsettings?\b|تنظیمات|تنظیم", re.I)
# Words that already say it did not happen, read on the same clause as the claim: such a clause is true and stays.
# "not ready" is here on purpose ("the preview is not ready yet" is honest), "without" is not ("without sound, ready"
# still promises a file).
_SAYS_MISSING = re.compile(r"\b(could not|couldn't|cannot|can't|did not|didn't|does not|doesn't|failed|unable|no preview|"
                           r"not ready|not rendered|not created|not saved)\b|نتونستم|نشد|نکردم|نمی.?توانم|نداریم", re.I)


def _claims_file(clause: str) -> bool:
    """True when this clause promises a written file and does not also say it failed."""
    return bool(_CLAIMS_FILE.search(clause)) and not _SAYS_MISSING.search(clause) and not _SETTINGS.search(clause)


def _preview_truth(reply: str, rendered: bool) -> str:
    """Drop the part of a reply that reports a written preview when no preview was written this turn.

    The claim check proves project changes against the project, and a preview leaves no trace there; a small model
    that planned the whole turn in words happily says "rendered a preview" after calling nothing, and the person then
    looks for a file that does not exist. Only the claiming clause goes: "added a zoom and rendered a preview" keeps
    the zoom. A truth clause next to a false one is kept, so "I did not change the zoom, but the preview is ready"
    becomes "I did not change the zoom." `rendered` is whether this turn really wrote one (`Turn.renders`).
    """
    if rendered or not reply:
        return reply
    kept: List[str] = []
    for sentence in re.split(r"(?<=[.!?\n])\s+", str(reply)):
        clauses = [c.strip() for c in _CLAUSE.split(sentence) if c and c.strip()]
        if not clauses:
            continue
        if len(clauses) == 1:
            if not _claims_file(clauses[0]):
                kept.append(sentence)
            continue
        left = [c for c in clauses if not _claims_file(c)]
        if len(left) == len(clauses):
            kept.append(sentence)          # nothing to drop: the sentence is left exactly as it was written
            continue
        # "Watch it" or "ببین" alone points at the file that never appeared: a clause too short to stand on its own
        # goes with the claim it was attached to.
        left = [c for c in left if len(c.split()) >= 3]
        if left:
            said = ", ".join(c.rstrip(" .") for c in left)
            kept.append(said[0].upper() + said[1:] + ".")
    text = " ".join(s.strip() for s in kept if s.strip()).strip()
    return text or "I did not render a preview this time."


def _num(x: Any) -> str:
    return (f"{float(x):.2f}").rstrip("0").rstrip(".")
