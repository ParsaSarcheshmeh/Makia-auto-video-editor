"""Talking to AI servers over HTTP.

A `Conn` is everything needed to reach one server: address, key, extra
headers, whether to verify TLS, timeout. The router builds one from either a
saved provider or a local engine, so the feature code never cares which.

Two things here exist because of real networks:

* **Proxy bypass for local addresses.** This machine (like many) exports an
  HTTP proxy for the whole shell. Sending a request for `192.168.1.50` or
  `localhost` through it fails, so private hosts are contacted directly while
  public hosts (hosted providers) still honour the proxy settings.
* **Friendly errors.** Connection refused, wrong key and bad certificates are
  turned into one sentence a person can act on (`ProviderCallError`).
"""
from __future__ import annotations

import base64
import math
import ipaddress
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx


class ProviderCallError(RuntimeError):
    """A call to a provider failed; the message is safe and useful to show."""


@dataclass
class Conn:
    base_url: str
    api_key: str = ""
    headers: Dict[str, str] = field(default_factory=dict)
    verify_tls: bool = True
    timeout: float = 120.0
    protocol: str = "openai"
    label: str = ""
    local: bool = False   # our own engine: may receive llama.cpp-only options


def is_private_host(host: str) -> bool:
    """True for loopback, LAN and link-local addresses and plain local names."""
    host = (host or "").strip("[]").lower()
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local
    except ValueError:
        return host == "localhost" or host.endswith((".local", ".lan", ".internal", ".home.arpa")) or "." not in host


def client(conn: Conn, timeout: Optional[float] = None) -> httpx.Client:
    host = urlparse(conn.base_url).hostname or ""
    return httpx.Client(
        timeout=httpx.Timeout(timeout or conn.timeout, connect=min(15.0, timeout or conn.timeout)),
        verify=conn.verify_tls,
        trust_env=not is_private_host(host),
    )


def _headers(conn: Conn) -> Dict[str, str]:
    h = dict(conn.headers)
    if conn.api_key and not any(k.lower() == "authorization" for k in h):
        h["Authorization"] = f"Bearer {conn.api_key}"
    return h


def explain(exc: Exception, conn: Conn) -> str:
    """One actionable sentence for a failed request."""
    host = urlparse(conn.base_url).netloc
    name = conn.label or host
    if isinstance(exc, httpx.ConnectTimeout):
        return f"{name} did not answer in time. Is it switched on and on the same Wi-Fi?"
    if isinstance(exc, httpx.ReadTimeout):
        return f"{name} took too long to reply (the model may still be loading). Try again, or raise its timeout."
    if isinstance(exc, httpx.ConnectError):
        text = str(exc)
        if "CERTIFICATE" in text.upper() or "SSL" in text.upper():
            return f"{name} uses a certificate this computer does not trust. For a home server with a self-signed certificate, turn off 'Verify certificate' on the provider."
        return f"Can't reach {name}. Check the address, that the server is running, and that a firewall is not blocking it."
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        detail = _error_detail(exc.response)
        if code in (401, 403):
            return f"{name} refused the API key ({code}). Check the key on the provider."
        if code == 404:
            return f"{name} does not have that endpoint or model (404). {detail}".strip()
        if code == 429:
            return f"{name} says you are sending too many requests (429). Wait a moment."
        return f"{name} returned an error ({code}). {detail}".strip()
    return f"{name}: {exc}"


def _error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        err = data.get("error", data)
        msg = err.get("message") if isinstance(err, dict) else str(err)
        return str(msg)[:200]
    except Exception:
        return resp.text[:200]


# ─────────────────────────────────────────────────────────────
# OpenAI-style protocol
# ─────────────────────────────────────────────────────────────
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_thinking(text: str) -> str:
    """Remove reasoning blocks some models put in the answer itself."""
    text = _THINK_RE.sub("", text or "")
    if "</think>" in text:  # opening tag was consumed by the chat template
        text = text.split("</think>", 1)[1]
    return text.strip()


def list_models(conn: Conn) -> List[str]:
    try:
        # A discovery probe asks for 1.5 s; a saved provider keeps its own timeout. The old hard-coded 15 s made a
        # half-dead local port stall "Connect local Inkling" for 15 s before trying the next one.
        with client(conn, min(15.0, conn.timeout or 15.0)) as c:
            resp = c.get(conn.base_url.rstrip("/") + "/models", headers=_headers(conn))
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        raise ProviderCallError(explain(exc, conn)) from exc
    items = data.get("data") if isinstance(data, dict) else data
    ids = [str(m.get("id") or m.get("name") or m.get("model")) for m in (items or []) if isinstance(m, dict)]
    return sorted({i for i in ids if i and i != "None"})


def chat(
    conn: Conn,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    json_schema: Optional[Dict[str, Any]] = None,
    json_mode: bool = False,
    sampling: Optional[Dict[str, Any]] = None,
    think: int = 0,
    trace: Optional[List[str]] = None,
) -> str:
    """One chat completion; returns the assistant text with reasoning removed.

    `think` > 0 lets a local model reason before it answers, for at most that many tokens (they are added to
    `max_tokens`, so the answer keeps its own room); the reasoning text is appended to `trace` when one is given.
    A model that reasons by itself (hosted providers) is left alone and its reasoning is only collected.

    Structured output is requested in decreasing strictness and the first form
    the server accepts is used: a JSON schema (guaranteed shape on llama.cpp
    and OpenAI), then plain JSON mode, then just the prompt. Different servers
    reject different forms with a 400, so the ladder is walked on those.
    """
    body: Dict[str, Any] = {
        "model": model or "local", "messages": messages, "temperature": temperature,
        "max_tokens": max_tokens, "stream": False,
    }
    for key, value in (sampling or {}).items():
        body[key] = value
    if conn.local:
        body["chat_template_kwargs"] = {"enable_thinking": think > 0}
        # The budget is always sent, 0 included. Switching thinking off in the template is not enough for Gemma 4: asked for JSON
        # it still opened a thinking channel, with no limit, and a long thought used up `max_tokens` and left the answer empty
        # (measured: 195 tokens and 3.5 s for a 37-token answer; planner steps came back empty and were asked three times).
        body["thinking_budget_tokens"] = int(think)
        if think > 0:
            body["max_tokens"] = int(max_tokens) + int(think)
    formats: List[Optional[Dict[str, Any]]] = [None]
    if json_schema:
        formats = [
            {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": json_schema if conn.local else _without_bounds(json_schema)}},
            {"type": "json_object"}, None,
        ]
    elif json_mode:
        formats = [{"type": "json_object"}, None]

    last: Optional[Exception] = None
    with client(conn) as c:
        for fmt in formats:
            payload = dict(body)
            if fmt:
                payload["response_format"] = fmt
            try:
                resp = c.post(conn.base_url.rstrip("/") + "/chat/completions", json=payload, headers=_headers(conn))
                if resp.status_code in (400, 422) and fmt is not None:
                    last = httpx.HTTPStatusError("bad request", request=resp.request, response=resp)
                    continue
                resp.raise_for_status()
                data = resp.json()
                message = (data.get("choices") or [{}])[0].get("message") or {}
                if trace is not None and message.get("reasoning_content"):
                    trace.append(str(message["reasoning_content"]))
                text = message.get("content")
                if isinstance(text, list):  # some servers return content parts
                    text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
                return strip_thinking(text or "")
            except httpx.HTTPError as exc:
                raise ProviderCallError(explain(exc, conn)) from exc
    raise ProviderCallError(explain(last, conn) if last else "No answer from the provider")


# ─────────────────────────────────────────────────────────────
# Tool calling (one chat turn, with function tools)
# ─────────────────────────────────────────────────────────────
@dataclass
class ChatTurn:
    """One assistant reply that may ask for tools.

    `tool_calls` holds `{"id", "name", "arguments"}`, `arguments` being the raw JSON text the model wrote (parsed
    by the caller, which knows the tool's shape). `finish_reason` is "tool_calls", "stop", "length" ... as the
    server reports it. The assistant message to append to the history is `message()`: it is what the model itself
    said, so the server sees its own tool_calls echoed back exactly.
    """
    text: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def message(self) -> Dict[str, Any]:
        msg: Dict[str, Any] = {"role": "assistant", "content": self.text or None}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in self.tool_calls]
        return msg


def chat_tools(
    conn: Conn,
    model: str,
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    *,
    tool_choice: Optional[Any] = "auto",
    temperature: float = 0.2,
    max_tokens: int = 2048,
    sampling: Optional[Dict[str, Any]] = None,
    trace: Optional[List[str]] = None,
) -> ChatTurn:
    """One chat completion that offers `tools` (OpenAI function-tool shape) and returns a `ChatTurn`.

    `tool_choice` is "auto", "none", "required" or `{"type": "function", "function": {"name": ...}}`. A server that
    refuses the tool fields (400/422) is asked once more without them, so the caller still gets prose instead of an
    error; the answer then simply has no tool calls. Reasoning text goes to `trace` like `chat` does.
    """
    body: Dict[str, Any] = {
        "model": model or "local", "messages": messages, "temperature": temperature,
        "max_tokens": max_tokens, "stream": False, "tools": tools, "tool_choice": tool_choice if tools else "none",
    }
    for key, value in (sampling or {}).items():
        body[key] = value
    if conn.local:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    last: Optional[Exception] = None
    with client(conn) as c:
        for payload in (body, {k: v for k, v in body.items() if k not in ("tools", "tool_choice")}):
            try:
                resp = c.post(conn.base_url.rstrip("/") + "/chat/completions", json=payload, headers=_headers(conn))
                if resp.status_code in (400, 422) and "tools" in payload:
                    last = httpx.HTTPStatusError("bad request", request=resp.request, response=resp)
                    continue
                resp.raise_for_status()
                data = resp.json()
            except httpx.HTTPError as exc:
                raise ProviderCallError(explain(exc, conn)) from exc
            return _parse_turn(data, trace)
    raise ProviderCallError(explain(last, conn) if last else "No answer from the provider")


def _parse_turn(data: Dict[str, Any], trace: Optional[List[str]]) -> ChatTurn:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    if trace is not None and message.get("reasoning_content"):
        trace.append(str(message["reasoning_content"]))
    text = message.get("content")
    if isinstance(text, list):
        text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    calls: List[Dict[str, Any]] = []
    for i, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function") or {}
        if not fn.get("name"):
            continue
        args = fn.get("arguments")
        calls.append({"id": str(call.get("id") or f"call_{i}"), "name": str(fn["name"]),
                      "arguments": args if isinstance(args, str) else json.dumps(args or {})})
    return ChatTurn(text=strip_thinking(text or ""), tool_calls=calls, finish_reason=str(choice.get("finish_reason") or ""),
                    meta={"model": data.get("model", ""), "usage": data.get("usage") or {}})


def tool_result(call_id: str, content: Any, name: str = "") -> Dict[str, Any]:
    """The `tool` message that answers one tool_call (content is JSON text; anything else is encoded)."""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, default=str)
    msg: Dict[str, Any] = {"role": "tool", "tool_call_id": call_id, "content": content}
    if name:
        msg["name"] = name
    return msg


_BOUNDS = {"maxLength", "minLength", "maxItems", "minItems"}


def _without_bounds(schema: Any) -> Any:
    """The schema without size limits. llama.cpp turns `maxLength` / `maxItems` into hard grammar limits (a small model cannot ramble past
    them, so its JSON is never cut off by `max_tokens`), but strict hosted APIs may reject them, so they are only sent to local engines."""
    if isinstance(schema, dict):
        return {k: _without_bounds(v) for k, v in schema.items() if k not in _BOUNDS}
    if isinstance(schema, list):
        return [_without_bounds(v) for v in schema]
    return schema


def media_message(prompt: str, jpeg_images: Optional[List[bytes]] = None, wav_clips: Optional[List[bytes]] = None) -> Dict[str, Any]:
    """A user message holding text, pictures and short sound clips (OpenAI content parts).

    Audio goes as `input_audio` (base64 WAV); llama-server accepts it when the model
    was started with a projector that has an audio encoder, such as LFM3-Omni.
    """
    parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for raw in jpeg_images or []:
        b64 = base64.b64encode(raw).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    for raw in wav_clips or []:
        parts.append({"type": "input_audio", "input_audio": {"data": base64.b64encode(raw).decode("ascii"), "format": "wav"}})
    return {"role": "user", "content": parts}


def image_message(prompt: str, jpeg_images: List[bytes]) -> Dict[str, Any]:
    """A user message holding text plus pictures, in the OpenAI vision format."""
    return media_message(prompt, jpeg_images)


def choice_probs(conn: Conn, model: str, messages: List[Dict[str, Any]], letters: str, *, sampling: Optional[Dict[str, Any]] = None) -> List[float]:
    """Probability of each option letter, read from the first answer token's log-probabilities.

    This is the "decision model" readout: nothing is generated, the model is asked to start its
    answer with one letter and we look at how likely each allowed letter was, then renormalise
    over just those letters. A server that does not return log-probabilities falls back to the
    letter it chose, as a probability of 1.0 (callers treat that as "no calibration available").
    """
    body: Dict[str, Any] = {"model": model or "local", "messages": messages, "temperature": 0.0, "max_tokens": 1,
                            "stream": False, "logprobs": True, "top_logprobs": 20}
    for key, value in (sampling or {}).items():
        if key not in ("top_p", "top_k"):
            body[key] = value
    if conn.local:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    try:
        with client(conn) as c:
            resp = c.post(conn.base_url.rstrip("/") + "/chat/completions", json=body, headers=_headers(conn))
            resp.raise_for_status()
            choice = (resp.json().get("choices") or [{}])[0]
    except httpx.HTTPError as exc:
        raise ProviderCallError(explain(exc, conn)) from exc
    content = (choice.get("logprobs") or {}).get("content") or []
    top = (content[0].get("top_logprobs") if content else None) or []
    seen: Dict[str, float] = {}
    for item in top:
        token = str(item.get("token", "")).strip()
        if token in letters and token not in seen:
            seen[token] = float(item.get("logprob", -30.0))
    if not seen:
        picked = str((choice.get("message") or {}).get("content", "")).strip()[:1]
        if picked in letters:
            return [1.0 if letter == picked else 0.0 for letter in letters]
        raise ProviderCallError("The model did not answer with one of the options")
    peak = max(seen.values())
    weights = [math.exp(seen.get(letter, -30.0) - peak) for letter in letters]
    total = sum(weights) or 1.0
    return [w / total for w in weights]


def transcribe(conn: Conn, model: str, wav: Path, language: Optional[str]) -> Dict[str, Any]:
    """OpenAI `/audio/transcriptions` with word and segment timestamps.

    Works with OpenAI, Groq, whisper.cpp's server, faster-whisper-server /
    speaches and LocalAI. Servers that return only `text` (no timestamps) give
    an empty `words` list and the caller decides what to do.
    """
    # A repeated field is sent as a list value: httpx turns it into two form parts.
    data: Dict[str, Any] = {"model": model or "whisper-1", "response_format": "verbose_json",
                            "timestamp_granularities[]": ["word", "segment"]}
    if language and language != "auto":
        data["language"] = language
    try:
        with client(conn, max(conn.timeout, 300)) as c, open(wav, "rb") as fh:
            resp = c.post(conn.base_url.rstrip("/") + "/audio/transcriptions", data=data,
                          files={"file": (wav.name, fh, "audio/wav")}, headers=_headers(conn))
            resp.raise_for_status()
            out = resp.json()
    except httpx.HTTPError as exc:
        raise ProviderCallError(explain(exc, conn)) from exc
    words = [{"text": str(w.get("word", "")).strip(), "start": float(w.get("start", 0)), "end": float(w.get("end", 0))}
             for w in out.get("words", []) if str(w.get("word", "")).strip()]
    segments = [{"text": str(s.get("text", "")).strip(), "start": float(s.get("start", 0)), "end": float(s.get("end", 0))}
                for s in out.get("segments", [])]
    return {"language": out.get("language") or language or "", "duration": float(out.get("duration") or 0),
            "text": out.get("text", ""), "words": words, "segments": segments}


def openai_image(conn: Conn, model: str, prompt: str, width: int, height: int) -> bytes:
    """OpenAI `/images/generations` returning one picture as PNG/JPEG bytes."""
    body = {"model": model or "", "prompt": prompt, "n": 1, "size": f"{width}x{height}", "response_format": "b64_json"}
    try:
        with client(conn, max(conn.timeout, 300)) as c:
            resp = c.post(conn.base_url.rstrip("/") + "/images/generations", json=body, headers=_headers(conn))
            if resp.status_code in (400, 422):  # some servers reject response_format
                body.pop("response_format")
                resp = c.post(conn.base_url.rstrip("/") + "/images/generations", json=body, headers=_headers(conn))
            resp.raise_for_status()
            item = (resp.json().get("data") or [{}])[0]
            if item.get("b64_json"):
                return base64.b64decode(item["b64_json"])
            url = item.get("url", "")
            # Only follow a picture URL on the provider's own host.
            if url and urlparse(url).netloc == urlparse(conn.base_url).netloc:
                got = c.get(url, headers=_headers(conn))
                got.raise_for_status()
                return got.content
    except httpx.HTTPError as exc:
        raise ProviderCallError(explain(exc, conn)) from exc
    raise ProviderCallError("The provider returned no image")


# ─────────────────────────────────────────────────────────────
# Stable Diffusion WebUI (AUTOMATIC1111 / Forge)
# ─────────────────────────────────────────────────────────────
def a1111_image(conn: Conn, prompt: str, negative: str, width: int, height: int, steps: int, cfg: float, seed: int) -> bytes:
    body = {"prompt": prompt, "negative_prompt": negative, "width": width, "height": height,
            "steps": steps, "cfg_scale": cfg, "seed": seed, "batch_size": 1}
    try:
        with client(conn, max(conn.timeout, 600)) as c:
            resp = c.post(conn.base_url.rstrip("/") + "/sdapi/v1/txt2img", json=body, headers=_headers(conn))
            resp.raise_for_status()
            images = resp.json().get("images") or []
    except httpx.HTTPError as exc:
        raise ProviderCallError(explain(exc, conn)) from exc
    if not images:
        raise ProviderCallError("The provider returned no image")
    return base64.b64decode(images[0].split(",", 1)[-1])


# ─────────────────────────────────────────────────────────────
# Testing a connection
# ─────────────────────────────────────────────────────────────
def probe(conn: Conn) -> Dict[str, Any]:
    """Check a provider is reachable and report what it offers. Never raises."""
    started = time.time()
    try:
        if conn.protocol == "openai":
            models = list_models(conn)
            return {"ok": True, "ms": int((time.time() - started) * 1000), "models": models[:200],
                    "message": f"Connected, {len(models)} model{'s' if len(models) != 1 else ''} available"}
        if conn.protocol == "acestep":
            with client(conn, 15) as c:
                resp = c.get(conn.base_url.rstrip("/") + "/props", headers=_headers(conn))
                resp.raise_for_status()
                models = resp.json().get("models", {})
            return {"ok": True, "ms": int((time.time() - started) * 1000),
                    "models": sorted(models.get("dit", []) + models.get("lm", [])),
                    "message": f"Connected to ACE-Step, {len(models.get('dit', []))} music model(s)"}
        if conn.protocol == "a1111":
            with client(conn, 15) as c:
                resp = c.get(conn.base_url.rstrip("/") + "/sdapi/v1/sd-models", headers=_headers(conn))
                resp.raise_for_status()
                names = [m.get("title") or m.get("model_name") for m in resp.json()]
            return {"ok": True, "ms": int((time.time() - started) * 1000), "models": [n for n in names if n][:100],
                    "message": "Connected to Stable Diffusion WebUI"}
    except ProviderCallError as exc:
        return {"ok": False, "ms": int((time.time() - started) * 1000), "models": [], "message": str(exc)}
    except httpx.HTTPError as exc:
        return {"ok": False, "ms": int((time.time() - started) * 1000), "models": [], "message": explain(exc, conn)}
    return {"ok": False, "ms": 0, "models": [], "message": f"Unknown protocol {conn.protocol}"}


def parse_json_loose(text: str) -> Any:
    """Parse the JSON in a model's reply, tolerating code fences and chatter.

    Small models often wrap JSON in ```json fences or add a sentence around it.
    Take the outermost {...} or [...] and parse that.
    """
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    spans = []
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if start != -1 and end > start:
            spans.append((start, end))
    # Try whichever bracket opens first: a reply that is an array of objects
    # starts with "[" even though it contains "{" later.
    for start, end in sorted(spans):
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            continue
    return json.loads(text)
