"""OpenAI-compatible chat client: streaming, retries, tool-call assembly, capability probing.

Works with vLLM, Ollama, LM Studio, llama.cpp server, OpenRouter, Groq, DeepSeek, OpenAI...

It speaks the protocol directly over httpx (the same HTTP library the OpenAI SDK uses) instead of through
the SDK: importing the SDK took ~1.7 s and its lazily imported resources another ~1 s on the first request,
most of MUYAH-CODE's startup time and a good part of its memory, for what is one JSON POST and a stream of
server-sent events.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from muyah_code.llm.models import is_billing_error, is_context_overflow, is_tools_unsupported

THINK_RE = re.compile(r"<think>([\s\S]*?)(?:</think>|$)")


def limit_headers(headers) -> dict:
    """The rate-limit related headers of a response (what /usage shows about the provider's limits)."""
    out = {}
    for k, v in dict(headers or {}).items():
        low = k.lower()
        if "ratelimit" in low or low == "retry-after":
            out[low] = v
    return out


ENDPOINT_KEY = "_endpoint"  # on assistant messages whose tool calls carry provider fields


STANDARD_TOOL_CALL_KEYS = {"index", "id", "type", "function"}


def _extra_fields(tool_call: dict) -> dict:
    """A tool call's non-standard fields (the server's own additions, e.g. Gemini's thought signature)."""
    return {k: v for k, v in (tool_call or {}).items() if k not in STANDARD_TOOL_CALL_KEYS and v is not None}


def _merge(into: dict, new: dict) -> None:
    """Merge streamed pieces of provider fields (nested dicts merge; strings from later chunks append)."""
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(into.get(k), dict):
            _merge(into[k], v)
        elif isinstance(v, str) and isinstance(into.get(k), str) and into[k] != v:
            into[k] += v
        else:
            into[k] = v


class LLMError(Exception):
    """kind: rate_limit | server | network | timeout (worth trying another provider) | other."""

    def __init__(self, message: str = "", kind: str = "other"):
        super().__init__(message)
        self.kind = kind


class HTTPStatusFailure(Exception):
    """The server answered with an error status (or sent an error inside the stream)."""

    def __init__(self, status_code: int, body, headers=None):
        self.status_code = status_code
        self.body = body if isinstance(body, dict) else {"message": str(body or "")}
        self.headers = headers or {}
        err = self.body.get("error")
        self.message = self.body.get("message") or (err.get("message", "") if isinstance(err, dict) else str(err or ""))
        super().__init__(f"HTTP {status_code}: {self.message or self.body}")


def error_kind(e: BaseException) -> str:
    if isinstance(e, HTTPStatusFailure):
        return "rate_limit" if e.status_code == 429 else "server" if e.status_code >= 500 else "other"
    if isinstance(e, httpx.TimeoutException):
        return "timeout"
    if isinstance(e, httpx.HTTPError):
        return "network"
    return "other"


class RequestStopped(Exception):
    """The caller gave the request up (Ctrl+C) while its reply was streaming; the connection is closed."""


class ToolsUnsupportedError(LLMError):
    """The server rejected the `tools` parameter (e.g. vLLM without --enable-auto-tool-choice)."""


class ContextOverflowError(LLMError):
    """The prompt does not fit the model's context window."""


@dataclass
class ToolCall:
    name: str
    arguments: dict | None
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:12])
    raw_arguments: str = ""
    parse_error: str | None = None
    # provider fields to send back unchanged with this call, e.g. Gemini's
    # {"extra_content": {"google": {"thought_signature": "..."}}} (required for its next request)
    extra: dict = field(default_factory=dict)

    def signature(self) -> str:
        return self.name + ":" + json.dumps(self.arguments, sort_keys=True, default=str)


@dataclass
class AssistantMessage:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    # provider-private data to replay with this message (keys start with "_"; stripped for other providers)
    raw: dict = field(default_factory=dict)
    # the reply was stopped while it streamed because it kept repeating itself (finish_reason is then "length")
    repeated: bool = False

    def to_message(self) -> dict:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        msg.update(self.raw)
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": replay_arguments(tc.raw_arguments, None if tc.parse_error else tc.arguments),
                    },
                    **tc.extra,
                }
                for tc in self.tool_calls
            ]
        return msg


def estimate_tokens(obj: Any) -> int:
    """Cheap, model-agnostic token estimate (~3.5 chars/token for code-heavy text)."""
    if isinstance(obj, str):
        text = obj
    else:
        text = json.dumps(obj, default=str, ensure_ascii=False)
    return int(len(text) / 3.5) + 1


def parse_arguments(raw: str) -> tuple[dict | None, str | None]:
    raw = (raw or "").strip()
    if not raw:
        return {}, None
    try:
        val = json.loads(raw)
    except json.JSONDecodeError as e:
        # Some models wrap arguments in code fences or add trailing junk; take the first JSON object.
        try:
            start = raw.index("{")
            val, _ = json.JSONDecoder().raw_decode(raw[start:])
        except (ValueError, json.JSONDecodeError):
            return None, f"arguments are not valid JSON: {e}"
    if isinstance(val, str):  # double-encoded
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            return None, "arguments are a string, expected a JSON object"
    if not isinstance(val, dict):
        return None, f"arguments must be a JSON object, got {type(val).__name__}"
    return val, None


def salvage_arguments(raw: str) -> tuple[dict, str | None]:
    """What is left of tool-call arguments that stop mid-way (the model hit its output limit while writing
    them): every complete field, plus the text of the string that was being written when the output stopped.
    Returns (fields, name of that unfinished field or None); ({}, None) when nothing is usable."""
    text = (raw or "").lstrip()
    fields: dict = {}
    if not text.startswith("{"):
        return fields, None
    decoder = json.JSONDecoder(strict=False)
    pos, end = 1, len(text)

    def skip(chars: str) -> None:
        nonlocal pos
        while pos < end and text[pos] in chars:
            pos += 1

    while True:
        skip(" \t\r\n,")
        if pos >= end or text[pos] != '"':
            return fields, None
        try:
            key, pos = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            return fields, None                      # stopped inside a field's name
        skip(" \t\r\n")
        if pos >= end or text[pos] != ":":
            return fields, None
        pos += 1
        skip(" \t\r\n")
        if pos >= end:
            return fields, None
        try:
            value, after = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            if text[pos] != '"':
                return fields, None
            fields[key] = _unfinished_string(text[pos + 1:])
            return fields, key
        if after >= end and isinstance(value, (int, float)) and not isinstance(value, bool):
            return fields, None                      # a number at the very end may itself be cut short
        fields[key] = value
        pos = after


def _unfinished_string(body: str) -> str:
    """The text of a JSON string that has no closing quote, without an escape the cut left half-written."""
    for drop in range(12):                           # at most "\ud83d\ude0": half of a two-part character
        try:
            text = json.loads('"' + body[:len(body) - drop] + '"', strict=False)
        except json.JSONDecodeError:
            continue
        return text[:-1] if text and "\ud800" <= text[-1] <= "\udbff" else text
    return ""


def replay_arguments(raw, parsed: dict | None = None) -> str:
    """A tool call's arguments as they can be sent back to a server: always one JSON object.

    Servers parse the arguments of every call in the conversation (llama.cpp answers HTTP 500 "Failed to parse
    tool call arguments as JSON" otherwise), so a call the output limit cut off mid-string would fail that
    request and every one after it. Such a call is replaced by its short complete fields and a note; the text
    it was writing is left out (it is incomplete, and it would only fill the context)."""
    if not isinstance(raw, str):
        return json.dumps(raw if isinstance(raw, dict) else parsed or {})
    try:
        if isinstance(json.loads(raw), dict):
            return raw
    except json.JSONDecodeError:
        pass
    if isinstance(parsed, dict):
        return json.dumps(parsed)
    fields, unfinished = salvage_arguments(raw)
    kept, left_out = {}, []
    for key, value in fields.items():
        if isinstance(value, str) and (key == unfinished or len(value) > 200):
            left_out.append(f"{key} ({len(value):,} characters)")
        elif isinstance(value, (str, int, float, bool)) or value is None:
            kept[key] = value
        else:
            left_out.append(key)
    if raw.strip():
        kept["_note"] = ("these arguments were not valid JSON (cut off by the output limit?), so the call did not "
                         "run as written" + (f"; left out here: {', '.join(left_out)}" if left_out else ""))
    return json.dumps(kept)


def repeated_block(text: str) -> int:
    """Length of the block `text` ends with over and over, 0 when it does not: at least six copies in a row
    that together span 1,500 characters or more.

    That is what a model stuck in a loop streams (the same lines, the same list items, blank lines) until
    its output limit: minutes of generation for nothing. A few copies, similar-but-different lines and short
    runs like a row of dashes are normal text and are left alone."""
    tail = text[-8000:]
    n = len(tail)
    if n < 1500:
        return 0
    probe, end = tail[-48:], n - 1
    for _ in range(40):
        # Every earlier place the last 48 characters appear is a candidate for the length of the loop. The
        # nearest one is often not it: in a list wrapped over several lines the same items come back inside
        # a line too (the reply this was written for repeated every 77 characters there, and every 401 as a whole).
        at = tail.rfind(probe, 0, end)
        if at < 0:
            return 0
        unit = n - 48 - at
        span = unit * -(-250 // unit)            # short units (one line, one item): compare longer stretches
        if span * 6 > n:
            return 0                             # anything farther back leaves no room for six copies
        block = tail[n - span:]
        if all(tail[n - span * k: n - span * (k - 1)] == block for k in range(2, 7)):
            return unit
        end = at + 47
    return 0


class _RepeatWatch:
    """Watches each stream of one reply (text, reasoning, every tool call) for a loop."""

    STEP = 400                                   # look again after this many new characters

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.tails: dict = {}
        self.unseen: dict = {}

    def feed(self, key, piece: str) -> bool:
        """True when the stream `key` now ends in a loop."""
        if not self.enabled or not piece:
            return False
        self.tails[key] = (self.tails.get(key, "") + piece)[-8000:]
        self.unseen[key] = self.unseen.get(key, 0) + len(piece)
        if self.unseen[key] < self.STEP:
            return False
        self.unseen[key] = 0
        return repeated_block(self.tails[key]) > 0


def split_think(text: str) -> tuple[str, str]:
    """Separate <think>...</think> reasoning (Qwen3, DeepSeek-R1) from the visible answer."""
    if "<think>" not in text:
        return text, ""
    reasoning = "\n".join(m.strip() for m in THINK_RE.findall(text))
    visible = THINK_RE.sub("", text).strip()
    return visible, reasoning


class _ThinkFilter:
    """Streams visible text while holding back <think> blocks."""

    def __init__(self, on_text: Callable[[str], None] | None, on_reasoning: Callable[[str], None] | None):
        self.on_text = on_text
        self.on_reasoning = on_reasoning
        self.buf = ""
        self.inside = False

    def feed(self, chunk: str) -> None:
        self.buf += chunk
        while self.buf:
            tag = "</think>" if self.inside else "<think>"
            idx = self.buf.find(tag)
            if idx == -1:
                # keep a tail that could be the start of a tag
                keep = len(tag) - 1
                emit, self.buf = (self.buf[:-keep], self.buf[-keep:]) if len(self.buf) > keep else ("", self.buf)
                self._emit(emit)
                return
            self._emit(self.buf[:idx])
            self.buf = self.buf[idx + len(tag):]
            self.inside = not self.inside

    def flush(self) -> None:
        self._emit(self.buf)
        self.buf = ""

    def _emit(self, text: str) -> None:
        if not text:
            return
        cb = self.on_reasoning if self.inside else self.on_text
        if cb:
            cb(text)


CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def printable(value):
    """Strip NUL and other control bytes from anything sent to a model (tabs and newlines stay).

    A single zero byte anywhere - a binary file that slipped past the text check, command output, a file a
    full disk left zero-padded - makes providers reject the whole request ("NUL bytes are not supported in
    prompts"), and it would keep failing until that message was compacted away."""
    if isinstance(value, str):
        return CONTROL.sub("", value) if CONTROL.search(value) else value
    if isinstance(value, dict):
        return {k: printable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [printable(v) for v in value]
    return value


def _retryable(e: BaseException) -> bool:
    return isinstance(e, httpx.HTTPError) or (isinstance(e, HTTPStatusFailure) and
                                             (e.status_code == 429 or e.status_code >= 500))


def _retry_limit(e: BaseException, configured: int) -> int:
    """How many more times to try. A request that waited out its whole timeout, a tunnel that gave up after
    100 silent seconds (524, 522, 504) and a plain server error (500) mostly fail the same way again, and
    every attempt can cost minutes (a 524 retried three times took 9 minutes each in real logs): once more
    only. A refused connection, 429, 502 and 503 fail fast and often pass on a later try: the full count."""
    slow_or_repeatable = (getattr(e, "status_code", None) in (500, 504, 522, 524)
                          or isinstance(e, httpx.ReadTimeout))
    return min(1, configured) if slow_or_repeatable else configured


def make_client(cfg):
    """The right client for the configured API: native Claude, or any OpenAI-compatible server."""
    if (cfg.get("api") or "openai") == "anthropic":
        from muyah_code.llm.anthropic_client import AnthropicClient

        return AnthropicClient.from_config(cfg)
    return LLMClient.from_config(cfg)


class LLMClient:
    api = "openai"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "none",
        temperature: float = 0.2,
        max_tokens: int = 4096,
        timeout: float = 300,
        stream: bool = True,
        extra_headers: dict | None = None,
        max_retries: int = 3,
        min_request_interval: float = 0.0,
        extra_body: dict | None = None,
        repeat_guard: bool = True,
    ):
        self.base_url = base_url
        self.model = model
        # stop a streamed reply that repeats itself instead of letting it run to the output limit
        self.repeat_guard = repeat_guard
        # settings only this server understands, sent with every request: sampling (top_k, min_p,
        # presence_penalty...), llama.cpp's {"chat_template_kwargs": {"enable_thinking": false}}, colibri's cache_slot
        self.extra_body = dict(extra_body or {})
        # services that allow one request every N seconds (the free trial): wait out the gap instead of failing
        self.min_request_interval = float(min_request_interval or 0)
        self._last_request_at = 0.0
        self.api_key = api_key or "none"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.stream = stream
        self.extra_headers = extra_headers or {}
        self.max_retries = max_retries
        # called with "sent" when a request leaves and "first_token" when the reply starts (live view)
        self.on_status: Callable[[str], None] | None = None
        self.limits: dict = {}        # rate-limit headers of the last response (see /usage)
        self.limits_at = 0.0
        # called after every successful request: (client, purpose, usage dict, seconds) -> usage accounting
        self.on_call: Callable[[Any, str, dict, float], None] | None = None
        # timeout <= 0 means "wait as long as it takes": huge models on CPU/NVMe streaming (e.g. colibri)
        # can spend many minutes on prefill before the first token arrives.
        http_timeout = httpx.Timeout(None, connect=30.0) if timeout <= 0 else httpx.Timeout(timeout, connect=30.0)
        self._http = httpx.Client(timeout=http_timeout, headers={
            "Authorization": f"Bearer {self.api_key}", "X-Title": "MUYAH-CODE", "User-Agent": "MUYAH-CODE",
            **self.extra_headers})
        self.total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "requests": 0}

    @classmethod
    def from_config(cls, cfg) -> LLMClient:
        return cls(
            base_url=cfg["base_url"],
            model=cfg["model"],
            api_key=cfg.get("api_key", "none"),
            temperature=float(cfg.get("temperature", 0.2)),
            max_tokens=int(cfg.get("max_tokens", 4096)),
            timeout=float(cfg.get("request_timeout", 300)),
            stream=bool(cfg.get("stream", True)),
            extra_headers=cfg.get("extra_headers") or {},
            min_request_interval=float(cfg.get("min_request_interval", 0) or 0),
            extra_body=cfg.get("extra_body") or {},
            repeat_guard=bool(cfg.get("repeat_guard", True)),
        )

    def _pace(self) -> None:
        if self.min_request_interval <= 0:
            return
        wait = self._last_request_at + self.min_request_interval - time.monotonic()
        if wait > 0:
            if getattr(self, "on_status", None) is not None:
                self.on_status("pacing")
            time.sleep(wait)
        self._last_request_at = time.monotonic()

    # ------------------------------------------------------------------ discovery

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + "/" + path

    def list_models(self, timeout: float = 15.0) -> list[dict]:
        resp = self._http.get(self._url("models"), timeout=timeout)
        if resp.status_code >= 400:
            raise HTTPStatusFailure(resp.status_code, _json_or_text(resp), resp.headers)
        data = resp.json()
        return [m for m in (data.get("data") if isinstance(data, dict) else data) or [] if isinstance(m, dict)]

    def probe_context_window(self, timeout: float = 10.0) -> int | None:
        """vLLM reports max_model_len, OpenRouter context_length, llama.cpp n_ctx."""
        try:
            models = self.list_models(timeout=timeout)
        except Exception:
            return None
        for m in models:
            if m.get("id") != self.model:
                continue
            for key in ("max_model_len", "context_length", "context_window", "n_ctx", "max_context_length"):
                val = m.get(key) or (m.get("meta") or {}).get(key)
                if isinstance(val, int) and val > 0:
                    return val
        return None

    # ------------------------------------------------------------------ chat

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        purpose: str = "main",
        tool_choice: str | None = None,
        on_tool_call: Callable[[str, str, int], None] | None = None,
        stopped: Callable[[], bool] | None = None,
    ) -> AssistantMessage:
        """purpose says what the call is for (main, subagent:<type>, compact, reflect...) in the usage log.
        on_tool_call(name, arguments so far, characters just added): a tool call as it is being written.
        stopped(): True once the caller has given the request up; the stream is then closed at its next line
        (raises RequestStopped), which also stops the server generating a reply nobody will read."""
        started = time.monotonic()
        messages = [self._outgoing(m) for m in messages]
        kwargs: dict[str, Any] = {
            **getattr(self, "extra_body", {}),       # first: it can add settings, never replace the request itself
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"

        attempt = 0
        shrunk = False
        while True:
            attempt += 1
            try:
                self._pace()
                if self.stream:
                    result = self._chat_stream(kwargs, on_text, on_reasoning, on_tool_call, stopped)
                else:
                    result = self._chat_once(kwargs, on_text, on_reasoning)
                self.total_usage["requests"] += 1
                for k in ("prompt_tokens", "completion_tokens"):
                    self.total_usage[k] += int(result.usage.get(k) or 0)
                if self.on_call is not None:
                    self.on_call(self, purpose, result.usage, time.monotonic() - started)
                return result
            except (HTTPStatusFailure, httpx.HTTPError) as e:
                status = getattr(e, "status_code", None)
                if status == 400:
                    msg = str(e).lower()
                    if is_billing_error(msg):
                        raise LLMError(self._billing_message(e)) from e
                    if is_context_overflow(msg):
                        if kwargs.get("max_tokens", 0) > 1024 and not shrunk:
                            # Often prompt + max_tokens > window: a smaller completion budget fits.
                            kwargs["max_tokens"] = max(1024, kwargs["max_tokens"] // 2)
                            shrunk = True
                            continue
                        raise ContextOverflowError(self._describe(e)) from e
                    if tools and is_tools_unsupported(msg):
                        raise ToolsUnsupportedError(str(e)) from e
                    raise LLMError(self._describe(e)) from e
                if status == 404:
                    raise LLMError(self._describe(e) + self._model_hint()) from e
                if status == 401:
                    raise LLMError(f"Authentication failed ({status}). Check api_key for {self.base_url}.") from e
                if status == 402 or is_billing_error(str(e)):   # e.g. OpenAI 429 insufficient_quota
                    raise LLMError(self._billing_message(e)) from e
                if _retryable(e):
                    if attempt > _retry_limit(e, self.max_retries):
                        raise LLMError(self._describe(e), kind=error_kind(e)) from e
                    time.sleep(max(min(2 ** attempt, 20), self.min_request_interval))
                    continue
                raise LLMError(self._describe(e), kind=error_kind(e)) from e

    def _post(self, body: dict) -> dict:
        """One non-streaming chat completion: the parsed JSON body."""
        if self.on_status:
            self.on_status("sent")
        resp = self._http.post(self._url("chat/completions"), json=body)
        self._remember_limits(resp.headers)
        data = _json_or_text(resp)
        if resp.status_code >= 400:
            raise HTTPStatusFailure(resp.status_code, data, resp.headers)
        if isinstance(data, dict) and data.get("error") and not data.get("choices"):
            raise HTTPStatusFailure(500, data, resp.headers)
        return data if isinstance(data, dict) else {}

    def _events(self, body: dict, stopped: Callable[[], bool] | None = None):
        """A streaming chat completion: yields each server-sent event's JSON."""
        if self.on_status:
            self.on_status("sent")
        with self._http.stream("POST", self._url("chat/completions"), json=body) as resp:
            self._remember_limits(resp.headers)
            if resp.status_code >= 400:
                resp.read()
                raise HTTPStatusFailure(resp.status_code, _json_or_text(resp), resp.headers)
            for line in resp.iter_lines():
                # Checked on every line, empty keep-alives included: colibri sends nothing else while it
                # writes a tool call, and a request given up there used to stay open until the server was
                # done, so the engine went on generating and the user's next prompt waited behind it.
                if stopped is not None and stopped():
                    raise RequestStopped()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return
                if not payload:
                    continue
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("error") and not event.get("choices"):
                    err = event["error"]
                    code = err.get("code") if isinstance(err, dict) else None
                    raise HTTPStatusFailure(code if isinstance(code, int) and code >= 400 else 500, event)
                yield event

    def _remember_limits(self, headers) -> None:
        found = limit_headers(headers)
        if found:
            self.limits, self.limits_at = found, time.time()

    def _chat_once(self, kwargs, on_text, on_reasoning) -> AssistantMessage:
        resp = self._post(kwargs)
        choices = resp.get("choices") or []
        if not choices:
            raise LLMError("Server returned no choices")
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        visible, think = split_think(content)
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "") + think
        if on_reasoning and reasoning:
            on_reasoning(reasoning)
        if on_text and visible:
            on_text(visible)
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            raw = fn.get("arguments") or ""
            raw = raw if isinstance(raw, str) else json.dumps(raw)
            args, err = parse_arguments(raw)
            call = ToolCall(name=fn.get("name") or "", arguments=args, raw_arguments=raw, parse_error=err,
                            extra=_extra_fields(tc))
            if tc.get("id"):
                call.id = tc["id"]
            calls.append(call)
        return self._tag(AssistantMessage(visible, reasoning, calls, choice.get("finish_reason"),
                                          resp.get("usage") or {}))

    def _chat_stream(self, kwargs, on_text, on_reasoning, on_tool_call=None, stopped=None) -> AssistantMessage:
        kwargs = {**kwargs, "stream": True, "stream_options": {"include_usage": True}}
        stream = self._events(kwargs, stopped)
        try:
            first_event = next(stream, None)
        except HTTPStatusFailure as e:
            if e.status_code == 400 and "stream_options" in str(e):   # an older server without usage in streams
                kwargs.pop("stream_options")
                stream = self._events(kwargs, stopped)
                first_event = next(stream, None)
            else:
                raise
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        pending: dict[int, dict] = {}
        finish = None
        usage: dict = {}

        def rec_reasoning(t: str) -> None:
            reasoning_parts.append(t)
            if on_reasoning:
                on_reasoning(t)

        def rec_text(t: str) -> None:
            text_parts.append(t)
            if on_text:
                on_text(t)

        filt = _ThinkFilter(rec_text, rec_reasoning)
        watch = _RepeatWatch(getattr(self, "repeat_guard", True))
        looping = False

        def chunks():
            if first_event is not None:
                yield first_event
            yield from stream

        try:
            first = True
            for chunk in chunks():
                if first and self.on_status:
                    first = False
                    self.on_status("first_token")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta")
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                if not delta:
                    continue
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if r:
                    rec_reasoning(r)
                    looping = watch.feed("reasoning", r) or looping
                if delta.get("content"):
                    filt.feed(delta["content"])
                    looping = watch.feed("text", delta["content"]) or looping
                for tcd in delta.get("tool_calls") or []:
                    idx = tcd.get("index") if tcd.get("index") is not None else len(pending)
                    slot = pending.setdefault(idx, {"id": None, "name": "", "args": "", "extra": {}})
                    if tcd.get("id"):
                        slot["id"] = tcd["id"]
                    _merge(slot["extra"], _extra_fields(tcd))
                    fn = tcd.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        piece = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
                        slot["args"] += piece
                        if on_tool_call is not None:
                            on_tool_call(slot["name"], slot["args"], len(piece))
                        looping = watch.feed(idx, piece) or looping
                if looping:
                    # Closing the stream stops the server too. What arrived is handled like a reply cut off
                    # by the output limit: the complete lines of a Write are kept, the model is told why.
                    finish = "length"
                    break
        finally:
            filt.flush()
            stream.close()

        calls = []
        for idx in sorted(pending):
            slot = pending[idx]
            if not slot["name"]:
                continue
            args, err = parse_arguments(slot["args"])
            tc = ToolCall(name=slot["name"], arguments=args, raw_arguments=slot["args"], parse_error=err,
                          extra=slot["extra"])
            if slot["id"]:
                tc.id = slot["id"]
            calls.append(tc)
        return self._tag(AssistantMessage("".join(text_parts).strip(), "".join(reasoning_parts), calls, finish,
                                          usage, repeated=looping))

    # ------------------------------------------------------------------ helpers

    def _tag(self, msg: AssistantMessage) -> AssistantMessage:
        """Remember which endpoint produced provider-specific tool-call fields (see `_outgoing`)."""
        if any(tc.extra for tc in msg.tool_calls):
            msg.raw[ENDPOINT_KEY] = self.base_url
        return msg

    def _outgoing(self, message: dict) -> dict:
        """The message as this server should see it: without provider-private keys ("_..."), and without
        another provider's tool-call fields (after /provider or /model switches mid-conversation)."""
        out = {k: v for k, v in message.items() if not k.startswith("_")}
        if out.get("tool_calls") and message.get(ENDPOINT_KEY) != self.base_url:
            out["tool_calls"] = [{k: v for k, v in tc.items() if k in ("id", "type", "function")}
                                 for tc in out["tool_calls"]]
        if out.get("tool_calls"):       # a conversation saved before cut-off calls were stored as valid JSON
            out["tool_calls"] = [_sendable(tc) for tc in out["tool_calls"]]
        return printable(out)

    def _describe(self, e: Exception) -> str:
        status = getattr(e, "status_code", None)
        detail = getattr(e, "message", "") or str(e)
        prefix = f"HTTP {status}: " if status else ""
        if status in (524, 522, 504):
            return (f"HTTP {status}: the tunnel/proxy gave up waiting for the model. Cloudflare quick tunnels "
                    "drop requests that stay silent for ~100s (long prefill on big models). If it keeps happening, "
                    "use the Pinggy address the server notebook prints (no such limit, but a free one stops "
                    "after 60 minutes), or a smaller prompt or model.")
        if isinstance(e, httpx.HTTPError):
            return f"Cannot reach {self.base_url} ({e.__class__.__name__}). Is the server/tunnel up? Try /model or /config."
        if detail.lstrip()[:15].lower().startswith(("<!doctype", "<html")):
            # a proxy's or tunnel's error page, not an API reply: say what it means instead of printing HTML
            if status == 530:
                return ("HTTP 530: the tunnel address no longer leads anywhere (the tunnel was closed or the "
                        "machine behind it stopped). Start the tunnel again, then run muyah connect with its new "
                        "address.")
            return (f"HTTP {status}: the tunnel or proxy answered, but the model server behind it did not. "
                    "Is the server still running? Check its log, then try again.")
        return prefix + detail[:800]

    def _billing_message(self, e: Exception) -> str:
        text = str(e)
        low = text.lower()
        if any(s in low for s in ("free_tier", "free tier", "retrydelay", "per minute", "perminute", "per day")):
            m = re.search(r"retry(?:delay)?['\": ]+(\d+(?:\.\d+)?)s", text, re.IGNORECASE)
            wait = f" Try again in about {float(m.group(1)):.0f}s," if m else " Wait a minute and try again,"
            return (f"Rate limit reached for {self.model}: this key is on a free tier with a small number of "
                    f"requests per minute/day, and they are used up.{wait} use a different model or key, or "
                    f"enable billing in the provider's console. (The key itself works.)")
        return (f"The account behind this API key has no credits or quota left ({self.base_url}). The key itself "
                f"is fine: add credits / a payment method in the provider's console, then retry. "
                f"Details: {self._describe(e)[:200]}")

    def _model_hint(self) -> str:
        try:
            ids = [m.get("id") for m in self.list_models(timeout=10)]
        except Exception:
            return ""
        if not ids:
            return ""
        return f"\nModel '{self.model}' not found. Available: {', '.join(ids[:10])}. Switch with /model <name>."


def _sendable(tool_call: dict) -> dict:
    """The stored tool call, with arguments a server can parse (see `replay_arguments`)."""
    fn = tool_call.get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
        return tool_call
    arguments = replay_arguments(fn["arguments"])
    return tool_call if arguments is fn["arguments"] else {**tool_call, "function": {**fn, "arguments": arguments}}


def _json_or_text(resp: httpx.Response):
    try:
        return resp.json()
    except ValueError:
        return {"message": resp.text[:2000]}
