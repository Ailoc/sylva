#!/usr/bin/env python3
"""OpenAI-compatible HTTP service for local Sylva models.

Examples:
    python openai_server.py --model-path checkpoints_dpo/best_checkpoint.pt

Then use the official OpenAI SDK:
    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
    client.chat.completions.create(
        model="sylva",
        messages=[{"role": "user", "content": "你好"}],
    )
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from chat import extract_assistant_reply, render_chat_prompt, trim_messages_to_token_budget


JSON_HEADERS = {"Content-Type": "application/json; charset=utf-8"}
SSE_HEADERS = {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache",
    "Connection": "close",
    "X-Accel-Buffering": "no",
}

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


@dataclass
class ServiceConfig:
    """Runtime configuration for the OpenAI-compatible service."""

    model_path: str
    tokenizer_path: str = "model"
    model_id: str = "sylva"
    host: str = "127.0.0.1"
    port: int = 8000
    device: Optional[str] = None
    compile_model: bool = False
    api_key: Optional[str] = None
    default_max_tokens: int = 512
    default_temperature: float = 0.7
    default_top_p: float = 0.9
    default_top_k: Optional[int] = 50
    default_repetition_penalty: float = 1.08
    open_thinking: bool = False
    show_thinking: bool = False


def now_ts() -> int:
    """Return OpenAI-style unix timestamp."""
    return int(time.time())


def new_id(prefix: str) -> str:
    """Create a compact OpenAI-style object id."""
    return f"{prefix}-{uuid.uuid4().hex}"


def json_dumps(data: Any) -> str:
    """Serialize JSON without escaping Chinese text."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def normalize_content(content: Any) -> str:
    """Convert OpenAI text/content-part shapes into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in ("text", "input_text"):
                text = item.get("text", "")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item.get("content"), str):
                parts.append(item["content"])
        return "\n".join(part for part in parts if part)
    return str(content)


def normalize_messages(messages: Any) -> List[Dict[str, Any]]:
    """Normalize OpenAI chat messages for tokenizer chat_template."""
    if not isinstance(messages, list):
        raise ValueError("messages must be a list.")

    normalized: List[Dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object.")

        role = message.get("role")
        if role not in ("system", "user", "assistant", "tool", "function"):
            raise ValueError(f"unsupported message role: {role!r}")

        normalized_message: Dict[str, Any] = {
            "role": "tool" if role == "function" else role,
            "content": normalize_content(message.get("content")),
        }

        if message.get("name") is not None:
            normalized_message["name"] = message["name"]
        if message.get("tool_call_id") is not None:
            normalized_message["tool_call_id"] = message["tool_call_id"]
        if message.get("reasoning_content") is not None:
            normalized_message["reasoning_content"] = normalize_content(
                message.get("reasoning_content")
            )
        if isinstance(message.get("tool_calls"), list):
            normalized_message["tool_calls"] = message["tool_calls"]

        normalized.append(normalized_message)

    return normalized


def normalize_tools(tools: Any, tool_choice: Any = None) -> Optional[List[Dict[str, Any]]]:
    """Normalize OpenAI tools; return None when tools should not be exposed."""
    if tool_choice == "none":
        return None
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("tools must be a list when provided.")

    normalized_tools: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("each tool must be an object.")
        if tool.get("type") != "function":
            raise ValueError("only function tools are supported.")
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise ValueError("function tools require function.name.")
        normalized_tools.append(tool)

    return normalized_tools or None


def functions_to_tools(functions: Any) -> Optional[List[Dict[str, Any]]]:
    """Convert legacy OpenAI functions=[...] into tools=[...]."""
    if functions is None:
        return None
    if not isinstance(functions, list):
        raise ValueError("functions must be a list when provided.")
    return [{"type": "function", "function": function} for function in functions]


def request_tools(request: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Read modern tools or legacy functions from a chat request."""
    raw_tools = request.get("tools")
    tool_choice = request.get("tool_choice", request.get("function_call"))
    if raw_tools is None:
        raw_tools = functions_to_tools(request.get("functions"))
    return normalize_tools(raw_tools, tool_choice)


def truncate_on_stop(text: str, stop: Any) -> Tuple[str, bool]:
    """Apply OpenAI stop strings to generated text."""
    if stop is None:
        return text, False

    stop_strings: List[str]
    if isinstance(stop, str):
        stop_strings = [stop]
    elif isinstance(stop, list):
        stop_strings = [item for item in stop if isinstance(item, str)]
    else:
        return text, False

    best_pos: Optional[int] = None
    for stop_string in stop_strings:
        if not stop_string:
            continue
        pos = text.find(stop_string)
        if pos >= 0 and (best_pos is None or pos < best_pos):
            best_pos = pos

    if best_pos is None:
        return text, False
    return text[:best_pos], True


def strip_prompt(full_text: str, prompt: str) -> str:
    """Return completion-only text from a full prompt+completion decode."""
    if full_text.startswith(prompt):
        return full_text[len(prompt):]
    if prompt in full_text:
        return full_text.split(prompt, 1)[-1]
    return full_text


def _normalize_tool_call_payload(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert model-emitted tool JSON into OpenAI tool_call shape."""
    function_payload = payload.get("function") if isinstance(payload.get("function"), dict) else payload
    name = function_payload.get("name")
    if not isinstance(name, str) or not name:
        return None

    arguments = function_payload.get("arguments", {})
    if isinstance(arguments, str):
        arguments_text = arguments
    else:
        arguments_text = json_dumps(arguments)

    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments_text,
        },
    }


def parse_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Parse <tool_call>{...}</tool_call> blocks from model output."""
    tool_calls: List[Dict[str, Any]] = []

    for match in TOOL_CALL_RE.finditer(text):
        raw_payload = match.group(1).strip()
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            tool_call = _normalize_tool_call_payload(payload)
            if tool_call is not None:
                tool_calls.append(tool_call)

    content = TOOL_CALL_RE.sub("", text).strip()

    if not tool_calls and content.startswith("{") and content.endswith("}"):
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            tool_call = _normalize_tool_call_payload(payload)
            if tool_call is not None:
                tool_calls.append(tool_call)
                content = ""

    return content, tool_calls


def build_usage(tokenizer: Any, prompt: str, completion: str) -> Dict[str, int]:
    """Build OpenAI-compatible usage counts with tokenizer tokenization."""
    try:
        prompt_tokens = len(tokenizer.encode(prompt, add_bos=False, add_eos=False))
    except Exception:
        prompt_tokens = 0
    try:
        completion_tokens = len(tokenizer.encode(completion, add_bos=False, add_eos=False))
    except Exception:
        completion_tokens = 0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


class SylvaOpenAIService:
    """Model-backed OpenAI-compatible completion service."""

    def __init__(self, config: ServiceConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = None
        self.loaded_at = now_ts()
        self._generate_lock = threading.RLock()

    def load(self) -> None:
        """Load model and tokenizer lazily at server startup."""
        from slm import load_model_and_tokenizer

        model, tokenizer, device = load_model_and_tokenizer(
            model_path=self.config.model_path,
            tokenizer_path=self.config.tokenizer_path,
            device=self.config.device,
            compile_model=self.config.compile_model,
            strict=True,
        )
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    def ensure_loaded(self) -> None:
        """Raise if startup failed to load the model."""
        if self.model is None or self.tokenizer is None or self.device is None:
            raise RuntimeError("model is not loaded.")

    def model_list(self) -> Dict[str, Any]:
        """Return OpenAI-compatible model list."""
        return {
            "object": "list",
            "data": [
                {
                    "id": self.config.model_id,
                    "object": "model",
                    "created": self.loaded_at,
                    "owned_by": "local",
                }
            ],
        }

    def _request_max_tokens(self, request: Dict[str, Any]) -> int:
        value = request.get("max_completion_tokens", request.get("max_tokens"))
        if value is None:
            return int(self.config.default_max_tokens)
        value = int(value)
        if value <= 0:
            raise ValueError("max_tokens must be positive.")
        return value

    def _sampling_args(self, request: Dict[str, Any]) -> Dict[str, Any]:
        top_k = request.get("top_k", self.config.default_top_k)
        return {
            "temperature": float(request.get("temperature", self.config.default_temperature)),
            "top_p": float(request.get("top_p", self.config.default_top_p)),
            "top_k": int(top_k) if top_k is not None and int(top_k) > 0 else None,
            "repetition_penalty": float(
                request.get("repetition_penalty", self.config.default_repetition_penalty)
            ),
            "do_sample": not bool(request.get("greedy", False)),
        }

    def _chat_prompt(
        self,
        messages: Sequence[Dict[str, Any]],
        max_new_tokens: int,
        tools: Optional[Sequence[Dict[str, Any]]],
    ) -> str:
        self.ensure_loaded()
        max_prompt_tokens = int(self.model.config.max_seq_len) - max_new_tokens
        if max_prompt_tokens <= 0:
            raise ValueError("max_tokens is too large for model context length.")

        trimmed = trim_messages_to_token_budget(
            tokenizer=self.tokenizer,
            messages=messages,
            max_prompt_tokens=max_prompt_tokens,
            open_thinking=self.config.open_thinking,
        )
        return render_chat_prompt(
            tokenizer=self.tokenizer,
            messages=trimmed,
            open_thinking=self.config.open_thinking,
            tools=tools,
        )

    def chat_completion(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Run one non-streaming chat completion."""
        self.ensure_loaded()
        if int(request.get("n", 1)) != 1:
            raise ValueError("only n=1 is supported.")

        messages = normalize_messages(request.get("messages"))
        tools = request_tools(request)
        max_new_tokens = self._request_max_tokens(request)
        prompt = self._chat_prompt(messages, max_new_tokens, tools)
        sampling = self._sampling_args(request)

        from slm import stream_generate

        with self._generate_lock:
            full_output = stream_generate(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.tokenizer.eos_token_id,
                device=self.device,
                use_cache=True,
                skip_special_tokens=False,
                stream_prompt=False,
                on_token=None,
                **sampling,
            )

        reply = extract_assistant_reply(
            full_output=full_output,
            prompt=prompt,
            show_thinking=self.config.show_thinking,
        )
        reply, stopped_by_user_stop = truncate_on_stop(reply, request.get("stop"))
        content, tool_calls = parse_tool_calls(reply)

        message: Dict[str, Any] = {
            "role": "assistant",
            "content": content if content or not tool_calls else None,
        }
        finish_reason = "tool_calls" if tool_calls else "stop"
        if tool_calls:
            message["tool_calls"] = tool_calls
        elif stopped_by_user_stop:
            finish_reason = "stop"

        return {
            "id": new_id("chatcmpl"),
            "object": "chat.completion",
            "created": now_ts(),
            "model": str(request.get("model", self.config.model_id)),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": build_usage(self.tokenizer, prompt, reply),
        }

    def iter_chat_completion_chunks(self, request: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        """Yield OpenAI-compatible streaming chat completion chunks."""
        self.ensure_loaded()
        if int(request.get("n", 1)) != 1:
            raise ValueError("only n=1 is supported.")

        response_id = new_id("chatcmpl")
        created = now_ts()
        model_id = str(request.get("model", self.config.model_id))

        messages = normalize_messages(request.get("messages"))
        tools = request_tools(request)
        max_new_tokens = self._request_max_tokens(request)
        prompt = self._chat_prompt(messages, max_new_tokens, tools)
        sampling = self._sampling_args(request)

        yield {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }

        from slm import stream_generate

        if tools:
            with self._generate_lock:
                full_output = stream_generate(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=self.tokenizer.eos_token_id,
                    device=self.device,
                    use_cache=True,
                    skip_special_tokens=False,
                    stream_prompt=False,
                    on_token=None,
                    **sampling,
                )
            reply = extract_assistant_reply(
                full_output=full_output,
                prompt=prompt,
                show_thinking=self.config.show_thinking,
            )
            reply, _ = truncate_on_stop(reply, request.get("stop"))
            content, tool_calls = parse_tool_calls(reply)
            if tool_calls:
                yield {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": index, **tool_call}
                                    for index, tool_call in enumerate(tool_calls)
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                finish_reason = "tool_calls"
            else:
                if content:
                    yield self._chat_content_chunk(response_id, created, model_id, content)
                finish_reason = "stop"

            yield self._chat_finish_chunk(response_id, created, model_id, finish_reason)
            return

        printed_reply = ""
        stopped = False
        stop_value = request.get("stop")
        chunk_queue: "queue.Queue[Any]" = queue.Queue()
        done = object()

        def on_token(_delta_text: str, full_text: str) -> None:
            nonlocal printed_reply, stopped
            if stopped:
                return
            current_reply = extract_assistant_reply(
                full_output=full_text,
                prompt=prompt,
                show_thinking=self.config.show_thinking,
            )
            current_reply, stopped_now = truncate_on_stop(current_reply, stop_value)
            if current_reply.startswith(printed_reply):
                delta = current_reply[len(printed_reply):]
            else:
                delta = current_reply if not printed_reply else ""
            if delta:
                chunk_queue.put(
                    self._chat_content_chunk(response_id, created, model_id, delta)
                )
                printed_reply = current_reply
            if stopped_now:
                stopped = True

        def run_generation() -> None:
            try:
                with self._generate_lock:
                    stream_generate(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        prompt=prompt,
                        max_new_tokens=max_new_tokens,
                        eos_token_id=self.tokenizer.eos_token_id,
                        device=self.device,
                        use_cache=True,
                        skip_special_tokens=False,
                        stream_prompt=False,
                        on_token=on_token,
                        **sampling,
                    )
                chunk_queue.put(self._chat_finish_chunk(response_id, created, model_id, "stop"))
            except Exception as exc:
                chunk_queue.put(self._chat_content_chunk(response_id, created, model_id, str(exc)))
                chunk_queue.put(self._chat_finish_chunk(response_id, created, model_id, "stop"))
            finally:
                chunk_queue.put(done)

        threading.Thread(target=run_generation, daemon=True).start()

        while True:
            item = chunk_queue.get()
            if item is done:
                break
            yield item

    @staticmethod
    def _chat_content_chunk(
        response_id: str,
        created: int,
        model_id: str,
        content: str,
    ) -> Dict[str, Any]:
        return {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": None,
                }
            ],
        }

    @staticmethod
    def _chat_finish_chunk(
        response_id: str,
        created: int,
        model_id: str,
        finish_reason: str,
    ) -> Dict[str, Any]:
        return {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": finish_reason}
            ],
        }

    def completion(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Run one non-streaming legacy text completion."""
        self.ensure_loaded()
        if int(request.get("n", 1)) != 1:
            raise ValueError("only n=1 is supported.")

        prompt = request.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        prompt = normalize_content(prompt)
        max_new_tokens = self._request_max_tokens(request)
        sampling = self._sampling_args(request)

        from slm import stream_generate

        with self._generate_lock:
            full_output = stream_generate(
                model=self.model,
                tokenizer=self.tokenizer,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                eos_token_id=self.tokenizer.eos_token_id,
                device=self.device,
                use_cache=True,
                skip_special_tokens=True,
                stream_prompt=False,
                on_token=None,
                **sampling,
            )

        completion_text = strip_prompt(full_output, prompt)
        completion_text, _ = truncate_on_stop(completion_text, request.get("stop"))

        return {
            "id": new_id("cmpl"),
            "object": "text_completion",
            "created": now_ts(),
            "model": str(request.get("model", self.config.model_id)),
            "choices": [
                {
                    "text": completion_text,
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": build_usage(self.tokenizer, prompt, completion_text),
        }

    def iter_completion_chunks(self, request: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        """Yield OpenAI-compatible streaming text completion chunks."""
        self.ensure_loaded()
        if int(request.get("n", 1)) != 1:
            raise ValueError("only n=1 is supported.")

        response_id = new_id("cmpl")
        created = now_ts()
        model_id = str(request.get("model", self.config.model_id))
        prompt = request.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        prompt = normalize_content(prompt)
        max_new_tokens = self._request_max_tokens(request)
        sampling = self._sampling_args(request)
        printed_completion = ""
        stopped = False
        chunk_queue: "queue.Queue[Any]" = queue.Queue()
        done = object()

        from slm import stream_generate

        def on_token(_delta_text: str, full_text: str) -> None:
            nonlocal printed_completion, stopped
            if stopped:
                return
            current_completion = strip_prompt(full_text, prompt)
            current_completion, stopped_now = truncate_on_stop(
                current_completion,
                request.get("stop"),
            )
            if current_completion.startswith(printed_completion):
                delta = current_completion[len(printed_completion):]
            else:
                delta = current_completion if not printed_completion else ""
            if delta:
                chunk_queue.put(
                    {
                        "id": response_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "text": delta,
                                "index": 0,
                                "logprobs": None,
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                printed_completion = current_completion
            if stopped_now:
                stopped = True

        def finish_chunk() -> Dict[str, Any]:
            return {
                "id": response_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "text": "",
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": "stop",
                    }
                ],
            }

        def run_generation() -> None:
            try:
                with self._generate_lock:
                    stream_generate(
                        model=self.model,
                        tokenizer=self.tokenizer,
                        prompt=prompt,
                        max_new_tokens=max_new_tokens,
                        eos_token_id=self.tokenizer.eos_token_id,
                        device=self.device,
                        use_cache=True,
                        skip_special_tokens=True,
                        stream_prompt=False,
                        on_token=on_token,
                        **sampling,
                    )
                chunk_queue.put(finish_chunk())
            except Exception as exc:
                chunk_queue.put(
                    {
                        "id": response_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [
                            {
                                "text": str(exc),
                                "index": 0,
                                "logprobs": None,
                                "finish_reason": None,
                            }
                        ],
                    }
                )
                chunk_queue.put(finish_chunk())
            finally:
                chunk_queue.put(done)

        threading.Thread(target=run_generation, daemon=True).start()

        while True:
            item = chunk_queue.get()
            if item is done:
                break
            yield item


class OpenAIRequestHandler(BaseHTTPRequestHandler):
    """Minimal OpenAI-compatible JSON/SSE HTTP handler."""

    server_version = "SylvaOpenAI/1.0"

    def do_GET(self) -> None:
        service = self._service()
        path = urlparse(self.path).path.rstrip("/")

        if not self._authorized(service):
            self._send_error_json(401, "unauthorized", "authentication_error")
            return

        if path in ("", "/health", "/v1/health"):
            self._send_json({"status": "ok", "model": service.config.model_id})
            return
        if path == "/v1/models":
            self._send_json(service.model_list())
            return

        self._send_error_json(404, f"unknown endpoint: {path}", "invalid_request_error")

    def do_POST(self) -> None:
        service = self._service()
        path = urlparse(self.path).path.rstrip("/")

        if not self._authorized(service):
            self._send_error_json(401, "unauthorized", "authentication_error")
            return

        try:
            request = self._read_json()
            if path == "/v1/chat/completions":
                if bool(request.get("stream", False)):
                    self._send_sse(service.iter_chat_completion_chunks(request))
                else:
                    self._send_json(service.chat_completion(request))
                return
            if path == "/v1/completions":
                if bool(request.get("stream", False)):
                    self._send_sse(service.iter_completion_chunks(request))
                else:
                    self._send_json(service.completion(request))
                return
            self._send_error_json(404, f"unknown endpoint: {path}", "invalid_request_error")
        except ValueError as exc:
            self._send_error_json(400, str(exc), "invalid_request_error")
        except Exception as exc:
            self._send_error_json(500, str(exc), "server_error")

    def log_message(self, fmt: str, *args: Any) -> None:
        """Keep default access logging compact."""
        print(f"{self.address_string()} - {fmt % args}")

    def _service(self) -> SylvaOpenAIService:
        return self.server.service  # type: ignore[attr-defined]

    def _authorized(self, service: SylvaOpenAIService) -> bool:
        if not service.config.api_key:
            return True
        authorization = self.headers.get("Authorization", "")
        expected = f"Bearer {service.config.api_key}"
        return authorization == expected

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON body: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _send_headers(self, status_code: int, headers: Dict[str, str]) -> None:
        self.send_response(status_code)
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()

    def _send_json(self, data: Dict[str, Any], status_code: int = 200) -> None:
        body = json_dumps(data).encode("utf-8")
        headers = dict(JSON_HEADERS)
        headers["Content-Length"] = str(len(body))
        self._send_headers(status_code, headers)
        self.wfile.write(body)

    def _send_error_json(
        self,
        status_code: int,
        message: str,
        error_type: str,
    ) -> None:
        self._send_json(
            {
                "error": {
                    "message": message,
                    "type": error_type,
                    "param": None,
                    "code": None,
                }
            },
            status_code=status_code,
        )

    def _send_sse(self, chunks: Iterable[Dict[str, Any]]) -> None:
        iterator = iter(chunks)
        first_chunk: Optional[Dict[str, Any]]
        try:
            first_chunk = next(iterator)
        except StopIteration:
            first_chunk = None

        self._send_headers(200, SSE_HEADERS)

        if first_chunk is not None:
            line = f"data: {json_dumps(first_chunk)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        for chunk in iterator:
            line = f"data: {json_dumps(chunk)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def build_arg_parser() -> argparse.ArgumentParser:
    """Build command line parser."""
    parser = argparse.ArgumentParser(description="Serve Sylva with an OpenAI-compatible API.")
    parser.add_argument("--model-path", default="checkpoints_dpo/best_checkpoint.pt")
    parser.add_argument("--tokenizer-path", default="model")
    parser.add_argument("--model-id", default="sylva")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=None)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--api-key", default=os.environ.get("SYLVA_API_KEY"))
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--open-thinking", action="store_true")
    parser.add_argument("--show-thinking", action="store_true")
    return parser


def main() -> None:
    """Start the HTTP service."""
    args = build_arg_parser().parse_args()
    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    config = ServiceConfig(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        model_id=args.model_id,
        host=args.host,
        port=args.port,
        device=args.device,
        compile_model=args.compile,
        api_key=args.api_key,
        default_max_tokens=args.max_tokens,
        default_temperature=args.temperature,
        default_top_p=args.top_p,
        default_top_k=top_k,
        default_repetition_penalty=args.repetition_penalty,
        open_thinking=args.open_thinking,
        show_thinking=args.show_thinking,
    )
    service = SylvaOpenAIService(config)
    print(f"Loading model: {config.model_path}")
    service.load()
    print(f"Serving model '{config.model_id}' on http://{config.host}:{config.port}/v1")

    server = ThreadingHTTPServer((config.host, config.port), OpenAIRequestHandler)
    server.service = service  # type: ignore[attr-defined]
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
