"""OpenAI-compatible service protocol tests.

These tests avoid importing torch or loading real checkpoints. They validate
the JSON protocol helpers that make the service compatible with OpenAI SDKs.
"""

import json
from email.message import Message
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace


class FakeOpenAIService:
    """Small service double for HTTP handler tests."""

    def __init__(self, api_key=None):
        self.config = SimpleNamespace(api_key=api_key, model_id="sylva-test")

    def model_list(self):
        return {
            "object": "list",
            "data": [
                {
                    "id": "sylva-test",
                    "object": "model",
                    "created": 1,
                    "owned_by": "local",
                }
            ],
        }

    def chat_completion(self, request):
        assert request["messages"][0]["role"] == "user"
        return {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 1,
            "model": request.get("model", "sylva-test"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "你好"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def iter_chat_completion_chunks(self, request):
        yield {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": request.get("model", "sylva-test"),
            "choices": [
                {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
            ],
        }
        yield {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": request.get("model", "sylva-test"),
            "choices": [
                {"index": 0, "delta": {"content": "你好"}, "finish_reason": None}
            ],
        }
        yield {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": request.get("model", "sylva-test"),
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"}
            ],
        }

    def completion(self, request):
        return {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": 1,
            "model": request.get("model", "sylva-test"),
            "choices": [
                {
                    "text": " completion",
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    def iter_completion_chunks(self, request):
        yield {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": 1,
            "model": request.get("model", "sylva-test"),
            "choices": [
                {
                    "text": " completion",
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": None,
                }
            ],
        }
        yield {
            "id": "cmpl-test",
            "object": "text_completion",
            "created": 1,
            "model": request.get("model", "sylva-test"),
            "choices": [
                {
                    "text": "",
                    "index": 0,
                    "logprobs": None,
                    "finish_reason": "stop",
                }
            ],
        }


def call_handler(method, path, service, data=None, headers=None):
    """Drive the real BaseHTTPRequestHandler without binding a socket."""
    from openai_server import OpenAIRequestHandler

    body = json.dumps(data).encode("utf-8") if data is not None else b""
    message = Message()
    message["Content-Length"] = str(len(body))
    message["Content-Type"] = "application/json"
    for key, value in (headers or {}).items():
        message[key] = value

    handler = OpenAIRequestHandler.__new__(OpenAIRequestHandler)
    handler.server = SimpleNamespace(service=service)
    handler.rfile = BytesIO(body)
    handler.wfile = BytesIO()
    handler.headers = message
    handler.path = path
    handler.command = method
    handler.request_version = "HTTP/1.1"
    handler.requestline = f"{method} {path} HTTP/1.1"
    handler.client_address = ("127.0.0.1", 12345)
    handler.close_connection = True

    if method == "GET":
        handler.do_GET()
    elif method == "POST":
        handler.do_POST()
    else:
        raise AssertionError(f"unsupported method: {method}")

    raw_response = handler.wfile.getvalue()
    header_bytes, body_bytes = raw_response.split(b"\r\n\r\n", 1)
    header_lines = header_bytes.decode("iso-8859-1").split("\r\n")
    status = int(header_lines[0].split(" ")[1])
    response_headers = {}
    for line in header_lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            response_headers[key] = value.strip()
    return status, response_headers, body_bytes


def read_json_response(method, path, service, data=None, headers=None):
    status, response_headers, body = call_handler(
        method,
        path,
        service,
        data=data,
        headers=headers,
    )
    return status, response_headers, json.loads(body.decode("utf-8"))


def read_text_response(method, path, service, data, headers=None):
    status, response_headers, body = call_handler(
        method,
        path,
        service,
        data=data,
        headers=headers,
    )
    return status, response_headers, body.decode("utf-8")


def test_openai_server_imports_without_loading_torch():
    """The service module should be importable before model dependencies exist."""
    import openai_server

    parser = openai_server.build_arg_parser()

    assert parser.description == "Serve Sylva with an OpenAI-compatible API."
    assert callable(openai_server.parse_tool_calls)


def test_normalize_messages_accepts_text_parts_and_tool_calls():
    """OpenAI content parts and assistant tool_calls should normalize for chat templates."""
    from openai_server import normalize_messages

    messages = normalize_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "你好"},
                    {"type": "input_text", "text": "请调用工具"},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "结果"},
        ]
    )

    assert messages[0] == {"role": "user", "content": "你好\n请调用工具"}
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"] == ""
    assert messages[1]["tool_calls"][0]["function"]["name"] == "lookup"
    assert messages[2] == {
        "role": "tool",
        "content": "结果",
        "tool_call_id": "call_1",
    }


def test_request_tools_supports_modern_and_legacy_function_shapes():
    """The service should accept tools/tool_choice and legacy functions/function_call."""
    from openai_server import request_tools

    modern = request_tools(
        {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            "tool_choice": "auto",
        }
    )
    legacy = request_tools(
        {
            "functions": [
                {
                    "name": "search",
                    "parameters": {"type": "object"},
                }
            ],
            "function_call": "auto",
        }
    )

    assert modern[0]["function"]["name"] == "weather"
    assert legacy == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {"type": "object"},
            },
        }
    ]
    assert request_tools({"tools": modern, "tool_choice": "none"}) is None


def test_parse_tool_calls_returns_openai_tool_call_shape():
    """Model-emitted <tool_call> tags should become OpenAI message.tool_calls."""
    from openai_server import parse_tool_calls

    content, tool_calls = parse_tool_calls(
        '我来查一下。\n<tool_call>{"name":"weather","arguments":{"city":"上海"}}</tool_call>'
    )

    assert content == "我来查一下。"
    assert len(tool_calls) == 1
    assert tool_calls[0]["id"].startswith("call_")
    assert tool_calls[0]["type"] == "function"
    assert tool_calls[0]["function"]["name"] == "weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"city": "上海"}


def test_parse_plain_json_tool_call_without_tags():
    """Plain JSON tool-call output is accepted as a practical fallback."""
    from openai_server import parse_tool_calls

    content, tool_calls = parse_tool_calls('{"name":"lookup","arguments":"{\\"q\\":\\"x\\"}"}')

    assert content == ""
    assert tool_calls[0]["function"] == {
        "name": "lookup",
        "arguments": '{"q":"x"}',
    }


def test_openai_server_declares_sdk_compatible_routes():
    """The server must expose endpoints expected by the OpenAI SDK base_url=/v1."""
    source = Path("openai_server.py").read_text(encoding="utf-8")

    assert 'path == "/v1/models"' in source
    assert 'path == "/v1/chat/completions"' in source
    assert 'path == "/v1/completions"' in source
    assert '"chat.completion"' in source
    assert '"chat.completion.chunk"' in source
    assert '"text/event-stream' in source
    assert "data: [DONE]" in source


def test_http_models_endpoint_returns_openai_model_list_shape():
    """GET /v1/models should return the object shape consumed by OpenAI SDKs."""
    status, headers, body = read_json_response(
        "GET",
        "/v1/models",
        FakeOpenAIService(),
    )

    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    assert body == {
        "object": "list",
        "data": [
            {
                "id": "sylva-test",
                "object": "model",
                "created": 1,
                "owned_by": "local",
            }
        ],
    }


def test_http_chat_completion_returns_openai_chat_shape():
    """POST /v1/chat/completions should return OpenAI-compatible chat JSON."""
    status, headers, body = read_json_response(
        "POST",
        "/v1/chat/completions",
        FakeOpenAIService(),
        {
            "model": "sylva-test",
            "messages": [{"role": "user", "content": "你好"}],
        },
    )

    assert status == 200
    assert headers["Content-Type"].startswith("application/json")
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "你好"}
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == 2


def test_http_chat_stream_returns_sse_chunks_and_done_marker():
    """Streaming chat responses should use SSE data lines and finish with [DONE]."""
    status, headers, text = read_text_response(
        "POST",
        "/v1/chat/completions",
        FakeOpenAIService(),
        {
            "model": "sylva-test",
            "messages": [{"role": "user", "content": "你好"}],
            "stream": True,
        },
    )

    assert status == 200
    assert headers["Content-Type"].startswith("text/event-stream")
    assert 'data: {"id":"chatcmpl-test","object":"chat.completion.chunk"' in text
    assert '"delta":{"role":"assistant"}' in text
    assert '"delta":{"content":"你好"}' in text
    assert text.rstrip().endswith("data: [DONE]")


def test_http_completion_endpoint_returns_legacy_completion_shape():
    """POST /v1/completions should remain available for completion-style clients."""
    status, _headers, body = read_json_response(
        "POST",
        "/v1/completions",
        FakeOpenAIService(),
        {"model": "sylva-test", "prompt": "Hello"},
    )

    assert status == 200
    assert body["object"] == "text_completion"
    assert body["choices"][0]["text"] == " completion"
    assert body["choices"][0]["finish_reason"] == "stop"


def test_http_authentication_rejects_wrong_bearer_token():
    """When api_key is configured, the handler should enforce Authorization."""
    status, _headers, body = read_json_response(
        "GET",
        "/v1/models",
        FakeOpenAIService(api_key="secret"),
    )

    assert status == 401
    assert body["error"]["type"] == "authentication_error"
