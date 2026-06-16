"""流式生成入口的轻量测试。

这里不加载真实模型，保证没有 torch 的本地环境也能验证 CLI 辅助逻辑。
"""

from pathlib import Path


def test_generate_module_imports_without_loading_torch():
    """generate.py 的帮助和纯辅助函数不应在 import 时强制加载 torch。"""
    import generate

    assert callable(generate.stream_generate_text)
    assert generate.build_arg_parser().description == (
        "Generate text with a trained Sylva-style model."
    )


def test_slm_owns_streaming_generation_logic():
    """底层模型工具层应拥有流式生成逻辑，避免 CLI 复制采样循环。"""
    slm_source = Path("slm.py").read_text(encoding="utf-8")

    assert "def stream_generate(" in slm_source
    assert "on_token(delta, current_text)" in slm_source
    assert "def _text_delta(" in slm_source
    assert "def _prepare_generate_input_ids(" in slm_source
    assert "return stream_generate(" in slm_source


def test_generate_cli_delegates_streaming_to_slm():
    """generate.py 应只是 CLI 封装，实际流式生成委托给 slm.stream_generate。"""
    generate_source = Path("generate.py").read_text(encoding="utf-8")

    assert "from slm import stream_generate" in generate_source
    assert "return stream_generate(" in generate_source
    assert "def _stream_generate_text_impl(" not in generate_source
    assert "apply_repetition_penalty_" not in generate_source


def test_chat_delegates_streaming_to_slm_directly():
    """chat.py 是聊天入口，应直接使用底层 stream_generate，而不是依赖 generate.py CLI。"""
    chat_source = Path("chat.py").read_text(encoding="utf-8")
    generate_chat_reply = chat_source.split("def generate_chat_reply(", 1)[1]
    generate_chat_reply = generate_chat_reply.split("def print_help(", 1)[0]

    assert "from slm import stream_generate" in generate_chat_reply
    assert "full_output = stream_generate(" in generate_chat_reply
    assert "from generate import stream_generate_text" not in generate_chat_reply
