"""交互式聊天入口的轻量测试。

这些测试只验证 prompt 渲染、输出清理和历史裁剪等纯 Python 逻辑，
不 import torch，也不加载真实模型。
"""


class FakeTemplateTokenizer:
    """记录 apply_chat_template 调用参数的 tokenizer stub。"""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "kwargs": kwargs,
            }
        )
        return "TEMPLATE:" + messages[-1]["content"]


class LengthTokenizer:
    """用字符数近似 token 数，便于测试历史裁剪。"""

    def encode(self, text, add_bos=False, add_eos=False):
        return list(range(len(text)))


def test_render_chat_prompt_uses_sylva_template_with_empty_thinking_prefix():
    """聊天 prompt 应优先使用 tokenizer 的 chat_template，并默认关闭开放式 think。"""
    from chat import render_chat_prompt

    tokenizer = FakeTemplateTokenizer()
    messages = [{"role": "user", "content": "你好"}]

    prompt = render_chat_prompt(tokenizer, messages, open_thinking=False)

    assert prompt == "TEMPLATE:你好"
    assert tokenizer.calls == [
        {
            "messages": messages,
            "tokenize": False,
            "add_generation_prompt": True,
            "kwargs": {"open_thinking": False},
        }
    ]


def test_render_chat_prompt_falls_back_to_chatml_when_template_unavailable():
    """轻量 tokenizer 没有 chat_template 时，应回退到项目内置 ChatML 模板。"""
    from chat import render_chat_prompt

    class NoTemplateTokenizer:
        pass

    prompt = render_chat_prompt(
        NoTemplateTokenizer(),
        [
            {"role": "system", "content": "你是一个助手。"},
            {"role": "user", "content": "介绍一下你自己"},
        ],
        open_thinking=False,
    )

    assert prompt == (
        "<|im_start|>system\n你是一个助手。<|im_end|>\n"
        "<|im_start|>user\n介绍一下你自己<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def test_extract_assistant_reply_removes_prompt_special_tokens_and_thinking_block():
    """展示给用户的回复默认不应包含 prompt、special token 或 think 内容。"""
    from chat import extract_assistant_reply

    prompt = (
        "<|im_start|>user\n你好<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    full_output = (
        prompt +
        "<think>\n先分析一下。\n</think>\n\n"
        "你好，我是一个智能助手。<|im_end|>\n<|im_start|>user\n"
    )

    assert extract_assistant_reply(full_output, prompt, show_thinking=False) == (
        "你好，我是一个智能助手。"
    )


def test_extract_assistant_reply_can_keep_thinking_for_debugging():
    """调试 DPO 时可以显式保留 think 内容。"""
    from chat import extract_assistant_reply

    prompt = "<|im_start|>assistant\n<think>\n"
    full_output = prompt + "推理内容\n</think>\n\n最终回答<|im_end|>"

    assert extract_assistant_reply(full_output, prompt, show_thinking=True) == (
        "<think>\n推理内容\n</think>\n\n最终回答"
    )


def test_trim_messages_to_token_budget_keeps_system_and_latest_turns():
    """上下文过长时应优先丢弃最旧轮次，保留 system 和最新用户问题。"""
    from chat import render_chat_prompt, trim_messages_to_token_budget

    tokenizer = LengthTokenizer()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "old user text"},
        {"role": "assistant", "content": "old assistant text"},
        {"role": "user", "content": "new question"},
    ]

    trimmed = trim_messages_to_token_budget(
        tokenizer=tokenizer,
        messages=messages,
        max_prompt_tokens=120,
        open_thinking=False,
    )

    prompt = render_chat_prompt(tokenizer, trimmed, open_thinking=False)
    assert len(tokenizer.encode(prompt)) <= 120
    assert trimmed == [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "new question"},
    ]
