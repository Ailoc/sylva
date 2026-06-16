#!/usr/bin/env python3
"""SFT/DPO 模型交互式聊天与对比测试入口。

典型用法：
    python chat.py --model-path checkpoints_dpo/best_model.pt
    python chat.py --model-path checkpoints_sft/best_model.pt
    python chat.py --compare

这个脚本与 generate.py 的区别：
    1. 自动使用 Sylva chat_template，而不是让用户手写 ChatML prompt；
    2. 支持多轮历史，适合测试 SFT/DPO 后的真实聊天效果；
    3. 默认使用空 <think></think> 生成前缀，避免 DPO 模型把思考过程展示给用户；
    4. 支持同一条输入同时送给 SFT 和 DPO，做交互式 A/B 对比。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


Message = Dict[str, Any]
ReplyCallback = Callable[[str], None]

THINK_BLOCK_RE = re.compile(r"<think>\s*.*?(?:</think>|$)\s*", re.DOTALL)
SPECIAL_MARKERS = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|im_start|>user",
    "<|im_start|>system",
)


def _message_content(message: Message) -> str:
    """安全读取 message.content。"""
    content = message.get("content", "")
    return content if isinstance(content, str) else ""


def _split_reasoning_content(content: str) -> Tuple[str, str]:
    """从 assistant content 中拆出 think 和最终回答。"""
    if "</think>" not in content:
        return "", content

    before_end, answer = content.split("</think>", 1)
    if "<think>" in before_end:
        reasoning = before_end.rsplit("<think>", 1)[-1]
    else:
        reasoning = before_end

    return reasoning.strip("\n"), answer.lstrip("\n")


def _render_chatml_fallback(
    messages: Sequence[Message],
    open_thinking: bool = False,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """transformers chat_template 不可用时的轻量 ChatML fallback。"""
    parts: List[str] = []
    rendered_messages = list(messages)

    if tools:
        tools_prompt = (
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "Return each function call as JSON inside <tool_call></tool_call> tags.\n"
            f"Available tools: {json.dumps(list(tools), ensure_ascii=False)}"
        )
        if rendered_messages and rendered_messages[0].get("role") == "system":
            rendered_messages[0] = {
                **rendered_messages[0],
                "content": f"{_message_content(rendered_messages[0])}\n\n{tools_prompt}",
            }
        else:
            rendered_messages.insert(0, {"role": "system", "content": tools_prompt})

    for message in rendered_messages:
        role = message.get("role", "user")
        content = _message_content(message)

        if role == "assistant":
            reasoning = message.get("reasoning_content", "")
            if not isinstance(reasoning, str) or reasoning == "":
                reasoning, content = _split_reasoning_content(content)

            parts.append(
                "<|im_start|>assistant\n"
                f"<think>\n{reasoning.strip(chr(10))}\n</think>\n\n"
                f"{content.lstrip(chr(10))}<|im_end|>\n"
            )
            continue

        if role not in ("system", "user", "tool"):
            role = "user"

        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    parts.append("<|im_start|>assistant\n")
    if open_thinking:
        parts.append("<think>\n")
    else:
        parts.append("<think>\n\n</think>\n\n")

    return "".join(parts)


def render_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Message],
    open_thinking: bool = False,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """把 messages 渲染成模型可直接续写的 chat prompt。"""
    try:
        kwargs = {"open_thinking": open_thinking}
        if tools:
            kwargs["tools"] = list(tools)

        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
    except AttributeError:
        return _render_chatml_fallback(
            messages,
            open_thinking=open_thinking,
            tools=tools,
        )
    except TypeError:
        try:
            kwargs = {}
            if tools:
                kwargs["tools"] = list(tools)

            return tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                **kwargs,
            )
        except Exception:
            return _render_chatml_fallback(
                messages,
                open_thinking=open_thinking,
                tools=tools,
            )


def extract_assistant_reply(
    full_output: str,
    prompt: str,
    show_thinking: bool = False,
) -> str:
    """从完整 decode 文本中提取本轮 assistant 回复。"""
    text = full_output
    open_think_prompt = prompt.rstrip().endswith("<think>")

    if text.startswith(prompt):
        text = text[len(prompt):]
    elif prompt in text:
        text = text.split(prompt, 1)[-1]
    else:
        assistant_marker = "<|im_start|>assistant\n"
        if assistant_marker in text:
            text = text.rsplit(assistant_marker, 1)[-1]

    for marker in SPECIAL_MARKERS:
        marker_pos = text.find(marker)
        if marker_pos >= 0:
            text = text[:marker_pos]

    text = text.strip()

    if open_think_prompt and text and not text.startswith("<think>"):
        text = "<think>\n" + text

    if not show_thinking:
        text = THINK_BLOCK_RE.sub("", text)

    text = text.replace("<|im_start|>assistant", "")
    text = text.replace("<|im_start|>", "")
    text = text.replace("<|im_end|>", "")
    text = text.replace("<|endoftext|>", "")

    if not show_thinking:
        text = text.replace("<think>", "").replace("</think>", "")

    return text.strip()


def _prompt_token_count(tokenizer: Any, messages: Sequence[Message], open_thinking: bool) -> int:
    """计算当前 prompt token 数。"""
    prompt = render_chat_prompt(tokenizer, messages, open_thinking=open_thinking)
    return len(tokenizer.encode(prompt, add_bos=False, add_eos=False))


def trim_messages_to_token_budget(
    tokenizer: Any,
    messages: Sequence[Message],
    max_prompt_tokens: int,
    open_thinking: bool = False,
) -> List[Message]:
    """按 token 预算裁剪历史，优先保留 system 和最新用户输入。"""
    if max_prompt_tokens <= 0:
        raise ValueError("max_prompt_tokens must be positive.")

    trimmed = [dict(message) for message in messages]

    while len(trimmed) > 1:
        if _prompt_token_count(tokenizer, trimmed, open_thinking) <= max_prompt_tokens:
            return trimmed

        first_history_index = 1 if trimmed and trimmed[0].get("role") == "system" else 0
        if len(trimmed) - first_history_index <= 1:
            break

        del trimmed[first_history_index]

        if (
            first_history_index < len(trimmed) - 1
            and trimmed[first_history_index].get("role") == "assistant"
        ):
            del trimmed[first_history_index]

    return trimmed


def build_messages(
    system_prompt: str,
    history: Sequence[Message],
    user_text: str,
    use_history: bool = True,
    max_history_turns: Optional[int] = None,
) -> List[Message]:
    """组装本轮 chat messages。"""
    messages: List[Message] = []

    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    history_items = list(history) if use_history else []
    if max_history_turns is not None and max_history_turns >= 0:
        history_items = history_items[-max_history_turns * 2 :] if max_history_turns > 0 else []

    messages.extend(dict(message) for message in history_items)
    messages.append({"role": "user", "content": user_text})
    return messages


@dataclass
class ChatSession:
    """一个已加载模型的交互会话。"""

    name: str
    model_path: str
    model: Any
    tokenizer: Any
    device: Any
    history: List[Message]


def build_arg_parser() -> argparse.ArgumentParser:
    """定义命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Interactively test SFT/DPO Sylva-style chat models."
    )

    parser.add_argument("--model-path", default="checkpoints_dpo/best_model.pt")
    parser.add_argument("--model-name", default="model")
    parser.add_argument("--tokenizer-path", default="model")
    parser.add_argument("--device", default=None)
    parser.add_argument("--compile", action="store_true")

    parser.add_argument("--compare", action="store_true", help="同时加载 SFT 和 DPO 做 A/B 对比。")
    parser.add_argument("--sft-model-path", default="checkpoints_sft/best_model.pt")
    parser.add_argument("--dpo-model-path", default="checkpoints_dpo/best_model.pt")

    parser.add_argument("--system", default="", help="可选 system prompt。")
    parser.add_argument("--no-history", action="store_true", help="每轮只使用当前用户输入。")
    parser.add_argument("--history-turns", type=int, default=8, help="最多保留多少轮历史；0 表示不保留。")

    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    parser.add_argument("--greedy", action="store_true")

    parser.add_argument(
        "--open-thinking",
        action="store_true",
        help="让模型从 <think> 内开始生成；默认使用空 think 前缀，更适合普通聊天测试。",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="显示模型生成的 <think> 内容；默认隐藏。",
    )
    parser.add_argument("--show-raw", action="store_true", help="额外打印完整 decode 输出，便于排查模板问题。")

    return parser


def _load_chat_session(
    name: str,
    model_path: str,
    tokenizer_path: str,
    device: Optional[str],
    compile_model: bool,
) -> ChatSession:
    """加载单个模型会话。"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{name} model not found: {model_path}")

    from slm import load_model_and_tokenizer

    print(f"正在加载 {name}: {model_path}")
    model, tokenizer, resolved_device = load_model_and_tokenizer(
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        device=device,
        compile_model=compile_model,
        strict=True,
    )

    print(
        f"{name} 加载完成 | device={resolved_device} | "
        f"vocab={tokenizer.n_vocab} | params={model.get_num_params() / 1e6:.2f}M"
    )

    return ChatSession(
        name=name,
        model_path=model_path,
        model=model,
        tokenizer=tokenizer,
        device=resolved_device,
        history=[],
    )


def load_sessions(args: argparse.Namespace) -> List[ChatSession]:
    """根据参数加载一个或两个模型。"""
    if args.compare:
        return [
            _load_chat_session(
                name="SFT",
                model_path=args.sft_model_path,
                tokenizer_path=args.tokenizer_path,
                device=args.device,
                compile_model=args.compile,
            ),
            _load_chat_session(
                name="DPO",
                model_path=args.dpo_model_path,
                tokenizer_path=args.tokenizer_path,
                device=args.device,
                compile_model=args.compile,
            ),
        ]

    return [
        _load_chat_session(
            name=args.model_name,
            model_path=args.model_path,
            tokenizer_path=args.tokenizer_path,
            device=args.device,
            compile_model=args.compile,
        )
    ]


def _max_prompt_tokens(session: ChatSession, max_new_tokens: int) -> int:
    """根据模型上下文长度计算 prompt 可用预算。"""
    max_seq_len = int(session.model.config.max_seq_len)
    budget = max_seq_len - max_new_tokens
    if budget <= 0:
        raise ValueError(
            f"max_new_tokens={max_new_tokens} is too large for "
            f"{session.name} max_seq_len={max_seq_len}."
        )
    return budget


def generate_chat_reply(
    session: ChatSession,
    user_text: str,
    args: argparse.Namespace,
    on_text: Optional[ReplyCallback] = None,
) -> Tuple[str, str, str]:
    """流式生成单个模型在当前轮的回复。"""
    from slm import stream_generate

    messages = build_messages(
        system_prompt=args.system,
        history=session.history,
        user_text=user_text,
        use_history=not args.no_history,
        max_history_turns=args.history_turns,
    )
    messages = trim_messages_to_token_budget(
        tokenizer=session.tokenizer,
        messages=messages,
        max_prompt_tokens=_max_prompt_tokens(session, args.max_new_tokens),
        open_thinking=args.open_thinking,
    )
    prompt = render_chat_prompt(
        tokenizer=session.tokenizer,
        messages=messages,
        open_thinking=args.open_thinking,
    )

    top_k = args.top_k if args.top_k and args.top_k > 0 else None

    printed_reply = ""

    def handle_stream_update(_delta_text: str, full_text: str) -> None:
        nonlocal printed_reply

        current_reply = extract_assistant_reply(
            full_output=full_text,
            prompt=prompt,
            show_thinking=args.show_thinking,
        )
        if current_reply.startswith(printed_reply):
            delta = current_reply[len(printed_reply):]
        else:
            delta = current_reply if not printed_reply else ""

        if delta and on_text is not None:
            on_text(delta)

        printed_reply = current_reply

    full_output = stream_generate(
        model=session.model,
        tokenizer=session.tokenizer,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        do_sample=not args.greedy,
        eos_token_id=session.tokenizer.eos_token_id,
        device=session.device,
        use_cache=True,
        skip_special_tokens=False,
        stream_prompt=False,
        on_token=handle_stream_update,
    )
    reply = extract_assistant_reply(
        full_output=full_output,
        prompt=prompt,
        show_thinking=args.show_thinking,
    )

    if on_text is not None and reply.startswith(printed_reply):
        tail = reply[len(printed_reply):]
        if tail:
            on_text(tail)

    return reply, prompt, full_output


def print_help() -> None:
    """打印交互模式命令。"""
    print(
        "\n可用命令:\n"
        "  /help       显示这段帮助\n"
        "  /clear      清空当前会话历史\n"
        "  /history    查看当前保留的历史\n"
        "  /exit       退出；/quit 和 /q 也可以\n"
    )


def print_history(sessions: Sequence[ChatSession]) -> None:
    """打印各模型当前历史。"""
    for session in sessions:
        print(f"\n[{session.name} history]")
        if not session.history:
            print("(empty)")
            continue
        for message in session.history:
            role = message.get("role", "unknown")
            content = _message_content(message)
            print(f"{role}: {content}")


def interactive_loop(sessions: Sequence[ChatSession], args: argparse.Namespace) -> None:
    """主交互循环。"""
    print("\n进入交互式聊天测试。输入 /help 查看命令，输入 /exit 退出。")
    print(
        f"decode: max_new={args.max_new_tokens}, temp={args.temperature}, "
        f"top_p={args.top_p}, top_k={args.top_k}, repetition_penalty={args.repetition_penalty}"
    )
    if not args.show_thinking:
        print("当前默认隐藏 <think> 内容；需要观察 DPO 思考区时可加 --show-thinking。")

    while True:
        try:
            user_text = input("\n你 > ").strip()
        except KeyboardInterrupt:
            print("\n退出。")
            break

        if not user_text:
            continue

        command = user_text.lower()
        if command in ("/exit", "/quit", "/q", "exit", "quit", "q"):
            print("退出。")
            break
        if command == "/help":
            print_help()
            continue
        if command == "/clear":
            for session in sessions:
                session.history.clear()
            print("历史已清空。")
            continue
        if command == "/history":
            print_history(sessions)
            continue

        for session in sessions:
            print(f"\n[{session.name}] ", end="", flush=True)
            try:
                reply, prompt, full_output = generate_chat_reply(
                    session=session,
                    user_text=user_text,
                    args=args,
                    on_text=lambda text: print(text, end="", flush=True),
                )
            except Exception as exc:
                print()
                print(f"[{session.name}] 生成失败: {exc}")
                continue

            print()

            if args.show_raw:
                print(f"\n[{session.name} raw prompt]\n{prompt}")
                print(f"\n[{session.name} raw output]\n{full_output}")

            if not args.no_history and args.history_turns != 0:
                session.history.append({"role": "user", "content": user_text})
                session.history.append({"role": "assistant", "content": reply})


def main() -> None:
    """命令行入口。"""
    parser = build_arg_parser()
    args = parser.parse_args()

    sessions = load_sessions(args)
    interactive_loop(sessions, args)


if __name__ == "__main__":
    main()
