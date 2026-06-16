#!/usr/bin/env python3
"""统一的文本生成入口。

这个脚本替代原来的 generate_text.py 和 generate_interactive.py：
    - 传入 --prompt 时，执行单次生成；
    - 不传 --prompt 或传入 --interactive 时，进入交互式生成。

示例：
    python generate.py --prompt "今天天气真"
    python generate.py --interactive
"""

import argparse
from typing import Callable, Optional


StreamCallback = Callable[[str, str], None]


def build_arg_parser() -> argparse.ArgumentParser:
    """定义命令行参数。"""
    parser = argparse.ArgumentParser(description="Generate text with a trained Sylva-style model.")

    # 模型权重路径；训练器默认会把最优纯权重保存到 checkpoints_sylva/best_model.pt。
    parser.add_argument("--model-path", default="checkpoints_sylva/best_model.pt")
    # Sylva tokenizer 目录；里面应包含 tokenizer.json 和 tokenizer_config.json。
    parser.add_argument("--tokenizer-path", default="model")
    # 单次生成 prompt；不传时默认进入交互模式。
    parser.add_argument("--prompt", default=None)
    # 指定设备；None 表示由 load_model_and_tokenizer 自动选择 cuda/cpu。
    parser.add_argument("--device", default=None)

    # 每次最多生成多少个新 token，不包含 prompt 本身。
    parser.add_argument("--max-new-tokens", type=int, default=200)
    # temperature <= 0 时走 greedy；越大越随机。
    parser.add_argument("--temperature", type=float, default=0.8)
    # top-k：只从 logit 最大的 k 个 token 中采样；0 表示关闭。
    parser.add_argument("--top-k", type=int, default=50)
    # top-p：只从累计概率达到 p 的 token 集合中采样。
    parser.add_argument("--top-p", type=float, default=0.95)
    # 重复惩罚；1.0 表示关闭，略大于 1 可以减少重复。
    parser.add_argument("--repetition-penalty", type=float, default=1.05)

    # 交互模式开关；即使传了 prompt，也可以用它强制进入多轮输入。
    parser.add_argument("--interactive", action="store_true")
    # greedy 模式开关；打开后不做随机采样。
    parser.add_argument("--greedy", action="store_true")
    # 是否启用 torch.compile；推理首次调用会有编译开销。
    parser.add_argument("--compile", action="store_true")

    return parser


def stream_generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    top_p: float = 0.95,
    repetition_penalty: float = 1.0,
    do_sample: bool = True,
    eos_token_id: Optional[int] = None,
    device=None,
    use_cache: bool = True,
    skip_special_tokens: bool = True,
    stream_prompt: bool = False,
    on_token: Optional[StreamCallback] = None,
) -> str:
    """
    自回归流式生成。

    on_token(delta_text, full_text) 会在每次产生可显示新增文本时被调用；
    返回值仍然是完整 decode 文本，便于上层保存历史或做后处理。
    """
    from slm import stream_generate

    return stream_generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        eos_token_id=eos_token_id,
        device=device,
        use_cache=use_cache,
        skip_special_tokens=skip_special_tokens,
        stream_prompt=stream_prompt,
        on_token=on_token,
    )


def run_once(
    model,
    tokenizer,
    device,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    top_p: float,
    repetition_penalty: float,
    do_sample: bool,
    on_token: Optional[StreamCallback] = None,
    stream_prompt: bool = False,
) -> str:
    """
    执行一次文本生成。

    输入：
        prompt: 原始提示文本；

    输出：
        生成后的完整文本，包含 prompt 和新生成内容。
    """
    return stream_generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        eos_token_id=tokenizer.eos_token_id,
        device=device,
        use_cache=True,
        skip_special_tokens=True,
        stream_prompt=stream_prompt,
        on_token=on_token,
    )


def interactive_loop(model, tokenizer, device, args: argparse.Namespace) -> None:
    """多轮交互式生成循环。"""
    print("=" * 80)
    print("交互式文本生成：输入 prompt 后按回车，输入 quit / exit / q 退出。")
    print("=" * 80)

    while True:
        try:
            # 从终端读取一行 prompt。
            prompt = input("prompt > ").strip()

            # 空输入直接继续等待。
            if not prompt:
                continue

            # 常见退出命令。
            if prompt.lower() in ("quit", "exit", "q"):
                print("退出。")
                break

            print("生成中...")

            print("输出 > ", end="", flush=True)
            run_once(
                model=model,
                tokenizer=tokenizer,
                device=device,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                do_sample=not args.greedy,
                on_token=lambda text, _full_text: print(text, end="", flush=True),
                stream_prompt=True,
            )

            print()

        except KeyboardInterrupt:
            print("\n退出。")
            break
        except Exception as exc:
            # 交互模式下不让单次错误直接结束整个程序，方便继续试别的 prompt。
            print(f"生成失败: {exc}")
            print()


def main() -> None:
    """命令行入口。"""
    parser = build_arg_parser()
    args = parser.parse_args()

    from slm import load_model_and_tokenizer

    # top_k <= 0 时视为关闭 top-k。
    top_k = args.top_k if args.top_k and args.top_k > 0 else None

    print("正在加载模型...")
    print(f"模型路径: {args.model_path}")
    print(f"Tokenizer 路径: {args.tokenizer_path}")

    model, tokenizer, device = load_model_and_tokenizer(
        model_path=args.model_path,
        tokenizer_path=args.tokenizer_path,
        device=args.device,
        compile_model=args.compile,
        strict=True,
    )

    print(f"模型加载成功，设备: {device}")
    print(f"词表大小: {tokenizer.n_vocab}")
    print(f"模型参数量: {model.get_num_params() / 1e6:.2f}M")

    # 没有 prompt，或用户显式要求 interactive，都进入交互模式。
    if args.interactive or args.prompt is None:
        interactive_loop(model, tokenizer, device, args)
        return

    # 单次生成模式。
    print("=" * 80)
    run_once(
        model=model,
        tokenizer=tokenizer,
        device=device,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        do_sample=not args.greedy,
        on_token=lambda text, _full_text: print(text, end="", flush=True),
        stream_prompt=True,
    )
    print()
    print("=" * 80)


if __name__ == "__main__":
    main()
