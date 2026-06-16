# Sylva SLM

<p align="center">
  <img src="imgs/logo.jpg" alt="Sylva logo" width="520">
</p>

<p align="center">
  一个从模型结构、数据集、训练循环到聊天与 OpenAI 兼容服务都可读、可改、可实验的小型语言模型项目。
</p>

## 项目概览

Sylva SLM 是一个面向学习、实验和小模型迭代的 PyTorch 语言模型仓库。它实现了 Sylva/LLaMA 风格的 decoder-only causal language model，并围绕同一套模型提供完整工作流：

- 使用 Sylva tokenizer 进行 JSONL 预训练。
- 从预训练 checkpoint 继续进行 SFT 监督微调。
- 从 SFT checkpoint 继续进行 DPO 偏好优化。
- 支持单次生成、交互式生成、多轮聊天、SFT/DPO A/B 对比。
- 提供 OpenAI SDK 兼容的本地 HTTP 服务，支持 `/v1/models`、`/v1/chat/completions`、`/v1/completions` 和 SSE streaming。
- 保存训练日志、checkpoint，并提供训练曲线绘制工具。
- 通过轻量测试覆盖 tokenizer 迁移、数据格式解析、聊天模板、OpenAI 协议和关键源码约束。

这个项目的特点不是把复杂框架藏起来，而是把语言模型训练的关键路径写在清晰的 Python 文件中，方便逐层阅读、调试和扩展。

## 核心能力

| 模块 | 文件 | 说明 |
| --- | --- | --- |
| 模型结构 | `slm.py` | RMSNorm、RoPE、QK-Norm、GQA、SwiGLU、KV cache、权重绑定、gradient checkpointing、生成采样 |
| Tokenizer 适配 | `tokenizer.py` | 优先加载 `transformers.AutoTokenizer`，不可用时回退到 `tokenizers.Tokenizer` |
| 预训练数据 | `dataset.py` | JSONL 文本抽取、offset 索引、文档 packing、随机裁剪、padding label mask |
| 预训练循环 | `trainer.py` | AdamW、warmup + cosine decay、AMP、梯度累积、梯度裁剪、checkpoint、详细日志 |
| SFT | `sft_dataset.py`、`train_sft.py` | ChatML 渲染、assistant-only label mask、从预训练权重加载 |
| DPO | `dpo_dataset.py`、`train_dpo.py` | chosen/rejected 偏好对解析、冻结 reference model、DPO loss |
| 文本生成 | `generate.py` | 单次 prompt 生成与交互式续写，支持流式 token 输出 |
| 聊天测试 | `chat.py` | 使用 tokenizer chat template，多轮历史、隐藏/显示 `<think>`、SFT/DPO 对比 |
| OpenAI 服务 | `openai_server.py`、`serve_openai.sh` | 纯标准库 HTTP 服务，兼容 OpenAI SDK 的 chat/completion 接口 |
| 曲线绘制 | `plot_training_curves.py` | 绘制 loss、学习率、吞吐、梯度范数、显存曲线，matplotlib 不可用时输出 SVG |
| 测试 | `tests/` | 不加载真实大模型的协议、数据、模板和源码约束测试 |

## 模型架构

默认模型是一个 Sylva/LLaMA 风格的 decoder-only Transformer。核心配置来自 `LMConfig` 和训练脚本：

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `vocab_size` | 由 tokenizer 决定，当前 Sylva 词表为 6400 | embedding 和 lm head 的词表大小 |
| `max_seq_len` | 预训练默认 340，脚本可覆盖 | RoPE cache 和输入上下文上限 |
| `hidden_size` | 768 | token hidden dimension |
| `num_layers` | 8 | Transformer block 层数 |
| `num_heads` | 8 | Query attention heads |
| `num_kv_heads` | 4 | Key/Value heads，用于 GQA |
| `intermediate_size` | 自动计算并对齐到 256 倍数 | SwiGLU FFN 宽度 |
| `rope_theta` | 1000000.0 | RoPE 频率基数 |
| `rms_norm_eps` | 1e-6 | RMSNorm 稳定项 |
| `tie_word_embeddings` | true | token embedding 与 lm head 权重绑定 |
| `use_cache` | true | 推理时默认启用 KV cache |
| `use_gradient_checkpointing` | false | 训练时可打开以节省显存 |

### Transformer Block

![Transformer Block Structure](imgs/img2.png)

每个 block 采用 Pre-Norm 结构：

1. `RMSNorm`
2. causal self-attention
3. residual add
4. `RMSNorm`
5. SwiGLU feed-forward
6. residual add

模型在初始化后会缩放 residual 分支末端投影，降低深层残差累积带来的不稳定性。

### Causal Self-Attention

![Causal Self-Attention Module](imgs/img3.png)

attention 模块包含以下设计：

- `q_proj`、`k_proj`、`v_proj` 分别映射到 Q/K/V。
- Q 使用 `num_heads`，K/V 使用 `num_kv_heads`，再通过 `repeat_kv` 实现 GQA。
- Q 和 K 在进入 RoPE 前应用 RMSNorm，也就是 QK-Norm。
- 推理时可接收和返回每层 `(K, V)` cache，逐 token 解码时只输入最后一个 token。
- 使用 PyTorch `scaled_dot_product_attention`，无 cache 或纯训练路径下使用 causal attention。

### 输出、Loss 与推理路径

![Output, Training Loss, and Inference Flow](imgs/img4.png)

训练时 `dataset.py`、`sft_dataset.py` 和 `dpo_dataset.py` 返回与 `input_ids` 对齐的 `labels`。真正的 causal shift 在 `LMModel.forward()` 内部完成：

```text
shift_logits = logits[:, :-1, :]
shift_labels = labels[:, 1:]
loss = cross_entropy(shift_logits, shift_labels, ignore_index=-100)
```

这样预训练、SFT 和 DPO 都共享同一套模型 loss 约定，数据集只需要负责把不参与监督的位置标成 `ignore_index`。

## 目录结构

```text
.
├── slm.py                     # 模型结构、checkpoint 加载、采样生成
├── tokenizer.py               # Sylva tokenizer 适配器
├── dataset.py                 # 预训练 JSONL Dataset
├── trainer.py                 # 预训练入口
├── sft_dataset.py             # SFT 数据解析与 label mask
├── train_sft.py               # SFT 训练入口
├── dpo_dataset.py             # DPO 偏好数据解析
├── train_dpo.py               # DPO 训练入口
├── generate.py                # 文本生成 CLI
├── chat.py                    # 多轮聊天与 SFT/DPO 对比 CLI
├── openai_server.py           # OpenAI-compatible HTTP server
├── serve_openai.sh            # OpenAI 服务启动脚本
├── plot_training_curves.py    # 训练曲线绘制
├── train_48g.sh               # 预训练参考命令
├── train_sft_48g.sh           # SFT 参考命令
├── train_dpo_48g.sh           # DPO 参考命令
├── model/
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── imgs/
│   ├── logo.jpg
│   ├── img2.png
│   ├── img3.png
│   └── img4.png
└── tests/
```

`imgs/img1.png` 当前不是有效 PNG 图片，而是一个 45B 的 JSON 错误响应，因此 README 没有引用它。

## 环境准备

建议使用 Python 3.10+ 和 PyTorch 2.x。训练推荐 NVIDIA GPU；CPU 环境适合阅读源码、跑轻量测试、验证数据解析和做极小规模调试。

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install torch numpy transformers tokenizers pytest
pip install matplotlib openai
```

下面的直接命令统一使用 `python3`。项目内的 `.sh` 脚本默认调用 `python`，建议在激活虚拟环境后运行；如果你的系统没有 `python` 命令，可以直接使用对应的 `python3 ...` 命令。

依赖说明：

- `torch`：模型、训练和推理必需。
- `numpy`：数据集索引、随机性和训练辅助逻辑使用。
- `transformers`：优先加载 Sylva tokenizer 和 chat template。
- `tokenizers`：当 `transformers` 不可用时作为 tokenizer fallback。
- `pytest`：运行测试。
- `matplotlib`：绘制 PNG 训练曲线；没有它时脚本会输出 SVG fallback。
- `openai`：只在你想用官方 OpenAI SDK 调本地服务时需要。

## Tokenizer

仓库已经包含 Sylva tokenizer 文件：

```text
model/tokenizer.json
model/tokenizer_config.json
```

`SylvaTokenizer` 会按如下顺序加载：

1. 使用 `transformers.AutoTokenizer.from_pretrained("model", use_fast=True, trust_remote_code=True)`。
2. 如果失败，使用 `tokenizers.Tokenizer.from_file("model/tokenizer.json")`。

`tokenizer_config.json` 中包含 ChatML 风格的 `chat_template`，支持：

- `<|im_start|>` / `<|im_end|>` 对话边界。
- `<think>` / `</think>` 推理内容区。
- `<tool_call>` / `<tool_response>` 工具调用格式。
- OpenAI tools/function calling 形态的模板渲染。

## 数据格式

训练脚本默认引用以下文件名，但当前仓库没有随附训练数据，你需要自行准备并放在项目根目录，或通过 `--data-path` 指定路径：

```text
pretrain_t2t_mini.jsonl
sft_t2t_mini.jsonl
dpo.jsonl
```

### 预训练 JSONL

`JsonlPretrainDataset` 支持多种常见字段。最直接的格式是：

```jsonl
{"text": "这里是一段用于预训练的文本。"}
```

也支持：

```jsonl
{"content": "..."}
{"raw": "..."}
{"document": "..."}
{"prompt": "...", "response": "..."}
{"instruction": "...", "input": "...", "output": "..."}
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

数据集会建立 JSONL 行 offset 索引，不把全文一次性读入内存。训练集默认随机裁剪长文本，验证集默认固定截断以保证评估稳定。

### SFT JSONL

SFT 推荐使用多轮对话格式：

```jsonl
{"conversations":[{"role":"user","content":"介绍一下 Sylva SLM。"},{"role":"assistant","content":"Sylva SLM 是一个..."}]}
```

也支持 OpenAI/HF 常见的 `messages` 字段：

```jsonl
{"messages":[{"role":"system","content":"你是一个简洁的助手。"},{"role":"user","content":"你好"},{"role":"assistant","content":"你好！"}]}
```

以及 instruction tuning 格式：

```jsonl
{"instruction":"把下面句子翻译成英文","input":"今天天气很好。","output":"The weather is nice today."}
```

默认情况下，SFT 只对 assistant 回复 token 计算 loss；system、user、tool 等上下文位置会被标为 `ignore_index=-100`。

### DPO JSONL

DPO 支持 Sylva 偏好对格式：

```jsonl
{"chosen":[{"role":"user","content":"解释 RMSNorm。"},{"role":"assistant","content":"RMSNorm 是..."}],"rejected":[{"role":"user","content":"解释 RMSNorm。"},{"role":"assistant","content":"不知道。"}]}
```

也支持 `prompt + chosen/rejected` 字符串格式：

```jsonl
{"prompt":"解释 GQA 的作用。","chosen":"GQA 通过减少 K/V head...","rejected":"GQA 就是普通注意力。"}
```

DPO 训练时 policy model 从 SFT 权重初始化，reference model 默认加载同一份 SFT 权重并冻结。

## 训练流程

### 1. 预训练

使用默认配置：

```bash
python3 trainer.py --data-path pretrain_t2t_mini.jsonl
```

使用项目内参考脚本：

```bash
bash train_48g.sh
```

脚本中的参考配置包括：

- 12 层 Transformer。
- hidden size 768。
- 16 个 Q heads，4 个 KV heads。
- max sequence length 512。
- bf16 mixed precision。
- batch size 64，gradient accumulation steps 4。
- 学习率 `3e-4`，最小学习率 `3e-5`。

训练输出默认保存到：

```text
checkpoints_sylva/
├── checkpoint_epoch_*.pt
├── latest_checkpoint.pt
├── best_model.pt
└── best_checkpoint.pt

logs_sylva/
└── training_logs.json
```

其中：

- `best_model.pt` 只保存模型权重，适合推理加载。
- `best_checkpoint.pt` 保存模型、优化器、scheduler、scaler、日志和解析后的模型配置，适合继续训练。
- `latest_checkpoint.pt` 用于 `--resume`。

### 2. SFT 监督微调

```bash
python3 train_sft.py \
  --data-path sft_t2t_mini.jsonl \
  --pretrained-model-path checkpoints_sylva/best_checkpoint.pt
```

或使用参考脚本：

```bash
bash train_sft_48g.sh
```

SFT 默认行为：

- 从预训练 checkpoint 继承模型结构。
- 默认 max sequence length 768。
- 默认只训练 assistant 回复 token。
- 默认学习率 `2e-5`，最小学习率 `2e-6`。
- 输出到 `checkpoints_sft/` 和 `logs_sft/`。

如果想让所有 token 都参与 loss，可以添加：

```bash
python3 train_sft.py --train-on-all-tokens
```

### 3. DPO 偏好优化

```bash
python3 train_dpo.py \
  --data-path dpo.jsonl \
  --sft-model-path checkpoints_sft/best_checkpoint.pt
```

或使用参考脚本：

```bash
bash train_dpo_48g.sh
```

DPO 默认行为：

- policy model 加载 SFT checkpoint 并参与更新。
- reference model 默认加载同一份 SFT checkpoint 并冻结。
- 默认 max sequence length 1024。
- 默认 `beta=0.15`。
- 默认学习率 `4e-8`，用于避免偏好微调破坏 SFT 后的基础能力。
- 输出到 `checkpoints_dpo/` 和 `logs_dpo/`。

指定独立 reference model：

```bash
python3 train_dpo.py \
  --data-path dpo.jsonl \
  --sft-model-path checkpoints_sft/best_checkpoint.pt \
  --reference-model-path checkpoints_sft/reference_checkpoint.pt
```

## 生成与聊天

### 单次文本生成

```bash
python3 generate.py \
  --model-path checkpoints_sylva/best_model.pt \
  --prompt "请用一句话介绍 causal language model。"
```

常用生成参数：

```bash
python3 generate.py \
  --model-path checkpoints_sylva/best_model.pt \
  --prompt "写一段关于小模型训练的说明：" \
  --max-new-tokens 200 \
  --temperature 0.8 \
  --top-k 50 \
  --top-p 0.95 \
  --repetition-penalty 1.05
```

### 交互式续写

```bash
python3 generate.py --interactive --model-path checkpoints_sylva/best_model.pt
```

### 多轮聊天

```bash
python3 chat.py --model-path checkpoints_dpo/best_model.pt
```

带 system prompt：

```bash
python3 chat.py \
  --model-path checkpoints_dpo/best_model.pt \
  --system "你是一个严谨、简洁的中文助手。"
```

对比 SFT 与 DPO：

```bash
python3 chat.py \
  --compare \
  --sft-model-path checkpoints_sft/best_model.pt \
  --dpo-model-path checkpoints_dpo/best_model.pt
```

聊天 CLI 支持的交互命令：

```text
/help       显示帮助
/clear      清空当前会话历史
/history    查看当前保留的历史
/exit       退出
```

默认情况下，聊天模式会使用空 `<think></think>` 生成前缀，并隐藏模型生成的 `<think>` 内容。需要观察推理区时可以加：

```bash
python3 chat.py --model-path checkpoints_dpo/best_model.pt --show-thinking
```

## OpenAI 兼容服务

启动服务：

```bash
bash serve_openai.sh
```

或直接启动：

```bash
python3 openai_server.py \
  --model-path checkpoints_dpo/best_checkpoint.pt \
  --tokenizer-path model \
  --model-id sylva \
  --host 127.0.0.1 \
  --port 8000
```

`serve_openai.sh` 支持通过环境变量覆盖默认值：

```bash
MODEL_PATH=checkpoints_dpo/best_checkpoint.pt \
TOKENIZER_PATH=model \
MODEL_ID=sylva \
HOST=0.0.0.0 \
PORT=8000 \
MAX_TOKENS=512 \
TEMPERATURE=0.7 \
TOP_P=0.9 \
TOP_K=50 \
REPETITION_PENALTY=1.08 \
bash serve_openai.sh
```

启用 API key：

```bash
SYLVA_API_KEY=local-secret bash serve_openai.sh
```

服务端会校验：

```text
Authorization: Bearer local-secret
```

### 使用 OpenAI SDK 调用

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local-secret",
)

response = client.chat.completions.create(
    model="sylva",
    messages=[
        {"role": "user", "content": "你好，请介绍一下你自己。"},
    ],
)

print(response.choices[0].message.content)
```

Streaming：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-secret")

stream = client.chat.completions.create(
    model="sylva",
    messages=[{"role": "user", "content": "解释一下 GQA。"}],
    stream=True,
)

for event in stream:
    delta = event.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

支持的接口：

| Method | Path | 说明 |
| --- | --- | --- |
| `GET` | `/health` | 健康检查 |
| `GET` | `/v1/health` | OpenAI path 前缀下的健康检查 |
| `GET` | `/v1/models` | OpenAI model list 形态 |
| `POST` | `/v1/chat/completions` | Chat Completions，支持 stream |
| `POST` | `/v1/completions` | Legacy Completions，支持 stream |

## 训练曲线

训练会写出 `training_logs.json`，其中包含：

- epoch 级 train/validation loss。
- step 级 batch loss 和 running loss。
- learning rate。
- tokens per second。
- gradient norm。
- GPU memory GB。
- epoch 耗时和 tokens seen。

绘图：

```bash
python3 plot_training_curves.py \
  --log-path logs_sylva/training_logs.json \
  --save-path logs_sylva/training_curves.png
```

如果没有安装 `matplotlib`，脚本会自动生成同名 `.svg` 曲线报告。

## 测试

运行全部测试：

```bash
python3 -m pytest -q
```

测试设计刻意避免导入真实大模型或启动训练，因此在没有 CUDA 和 checkpoint 的开发机上也能验证关键逻辑。当前测试覆盖重点包括：

- Sylva tokenizer 加载路径与 fallback 行为。
- SFT conversations/messages/instruction 格式解析。
- ChatML label mask 与 assistant-only loss 约定。
- DPO chosen/rejected 偏好对解析。
- `generate.py`、`chat.py`、`openai_server.py` 的轻量导入行为。
- OpenAI-compatible JSON/SSE 协议形态。
- checkpoint 结构推断和训练日志字段。

## 关键实现细节

### Checkpoint 兼容

`slm.py` 支持两类 checkpoint：

1. 完整 checkpoint：包含 `model_state_dict`、优化器、scheduler、日志和解析后的配置。
2. 纯权重 checkpoint：如 `best_model.pt`，只包含 state dict。

当加载纯权重时，项目会尝试从 tensor shape 推断模型结构，例如层数、hidden size、head 数、KV head 数和 FFN 宽度。这样推理脚本不一定依赖完整训练状态。

### 生成采样

`stream_generate()` 和 `generate()` 支持：

- greedy decoding。
- temperature sampling。
- top-k。
- top-p。
- repetition penalty。
- KV cache。
- 流式回调 `on_token(delta_text, full_text)`。

当启用 KV cache 且 `prompt + max_new_tokens` 超出模型 `max_seq_len` 时，代码会明确报错，避免 RoPE cache 越界。

### 数据监督约定

预训练、SFT 和 DPO 的共同约定是：

- `input_ids` 和 `labels` shape 都是 `[max_length]`。
- 数据集不做 causal shift。
- 不参与训练的位置写入 `ignore_index=-100`。
- 模型内部统一使用 `labels[:, 1:]` 作为下一个 token 监督目标。

这样可以减少不同训练阶段之间的 off-by-one 错误。

### OpenAI Tool Call

服务端支持把模型生成的：

```text
<tool_call>
{"name": "tool_name", "arguments": {"key": "value"}}
</tool_call>
```

解析成 OpenAI `message.tool_calls` 结构。请求侧也支持 OpenAI `tools` 和 legacy `functions` 字段，并会交给 tokenizer chat template 渲染。

## 常见问题

### `JSONL file not found`

训练数据不在当前仓库中。请把 `pretrain_t2t_mini.jsonl`、`sft_t2t_mini.jsonl`、`dpo.jsonl` 放到项目根目录，或用 `--data-path` 指定绝对路径。

### `Could not load Sylva tokenizer`

确认 `model/tokenizer.json` 和 `model/tokenizer_config.json` 存在，并安装至少一种 tokenizer backend：

```bash
pip install transformers tokenizers
```

### CUDA 显存不足

可以尝试：

- 减小 `--batch-size`。
- 增大 `--grad-accum-steps` 以维持等效 batch size。
- 减小 `--max-seq-len`。
- 添加 `--gradient-checkpointing`。
- 关闭 `--compile`，避免首次编译峰值开销。

### 生成时报上下文长度错误

`max_new_tokens + prompt token count` 不能超过模型 `max_seq_len`。请降低 `--max-new-tokens`，或加载/训练更长上下文的 checkpoint。

### OpenAI SDK 返回 unauthorized

如果服务启动时设置了 `SYLVA_API_KEY` 或 `--api-key`，SDK 里的 `api_key` 必须与之相同。服务端期望的 HTTP header 是：

```text
Authorization: Bearer <api-key>
```

## 开发建议

- 修改模型结构后，优先跑 `python3 -m pytest -q`，确认轻量协议和源码约束没有退化。
- 修改训练 loop 后，重点检查 `training_logs.json` 字段是否仍被 `plot_training_curves.py` 正确读取。
- 修改 SFT/DPO 数据解析后，优先补充纯函数测试，避免必须依赖 GPU 才能发现模板或 label mask 问题。
- 修改 OpenAI 服务后，优先验证 non-stream 和 stream 两条路径，并确认 `tests/test_openai_server.py` 仍能通过。

## License

当前仓库没有提供 license 文件。正式发布、复用或开源前，建议先补充明确的许可证。
