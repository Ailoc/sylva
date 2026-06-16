#!/usr/bin/env bash
set -euo pipefail

python openai_server.py \
  --model-path "${MODEL_PATH:-checkpoints_dpo/best_checkpoint.pt}" \
  --tokenizer-path "${TOKENIZER_PATH:-model}" \
  --model-id "${MODEL_ID:-sylva}" \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8000}" \
  --max-tokens "${MAX_TOKENS:-512}" \
  --temperature "${TEMPERATURE:-0.7}" \
  --top-p "${TOP_P:-0.9}" \
  --top-k "${TOP_K:-50}" \
  --repetition-penalty "${REPETITION_PENALTY:-1.08}"
