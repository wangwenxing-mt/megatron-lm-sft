#!/bin/bash
#
# Evaluate SFT model on HumanEval and GSM8K using OpenCompass.
#
# Prerequisites:
#   pip install opencompass
#
# Usage:
#   bash eval_opencompass.sh [model_path]
#
# First-time setup: patch the tokenizer with a chat template (one-time):
#   python patch_tokenizer_chat_template.py /home/tsinghua/sa/models/hf_exports/llama3_8b

MODEL_PATH=${1:-"/home/tsinghua/sa/models/Meta-Llama-3-8B"}

# Ensure chat_template is present in the tokenizer
python patch_tokenizer_chat_template.py --model_path "$MODEL_PATH"

export HUMANEVAL_ALLOW_EXECUTE=1

python -m opencompass.cli.main \
    --datasets humaneval_gen gsm8k_gen \
    --hf-type chat \
    --hf-path "$MODEL_PATH" \
    --tokenizer-path "$MODEL_PATH" \
    --max-seq-len 8192 \
    --max-out-len 4096 \
    --batch-size 8 \
    --max-num-workers 8 \
