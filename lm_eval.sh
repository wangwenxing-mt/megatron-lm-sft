#!/bin/bash
#
# Evaluate SFT model on MMLU, HumanEval and GSM8K using lm_eval.
#
# Prerequisites:
#   pip install lm-eval
#
# Usage:
#   bash eval_opencompass.sh [model_path]
#
# First-time setup: patch the tokenizer with a chat template (one-time):
#   python patch_tokenizer_chat_template.py /home/tsinghua/sa/models/hf_exports/llama3_8b

export MODEL_PATH=${1:-"/home/tsinghua/sa/models/Meta-Llama-3-8B"}
export HF_ENDPOINT=https://hf-mirror.com

# Ensure chat_template is present in the tokenizer
python patch_tokenizer_chat_template.py --model_path "$MODEL_PATH"

lm_eval \
    --model hf \
    --model_args pretrained="$MODEL_PATH",trust_remote_code=True \
    --tasks mmlu \
    --limit 100 \
    --batch_size 8 \
    --num_fewshot 3 \
    --output_path ./eval_results
