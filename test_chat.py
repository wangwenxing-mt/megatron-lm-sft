#!/usr/bin/env python3
"""Quick smoke test: load the exported HF model and generate a few responses."""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


LLAMA3_CHAT_TEMPLATE = (
    "{% set loop_messages = messages %}"
    "{% for message in loop_messages %}"
    "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'"
    "+ message['content'] | trim + '<|eot_id|>' %}"
    "{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}"
    "{{ content }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
)


def chat(model, tokenizer, messages, max_new_tokens=512):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        chat_template=LLAMA3_CHAT_TEMPLATE,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    stop_ids = [tokenizer.eos_token_id]
    if eot_id is not None:
        stop_ids.append(eot_id)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=stop_ids,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description="Test a HuggingFace chat model")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/tsinghua/sa/models/hf_exports/llama3_8b",
        help="Path to the exported HF model",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

    print(f"Loading model from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=dtype_map[args.dtype], device_map=args.device
    )
    model.eval()
    print(f"Model loaded on {args.device} ({args.dtype})\n")

    test_prompts = [
        [{"role": "user", "content": "Hello! Can you introduce yourself?"}],
        [{"role": "user", "content": "Write a Python function to check if a number is prime."}],
        [{"role": "user", "content": "What is 23 * 47?"}],
    ]

    for i, messages in enumerate(test_prompts, 1):
        prompt = messages[-1]["content"]
        print(f"{'='*60}")
        print(f"[Test {i}] User: {prompt}")
        print(f"{'='*60}")
        try:
            response = chat(model, tokenizer, messages)
            print(f"Assistant: {response}\n")
        except Exception as e:
            print(f"ERROR: {e}\n")


if __name__ == "__main__":
    main()
