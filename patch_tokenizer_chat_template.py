#!/usr/bin/env python3
"""Patch an exported HF tokenizer to include a Llama 3 chat template.

Usage:
    python patch_tokenizer_chat_template.py /path/to/exported/model
"""

import argparse
import json
from pathlib import Path

LLAMA3_CHAT_TEMPLATE = (
    "{% set loop_messages = messages %}"
    "{% for message in loop_messages %}"
    "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'"
    "+ message['content'] | trim + '<|eot_id|>' %}"
    "{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}"
    "{{ content }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
    "{% endif %}"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", help="Path to the exported HF model directory")
    parser.add_argument("--template", default=LLAMA3_CHAT_TEMPLATE, help="Chat template string")
    args = parser.parse_args()

    config_path = Path(args.model_path) / "tokenizer_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"{config_path} not found")

    with open(config_path) as f:
        config = json.load(f)

    config["chat_template"] = args.template

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Patched {config_path} with chat_template")


if __name__ == "__main__":
    main()
