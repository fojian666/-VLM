#!/usr/bin/env python3
"""
合并 LoRA 适配器到基座模型
产出完整模型（~15GB），后续推理无需 peft 库

用法:
    python merge_lora.py \
        --model_name ./models/Qwen2.5-VL-7B-Instruct \
        --adapter_path ./farmland-lora-output/final \
        --output_dir ./farmland-vlm-merged
"""

import argparse
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

# Python 3.12 兼容性
if sys.version_info >= (3, 12):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="合并 LoRA 适配器到基座模型")
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="基座模型路径或 HuggingFace ID",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="LoRA adapter 路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="合并后模型保存目录",
    )
    args = parser.parse_args()

    print(f"[Load] 加载基座模型: {args.model_name}")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True,
    )

    processor = AutoProcessor.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        local_files_only=True,
    )

    print(f"[Load] 加载 LoRA adapter: {args.adapter_path}")
    model = PeftModel.from_pretrained(model, args.adapter_path)

    print("[Merge] 合并权重中，请稍候...")
    model = model.merge_and_unload()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"[Save] 保存合并模型到: {args.output_dir}")
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)

    print("[Done] 合并完成！后续可直接加载此目录进行推理，无需 peft 库。")


if __name__ == "__main__":
    main()
