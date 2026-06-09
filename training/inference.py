#!/usr/bin/env python3
"""
双时相 VLM 推理脚本
支持基座模型 / 基座+LoRA 两种模式

用法:
    # 基座模型推理（无 LoRA）
    python inference.py \
        --model_name ./models/Qwen2.5-VL-7B-Instruct \
        --image_a data/A/2236.jpg \
        --image_b data/B/2236.jpg

    # 加载 LoRA 适配器推理
    python inference.py \
        --model_name ./models/Qwen2.5-VL-7B-Instruct \
        --adapter_path ./farmland-lora-output/final \
        --image_a data/A/2236.jpg \
        --image_b data/B/2236.jpg
"""

import argparse
import json
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info

# Python 3.12 兼容性
if sys.version_info >= (3, 12):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

SYSTEM_PROMPT = (
    "你是耕地保护监测专家，专门负责通过对比前后时相的无人机照片，"
    "判断耕地是否发生了非农化、非粮化或建设行为。"
)

USER_PROMPT = (
    "对比这两张前后时相的无人机照片（前时相与后时相，间隔1.5个月），"
    "判断是否发生了建设行为或非粮化非农化变化。\n\n"
    "请仔细观察：\n"
    "1) 后时相比前时相是否新增了建筑物、硬化地面、施工设备\n"
    "2) 种植作物类型是否发生了改变（如粮食改花卉/果树）\n"
    "3) 是否有土地被挖掘、堆料、动土痕迹\n"
    "4) 画面中是否有相关文字标识\n\n"
    "请严格按以下JSON输出：\n"
    '{"is_valid_clue": true/false, "category": "非农化/非粮化/动土/无", '
    '"confidence": "高/中/低", "evidence": ["证据1","证据2"], '
    '"reasoning": "综合判断理由"}'
)


def load_model(model_name: str, adapter_path: str = None):
    """加载模型和 processor"""
    processor = AutoProcessor.from_pretrained(
        model_name, trust_remote_code=True, local_files_only=True
    )

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
        print("[Device] 使用 CUDA")
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
        print("[Device] 使用 MPS (Apple Silicon)")
    else:
        device = "cpu"
        dtype = torch.float32
        print("[Device] 使用 CPU")

    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
    ).to(device)

    if adapter_path:
        print(f"[Adapter] 加载 LoRA: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.to(device)

    model.eval()
    return model, processor, device


def infer(model, processor, device, image_a: str, image_b: str):
    """执行推理"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_a},
                {"type": "image", "image": image_b},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]

    image_inputs, video_inputs = process_vision_info(messages)

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )

    # 去掉输入部分的 tokens，只保留生成内容
    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return output_text


def main():
    parser = argparse.ArgumentParser(description="耕地 VLM 双时相推理")
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="基座模型路径或 HuggingFace ID",
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="LoRA adapter 路径（可选）",
    )
    parser.add_argument(
        "--image_a",
        type=str,
        required=True,
        help="前时相图片路径",
    )
    parser.add_argument(
        "--image_b",
        type=str,
        required=True,
        help="后时相图片路径",
    )
    args = parser.parse_args()

    print(f"[Model] 加载模型: {args.model_name}")
    model, processor, device = load_model(args.model_name, args.adapter_path)

    print(f"[Infer] 推理: {args.image_a} + {args.image_b}")
    result = infer(model, processor, device, args.image_a, args.image_b)

    print("\n========== 推理结果 ==========")
    print(result)
    print("==============================\n")

    # 尝试解析 JSON
    try:
        parsed = json.loads(result)
        print("[JSON] 解析成功:")
        print(json.dumps(parsed, ensure_ascii=False, indent=2))
    except json.JSONDecodeError:
        print("[Warning] 输出不是标准 JSON，请检查模型输出格式")


if __name__ == "__main__":
    main()
