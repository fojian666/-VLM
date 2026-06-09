#!/usr/bin/env python3
"""
基座模型 / LoRA 模型评估脚本
计算 Accuracy、Precision、Recall、F1

用法:
    python evaluate.py \
        --model_name ./models/Qwen2.5-VL-7B-Instruct \
        --test_json ./farmland-lora-output/test_samples.json \
        --limit 20
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
from qwen_vl_utils import process_vision_info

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

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return output_text


def parse_is_valid(text: str) -> bool | None:
    """从模型输出中提取 is_valid_clue"""
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        data = json.loads(text)
        return bool(data.get("is_valid_clue", False))
    except (json.JSONDecodeError, TypeError):
        pass

    # 兜底：正则匹配
    match = re.search(r'"is_valid_clue"\s*:\s*(true|false)', text, re.IGNORECASE)
    if match:
        return match.group(1).lower() == "true"

    # 再兜底：关键词匹配
    lower = text.lower()
    if '"is_valid_clue": true' in lower or 'true' in lower:
        return True
    if '"is_valid_clue": false' in lower or 'false' in lower:
        return False

    return None


def compute_metrics(y_true, y_pred):
    """计算二分类指标"""
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)

    accuracy = (tp + tn) / len(y_true) if y_true else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "total": len(y_true),
    }


def main():
    parser = argparse.ArgumentParser(description="耕地 VLM 评估脚本")
    parser.add_argument("--model_name", type=str, required=True, help="基座模型路径")
    parser.add_argument("--adapter_path", type=str, default=None, help="LoRA 路径（可选）")
    parser.add_argument("--test_json", type=str, required=True, help="测试集 JSON 路径")
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 条（快速测试）")
    parser.add_argument("--output", type=str, default=None, help="结果保存路径（可选）")
    args = parser.parse_args()

    # 加载测试集
    with open(args.test_json, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if args.limit:
        samples = samples[: args.limit]
        print(f"[Eval] 快速模式：只评估前 {args.limit} 条")
    else:
        print(f"[Eval] 完整评估：共 {len(samples)} 条")

    # 加载模型
    print(f"[Model] 加载模型: {args.model_name}")
    model, processor, device = load_model(args.model_name, args.adapter_path)

    y_true = []
    y_pred = []
    results = []

    for i, sample in enumerate(samples):
        print(f"\n[{i + 1}/{len(samples)}] {sample['filename']} (label={sample['label']})")

        start = time.time()
        raw_output = infer(model, processor, device, sample["image_a"], sample["image_b"])
        elapsed = time.time() - start

        pred_valid = parse_is_valid(raw_output)
        pred_label = 1 if pred_valid else 0

        y_true.append(sample["label"])
        y_pred.append(pred_label)

        print(f"  推理耗时: {elapsed:.1f}s")
        print(f"  模型输出: {raw_output[:200]}...")
        print(f"  解析结果: is_valid={pred_valid} -> pred_label={pred_label}")

        results.append(
            {
                "filename": sample["filename"],
                "label": sample["label"],
                "pred_label": pred_label,
                "pred_valid": pred_valid,
                "raw_output": raw_output,
                "elapsed": elapsed,
            }
        )

    # 计算指标
    metrics = compute_metrics(y_true, y_pred)

    print("\n" + "=" * 50)
    print("评估结果")
    print("=" * 50)
    print(f"样本数: {metrics['total']}")
    print(f"Accuracy  (准确率):  {metrics['accuracy']:.4f}")
    print(f"Precision (精准率):  {metrics['precision']:.4f}")
    print(f"Recall    (召回率):  {metrics['recall']:.4f}")
    print(f"F1 Score  (F1值):    {metrics['f1']:.4f}")
    print(f"混淆矩阵: TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']}, TN={metrics['tn']}")
    print("=" * 50)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(
                {"metrics": metrics, "results": results},
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[Save] 详细结果已保存: {args.output}")


if __name__ == "__main__":
    main()
