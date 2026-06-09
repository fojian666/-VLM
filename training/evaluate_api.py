#!/usr/bin/env python3
"""
API 模型评估脚本（Qwen-VL-Max / DashScope）
与 evaluate.py 结果做对比

用法:
    python evaluate_api.py \
        --test_json ./farmland-lora-output/test_samples.json \
        --limit 20 \
        --api_key sk-xxx \
        --base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
        --model qwen-vl-max
"""

import argparse
import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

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
    "你是耕地保护监测系统的核心判断模块。请基于以下规则，对比前后两张无人机航拍切片（间隔约1.5个月），判断是否发生了需要上报的非农化、非粮化或建设动土行为。\n\n"
    "【关键排除规则——以下情况不算违规，必须判为 false】\n"
    "1. 正常的农作物生长过程（如播种→出苗→长叶、颜色由浅变深）不属于非粮化\n"
    "2. 季节性休耕与复耕、收割后短暂裸露、翻土备播属于正常农事，不算动土\n"
    "3. 仅因光照、季节导致的植被颜色深浅变化不算变化\n"
    "4. 农田内部正常的灌溉设施、田埂、简易塑料棚（非永久性建筑）不算非农化\n\n"
    "【真正需要报警的违规变化】\n"
    "- 非农化：新增永久性建筑物、房屋、厂房、硬化地面（水泥/沥青）、停车场、围墙、塔吊等施工设备\n"
    "- 非粮化：耕地被改种长期经济林木、花卉苗木、草坪绿化、果树苗圃（排除正常轮作）\n"
    "- 动土：建设性大规模深挖、填埋、堆土（非耕作性质的平整）、施工便道、渣土堆放\n\n"
    "请严格按以下JSON输出：\n"
    '{"is_valid_clue": true/false, "category": "非农化/非粮化/动土/无", '
    '"confidence": "高/中/低", "evidence": ["证据1","证据2"], '
    '"reasoning": "综合判断理由"}'
)


def image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"


def infer_api(
    api_key: str,
    base_url: str,
    model: str,
    image_a: str,
    image_b: str,
    timeout: int = 120,
    max_retries: int = 3,
) -> str:
    """通过 API 调用 Qwen-VL-Max 进行推理（带重试）"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_to_base64(image_a)}},
                {"type": "image_url", "image_url": {"url": image_to_base64(image_b)}},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 512,
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    url = f"{base_url.rstrip('/')}/chat/completions"
    last_err = None
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
        except Exception as exc:
            last_err = exc
            print(f"    API 调用失败 (尝试 {attempt + 1}/{max_retries}): {exc}")
            if attempt < max_retries - 1:
                import time
                time.sleep(2 ** attempt)
    raise last_err


def parse_is_valid(text: str) -> bool | None:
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

    match = re.search(r'"is_valid_clue"\s*:\s*(true|false)', text, re.IGNORECASE)
    if match:
        return match.group(1).lower() == "true"

    lower = text.lower()
    if '"is_valid_clue": true' in lower or 'true' in lower:
        return True
    if '"is_valid_clue": false' in lower or 'false' in lower:
        return False

    return None


def compute_metrics(y_true, y_pred):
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
    parser = argparse.ArgumentParser(description="API 模型评估脚本 (Qwen-VL-Max)")
    parser.add_argument("--test_json", type=str, required=True, help="测试集 JSON 路径")
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 条")
    parser.add_argument("--api_key", type=str, default=os.environ.get("VISION_API_KEY"), help="API Key")
    parser.add_argument("--base_url", type=str, default="https://dashscope.aliyuncs.com/compatible-mode/v1", help="API Base URL")
    parser.add_argument("--model", type=str, default="qwen-vl-max", help="模型名称")
    parser.add_argument("--output", type=str, default=None, help="结果保存路径")
    args = parser.parse_args()

    if not args.api_key:
        print("错误: 未提供 API Key，请通过 --api_key 或环境变量 VISION_API_KEY 设置")
        sys.exit(1)

    with open(args.test_json, "r", encoding="utf-8") as f:
        samples = json.load(f)

    if args.limit:
        samples = samples[: args.limit]
        print(f"[Eval] API 快速模式：只评估前 {args.limit} 条")
    else:
        print(f"[Eval] API 完整评估：共 {len(samples)} 条")

    print(f"[Model] API 模型: {args.model}")

    y_true = []
    y_pred = []
    results = []

    for i, sample in enumerate(samples):
        print(f"\n[{i + 1}/{len(samples)}] {sample['filename']} (label={sample['label']})")

        start = time.time()
        try:
            raw_output = infer_api(
                args.api_key,
                args.base_url,
                args.model,
                sample["image_a"],
                sample["image_b"],
            )
        except Exception as exc:
            print(f"  API 调用失败: {exc}")
            raw_output = ""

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

    metrics = compute_metrics(y_true, y_pred)

    print("\n" + "=" * 50)
    print(f"API 模型 ({args.model}) 评估结果")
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
                {"metrics": metrics, "results": results, "model": args.model},
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[Save] 详细结果已保存: {args.output}")


if __name__ == "__main__":
    main()
