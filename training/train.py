#!/usr/bin/env python3
"""
双时相 VLM LoRA 训练脚本
基于 Qwen2.5-VL-7B-Instruct，支持 MPS/CUDA/CPU 自动检测

用法:
    python train.py \
        --model_name ./models/Qwen2.5-VL-7B-Instruct \
        --data_dir ./data \
        --output_dir ./farmland-lora-output \
        --balance
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
)
from qwen_vl_utils import process_vision_info

# Python 3.12 兼容性：避免 TextIOWrapper 静默崩溃问题
if sys.version_info >= (3, 12):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# ============ 配置常量 ============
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

POSITIVE_EVIDENCE_POOL = [
    "后时相出现新增建筑物或硬化地面",
    "种植作物从粮食作物改为非粮作物",
    "现场出现施工设备或建筑堆料",
    "土地被挖掘或出现动土痕迹",
    "后时相新增了非农设施",
]

NEGATIVE_EVIDENCE_POOL = [
    "前后时相无明显变化，土地状态保持一致",
    "作物长势正常，未见违规种植或建设",
    "无新增建筑物、无硬化地面、无施工痕迹",
    "土地未被挖掘，未见动土或堆料行为",
]

POSITIVE_REASONING_POOL = [
    "后时相相比前时相发生了明显变化，出现非农化迹象，属于有效线索。",
    "对比前后时相，后时相出现明显的非粮化建设痕迹，属于有效线索。",
    "前后时相对比发现土地被非法动用，存在动土堆料行为，属于有效线索。",
]

NEGATIVE_REASONING_POOL = [
    "前后时相基本一致，未发现非农化、非粮化或建设行为。",
    "两期影像对比显示耕地状态正常，无业务变化。",
]


# ============ 数据加载 ============
def load_data(data_dir: str):
    """读取 labels.txt，返回样本列表（含 A/B 图片路径）"""
    data_dir = Path(data_dir)
    labels_file = data_dir / "labels.txt"

    if not labels_file.exists():
        raise FileNotFoundError(f"找不到标签文件: {labels_file}")

    samples = []
    with open(labels_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            filename = parts[0]
            try:
                label = int(parts[1])
            except ValueError:
                continue

            image_a = data_dir / "A" / filename
            image_b = data_dir / "B" / filename

            if image_a.exists() and image_b.exists():
                samples.append(
                    {
                        "filename": filename,
                        "label": label,
                        "image_a": str(image_a),
                        "image_b": str(image_b),
                    }
                )
            else:
                print(f"警告: 缺少图片文件 {filename}，跳过")

    return samples


def balance_samples(samples: list, neg_pos_ratio: int = 2):
    """
    下采样负样本，使正负比例约等于指定比例。
    默认 neg_pos_ratio=2 表示 2:1（负:正）。
    """
    pos = [s for s in samples if s["label"] == 1]
    neg = [s for s in samples if s["label"] == 0]

    target_neg = len(pos) * neg_pos_ratio
    if len(neg) > target_neg:
        neg = random.sample(neg, target_neg)

    balanced = pos + neg
    random.shuffle(balanced)
    print(
        f"[Balance] 正样本: {len(pos)}, 负样本: {len(neg)}, "
        f"总计: {len(balanced)}, 比例: {len(neg)}:{len(pos)}"
    )
    return balanced


def stratified_split(samples: list, train_ratio=0.7, val_ratio=0.15, seed=42):
    """分层划分数据集，保持正负样本比例"""
    random.seed(seed)

    pos = [s for s in samples if s["label"] == 1]
    neg = [s for s in samples if s["label"] == 0]

    random.shuffle(pos)
    random.shuffle(neg)

    def _split(lst, tr, vr):
        n = len(lst)
        train_n = int(n * tr)
        val_n = int(n * vr)
        return lst[:train_n], lst[train_n : train_n + val_n], lst[train_n + val_n :]

    p_tr, p_va, p_te = _split(pos, train_ratio, val_ratio)
    n_tr, n_va, n_te = _split(neg, train_ratio, val_ratio)

    train = p_tr + n_tr
    val = p_va + n_va
    test = p_te + n_te

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)

    return train, val, test


# ============ 训练样本生成 ============
def build_answer(label: int) -> str:
    """根据标签生成 assistant 的 JSON 回答"""
    if label == 1:
        category = random.choice(["非农化", "非粮化", "动土"])
        evidence = random.choice(POSITIVE_EVIDENCE_POOL)
        reasoning = random.choice(POSITIVE_REASONING_POOL)
        return json.dumps(
            {
                "is_valid_clue": True,
                "category": category,
                "confidence": "高",
                "evidence": [evidence],
                "reasoning": reasoning,
            },
            ensure_ascii=False,
        )
    else:
        evidence = random.choice(NEGATIVE_EVIDENCE_POOL)
        reasoning = random.choice(NEGATIVE_REASONING_POOL)
        return json.dumps(
            {
                "is_valid_clue": False,
                "category": "无",
                "confidence": "高",
                "evidence": [evidence],
                "reasoning": reasoning,
            },
            ensure_ascii=False,
        )


# ============ Dataset ============
class FarmlandDataset(torch.utils.data.Dataset):
    """双时相 VLM 训练数据集"""

    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        answer = build_answer(sample["label"])

        # Qwen2.5-VL 的多图对话格式
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sample["image_a"]},
                    {"type": "image", "image": sample["image_b"]},
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
            {"role": "assistant", "content": answer},
        ]

        # 提取图片/视频输入
        image_inputs, video_inputs = process_vision_info(messages)

        # 完整对话文本（含 assistant 回答）
        full_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        # 仅 user 文本（含 generation prompt）
        user_messages = messages[:-1]  # 去掉 assistant
        user_text = self.processor.apply_chat_template(
            user_messages, tokenize=False, add_generation_prompt=True
        )

        # 分别编码，用于构造 labels
        full_inputs = self.processor(
            text=[full_text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding=True,
        )

        user_inputs = self.processor(
            text=[user_text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding=True,
        )

        # 构造 labels：user 部分（含 generation prompt）mask 为 -100
        input_ids = full_inputs.input_ids.squeeze(0)
        labels = input_ids.clone()
        user_length = user_inputs.input_ids.shape[1]
        labels[:user_length] = -100

        item = {
            "input_ids": input_ids,
            "attention_mask": full_inputs.attention_mask.squeeze(0),
            "labels": labels,
        }

        # Qwen2.5-VL 的图片特征字段
        if "pixel_values" in full_inputs:
            item["pixel_values"] = full_inputs.pixel_values
        if "image_grid_thw" in full_inputs:
            item["image_grid_thw"] = full_inputs.image_grid_thw

        return item


# ============ DataCollator ============
class FarmlandDataCollator:
    """处理 batch padding，兼容 VLM 图片输入"""

    def __init__(self, processor):
        self.processor = processor
        self.pad_token_id = processor.tokenizer.pad_token_id

    def __call__(self, features):
        input_ids = [f["input_ids"] for f in features]
        attention_masks = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]

        max_len = max(len(x) for x in input_ids)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for i in range(len(features)):
            pad_len = max_len - len(input_ids[i])
            batch_input_ids.append(
                torch.cat(
                    [
                        input_ids[i],
                        torch.full(
                            (pad_len,), self.pad_token_id, dtype=torch.long
                        ),
                    ]
                )
            )
            batch_attention_mask.append(
                torch.cat(
                    [attention_masks[i], torch.zeros(pad_len, dtype=torch.long)]
                )
            )
            batch_labels.append(
                torch.cat(
                    [labels[i], torch.full((pad_len,), -100, dtype=torch.long)]
                )
            )

        batch = {
            "input_ids": torch.stack(batch_input_ids),
            "attention_mask": torch.stack(batch_attention_mask),
            "labels": torch.stack(batch_labels),
        }

        # 图片特征：batch_size=1 时直接取，>1 时 concat
        if "pixel_values" in features[0] and features[0]["pixel_values"] is not None:
            batch["pixel_values"] = torch.cat(
                [f["pixel_values"] for f in features], dim=0
            )
        if "image_grid_thw" in features[0] and features[0]["image_grid_thw"] is not None:
            batch["image_grid_thw"] = torch.cat(
                [f["image_grid_thw"] for f in features], dim=0
            )

        return batch


# ============ 模型加载 ============
def load_model_and_processor(model_name: str):
    """加载模型和 processor，自动检测设备"""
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
        print("[Device] 使用 CPU（速度会很慢）")

    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
    )

    # MPS/CPU 下 device_map 不传，手动 to(device)
    if device in ("mps", "cpu"):
        model = model.to(device)
    else:
        model = model.to(device)

    # 开启 gradient checkpointing 节省显存
    model.gradient_checkpointing_enable()

    return model, processor, device


def setup_lora(model, rank=32, alpha=64, dropout=0.05):
    """挂载 LoRA 适配器"""
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ============ 主函数 ============
def main():
    parser = argparse.ArgumentParser(
        description="耕地非粮化/非农化 VLM LoRA 微调训练"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="基座模型路径或 HuggingFace ID",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="数据目录（包含 A/、B/、labels.txt）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="训练输出目录",
    )
    parser.add_argument(
        "--balance",
        action="store_true",
        help="是否对负样本进行下采样平衡（默认 2:1）",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank (默认 32)",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=64,
        help="LoRA alpha (默认 64)",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="训练轮数 (默认 3)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="per-device batch size (默认 1)",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=8,
        help="梯度累积步数 (默认 8)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=2e-4,
        help="学习率 (默认 2e-4)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=1024,
        help="最大序列长度 (默认 1024)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子 (默认 42)",
    )
    args = parser.parse_args()

    # 固定随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 加载数据
    print(f"[Data] 从 {args.data_dir} 加载数据...")
    samples = load_data(args.data_dir)
    print(f"[Data] 共加载 {len(samples)} 个有效样本")

    pos_count = sum(1 for s in samples if s["label"] == 1)
    neg_count = sum(1 for s in samples if s["label"] == 0)
    print(f"[Data] 正样本(变化): {pos_count}, 负样本(无变化): {neg_count}")

    # 样本均衡
    if args.balance:
        samples = balance_samples(samples)

    # 划分数据集
    train_samples, val_samples, test_samples = stratified_split(
        samples, train_ratio=0.7, val_ratio=0.15, seed=args.seed
    )
    print(
        f"[Split] 训练集: {len(train_samples)}, "
        f"验证集: {len(val_samples)}, 测试集: {len(test_samples)}"
    )

    # 保存测试集（后续评估用）
    os.makedirs(args.output_dir, exist_ok=True)
    with open(
        os.path.join(args.output_dir, "test_samples.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(test_samples, f, ensure_ascii=False, indent=2)

    # 加载模型
    print(f"[Model] 加载模型: {args.model_name}")
    model, processor, device = load_model_and_processor(args.model_name)

    # 挂载 LoRA
    model = setup_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)

    # 构造数据集
    print("[Dataset] 构造训练/验证数据集...")
    train_dataset = FarmlandDataset(train_samples, processor)
    val_dataset = FarmlandDataset(val_samples, processor)

    # DataCollator
    data_collator = FarmlandDataCollator(processor)

    # 训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        fp16=(device in ("mps", "cpu")),
        bf16=(device == "cuda"),
        remove_unused_columns=False,
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # 开始训练
    print("[Train] 开始训练...")
    trainer.train()

    # 保存最终模型
    final_dir = os.path.join(args.output_dir, "final")
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)

    # 保存训练参数
    with open(
        os.path.join(args.output_dir, "training_args.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"[Done] 训练完成，模型保存至: {final_dir}")


if __name__ == "__main__":
    main()
