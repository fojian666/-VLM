# 耕地非粮化/非农化 VLM 图像分类模型 — 需求说明文档

> 编写日期：2026-06-05  
> 目标：带到有 GPU 的机器上，按此文档完成 LoRA 微调训练 + 推理部署

---

## 一、任务定义

### 1.1 核心任务

**二分类**：输入一张无人机/手机拍摄的耕地现场照片，输出判断——

| 标签 | 含义 | 典型场景 |
|------|------|---------|
| **是**（有效线索） | 存在非粮化或非农化迹象 | 堆放建材、施工痕迹、地面硬化、大棚改种花卉/果树苗圃、挖塘养鱼、搭建非农设施 |
| **否**（非有效线索） | 正常耕作状态或无异常 | 正常种植粮食作物、季节性休耕（土壤未硬化）、合规大棚种菜、农用物资临时堆放 |

### 1.2 关键难点（为什么需要大模型）

- 同一外观，不同用途：大棚种菜合法，大棚种花卉盆景→非粮化
- 同一地表，不同性质：季节性休耕正常，土地硬化+建材→非农化
- 需识别画面中的**文字标识**（施工告示牌、审批公示）
- 需综合**多线索推理**而非单特征匹配

---

## 二、数据说明

### 2.1 现有数据

- 格式：照片文件（jpg/png）
- 标签：二分类（是/否），已有标注
- 内容：耕地非粮化/非农化各类场景的正负样本

### 2.2 训练前数据准备

需要将现有标签转换为 VLM 可训练的**指令对话格式**（JSON），示例：

```json
{
  "image": "photos/IMG_001.jpg",
  "conversations": [
    {
      "from": "human",
      "value": "你是耕地保护监测专家。请判断这张照片中是否存在非粮化或非农化的有效线索。\n请仔细观察：\n1) 是否有建筑材料堆放或施工痕迹\n2) 种植作物类型是否符合耕地用途\n3) 是否有建筑物、硬化地面等非农设施\n4) 画面中是否有相关文字标识（告示牌、审批牌等）\n\n请严格按以下JSON输出：\n{\"is_valid_clue\": true/false, \"category\": \"非粮化/非农化/无\", \"confidence\": \"高/中/低\", \"evidence\": [\"证据1\",\"证据2\"], \"reasoning\": \"综合判断理由\"}"
    },
    {
      "from": "gpt",
      "value": "{\"is_valid_clue\": true, \"category\": \"非农化\", \"confidence\": \"高\", \"evidence\": [\"画面南侧有混凝土搅拌机与砂石堆场\", \"东侧土地已硬化失去耕作层\", \"现场无农作物种植痕迹\"], \"reasoning\": \"三处证据互相印证：施工设备+硬化地面+无作物生长，判定为在建非农设施，属有效线索。\"}"
    }
  ]
}
```

#### 数据划分建议

| 用途 | 比例 | 说明 |
|------|------|------|
| 训练集 | 70% | 用于 LoRA 权重更新 |
| 验证集 | 15% | 每轮训练后评估，防止过拟合 |
| 测试集 | 15% | 最终评估泛化能力，不参与训练 |

#### 数据量要求

- **最低**：200条（勉强可用，效果受限）
- **推荐**：500-1000条（效果明显，性价比高）
- **正负样本比例**：1:1 ~ 1:1.5 均可

---

## 三、模型选型

### 3.1 基座模型

**首选：Qwen2.5-VL-7B-Instruct**

| 项目 | 参数 |
|------|------|
| HuggingFace ID | `Qwen/Qwen2.5-VL-7B-Instruct` |
| 参数量 | 7B |
| 视觉编码 | ViT + 动态分辨率 |
| 中文能力 | 原生中文训练，中文 OCR 能力强 |
| 显存需求（推理） | ~16-18GB（bf16） |
| 显存需求（LoRA训练） | ~20-22GB（batch_size=4, lora_rank=64） |
| 下载地址 | https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct |

备选：`OpenGVLab/InternVL2-8B`（细粒度视觉更强，但中文稍弱）

### 3.2 选型理由

1. 千问系列对中文场景优化最成熟（你的场景涉及中文标识识别）
2. 7B 规模可在单张 RTX 4090 上完成 LoRA 微调
3. 生态成熟，LLaMA-Factory / vLLM 等均有直接支持
4. 通义千问有完善的细粒度视觉问答能力

---

## 四、训练方案

### 4.1 训练方式

**LoRA（Low-Rank Adaptation）微调**

- 不修改基座模型原始参数（~15GB），只训练一个"适配器"（~128MB）
- 适配器 = 挂在注意力层旁的旁路小矩阵
- 训练完成后产出文件：`adapter_model.safetensors`（约128MB）+ `adapter_config.json`

### 4.2 推荐训练框架

**方案A（推荐）：LLaMA-Factory**  
- 项目地址：https://github.com/hiyouga/LLaMA-Factory  
- 特点：可视化Web界面 + 一键训练，对新手友好  
- 内置 Qwen2.5-VL 的完整训练模板

**方案B（更灵活）：直接使用 transformers + peft**  
- 适合需要精细控制训练过程的场景
- 需要手动编写训练脚本（可参考附件的 train.py）

### 4.3 训练超参数

```yaml
# LLaMA-Factory 配置 或 脚本参数
model: Qwen/Qwen2.5-VL-7B-Instruct
finetuning_type: lora

# LoRA 参数
lora_rank: 64              # 低秩矩阵维度，分类任务64足够
lora_alpha: 128            # 缩放系数，通常设 rank 的2倍
lora_target: all           # 视觉+语言层全挂LoRA
lora_dropout: 0.05

# 训练参数
learning_rate: 2.0e-4
lr_scheduler: cosine
batch_size: 4              # 单卡4090≈4，A100≈8-12
gradient_accumulation_steps: 4   # 有效batch = 4×4 = 16
num_epochs: 3              # 小数据集不超过5轮
warmup_ratio: 0.1
max_length: 2048           # 图片+文本的token上限

# 优化器
optim: adamw_torch
weight_decay: 0.01

# 精度
bf16: true                 # A100/4090均支持，节省显存
```

### 4.4 硬件需求

| GPU | 可行性 | 训练时间（500条/3epoch） |
|-----|--------|------------------------|
| RTX 4090 24G | ✅ 推荐 | ~1.5-2小时 |
| RTX 3090 24G | ✅ 可跑 | ~2-3小时 |
| A100 40G | ✅ 充裕 | ~0.5-1小时 |
| RTX 4070 12G | ⚠️ 需降batch_size=1 | ~5-6小时 |
| RTX 3060 12G | ⚠️ 勉强，需QLoRA | ~8-10小时 |
| 显存 <12G | ❌ 不可行 | — |

---

## 五、训练产出与使用

### 5.1 产出文件

```
farmland-lora-output/
├── adapter_config.json          # LoRA配置记录
├── adapter_model.safetensors    # ★ 核心：增量权重，~128MB
├── checkpoint-500/              # 中间检查点（如有）
├── checkpoint-1000/
├── checkpoint-1500/
├── training_args.json           # 训练超参数记录
└── training_loss.png            # 损失曲线（如有）
```

### 5.2 使用方式

**方式一：挂载使用（灵活）**
```python
from peft import PeftModel
base = AutoModel.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", ...)
model = PeftModel.from_pretrained(base, "./farmland-lora-output/checkpoint-1500")
# 推理时 base + adapter 一起用
```

**方式二：合并后使用（交付）**
```python
merged = model.merge_and_unload()
merged.save_pretrained("./farmland-vlm-merged")  # 完整模型~15GB
# 后续直接加载这个目录，不再需要peft库
```

### 5.3 部署成API（生产环境推荐）

```bash
# vLLM 启动命令
python -m vllm.entrypoints.openai.api_server \
    --model ./farmland-vlm-merged \
    --served-model-name farmland-classifier \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.85 \
    --port 8000
```

调用端通过标准 OpenAI 接口格式请求即可。

---

## 六、评估指标

训练完成后，在**测试集**上评估以下指标：

| 指标 | 说明 | 目标值 |
|------|------|--------|
| Accuracy | 整体准确率 | > 90% |
| Precision | 查准率——判"是"的中有多少确实"是" | > 85% |
| Recall | 查全率——真正"是"的被找出来多少 | > 90%（宁可多报不可漏报） |
| F1-Score | 精确率与召回率的调和平均 | > 88% |
| 推理速度 | 单张图推理时间 | < 2秒（4090） |

> **业务偏好**：Recall > Precision（漏报比误报代价更大——遗漏一宗违法用地比多看一张正常照片严重得多）

---

## 七、数据格式转换脚本概要

训练前需写一个 Python 脚本完成以下转换（放在同一台 GPU 机器上跑）：

```
原始数据              →    训练格式（JSON）
├── photos/               [
│   ├── IMG_001.jpg         {
│   ├── IMG_002.jpg           "image": "photos/IMG_001.jpg",
│   └── ...                   "conversations": [...]
├── labels.csv              },
│   文件名, 标签             {
│   IMG_001.jpg, 是           "image": "photos/IMG_002.jpg",
│   IMG_002.jpg, 否           "conversations": [...]
│   ...                     },
                            ...
                            ]
```

转换后生成三个 JSON 文件：
- `train.json`（70%）
- `val.json`（15%）
- `test.json`（15%）

---

## 八、注意事项

1. **图片路径**：JSON 中的 image 字段用**相对路径**，与 JSON 文件位置对应
2. **图片预处理**：VLM 会自动处理分辨率，一般不需要手动 resize，但建议图片长边不超过 4096px 以节省显存
3. **正负样本的 evidence 字段**：
   - 正样本（是）：明确列出具体证据，描述位置和内容
   - 负样本（否）：说明为什么不是，例如"作物长势正常""无硬化无建材""季节休耕非抛荒"
4. **边界案例处理**：模糊不清的照片，confidence 标为"低"，reasoning 注明不确定原因
5. **灾难性遗忘防范**：epoch 不超过 5，learning_rate 不超过 2e-4，建议用 cosine scheduler
6. **训练前验证**：先用基座模型（不加载 LoRA）跑几张图，确认基座模型本身有基本的图像理解能力
7. **版本管理**：适配器文件 + 训练日志 + 评估结果一并归档，方便后续迭代对比
