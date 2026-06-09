# 耕地监测VLM（Agentic Image RAG + 双时相变化检测）

基于 LangGraph 的多模态 Agentic RAG 图像知识库系统，集成**双时相耕地变化检测**与**VLM LoRA 微调**能力。支持批量图片入库、语义向量检索、跨时间对比、AI 智能分类，全程可本地运行。

## 核心能力

### RAG 知识库
- **多模态图像理解**：调用阿里百炼 Qwen-VL 自动生成图片描述
- **语义向量检索**：基于文本嵌入向量进行相似度匹配
- **跨时间对比**：T1/T2 图片分库存储，可分别检索或交叉对比
- **Agentic 查询流程**：Query Understanding → Query Expansion → Vector Recall → Rerank → Explain → Result
- **批量入库**：支持并发控制与重试，适合几万张图片规模

### 智能分类（新增）
- **双模型并行推理**：本地 Qwen2.5-VL-7B-Instruct + 云端 Qwen-VL-Max 同时分析
- **双时相变化检测**：对比前后时相无人机切片，识别非农化/非粮化/建设动土
- **结果共识提示**：两模型一致时显示"达成共识"，分歧时提醒"建议人工复核"
- **实时对比滑块**：拖拽竖线直观对比同一位置前后变化

### VLM 微调（新增）
- **LoRA 微调脚本**：基于 Qwen2.5-VL-7B-Instruct，使用耕地标注数据训练
- **样本自动平衡**：正负样本比例可调（默认 1:2），解决数据不平衡
- **评估体系**：本地模型 zero-shot 评估 + API 模型 prompt 优化对比
- **模型合并工具**：训练完成后一键合并 LoRA 权重到基座模型

## 技术栈

### 后端

| 层级 | 方案 |
|------|------|
| 视觉模型 | 阿里百炼 Qwen-VL-Max（云端）/ Qwen2.5-VL-7B-Instruct（本地） |
| 文本嵌入 | 阿里百炼 text-embedding-v3 |
| 本地分类模型 | Qwen2.5-VL-7B-Instruct + LoRA |
| 数据库 | SQLite（本地文件） |
| 对象存储 | 本地文件系统 |
| 向量存储 | 本地 JSON 索引 + 余弦相似度 / Qdrant |
| 工作流 | LangGraph |
| API 框架 | FastAPI |

### 前端

| 层级 | 方案 |
|------|------|
| 框架 | React 18 + TypeScript |
| 构建工具 | Vite |
| 样式 | Tailwind CSS |
| 路由 | React Router v6 |
| 状态管理 | Zustand |
| 动效 | Canvas 粒子背景、3D 倾斜卡片、鼠标光晕、滚动触发、打字机、图片对比滑块、流光按钮、心跳指示器等 |

## 项目结构

```text
.
├── backend/                        （后端服务）
│   ├── scripts/
│   │   └── batch_ingest_t1_t2.py   （T1/T2 批量入库脚本）
│   ├── src/
│   │   ├── agents/                 （各类 Agent：意图识别、检索、重排等）
│   │   ├── batch_tasks/            （批处理任务：归档、去重、统计等）
│   │   ├── caption/                （图片描述生成：Qwen-VL 封装）
│   │   ├── classification/         （耕地分类服务：本地模型 + API 调用）
│   │   ├── config/                 （配置管理、日志）
│   │   ├── database/               （数据库模型与仓库）
│   │   ├── embeddings/             （文本/图像嵌入模型封装）
│   │   ├── evaluation/             （评估指标）
│   │   ├── graph/                  （LangGraph 工作流定义）
│   │   ├── ingestion/              （图片入库流水线）
│   │   ├── llm/                    （大模型客户端）
│   │   ├── models/                 （DTO、Schema）
│   │   ├── prompts/                （Agent Prompt 模板）
│   │   ├── retrieval/              （检索模块：向量、元数据、混合检索）
│   │   ├── storage/                （对象存储抽象：本地/MinIO）
│   │   └── vector_store/           （向量存储抽象：本地/Qdrant）
│   ├── tests/                      （单元测试）
│   ├── main.py                     （FastAPI 入口）
│   ├── .env.example                （环境变量配置模板）
│   └── pyproject.toml              （依赖配置）
├── frontend/                       （前端应用）
│   ├── src/
│   │   ├── components/             （UI 组件：粒子背景、3D 卡片、对比滑块、打字机等）
│   │   ├── pages/                  （页面：向量库、搜索、对比、智能分类）
│   │   ├── hooks/                  （自定义 Hooks）
│   │   ├── api.ts                  （API 请求封装）
│   │   ├── store.ts                （全局状态管理）
│   │   └── index.css               （全局样式与动画关键帧）
│   ├── index.html
│   ├── package.json
│   ├── tailwind.config.js
│   └── vite.config.ts
├── training/                       （VLM 微调与评估）
│   ├── train.py                    （LoRA 微调脚本）
│   ├── evaluate.py                 （本地模型评估）
│   ├── evaluate_api.py             （API 模型评估 + prompt 优化对比）
│   ├── inference.py                （单条推理脚本）
│   ├── merge_lora.py               （LoRA 权重合并工具）
│   └── requirements.txt            （训练环境依赖）
├── docs/                           （设计文档）
│   ├── PRD.md
│   └── Technical_Architecture.md
├── start.sh                        （一键启动前后端脚本）
└── README.md                       （本文档）
```

## 快速开始

### 1. 安装后端依赖

```bash
cd backend
pip install -e ".[ml]"
```

> 注：`[ml]` 包含 transformers、peft、trl 等训练相关依赖。如仅需运行服务，直接 `pip install -e .` 即可。

### 2. 配置环境变量

复制 `backend/.env.example` 为 `backend/.env`，填入你的阿里百炼 API Key：

```ini
# 阿里百炼（一个 Key 可同时用于 LLM + 视觉 + 嵌入）
LLM_API_KEY=sk-你的密钥
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-turbo

VISION_API_KEY=sk-你的密钥
VISION_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
VISION_MODEL=qwen-vl-max

EMBEDDING_API_KEY=sk-你的密钥
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v3

# 本地分类模型路径（可选，用于本地推理）
CLASSIFY_MODEL_PATH=./training/models/Qwen2.5-VL-7B-Instruct

# 纯本地后端（无需 Docker）
DB_BACKEND=sqlite
DATABASE_URL=sqlite+aiosqlite:///./data/agentic_image_rag.db
VECTOR_BACKEND=local
STORAGE_BACKEND=local

# 批量入库并发控制
INGESTION_CONCURRENCY=8
INGESTION_MAX_RETRIES=3
```

### 3. 批量入库 T1/T2 图片

```bash
cd backend
python scripts/batch_ingest_t1_t2.py
```

执行后：
- 图片存入 `data/images/t1_images/` 和 `t2_images/`
- 描述向量存入 `data/vectors/`
- 元数据存入 SQLite `data/agentic_image_rag.db`

### 4. 启动服务

#### 方式一：一键启动（推荐）

```bash
./start.sh
```

自动启动后端（`localhost:8000`）和前端（`localhost:5173`），支持 `Ctrl+C` 一键关闭。

#### 方式二：手动启动

```bash
# 终端 1：启动后端
cd backend
python main.py

# 终端 2：启动前端
cd frontend
npm install
npm run dev
```

## 功能页面

| 页面 | 路由 | 功能 |
|------|------|------|
| **向量库** | `/vectors` | 查看所有入库图片，支持按 T1/T2 筛选，3D 倾斜卡片 |
| **相似度检索** | `/search` | 文本查询 + 图片参考检索，相似度阈值调节 |
| **配对对比** | `/compare` | T1/T2 图片对并排对比，相似度分数 + 视觉差异滑块 |
| **智能分类** | `/classify` | 上传前后时相切片，双模型并行推理，实时对比滑块 + 打字机效果 |

## VLM 微调（可选）

如需针对特定耕地场景微调模型，准备双时相图片对和标签文件后执行：

```bash
cd training

# 1. 下载基座模型
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir ./models/Qwen2.5-VL-7B-Instruct

# 2. 启动训练（自动平衡样本、保存 checkpoint）
python train.py \
    --model_name ./models/Qwen2.5-VL-7B-Instruct \
    --data_dir /path/to/训练样本 \
    --output_dir ./farmland-lora-output \
    --balance \
    --num_epochs 3

# 3. 合并 LoRA 权重
python merge_lora.py \
    --base_model ./models/Qwen2.5-VL-7B-Instruct \
    --lora_path ./farmland-lora-output/final_lora \
    --output ./farmland-vlm-merged

# 4. 更新 backend/.env 中的 CLASSIFY_MODEL_PATH 指向合并后的模型
```

## 检索能力验证

| 场景 | 相似度 |
|------|--------|
| 同集合检索（T1 搜 T1） | 1.0000（自身）/ 0.85+（相似图） |
| 跨集合检索（T1 搜 T2） | 0.85 ~ 0.91（语义相关图） |

## 注意事项

- `.env` 中的 API Key 请妥善保管，已加入 `.gitignore`，不会提交到仓库
- `data/`、`training/farmland-lora-output/`、`training/models/` 等目录已加入 `.gitignore`
- 本地运行 7B 模型需要充足内存（建议 24GB+），如显存不足可调整 `max_length` 或关闭 gradient checkpointing
- 如需处理几万张以上图片，建议开启本地 SigLIP 模型以节省 API 调用费用
