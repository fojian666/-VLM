"""
耕地分类服务 —— 基于微调后的 Qwen2.5-VL 模型进行双时相推理。

模型路径通过环境变量配置：
    CLASSIFY_MODEL_PATH=./training/farmland-vlm-merged
    CLASSIFY_ADAPTER_PATH=./training/outputs/final_lora  (可选，用于 LoRA 模式)
"""

import base64
import json
import logging
import os
import re
from pathlib import Path

from src.config.settings import get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "你是耕地保护监测专家，专门负责通过对比前后时相的无人机照片，"
    "判断耕地是否发生了非农化、非粮化或建设行为。"
)

HUMAN_PROMPT = (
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

API_SYSTEM_PROMPT = (
    "你是耕地保护监测系统的核心判断模块。请基于以下规则，"
    "对比前后两张无人机航拍切片（间隔约1.5个月），判断是否发生了需要上报的非农化、非粮化或建设动土行为。"
)

API_USER_PROMPT = (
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


class FarmlandClassifier:
    """封装模型加载和推理逻辑，支持单例复用。"""

    def __init__(
        self,
        model_path: str | None = None,
        adapter_path: str | None = None,
        device: str | None = None,
    ):
        settings = get_settings()
        self.model_path = model_path or os.environ.get(
            "CLASSIFY_MODEL_PATH", "Qwen/Qwen2.5-VL-7B-Instruct"
        )
        self.adapter_path = adapter_path or os.environ.get("CLASSIFY_ADAPTER_PATH") or None
        self._device_str = device
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        # 惰性导入：避免模块级导入 torch/transformers 导致未安装时启动失败
        import torch
        from PIL import Image
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from qwen_vl_utils import process_vision_info

        self._torch = torch
        self._Image = Image
        self._PeftModel = PeftModel
        self._AutoModelForImageTextToText = AutoModelForImageTextToText
        self._AutoProcessor = AutoProcessor
        self._process_vision_info = process_vision_info

        device = torch.device(
            self._device_str or ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        self.device = device

        logger.info("Loading classification model from %s", self.model_path)
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_path, trust_remote_code=True, local_files_only=True
            )
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_path,
                dtype=torch.float16,
                trust_remote_code=True,
                local_files_only=True,
            )
        except OSError as exc:
            if "does not appear to have a file named" in str(exc) or "is not a local folder" in str(exc):
                raise RuntimeError(
                    f"模型 '{self.model_path}' 未在本地找到。"
                    f"请先下载: huggingface-cli download {self.model_path} "
                    f"或将 CLASSIFY_MODEL_PATH 指向本地已有模型路径。"
                ) from exc
            raise
        self._model.to(device)

        if self.adapter_path and Path(self.adapter_path).exists():
            logger.info("Loading LoRA adapter from %s", self.adapter_path)
            self._model = PeftModel.from_pretrained(self._model, self.adapter_path)
            self._model.to(device)

        self._model.eval()
        logger.info("Classification model ready on %s", device)

    def classify_pair(self, image_a_path: str, image_b_path: str) -> dict:
        """对双时相图片进行分类，返回结构化结果。"""
        self._ensure_loaded()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_a_path},
                    {"type": "image", "image": image_b_path},
                    {"type": "text", "text": HUMAN_PROMPT},
                ],
            },
        ]

        image_inputs, video_inputs = self._process_vision_info(messages)

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self._torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
            )

        # 去掉输入部分的 tokens
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs["input_ids"], output_ids)
        ]

        raw_text = self._processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        parsed = self._parse_json(raw_text)
        return {
            "image_a": image_a_path,
            "image_b": image_b_path,
            "raw_output": raw_text,
            "result": parsed,
        }

    @staticmethod
    def _parse_json(text: str) -> dict:
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return {"raw_text": text, "parse_error": True}


# 全局单例（懒加载）
_classifier: FarmlandClassifier | None = None


def get_classifier() -> FarmlandClassifier:
    global _classifier
    if _classifier is None:
        _classifier = FarmlandClassifier()
    return _classifier


def classify_image_pair(image_a_path: str, image_b_path: str) -> dict:
    """便捷函数：直接调用分类器对比两张图。"""
    try:
        return get_classifier().classify_pair(image_a_path, image_b_path)
    except ImportError as exc:
        logger.warning("Classification import error: %s", exc)
        raise RuntimeError(
            f"分类模型加载失败: {exc}"
        ) from exc


def _image_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    return f"data:image/jpeg;base64,{base64.b64encode(data).decode()}"


def _parse_api_response(text: str) -> dict:
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r'"is_valid_clue"\s*:\s*(true|false)', text, re.IGNORECASE)
    if match:
        is_valid = match.group(1).lower() == "true"
        return {"is_valid_clue": is_valid, "category": "未知", "confidence": "低", "evidence": [], "reasoning": text}
    return {"is_valid_clue": False, "category": "未知", "confidence": "低", "evidence": [], "reasoning": text, "parse_error": True}


def classify_pair_api(image_a_path: str, image_b_path: str) -> dict:
    """调用云端 Qwen-VL-Max API 进行双时相分类。"""
    import httpx

    settings = get_settings()
    api_key = settings.vision_api_key or settings.llm_api_key
    if not api_key:
        raise RuntimeError("未配置 vision_api_key 或 llm_api_key，请在 .env 文件中设置")

    base_url = (settings.vision_base_url or settings.llm_base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
    model = settings.vision_model or "qwen-vl-max"

    messages = [
        {"role": "system", "content": API_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _image_to_base64(image_a_path)}},
                {"type": "image_url", "image_url": {"url": _image_to_base64(image_b_path)}},
                {"type": "text", "text": API_USER_PROMPT},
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

    resp = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    raw_text = data["choices"][0]["message"]["content"]
    parsed = _parse_api_response(raw_text)
    return {
        "image_a": image_a_path,
        "image_b": image_b_path,
        "raw_output": raw_text,
        "result": parsed,
    }
