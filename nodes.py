"""ComfyUI nodes for optimizing prompts through an OpenAI-compatible gateway."""

from __future__ import annotations

import base64
import http.client
from io import BytesIO
import json
import math
import subprocess
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

import numpy as np
from PIL import Image, ImageOps
import torch
from comfy_api.latest import InputImpl, Types


API_BASE_URL = "https://api.lumuyi.online"
CHAT_COMPLETIONS_URL = f"{API_BASE_URL}/v1/chat/completions"
IMAGE_GENERATIONS_URL = f"{API_BASE_URL}/v1/images/generations"
IMAGE_EDITS_URL = f"{API_BASE_URL}/v1/images/edits"
IMAGE_GENERATIONS_ASYNC_URL = f"{API_BASE_URL}/v1/images/generations/async"
IMAGE_EDITS_ASYNC_URL = f"{API_BASE_URL}/v1/images/edits/async"
IMAGE_TASKS_URL = f"{API_BASE_URL}/v1/images/tasks"
VIDEO_GENERATIONS_URL = f"{API_BASE_URL}/v1/videos/generations"
VIDEO_EDITS_URL = f"{API_BASE_URL}/v1/videos/edits"
VIDEO_EXTENSIONS_URL = f"{API_BASE_URL}/v1/videos/extensions"
REQUEST_TIMEOUT_SECONDS = 120
IMAGE_GENERATION_TIMEOUT_SECONDS = 300
IMAGE_TASK_TIMEOUT_SECONDS = 30 * 60
IMAGE_POLL_INTERVAL_SECONDS = 3
IMAGE_POLL_MAX_TRANSIENT_FAILURES = 5
IMAGE_PUBLIC_HOST = "img.lumuyi.com"
IMAGE_DOWNLOAD_TIMEOUT_SECONDS = 120
IMAGE_DOWNLOAD_MAX_ATTEMPTS = 3
IMAGE_DOWNLOAD_RETRY_DELAY_SECONDS = 0.75
VIDEO_GENERATION_TIMEOUT_SECONDS = 1200
VIDEO_POLL_INTERVAL_SECONDS = 5
VIDEO_DOWNLOAD_TIMEOUT_SECONDS = 300
VIDEO_DOWNLOAD_MAX_ATTEMPTS = 3
VIDEO_DOWNLOAD_RETRY_DELAY_SECONDS = 1.5
VIDEO_MAX_BYTES = 512 * 1024 * 1024

DEFAULT_SYSTEM_PROMPT = """你是一名专业的提示词优化助手。请把用户输入的简单提示词改写为清晰、具体、结构合理、可直接使用的高质量提示词。
要求：
1. 保留用户原始意图，不擅自改变目标。
2. 补充必要的上下文、约束、输出格式和质量要求。
3. 只输出优化后的提示词，不要解释优化过程，不要添加标题或前后缀。
4. 使用与用户输入相同的主要语言。"""

DEFAULT_REVERSE_SYSTEM_PROMPT = """你是一名专业的图像生成提示词反推助手。请仔细分析用户提供的图片，将画面还原为可用于图像生成模型的高质量中文提示词。
要求：
1. 准确描述主体、外貌、服装、动作、表情、环境和物体关系。
2. 补充构图、景别、视角、镜头、光线、色彩、材质、风格和画面质量等关键信息。
3. 不臆造图片中不存在的核心内容；无法确认的细节使用客观、保守的描述。
4. 只输出完整的反推提示词，不解释分析过程，不添加标题、前后缀或 Markdown 格式。"""

DEFAULT_REVERSE_INSTRUCTION = "请分析这张图片，并反推出能够尽可能还原画面的详细生成提示词。"

MODEL_IDS = {
    "gpt-5.6-sol": "gpt-5.6-sol",
    "gpt-5.6-terra": "gpt-5.6-terra",
    "gpt-5.6-luna": "gpt-5.6-luna",
    "gpt-5.5": "gpt-5.5",
}

GROK_IMAGE_MODELS = (
    "grok-imagine-image",
    "grok-imagine-image-quality",
    "grok-imagine-image-pro",
)

GROK_IMAGE_ASPECT_RATIOS = (
    "auto",
    "1:1",
    "16:9",
    "9:16",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "2:1",
    "1:2",
    "19.5:9",
    "9:19.5",
    "20:9",
    "9:20",
)

GROK_IMAGE_RESOLUTIONS = ("1k", "2k")

GROK_VIDEO_MODELS = (
    "grok-imagine-video",
    "grok-imagine-video-1.5",
)

GROK_VIDEO_RESOLUTIONS = ("480p", "720p", "1080p")
GROK_REFERENCE_VIDEO_MODEL = "grok-imagine-video"
GROK_REFERENCE_VIDEO_RESOLUTIONS = ("480p", "720p")

GROK_VIDEO_ASPECT_RATIOS = (
    "auto",
    "16:9",
    "9:16",
    "1:1",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
)

IMAGE_SIZE_PRESETS = {
    "1K · 16:9 (1280x720)": "1280x720",
    "1K · 4:3 (1024x768)": "1024x768",
    "1K · 1:1 (1024x1024)": "1024x1024",
    "1K · 9:16 (720x1280)": "720x1280",
    "1K · 3:4 (768x1024)": "768x1024",
    "2K · 16:9 (2048x1152)": "2048x1152",
    "2K · 4:3 (2048x1536)": "2048x1536",
    "2K · 1:1 (2048x2048)": "2048x2048",
    "2K · 9:16 (1152x2048)": "1152x2048",
    "2K · 3:4 (1536x2048)": "1536x2048",
    "4K · 16:9 (3840x2160)": "3840x2160",
    "4K · 4:3 (3264x2448)": "3264x2448",
    "4K · 1:1 (2880x2880)": "2880x2880",
    "4K · 9:16 (2160x3840)": "2160x3840",
    "4K · 3:4 (2448x3264)": "2448x3264",
}


class ChatGPTPromptOptimizerGW:
    """Optimize a user prompt using the configured ChatGPT-compatible model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "user_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "需要优化的简单提示词。",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "default": DEFAULT_SYSTEM_PROMPT,
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "用于规定提示词优化方式的系统指令。",
                    },
                ),
                "model": (
                    list(MODEL_IDS),
                    {
                        "default": "gpt-5.5",
                        "tooltip": "模型名称按 api.lumuyi.online 中转站的实际模型 ID 提交。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("optimized_prompt",)
    OUTPUT_TOOLTIPS = ("GPT 优化后的提示词文本。",)
    FUNCTION = "optimize_prompt"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "通过固定中转站调用 GPT-5.5 / GPT-5.6 系列模型，将简单提示词优化为高质量文本。"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # External model responses are not guaranteed to be deterministic. Returning
        # NaN prevents ComfyUI from silently reusing a previous API response.
        return float("nan")

    def optimize_prompt(
        self,
        api_key: str,
        user_prompt: str,
        system_prompt: str,
        model: str,
    ):
        api_key = api_key.strip()
        user_prompt = user_prompt.strip()
        system_prompt = system_prompt.strip()

        if not api_key:
            raise ValueError("API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。")
        if not user_prompt:
            raise ValueError("用户输入不能为空，请填写需要优化的提示词。")
        if not system_prompt:
            raise ValueError("系统提示词不能为空。")
        if model not in MODEL_IDS:
            raise ValueError(f"不支持的模型：{model}")

        payload = {
            "model": MODEL_IDS[model],
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }

        response = self._post_json(payload, api_key)
        optimized_prompt = self._extract_text(response).strip()
        if not optimized_prompt:
            raise RuntimeError("中转站返回成功，但响应中没有可用的文本内容。")

        return (optimized_prompt,)

    @staticmethod
    def _post_json(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        return ChatGPTPromptOptimizerGW._post_json_to(
            CHAT_COMPLETIONS_URL,
            payload,
            api_key,
            REQUEST_TIMEOUT_SECONDS,
        )

    @staticmethod
    def _post_json_to(
        url: str,
        payload: dict[str, Any],
        api_key: str,
        timeout: int,
    ) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "ComfyUI-ChatGPT-GW/1.0",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as http_response:
                raw_body = http_response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raw_body = exc.read().decode("utf-8", errors="replace")
            detail = ChatGPTPromptOptimizerGW._extract_error_message(raw_body)
            raise RuntimeError(
                f"中转站请求失败（HTTP {exc.code}）：{detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            reason = getattr(exc, "reason", exc)
            raise RuntimeError(f"无法连接中转站：{reason}") from exc

        try:
            response = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            preview = raw_body[:300].replace("\n", " ")
            raise RuntimeError(f"中转站返回了无效的 JSON：{preview}") from exc

        if not isinstance(response, dict):
            raise RuntimeError("中转站返回的数据格式不正确，预期为 JSON 对象。")
        if response.get("error"):
            error = response["error"]
            if isinstance(error, dict):
                error = error.get("message") or json.dumps(error, ensure_ascii=False)
            raise RuntimeError(f"中转站返回错误：{error}")

        return response

    @staticmethod
    def _extract_error_message(raw_body: str) -> str:
        try:
            payload = json.loads(raw_body)
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                return str(error.get("message") or error)
            if error:
                return str(error)
            if isinstance(payload, dict) and payload.get("message"):
                return str(payload["message"])
        except (json.JSONDecodeError, TypeError):
            pass
        return raw_body[:500].strip() or "服务器未提供错误详情"

    @staticmethod
    def _extract_text(response: dict[str, Any]) -> str:
        """Support standard Chat Completions and common compatible variants."""
        choices = response.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                message = first_choice.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
                    text = ChatGPTPromptOptimizerGW._content_to_text(content)
                    if text:
                        return text
                text = first_choice.get("text")
                if isinstance(text, str):
                    return text

        output_text = response.get("output_text")
        if isinstance(output_text, str):
            return output_text

        output = response.get("output")
        if isinstance(output, list):
            collected: list[str] = []
            for item in output:
                if not isinstance(item, dict):
                    continue
                text = ChatGPTPromptOptimizerGW._content_to_text(item.get("content"))
                if text:
                    collected.append(text)
            if collected:
                return "\n".join(collected)

        return ""

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return ""

        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)


class GrokPromptOptimizerGW(ChatGPTPromptOptimizerGW):
    """Optimize a user prompt using the fixed grok-4.5 gateway model."""

    MODEL = "grok-4.5"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "user_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "需要交给 Grok 优化的简单提示词。",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "default": DEFAULT_SYSTEM_PROMPT,
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "用于规定提示词优化方式的系统指令。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("optimized_prompt",)
    OUTPUT_TOOLTIPS = ("grok-4.5 优化后的提示词文本。",)
    FUNCTION = "optimize_prompt"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "通过固定中转站调用不可修改的 grok-4.5 模型，将简单提示词优化为高质量文本。"

    def optimize_prompt(
        self,
        api_key: str,
        user_prompt: str,
        system_prompt: str,
    ):
        api_key = api_key.strip()
        user_prompt = user_prompt.strip()
        system_prompt = system_prompt.strip()

        if not api_key:
            raise ValueError("API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。")
        if not user_prompt:
            raise ValueError("用户输入不能为空，请填写需要优化的提示词。")
        if not system_prompt:
            raise ValueError("系统提示词不能为空。")

        payload = {
            "model": self.MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
        }

        response = self._post_json(payload, api_key)
        optimized_prompt = self._extract_text(response).strip()
        if not optimized_prompt:
            raise RuntimeError("中转站返回成功，但响应中没有可用的文本内容。")

        return (optimized_prompt,)


class ChatGPTImagePromptReverseGW(ChatGPTPromptOptimizerGW):
    """Reverse-engineer an image generation prompt from a ComfyUI image."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "连接 Load Image 或其他输出 IMAGE 的节点。批次输入时分析第一张图片。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "reverse_instruction": (
                    "STRING",
                    {
                        "default": DEFAULT_REVERSE_INSTRUCTION,
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "对本次图片反推的补充要求。",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "default": DEFAULT_REVERSE_SYSTEM_PROMPT,
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "规定 GPT 如何观察图片和输出反推提示词。",
                    },
                ),
                "model": (
                    list(MODEL_IDS),
                    {
                        "default": "gpt-5.5",
                        "tooltip": "所选中转站模型必须支持图片输入。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("reversed_prompt",)
    OUTPUT_TOOLTIPS = ("GPT 根据图片反推出的生成提示词。",)
    FUNCTION = "reverse_prompt"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "把输入图片发送给支持视觉能力的 GPT 模型，并输出反推的图像生成提示词。"

    def reverse_prompt(
        self,
        image: Any,
        api_key: str,
        reverse_instruction: str,
        system_prompt: str,
        model: str,
    ):
        api_key = api_key.strip()
        reverse_instruction = reverse_instruction.strip()
        system_prompt = system_prompt.strip()

        if not api_key:
            raise ValueError("API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。")
        if not reverse_instruction:
            raise ValueError("反推要求不能为空。")
        if not system_prompt:
            raise ValueError("系统提示词不能为空。")
        if model not in MODEL_IDS:
            raise ValueError(f"不支持的模型：{model}")

        image_data_url = self._image_to_data_url(image)
        payload = {
            "model": MODEL_IDS[model],
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": reverse_instruction},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_data_url,
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            "stream": False,
        }

        response = self._post_json(payload, api_key)
        reversed_prompt = self._extract_text(response).strip()
        if not reversed_prompt:
            raise RuntimeError("中转站返回成功，但响应中没有可用的反推提示词。")

        return (reversed_prompt,)

    @staticmethod
    def _image_to_data_url(image: Any) -> str:
        try:
            first_image = image[0]
            if hasattr(first_image, "detach"):
                first_image = first_image.detach()
            if hasattr(first_image, "cpu"):
                first_image = first_image.cpu()
            if hasattr(first_image, "numpy"):
                first_image = first_image.numpy()
            array = np.asarray(first_image)
        except Exception as exc:
            raise ValueError("无法读取输入图片，请确认输入为有效的 ComfyUI IMAGE。") from exc

        if array.ndim != 3 or array.shape[2] not in (1, 3, 4):
            raise ValueError(
                f"图片格式不正确，预期为 [B,H,W,C]，实际单张形状为 {array.shape}。"
            )
        if array.shape[0] < 1 or array.shape[1] < 1:
            raise ValueError("输入图片的宽或高不能为 0。")

        if np.issubdtype(array.dtype, np.floating):
            array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
            array = np.clip(array * 255.0 + 0.5, 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)

        if array.shape[2] == 1:
            array = np.repeat(array, 3, axis=2)
        elif array.shape[2] == 4:
            rgba = Image.fromarray(array, mode="RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            pil_image = background
        else:
            pil_image = Image.fromarray(array, mode="RGB")

        if array.shape[2] != 4:
            pil_image = Image.fromarray(array, mode="RGB")

        max_dimension = 2048
        if max(pil_image.size) > max_dimension:
            scale = max_dimension / max(pil_image.size)
            resized = (
                max(1, round(pil_image.width * scale)),
                max(1, round(pil_image.height * scale)),
            )
            pil_image = pil_image.resize(resized, Image.Resampling.LANCZOS)

        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=92, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"


class GrokImagePromptReverseGW(ChatGPTImagePromptReverseGW):
    """Reverse an image prompt using the fixed grok-4.5 gateway model."""

    MODEL = "grok-4.5"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "连接 Load Image 或其他输出 IMAGE 的节点。批次输入时分析第一张图片。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "reverse_instruction": (
                    "STRING",
                    {
                        "default": DEFAULT_REVERSE_INSTRUCTION,
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "对本次图片反推的补充要求。",
                    },
                ),
                "system_prompt": (
                    "STRING",
                    {
                        "default": DEFAULT_REVERSE_SYSTEM_PROMPT,
                        "multiline": True,
                        "dynamicPrompts": True,
                        "tooltip": "规定 Grok 如何观察图片和输出反推提示词。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("reversed_prompt",)
    OUTPUT_TOOLTIPS = ("grok-4.5 根据图片反推出的生成提示词。",)
    FUNCTION = "reverse_prompt"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "使用固定且不可修改的 grok-4.5 模型分析图片，并输出反推的图像生成提示词。"

    def reverse_prompt(
        self,
        image: Any,
        api_key: str,
        reverse_instruction: str,
        system_prompt: str,
    ):
        api_key = api_key.strip()
        reverse_instruction = reverse_instruction.strip()
        system_prompt = system_prompt.strip()

        if not api_key:
            raise ValueError("API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。")
        if not reverse_instruction:
            raise ValueError("反推要求不能为空。")
        if not system_prompt:
            raise ValueError("系统提示词不能为空。")

        image_data_url = self._image_to_data_url(image)
        payload = {
            "model": self.MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": reverse_instruction},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_data_url,
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            "stream": False,
        }

        response = self._post_json(payload, api_key)
        reversed_prompt = self._extract_text(response).strip()
        if not reversed_prompt:
            raise RuntimeError("中转站返回成功，但响应中没有可用的反推提示词。")

        return (reversed_prompt,)


class ChatGPTImageGeneratorGW(ChatGPTPromptOptimizerGW):
    """Generate a ComfyUI image with the fixed gpt-image-2 model."""

    MODEL = "gpt-image-2"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "defaultInput": True,
                        "tooltip": "连接提示词优化节点的 STRING 输出，或转换为控件后直接填写。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "size": (
                    list(IMAGE_SIZE_PRESETS),
                    {
                        "default": "1K · 1:1 (1024x1024)",
                        "tooltip": "选择 K 档位、画面比例和对应的实际像素尺寸。",
                    },
                ),
                "quality": (
                    ["auto", "low", "medium", "high"],
                    {
                        "default": "auto",
                        "tooltip": "生成质量越高，通常耗时和费用也越高。",
                    },
                ),
                "batch_count": (
                    ["1", "2", "3", "4"],
                    {
                        "default": "1",
                        "tooltip": "生成的图片数量。中转站不支持批量参数，因此会逐张请求，最多 4 张。",
                    },
                ),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("由 gpt-image-2 生成的 ComfyUI 图片。",)
    FUNCTION = "generate_image"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "使用固定模型 gpt-image-2 根据文本提示词生成图片。"

    def generate_image(
        self,
        prompt: str,
        api_key: str,
        size: str,
        quality: str,
        batch_count: str,
    ):
        return self._generate_images(
            prompt,
            api_key,
            size,
            quality,
            batch_count,
            self.MODEL,
        )

    def _generate_images(
        self,
        prompt: str,
        api_key: str,
        size: str,
        quality: str,
        batch_count: str,
        model: str,
    ):
        prompt = prompt.strip()
        api_key = api_key.strip()
        if not prompt:
            raise ValueError("文生图提示词不能为空。")
        if not api_key:
            raise ValueError("API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。")
        try:
            image_count = int(batch_count)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"无效的生成数量：{batch_count}") from exc
        if image_count < 1 or image_count > 4:
            raise ValueError("生成数量必须在 1 到 4 之间。")

        requested_size = IMAGE_SIZE_PRESETS.get(size, size)
        target_size = self._parse_target_size(requested_size)
        request_prompt = (
            self._append_image_aspect_ratio_to_prompt(prompt, size, requested_size)
            if model == ChatGPTImageGeneratorGW.MODEL
            else prompt
        )
        payload = {
            "model": model,
            "prompt": request_prompt,
            "size": requested_size,
            "quality": quality,
        }
        if model == ChatGPTImageGeneratorGW.MODEL:
            payload["output_format"] = "jpeg"
        elif model in GROK_IMAGE_MODELS:
            # Keep the request on the configured gateway while asking xAI-compatible
            # routes to return the image inline. This avoids a second client-side
            # TLS connection to short-lived imgen.x.ai URLs.
            payload["response_format"] = "b64_json"
        tensors: list[torch.Tensor] = []
        for index in range(image_count):
            try:
                if model == ChatGPTImageGeneratorGW.MODEL:
                    submission = self._post_json_to(
                        IMAGE_GENERATIONS_ASYNC_URL,
                        payload,
                        api_key,
                        IMAGE_GENERATION_TIMEOUT_SECONDS,
                    )
                    image_payloads = self._wait_for_async_image_task(
                        submission, api_key
                    )
                else:
                    response = self._post_json_to(
                        IMAGE_GENERATIONS_URL,
                        payload,
                        api_key,
                        IMAGE_GENERATION_TIMEOUT_SECONDS,
                    )
                    image_payloads = self._extract_generated_image_payloads(response)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"第 {index + 1}/{image_count} 张图片生成失败：{exc}"
                ) from exc
            if not image_payloads:
                raise RuntimeError(
                    f"第 {index + 1}/{image_count} 次请求成功，但没有返回可用图片。"
                )
            if len(image_payloads) != 1:
                raise RuntimeError(
                    f"第 {index + 1}/{image_count} 次单图请求意外返回了 "
                    f"{len(image_payloads)} 张图片。"
                )
            tensors.append(
                self._image_bytes_to_tensor(image_payloads[0], target_size)
            )
        try:
            batch = torch.cat(tensors, dim=0)
        except RuntimeError as exc:
            raise RuntimeError("中转站返回的多张图片尺寸不一致，无法组成 ComfyUI 批次。") from exc
        return (batch,)

    @classmethod
    def _wait_for_async_image_task(
        cls,
        submission: dict[str, Any],
        api_key: str,
    ) -> list[bytes]:
        task_id = str(submission.get("task_id") or submission.get("id") or "").strip()
        request_id = cls._async_image_request_id(submission)
        if not task_id:
            raise RuntimeError("Async image submission did not return task_id.")

        raw_poll_url = str(submission.get("poll_url") or "").strip()
        if raw_poll_url:
            poll_url = urllib.parse.urljoin(f"{API_BASE_URL}/", raw_poll_url)
        else:
            poll_url = f"{IMAGE_TASKS_URL}/{urllib.parse.quote(task_id, safe='')}"
        cls._validate_async_image_poll_url(poll_url, task_id, request_id)

        response = submission
        status = str(response.get("status") or "").strip().lower()
        completed_statuses = {"completed", "succeeded", "success"}
        pending_statuses = {
            "",
            "processing",
            "pending",
            "queued",
            "running",
            "in_progress",
        }
        failed_statuses = {"failed", "error", "cancelled", "canceled"}
        deadline = time.monotonic() + IMAGE_TASK_TIMEOUT_SECONDS

        while status not in completed_statuses:
            if status in failed_statuses:
                detail = cls._async_image_error_detail(response) or f"status={status}"
                raise RuntimeError(
                    f"Async image task failed: {detail} "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})"
                )
            if status not in pending_statuses:
                detail = cls._async_image_error_detail(response)
                raise RuntimeError(
                    f"Async image task returned unknown status {status or 'missing'}"
                    f"{f': {detail}' if detail else ''} "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})"
                )
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Async image task timed out after {IMAGE_TASK_TIMEOUT_SECONDS // 60} minutes "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})."
                )

            cls._throw_if_processing_interrupted()
            time.sleep(IMAGE_POLL_INTERVAL_SECONDS)
            remaining = max(1, int(deadline - time.monotonic()))
            response = cls._get_async_image_task_json(
                poll_url,
                api_key,
                min(REQUEST_TIMEOUT_SECONDS, remaining),
                task_id,
                request_id,
            )
            request_id = cls._async_image_request_id(response) or request_id
            status = str(response.get("status") or "").strip().lower()

        urls = cls._extract_async_image_urls(response, task_id, request_id)
        return [cls._download_generated_image_url(url) for url in urls]

    @staticmethod
    def _throw_if_processing_interrupted() -> None:
        try:
            from comfy.model_management import throw_exception_if_processing_interrupted

            throw_exception_if_processing_interrupted()
        except ImportError:
            pass

    @staticmethod
    def _async_image_request_id(response: dict[str, Any]) -> str:
        result = response.get("result")
        if not isinstance(result, dict):
            result = {}
        return str(
            response.get("request_id")
            or response.get("requestId")
            or result.get("request_id")
            or result.get("requestId")
            or ""
        ).strip()

    @staticmethod
    def _async_image_error_detail(response: dict[str, Any]) -> str:
        for container in (response, response.get("result")):
            if not isinstance(container, dict):
                continue
            for key in ("message", "detail"):
                value = container.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            error = container.get("error")
            if isinstance(error, str) and error.strip():
                return error.strip()
            if isinstance(error, dict):
                for key in ("message", "detail"):
                    value = error.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
                return json.dumps(error, ensure_ascii=False)
        return ""

    @staticmethod
    def _validate_async_image_poll_url(
        poll_url: str,
        task_id: str,
        request_id: str,
    ) -> None:
        expected = urllib.parse.urlsplit(API_BASE_URL)
        actual = urllib.parse.urlsplit(poll_url)
        if (
            actual.scheme not in {"http", "https"}
            or actual.scheme != expected.scheme
            or actual.netloc != expected.netloc
        ):
            raise RuntimeError(
                "Async image poll URL does not belong to the configured Sub2API service "
                f"(task_id={task_id}, request_id={request_id or 'unknown'})."
            )

    @classmethod
    def _extract_async_image_urls(
        cls,
        response: dict[str, Any],
        task_id: str,
        request_id: str,
    ) -> list[str]:
        result = response.get("result")
        if not isinstance(result, dict):
            result = {}
        urls: list[str] = []
        data = result.get("data")
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and isinstance(item.get("url"), str):
                    value = item["url"].strip()
                    if value:
                        urls.append(value)
        if not urls:
            for container in (response, result):
                value = container.get("image_url")
                if isinstance(value, str) and value.strip():
                    urls.append(value.strip())
                    break
        if not urls:
            raise RuntimeError(
                "Async image task completed without an image URL "
                f"(task_id={task_id}, request_id={request_id or 'unknown'})."
            )

        validated: list[str] = []
        for url in urls:
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme not in {"http", "https"}:
                raise RuntimeError(
                    "Async image result URL is not HTTP/HTTPS "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})."
                )
            if (parsed.hostname or "").lower() != IMAGE_PUBLIC_HOST.lower():
                raise RuntimeError(
                    f"Async image result URL is not on {IMAGE_PUBLIC_HOST} "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})."
                )
            signed_keys = {key.lower() for key, _ in urllib.parse.parse_qsl(parsed.query)}
            if {"x-amz-signature", "x-amz-expires"} & signed_keys:
                raise RuntimeError(
                    "Async image result is still a signed temporary URL "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})."
                )
            normalized = urllib.parse.urlunsplit(parsed)
            if normalized not in validated:
                validated.append(normalized)
        return validated

    @classmethod
    def _get_async_image_task_json(
        cls,
        url: str,
        api_key: str,
        timeout: int,
        task_id: str,
        request_id: str,
    ) -> dict[str, Any]:
        last_error: BaseException | None = None
        for attempt in range(IMAGE_POLL_MAX_TRANSIENT_FAILURES + 1):
            request = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Accept": "application/json",
                    "User-Agent": "ComfyUI-ChatGPT-GW/1.0",
                },
                method="GET",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as http_response:
                    raw_body = http_response.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                raw_body = exc.read().decode("utf-8", errors="replace")
                detail = ChatGPTPromptOptimizerGW._extract_error_message(raw_body)
                last_error = exc
                if (exc.code == 429 or exc.code >= 500) and attempt < IMAGE_POLL_MAX_TRANSIENT_FAILURES:
                    time.sleep(IMAGE_POLL_INTERVAL_SECONDS)
                    continue
                raise RuntimeError(
                    f"Async image poll failed (HTTP {exc.code}): {detail} "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})"
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                ssl.SSLError,
                ConnectionError,
                http.client.IncompleteRead,
            ) as exc:
                last_error = exc
                if attempt < IMAGE_POLL_MAX_TRANSIENT_FAILURES:
                    time.sleep(IMAGE_POLL_INTERVAL_SECONDS)
                    continue
                reason = getattr(exc, "reason", exc)
                raise RuntimeError(
                    f"Async image poll network request failed: {reason} "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})"
                ) from exc

            try:
                response = json.loads(raw_body)
            except json.JSONDecodeError as exc:
                preview = raw_body[:300].replace("\n", " ")
                raise RuntimeError(
                    f"Async image poll returned invalid JSON: {preview} "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})"
                ) from exc
            if not isinstance(response, dict):
                raise RuntimeError(
                    "Async image poll response is not a JSON object "
                    f"(task_id={task_id}, request_id={request_id or 'unknown'})."
                )
            return response

        raise RuntimeError(
            "Async image poll failed after retries "
            f"(task_id={task_id}, request_id={request_id or 'unknown'}): {last_error}"
        )

    @classmethod
    def _extract_generated_image_payloads(
        cls, response: dict[str, Any]
    ) -> list[bytes]:
        encoded_images: list[str] = []
        image_urls: list[str] = []

        data = response.get("data")
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("b64_json"), str):
                    encoded_images.append(item["b64_json"])
                elif isinstance(item.get("url"), str):
                    image_urls.append(item["url"])

        output = response.get("output")
        if isinstance(output, list):
            for item in output:
                if not isinstance(item, dict):
                    continue
                result = item.get("result")
                if isinstance(result, str):
                    encoded_images.append(result)

        decoded: list[bytes] = []
        for encoded in encoded_images:
            if encoded.startswith("data:"):
                if "," not in encoded:
                    raise RuntimeError("中转站返回了无效的图片 Data URL。")
                encoded = encoded.split(",", 1)[1]
            try:
                decoded.append(base64.b64decode(encoded, validate=True))
            except (ValueError, TypeError) as exc:
                raise RuntimeError("中转站返回了无效的 Base64 图片数据。") from exc

        for url in image_urls:
            if not url.startswith(("https://", "http://")):
                raise RuntimeError("中转站返回了不受支持的图片 URL。")
            decoded.append(cls._download_generated_image_url(url))

        return decoded

    @staticmethod
    def _download_generated_image_url(url: str) -> bytes:
        host = urllib.parse.urlsplit(url).hostname or "未知图片服务器"
        last_error: BaseException | None = None

        for attempt in range(1, IMAGE_DOWNLOAD_MAX_ATTEMPTS + 1):
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 ComfyUI-ChatGPT-GW/1.0",
                    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                },
            )
            try:
                with urllib.request.urlopen(
                    request, timeout=IMAGE_DOWNLOAD_TIMEOUT_SECONDS
                ) as image_response:
                    payload = image_response.read()
                if not payload:
                    raise RuntimeError(f"图片服务器 {host} 返回了空文件。")
                return payload
            except urllib.error.HTTPError as exc:
                last_error = exc
                if 400 <= exc.code < 500:
                    raise RuntimeError(
                        f"无法从图片服务器 {host} 下载图片（HTTP {exc.code}）。"
                    ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                ssl.SSLError,
                ConnectionError,
                http.client.IncompleteRead,
            ) as exc:
                last_error = exc

            if attempt < IMAGE_DOWNLOAD_MAX_ATTEMPTS:
                time.sleep(IMAGE_DOWNLOAD_RETRY_DELAY_SECONDS * attempt)

        reason = getattr(last_error, "reason", last_error)
        raise RuntimeError(
            f"无法从图片服务器 {host} 下载图片，已尝试 "
            f"{IMAGE_DOWNLOAD_MAX_ATTEMPTS} 次：{reason}"
        ) from last_error

    @staticmethod
    def _image_aspect_ratio_from_size(
        size_selection: str,
        requested_size: str,
    ) -> str:
        selection = str(size_selection or "").strip()
        normalized_size = str(requested_size or "").strip().lower()
        if selection.lower() == "auto" or normalized_size == "auto":
            return "auto"

        if "·" in selection:
            candidate = selection.split("·", 1)[1].split("(", 1)[0].strip()
            parts = candidate.split(":", 1)
            if len(parts) == 2 and all(part.isdigit() and int(part) > 0 for part in parts):
                return candidate

        try:
            width_text, height_text = normalized_size.split("x", 1)
            width, height = int(width_text), int(height_text)
        except (ValueError, AttributeError):
            return "auto"
        if width < 1 or height < 1:
            return "auto"
        divisor = math.gcd(width, height)
        return f"{width // divisor}:{height // divisor}"

    @classmethod
    def _append_image_aspect_ratio_to_prompt(
        cls,
        prompt: str,
        size_selection: str,
        requested_size: str,
    ) -> str:
        normalized_prompt = str(prompt or "").strip()
        aspect_ratio = cls._image_aspect_ratio_from_size(
            size_selection, requested_size
        )
        if not aspect_ratio or aspect_ratio == "auto":
            return normalized_prompt
        return f"{normalized_prompt}\n\n{aspect_ratio}"

    @staticmethod
    def _parse_target_size(size: str) -> tuple[int, int] | None:
        if size == "auto":
            return None
        try:
            width_text, height_text = size.lower().split("x", 1)
            width, height = int(width_text), int(height_text)
        except (ValueError, AttributeError) as exc:
            raise ValueError(f"无效的图片尺寸：{size}") from exc
        if width < 1 or height < 1 or width > 3840 or height > 3840:
            raise ValueError("图片宽高必须在 1 到 3840 像素之间。")
        total_pixels = width * height
        if total_pixels < 655_360 or total_pixels > 8_294_400:
            raise ValueError("图片总像素必须在 655360 到 8294400 之间。")
        if width % 16 or height % 16:
            raise ValueError("图片宽高必须都是 16 的倍数。")
        if max(width, height) / min(width, height) > 3:
            raise ValueError("图片长短边比例不能超过 3:1。")
        return width, height

    @staticmethod
    def _image_bytes_to_tensor(
        image_bytes: bytes,
        target_size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        try:
            with Image.open(BytesIO(image_bytes)) as image:
                if image.mode == "RGBA":
                    background = Image.new("RGB", image.size, (255, 255, 255))
                    background.paste(image, mask=image.getchannel("A"))
                    image = background
                else:
                    image = image.convert("RGB")
                if target_size is not None and image.size != target_size:
                    image = ImageOps.fit(
                        image,
                        target_size,
                        method=Image.Resampling.LANCZOS,
                        centering=(0.5, 0.5),
                    )
                array = np.asarray(image, dtype=np.float32) / 255.0
        except (OSError, ValueError) as exc:
            raise RuntimeError("中转站返回的数据不是有效图片。") from exc
        return torch.from_numpy(array.copy()).unsqueeze(0)


class GrokImageGeneratorGW(ChatGPTImageGeneratorGW):
    """Generate ComfyUI images with one of the supported Grok Imagine models."""

    MODELS = GROK_IMAGE_MODELS

    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs["required"]["model"] = (
            list(cls.MODELS),
            {
                "default": "grok-imagine-image",
                "tooltip": "选择 Grok Imagine 普通模型或质量模型。",
            },
        )
        return inputs

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("由所选 Grok Imagine 模型生成的 ComfyUI 图片。",)
    FUNCTION = "generate_image"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "使用可选的 Grok Imagine 图片模型根据文本提示词生成图片。"

    def generate_image(
        self,
        prompt: str,
        api_key: str,
        size: str,
        quality: str,
        batch_count: str,
        model: str,
    ):
        if model not in self.MODELS:
            raise ValueError(f"不支持的 Grok 文生图模型：{model}")
        return self._generate_images(
            prompt,
            api_key,
            size,
            quality,
            batch_count,
            model,
        )


class ChatGPTImageEditorGW(ChatGPTImageGeneratorGW):
    """Edit or compose one to four ComfyUI images with gpt-image-2."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_1": (
                    "IMAGE",
                    {
                        "tooltip": "必接的第 1 张参考图；若输入为批次，只上传批次中的第一张。",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "defaultInput": True,
                        "tooltip": "描述需要怎样修改、融合或重新构图。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "size": (
                    list(IMAGE_SIZE_PRESETS),
                    {
                        "default": "1K · 1:1 (1024x1024)",
                        "tooltip": "选择输出的 K 档位、画面比例和实际像素尺寸。",
                    },
                ),
                "quality": (
                    ["auto", "low", "medium", "high"],
                    {
                        "default": "auto",
                        "tooltip": "输出质量越高，通常耗时和费用也越高。",
                    },
                ),
            },
            "optional": {
                "image_2": (
                    "IMAGE",
                    {
                        "tooltip": "可选的第 2 张参考图；不连接时会自动忽略。",
                    },
                ),
                "image_3": (
                    "IMAGE",
                    {
                        "tooltip": "可选的第 3 张参考图；不连接时会自动忽略。",
                    },
                ),
                "image_4": (
                    "IMAGE",
                    {
                        "tooltip": "可选的第 4 张参考图；不连接时会自动忽略。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("由 gpt-image-2 合成或修改后的 ComfyUI 图片。",)
    FUNCTION = "edit_image"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "使用固定模型 gpt-image-2 对 1 到 4 张参考图进行合成或修改。"

    def edit_image(
        self,
        image_1: Any,
        prompt: str,
        api_key: str,
        size: str,
        quality: str,
        image_2: Any | None = None,
        image_3: Any | None = None,
        image_4: Any | None = None,
    ):
        prompt = prompt.strip()
        api_key = api_key.strip()
        if not prompt:
            raise ValueError("图片合成/修改提示词不能为空。")
        if not api_key:
            raise ValueError("API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。")

        requested_size = IMAGE_SIZE_PRESETS.get(size, size)
        target_size = self._parse_target_size(requested_size)
        request_prompt = self._append_image_aspect_ratio_to_prompt(
            prompt, size, requested_size
        )
        source_images = [
            image
            for image in (image_1, image_2, image_3, image_4)
            if image is not None
        ]
        if not source_images:
            raise ValueError("至少需要连接第 1 张参考图。")

        files = []
        for index, image in enumerate(source_images, start=1):
            files.append(
                (
                    "image[]",
                    f"reference_{index}.png",
                    "image/png",
                    self._comfy_image_to_png_bytes(image, index),
                )
            )

        fields = {
            "model": self.MODEL,
            "prompt": request_prompt,
            "size": requested_size,
            "quality": quality,
            "output_format": "jpeg",
        }
        try:
            submission = self._post_multipart_to(
                IMAGE_EDITS_ASYNC_URL,
                fields,
                files,
                api_key,
                IMAGE_GENERATION_TIMEOUT_SECONDS,
            )
            image_payloads = self._wait_for_async_image_task(submission, api_key)
        except RuntimeError as exc:
            raise RuntimeError(f"图片合成/修改失败：{exc}") from exc
        if not image_payloads:
            raise RuntimeError("请求成功，但中转站没有返回可用图片。")
        if len(image_payloads) != 1:
            raise RuntimeError(
                f"单图请求意外返回了 {len(image_payloads)} 张图片。"
            )
        return (self._image_bytes_to_tensor(image_payloads[0], target_size),)

    @staticmethod
    def _comfy_image_to_png_bytes(image: Any, image_index: int) -> bytes:
        try:
            first_image = image[0]
            if hasattr(first_image, "detach"):
                first_image = first_image.detach()
            if hasattr(first_image, "cpu"):
                first_image = first_image.cpu()
            if hasattr(first_image, "numpy"):
                first_image = first_image.numpy()
            array = np.asarray(first_image)
        except Exception as exc:
            raise ValueError(
                f"无法读取第 {image_index} 张参考图，请确认输入为有效的 ComfyUI IMAGE。"
            ) from exc

        if array.ndim != 3 or array.shape[2] not in (1, 3, 4):
            raise ValueError(
                f"第 {image_index} 张参考图格式不正确，预期为 [B,H,W,C]，"
                f"实际单张形状为 {array.shape}。"
            )
        if array.shape[0] < 1 or array.shape[1] < 1:
            raise ValueError(f"第 {image_index} 张参考图的宽或高不能为 0。")

        if np.issubdtype(array.dtype, np.floating):
            array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
            array = np.clip(array * 255.0 + 0.5, 0, 255).astype(np.uint8)
        else:
            array = np.clip(array, 0, 255).astype(np.uint8)

        if array.shape[2] == 1:
            array = np.repeat(array, 3, axis=2)
        mode = "RGBA" if array.shape[2] == 4 else "RGB"
        buffer = BytesIO()
        Image.fromarray(array, mode=mode).save(
            buffer,
            format="PNG",
            optimize=True,
        )
        payload = buffer.getvalue()
        if len(payload) > 50 * 1024 * 1024:
            raise ValueError(
                f"第 {image_index} 张参考图转换后超过 50 MB，请先缩小图片。"
            )
        return payload

    @staticmethod
    def _post_multipart_to(
        url: str,
        fields: dict[str, str],
        files: list[tuple[str, str, str, bytes]],
        api_key: str,
        timeout: int,
    ) -> dict[str, Any]:
        boundary = f"----ComfyUIChatGPTGW{uuid.uuid4().hex}"
        boundary_bytes = boundary.encode("ascii")
        body = bytearray()

        for name, value in fields.items():
            body.extend(b"--" + boundary_bytes + b"\r\n")
            body.extend(
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(
                    "ascii"
                )
            )
            body.extend(str(value).encode("utf-8"))
            body.extend(b"\r\n")

        for field_name, filename, content_type, payload in files:
            body.extend(b"--" + boundary_bytes + b"\r\n")
            body.extend(
                (
                    f'Content-Disposition: form-data; name="{field_name}"; '
                    f'filename="{filename}"\r\n'
                    f"Content-Type: {content_type}\r\n\r\n"
                ).encode("ascii")
            )
            body.extend(payload)
            body.extend(b"\r\n")
        body.extend(b"--" + boundary_bytes + b"--\r\n")

        request = urllib.request.Request(
            url,
            data=bytes(body),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Accept": "application/json",
                "User-Agent": "ComfyUI-ChatGPT-GW/1.0",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as http_response:
                raw_body = http_response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raw_body = exc.read().decode("utf-8", errors="replace")
            detail = ChatGPTPromptOptimizerGW._extract_error_message(raw_body)
            raise RuntimeError(
                f"中转站请求失败（HTTP {exc.code}）：{detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            reason = getattr(exc, "reason", exc)
            raise RuntimeError(f"无法连接中转站：{reason}") from exc

        try:
            response = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            preview = raw_body[:300].replace("\n", " ")
            raise RuntimeError(f"中转站返回了无效的 JSON：{preview}") from exc
        if not isinstance(response, dict):
            raise RuntimeError("中转站返回的数据格式不正确，预期为 JSON 对象。")
        if response.get("error"):
            error = response["error"]
            if isinstance(error, dict):
                error = error.get("message") or json.dumps(error, ensure_ascii=False)
            raise RuntimeError(f"中转站返回错误：{error}")
        return response


class GrokImageEditorGW(ChatGPTImageEditorGW):
    """Edit or compose up to three optional images with Grok Imagine."""

    MODELS = GROK_IMAGE_MODELS

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "defaultInput": True,
                        "tooltip": "描述需要怎样修改、融合或重新构图。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "aspect_ratio": (
                    list(GROK_IMAGE_ASPECT_RATIOS),
                    {
                        "default": "auto",
                        "tooltip": "多图合成时可指定输出比例；auto 跟随第一张输入图。单图编辑始终遵循原图比例。",
                    },
                ),
                "resolution": (
                    list(GROK_IMAGE_RESOLUTIONS),
                    {
                        "default": "1k",
                        "tooltip": "xAI 官方支持的输出分辨率档位。",
                    },
                ),
                "model": (
                    list(cls.MODELS),
                    {
                        "default": "grok-imagine-image-quality",
                        "tooltip": "选择用于图片修改或合成的 Grok Imagine 模型。",
                    },
                ),
            },
            "optional": {
                "image_1": (
                    "IMAGE",
                    {
                        "tooltip": "可选的第 1 张参考图；屏蔽或不连接时自动忽略。",
                    },
                ),
                "image_2": (
                    "IMAGE",
                    {
                        "tooltip": "可选的第 2 张参考图；屏蔽或不连接时自动忽略。",
                    },
                ),
                "image_3": (
                    "IMAGE",
                    {
                        "tooltip": "可选的第 3 张参考图；屏蔽或不连接时自动忽略。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    OUTPUT_TOOLTIPS = ("由所选 Grok Imagine 模型合成或修改后的图片。",)
    FUNCTION = "edit_image"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "使用可选的 Grok Imagine 图片模型和 xAI 官方 JSON 格式，通过中转站对最多 3 张可选图片进行修改或合成。"

    def edit_image(
        self,
        prompt: str,
        api_key: str,
        model: str,
        aspect_ratio: str,
        resolution: str,
        image_1: Any | None = None,
        image_2: Any | None = None,
        image_3: Any | None = None,
    ):
        prompt = prompt.strip()
        api_key = api_key.strip()
        if not prompt:
            raise ValueError("图片合成/修改提示词不能为空。")
        if not api_key:
            raise ValueError("API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。")
        if model not in self.MODELS:
            raise ValueError(f"不支持的 Grok 图片模型：{model}")
        if aspect_ratio not in GROK_IMAGE_ASPECT_RATIOS:
            raise ValueError(f"不支持的 Grok 图片比例：{aspect_ratio}")
        if resolution not in GROK_IMAGE_RESOLUTIONS:
            raise ValueError(f"不支持的 Grok 图片分辨率：{resolution}")

        source_images = [
            image for image in (image_1, image_2, image_3) if image is not None
        ]
        if not source_images:
            raise ValueError("至少需要连接 1 张参考图；3 个图片输入不能全部屏蔽。")

        image_inputs = []
        for index, image in enumerate(source_images, start=1):
            image_bytes = self._comfy_image_to_png_bytes(image, index)
            encoded = base64.b64encode(image_bytes).decode("ascii")
            image_inputs.append(
                {
                    "type": "image_url",
                    "url": f"data:image/png;base64,{encoded}",
                }
            )

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "resolution": resolution,
            "response_format": "b64_json",
        }
        if len(image_inputs) == 1:
            payload["image"] = image_inputs[0]
        else:
            payload["images"] = image_inputs
            if aspect_ratio != "auto":
                payload["aspect_ratio"] = aspect_ratio

        try:
            response = self._post_json_to(
                IMAGE_EDITS_URL,
                payload,
                api_key,
                IMAGE_GENERATION_TIMEOUT_SECONDS,
            )
            image_payloads = self._extract_generated_image_payloads(response)
        except RuntimeError as exc:
            raise RuntimeError(f"Grok 图片合成/修改失败：{exc}") from exc
        if not image_payloads:
            raise RuntimeError("请求成功，但中转站没有返回可用图片。")
        if len(image_payloads) != 1:
            raise RuntimeError(
                f"单图请求意外返回了 {len(image_payloads)} 张图片。"
            )
        return (self._image_bytes_to_tensor(image_payloads[0]),)


class GrokVideoGeneratorGW(ChatGPTImageEditorGW):
    """Generate a Grok video from text, or animate an optional input image."""

    MODELS = GROK_VIDEO_MODELS

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "defaultInput": True,
                        "tooltip": "描述视频内容、主体动作、镜头运动和画面风格。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "model": (
                    list(cls.MODELS),
                    {
                        "default": "grok-imagine-video",
                        "tooltip": "1.5 模型目前只支持图生视频，使用时必须连接图片。",
                    },
                ),
                "resolution": (
                    list(GROK_VIDEO_RESOLUTIONS),
                    {
                        "default": "720p",
                        "tooltip": "视频输出分辨率；1080p 仅用于 1.5 图生视频模型。",
                    },
                ),
                "aspect_ratio": (
                    list(GROK_VIDEO_ASPECT_RATIOS),
                    {
                        "default": "auto",
                        "tooltip": "auto：文生视频使用官方默认比例，图生视频跟随输入图片比例。",
                    },
                ),
                "duration": (
                    "INT",
                    {
                        "default": 6,
                        "min": 1,
                        "max": 15,
                        "step": 1,
                        "display": "slider",
                        "tooltip": "生成时长，官方支持 1 到 15 秒。",
                    },
                ),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "可选起始图片；连接后自动切换为图生视频，不连接则为文生视频。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    OUTPUT_TOOLTIPS = ("可连接到 ComfyUI Save Video 的原生视频。",)
    FUNCTION = "generate_video"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = "通过固定中转站使用 Grok Imagine 进行文生视频或图生视频。"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def generate_video(
        self,
        prompt: str,
        api_key: str,
        model: str,
        resolution: str,
        aspect_ratio: str,
        duration: int,
        image: Any | None = None,
    ):
        prompt = prompt.strip()
        api_key = api_key.strip()
        if not prompt:
            raise ValueError("视频生成提示词不能为空。")
        if not api_key:
            raise ValueError("API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。")
        if model not in self.MODELS:
            raise ValueError(f"不支持的 Grok 视频模型：{model}")
        if resolution not in GROK_VIDEO_RESOLUTIONS:
            raise ValueError(f"不支持的 Grok 视频分辨率：{resolution}")
        if resolution == "1080p" and model != "grok-imagine-video-1.5":
            raise ValueError(
                "1080p 当前只支持 grok-imagine-video-1.5 图生视频；"
                "grok-imagine-video 请选择 480p 或 720p。"
            )
        if aspect_ratio not in GROK_VIDEO_ASPECT_RATIOS:
            raise ValueError(f"不支持的 Grok 视频比例：{aspect_ratio}")
        try:
            duration_value = int(duration)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"无效的视频时长：{duration}") from exc
        if duration_value < 1 or duration_value > 15:
            raise ValueError("视频时长必须在 1 到 15 秒之间。")
        if model == "grok-imagine-video-1.5" and image is None:
            raise ValueError(
                "grok-imagine-video-1.5 当前只支持图生视频，请连接一张起始图片；"
                "文生视频请选择 grok-imagine-video。"
            )

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "duration": duration_value,
            "resolution": resolution,
        }
        if aspect_ratio != "auto":
            payload["aspect_ratio"] = aspect_ratio
        if image is not None:
            image_bytes = self._comfy_image_to_png_bytes(image, 1)
            encoded = base64.b64encode(image_bytes).decode("ascii")
            payload["image"] = {
                # sub2api's Grok media parser and its own regression tests use
                # image.image_url for image-to-video requests.
                "image_url": f"data:image/png;base64,{encoded}",
            }

        return self._submit_video_payload(payload, api_key, "Grok 视频生成失败")

    def _submit_video_payload(
        self,
        payload: dict[str, Any],
        api_key: str,
        error_label: str,
        request_url: str = VIDEO_GENERATIONS_URL,
    ):
        try:
            initial = self._post_json_to(
                request_url,
                payload,
                api_key,
                REQUEST_TIMEOUT_SECONDS,
            )
            request_id = self._extract_video_request_id(initial)
            if not request_id:
                raise RuntimeError(
                    "中转站没有返回视频 request_id，无法继续轮询视频任务。"
                )
            self._poll_video_result(request_id, api_key)
            # Sub2API 2026-07-20+ exposes an authenticated content endpoint for
            # direct and chained video relays. Always pull the finished bytes
            # through the API server instead of rewriting xAI's asset host.
            video_url = self._video_content_url(request_id)
            video_bytes = self._download_generated_video_url(video_url, api_key)
        except RuntimeError as exc:
            raise RuntimeError(f"{error_label}：{exc}") from exc

        return (InputImpl.VideoFromFile(BytesIO(video_bytes)),)

    @staticmethod
    def _extract_video_request_id(response: dict[str, Any]) -> str:
        for container in (response, response.get("data")):
            if not isinstance(container, dict):
                continue
            for key in ("request_id", "id"):
                value = container.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return ""

    @staticmethod
    def _video_content_url(request_id: str) -> str:
        request_path = urllib.parse.quote(request_id, safe="")
        return f"{API_BASE_URL}/v1/videos/{request_path}/content"

    @classmethod
    def _normalize_video_url_candidate(cls, value: Any, request_id: str) -> str:
        if not isinstance(value, str) or not value.strip():
            return ""
        raw = value.strip()
        parsed = urllib.parse.urlsplit(raw)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            return raw

        # New Sub2API status responses use a relative authenticated content
        # path. Only accept the exact path belonging to the current task.
        if not raw.startswith("/") or not request_id:
            return ""
        resolved = urllib.parse.urljoin(f"{API_BASE_URL}/", raw)
        target = urllib.parse.urlsplit(resolved)
        gateway = urllib.parse.urlsplit(API_BASE_URL)
        if (
            target.scheme.lower() != gateway.scheme.lower()
            or target.netloc.lower() != gateway.netloc.lower()
        ):
            return ""
        segments = [segment for segment in target.path.split("/") if segment]
        if (
            len(segments) != 4
            or segments[0] != "v1"
            or segments[1] != "videos"
            or segments[3] != "content"
            or urllib.parse.unquote(segments[2]) != request_id
        ):
            return ""
        return urllib.parse.urlunsplit(
            (target.scheme, target.netloc, target.path, target.query, "")
        )

    @classmethod
    def _extract_video_url(
        cls, response: dict[str, Any], request_id: str = ""
    ) -> str:
        containers = [response, response.get("data"), response.get("output")]
        for container in containers:
            if not isinstance(container, dict):
                continue
            video = container.get("video")
            if isinstance(video, dict):
                url = cls._normalize_video_url_candidate(
                    video.get("url"), request_id
                )
                if url:
                    return url
            for key in ("video_url", "url"):
                url = cls._normalize_video_url_candidate(
                    container.get(key), request_id
                )
                if url:
                    return url
        return ""

    @staticmethod
    def _video_failure_detail(response: dict[str, Any], status: str) -> str:
        for key in ("error", "message", "detail"):
            detail = response.get(key)
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("detail") or detail
            if detail:
                return str(detail)
        return f"视频任务状态为 {status}"

    @classmethod
    def _poll_video_result(
        cls, request_id: str, api_key: str
    ) -> dict[str, Any]:
        request_path = urllib.parse.quote(request_id, safe="")
        poll_url = f"{API_BASE_URL}/v1/videos/{request_path}"
        deadline = time.monotonic() + VIDEO_GENERATION_TIMEOUT_SECONDS
        progress_bar = None
        try:
            from comfy.utils import ProgressBar

            progress_bar = ProgressBar(100)
        except ImportError:
            pass

        while time.monotonic() < deadline:
            try:
                from comfy.model_management import (
                    throw_exception_if_processing_interrupted,
                )

                throw_exception_if_processing_interrupted()
            except ImportError:
                pass

            response = cls._get_json_from(
                poll_url,
                api_key,
                REQUEST_TIMEOUT_SECONDS,
            )
            status = str(response.get("status") or "").lower()
            progress = response.get("progress")
            if progress_bar is not None and isinstance(progress, (int, float)):
                progress_bar.update_absolute(max(0, min(100, int(progress))))
            if cls._extract_video_url(response, request_id) or status in {
                "done",
                "completed",
                "succeeded",
            }:
                if progress_bar is not None:
                    progress_bar.update_absolute(100)
                return response
            if status in {"failed", "expired", "cancelled", "canceled", "error"}:
                raise RuntimeError(cls._video_failure_detail(response, status))
            time.sleep(VIDEO_POLL_INTERVAL_SECONDS)

        raise RuntimeError(
            f"等待视频生成超时（超过 {VIDEO_GENERATION_TIMEOUT_SECONDS // 60} 分钟）。"
        )

    @staticmethod
    def _get_json_from(url: str, api_key: str, timeout: int) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": "ComfyUI-ChatGPT-GW/1.0",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as http_response:
                raw_body = http_response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            raw_body = exc.read().decode("utf-8", errors="replace")
            detail = ChatGPTPromptOptimizerGW._extract_error_message(raw_body)
            raise RuntimeError(
                f"中转站轮询失败（HTTP {exc.code}）：{detail}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
            reason = getattr(exc, "reason", exc)
            raise RuntimeError(f"无法连接中转站轮询视频：{reason}") from exc

        try:
            response = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            preview = raw_body[:300].replace("\n", " ")
            raise RuntimeError(f"中转站轮询返回了无效的 JSON：{preview}") from exc
        if not isinstance(response, dict):
            raise RuntimeError("中转站轮询数据格式不正确，预期为 JSON 对象。")
        if response.get("error") and not response.get("status"):
            error = response["error"]
            if isinstance(error, dict):
                error = error.get("message") or json.dumps(error, ensure_ascii=False)
            raise RuntimeError(f"中转站轮询返回错误：{error}")
        return response

    @staticmethod
    def _download_generated_video_url(url: str, api_key: str) -> bytes:
        if not url.startswith(("https://", "http://")):
            raise RuntimeError("中转站返回了不受支持的视频 URL。")
        host = urllib.parse.urlsplit(url).hostname or "未知视频服务器"
        gateway_host = urllib.parse.urlsplit(API_BASE_URL).hostname
        headers = {
            "User-Agent": "Mozilla/5.0 ComfyUI-ChatGPT-GW/1.0",
            "Accept": "video/mp4,video/webm,video/*,*/*;q=0.8",
            "Accept-Encoding": "identity",
            "Connection": "close",
        }
        if host == gateway_host:
            headers["Authorization"] = f"Bearer {api_key}"
        last_error: BaseException | None = None

        for attempt in range(1, VIDEO_DOWNLOAD_MAX_ATTEMPTS + 1):
            request_headers = {
                key: value for key, value in headers.items() if key != "Authorization"
            }
            request = urllib.request.Request(url, headers=request_headers)
            if host == gateway_host:
                # Do not forward the gateway key if a misconfigured content
                # endpoint redirects to a different host.
                request.add_unredirected_header(
                    "Authorization",
                    f"Bearer {api_key}",
                )
            try:
                with urllib.request.urlopen(
                    request, timeout=VIDEO_DOWNLOAD_TIMEOUT_SECONDS
                ) as video_response:
                    payload = video_response.read()
                if not payload:
                    raise RuntimeError(f"视频服务器 {host} 返回了空文件。")
                if len(payload) > VIDEO_MAX_BYTES:
                    raise RuntimeError("生成的视频超过 512 MB，无法载入 ComfyUI。")
                return payload
            except urllib.error.HTTPError as exc:
                last_error = exc
                if 400 <= exc.code < 500:
                    if host == gateway_host:
                        raw_body = exc.read().decode("utf-8", errors="replace")
                        detail = ChatGPTPromptOptimizerGW._extract_error_message(
                            raw_body
                        )
                        raise RuntimeError(
                            f"中转站视频流代理失败（HTTP {exc.code}）：{detail}"
                        ) from exc
                    raise RuntimeError(
                        f"无法从视频服务器 {host} 下载视频（HTTP {exc.code}）。"
                    ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                ssl.SSLError,
                ConnectionError,
                http.client.IncompleteRead,
            ) as exc:
                last_error = exc

            if attempt < VIDEO_DOWNLOAD_MAX_ATTEMPTS:
                time.sleep(VIDEO_DOWNLOAD_RETRY_DELAY_SECONDS * attempt)

        # Windows' bundled curl normally uses Schannel instead of Python's
        # OpenSSL, giving the configured download host an independent TLS path.
        # It also honors standard HTTP(S)_PROXY environment variables.
        curl_command = [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--retry",
            str(VIDEO_DOWNLOAD_MAX_ATTEMPTS),
            "--retry-delay",
            "1",
            "--connect-timeout",
            "30",
            "--max-time",
            str(VIDEO_DOWNLOAD_TIMEOUT_SECONDS),
            "--header",
            f"User-Agent: {headers['User-Agent']}",
            "--header",
            f"Accept: {headers['Accept']}",
            "--header",
            "Accept-Encoding: identity",
        ]
        if host == gateway_host:
            curl_command.extend(
                ["--header", f"Authorization: Bearer {api_key}"]
            )
        curl_command.append(url)
        try:
            completed = subprocess.run(
                curl_command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=VIDEO_DOWNLOAD_TIMEOUT_SECONDS + 30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if completed.returncode == 0:
                payload = completed.stdout
                if not payload:
                    raise RuntimeError(f"视频服务器 {host} 返回了空文件。")
                if len(payload) > VIDEO_MAX_BYTES:
                    raise RuntimeError("生成的视频超过 512 MB，无法载入 ComfyUI。")
                return payload
            stderr = completed.stderr.decode("utf-8", errors="replace").strip()
            last_error = RuntimeError(
                f"系统 curl 下载失败（退出码 {completed.returncode}）：{stderr}"
            )
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            last_error = exc

        # ComfyUI normally includes requests. Keep it as the final Python HTTP
        # fallback for hosts where curl is unavailable.
        try:
            import requests

            with requests.get(
                url,
                headers={key: value for key, value in headers.items() if key != "Connection"},
                timeout=(30, VIDEO_DOWNLOAD_TIMEOUT_SECONDS),
                stream=True,
            ) as response:
                if 400 <= response.status_code:
                    raise RuntimeError(
                        f"无法从视频服务器 {host} 下载视频（HTTP {response.status_code}）。"
                    )
                payload = bytearray()
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    payload.extend(chunk)
                    if len(payload) > VIDEO_MAX_BYTES:
                        raise RuntimeError("生成的视频超过 512 MB，无法载入 ComfyUI。")
                if not payload:
                    raise RuntimeError(f"视频服务器 {host} 返回了空文件。")
                return bytes(payload)
        except ImportError:
            pass
        except RuntimeError:
            raise
        except Exception as exc:
            last_error = exc

        reason = getattr(last_error, "reason", last_error)
        raise RuntimeError(
            f"视频已生成成功，但无法通过视频下载地址 {host} 获取成品；"
            f"本机下载失败原因：{reason}"
        ) from last_error


class GrokReferenceVideoGeneratorGW(GrokVideoGeneratorGW):
    """Generate a Grok video guided by one to seven reference images."""

    MODEL = GROK_REFERENCE_VIDEO_MODEL

    @classmethod
    def INPUT_TYPES(cls):
        reference_tooltip = (
            "可选参考图；七路输入中至少连接一路。参考图用于影响人物、物体、服装或风格，"
            "不会被强制作为视频首帧。"
        )
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "defaultInput": True,
                        "tooltip": "描述参考图中的元素应如何出现在视频中，以及动作、镜头和场景。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。",
                    },
                ),
                "resolution": (
                    list(GROK_REFERENCE_VIDEO_RESOLUTIONS),
                    {
                        "default": "720p",
                        "tooltip": "参考图生视频支持 480p 或 720p。",
                    },
                ),
                "aspect_ratio": (
                    list(GROK_VIDEO_ASPECT_RATIOS),
                    {
                        "default": "16:9",
                        "tooltip": "视频宽高比；auto 表示不向服务端指定比例。",
                    },
                ),
                "duration": (
                    "INT",
                    {
                        "default": 10,
                        "min": 1,
                        "max": 10,
                        "step": 1,
                        "display": "slider",
                        "tooltip": "参考图生视频最长 10 秒。",
                    },
                ),
            },
            "optional": {
                "reference_0": ("IMAGE", {"tooltip": reference_tooltip}),
                "reference_1": ("IMAGE", {"tooltip": reference_tooltip}),
                "reference_2": ("IMAGE", {"tooltip": reference_tooltip}),
                "reference_3": ("IMAGE", {"tooltip": reference_tooltip}),
                "reference_4": ("IMAGE", {"tooltip": reference_tooltip}),
                "reference_5": ("IMAGE", {"tooltip": reference_tooltip}),
                "reference_6": ("IMAGE", {"tooltip": reference_tooltip}),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    OUTPUT_TOOLTIPS = ("可连接到 ComfyUI Save Video 的原生视频。",)
    FUNCTION = "generate_reference_video"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = (
        "使用固定 grok-imagine-video 模型，根据一至七张参考图生成最长 10 秒的视频。"
    )

    def generate_reference_video(
        self,
        prompt: str,
        api_key: str,
        resolution: str,
        aspect_ratio: str,
        duration: int,
        reference_0: Any | None = None,
        reference_1: Any | None = None,
        reference_2: Any | None = None,
        reference_3: Any | None = None,
        reference_4: Any | None = None,
        reference_5: Any | None = None,
        reference_6: Any | None = None,
    ):
        prompt = prompt.strip()
        api_key = api_key.strip()
        if not prompt:
            raise ValueError("参考图生视频提示词不能为空。")
        if not api_key:
            raise ValueError(
                "API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。"
            )
        if resolution not in GROK_REFERENCE_VIDEO_RESOLUTIONS:
            raise ValueError(f"不支持的参考图生视频分辨率：{resolution}")
        if aspect_ratio not in GROK_VIDEO_ASPECT_RATIOS:
            raise ValueError(f"不支持的参考图生视频宽高比：{aspect_ratio}")
        try:
            duration_value = int(duration)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"无效的视频时长：{duration}") from exc
        if duration_value < 1 or duration_value > 10:
            raise ValueError("参考图生视频时长必须在 1 到 10 秒之间。")

        connected_references = [
            (1, reference_0),
            (2, reference_1),
            (3, reference_2),
            (4, reference_3),
            (5, reference_4),
            (6, reference_5),
            (7, reference_6),
        ]
        connected_references = [
            item for item in connected_references if item[1] is not None
        ]
        if not connected_references:
            raise ValueError("请至少连接一张参考图，最多可以连接七张。")

        reference_images: list[dict[str, str]] = []
        for image_index, reference in connected_references:
            image_bytes = self._comfy_image_to_png_bytes(reference, image_index)
            encoded = base64.b64encode(image_bytes).decode("ascii")
            reference_images.append(
                {"url": f"data:image/png;base64,{encoded}"}
            )

        payload: dict[str, Any] = {
            "model": self.MODEL,
            "prompt": prompt,
            "reference_images": reference_images,
            "duration": duration_value,
            "resolution": resolution,
        }
        if aspect_ratio != "auto":
            payload["aspect_ratio"] = aspect_ratio

        return self._submit_video_payload(
            payload,
            api_key,
            "Grok 参考图生视频失败",
        )


class GrokVideoEditorGW(GrokVideoGeneratorGW):
    """Edit an input ComfyUI video with the fixed Grok Imagine video model."""

    MODEL = "grok-imagine-video"
    MAX_INPUT_DURATION_SECONDS = 8.7

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (
                    "VIDEO",
                    {
                        "tooltip": "待修改的源视频。官方要求输入为 MP4，且最长 8.7 秒。",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "defaultInput": True,
                        "tooltip": "描述需要对源视频进行的修改。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    OUTPUT_TOOLTIPS = ("修改完成的 ComfyUI 原生视频。",)
    FUNCTION = "edit_video"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = (
        "使用固定 grok-imagine-video 模型修改最长 8.7 秒的 MP4 视频；"
        "输出继承源视频时长和比例，分辨率最高 720p。"
    )

    def edit_video(self, video: Any, prompt: str, api_key: str):
        prompt = prompt.strip()
        api_key = api_key.strip()
        if video is None:
            raise ValueError("请连接需要修改的视频。")
        if not prompt:
            raise ValueError("视频编辑提示词不能为空。")
        if not api_key:
            raise ValueError(
                "API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。"
            )

        video_bytes = self._comfy_video_to_mp4_bytes(video)
        encoded = base64.b64encode(video_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "model": self.MODEL,
            "prompt": prompt,
            "video": {
                "url": f"data:video/mp4;base64,{encoded}",
            },
        }
        return self._submit_video_payload(
            payload,
            api_key,
            "Grok 视频编辑失败",
            request_url=VIDEO_EDITS_URL,
        )

    @classmethod
    def _comfy_video_to_mp4_bytes(
        cls,
        video: Any,
        *,
        min_duration_seconds: float = 0.0,
        max_duration_seconds: float | None = None,
        operation_name: str = "视频编辑",
    ) -> bytes:
        get_duration = getattr(video, "get_duration", None)
        save_to = getattr(video, "save_to", None)
        if not callable(get_duration) or not callable(save_to):
            raise ValueError("输入不是有效的 ComfyUI VIDEO。")

        try:
            duration = float(get_duration())
        except Exception as exc:
            raise ValueError(f"无法读取输入视频时长：{exc}") from exc
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("输入视频时长无效。")
        if duration < min_duration_seconds - 0.001:
            raise ValueError(
                f"官方{operation_name}接口要求源视频至少 {min_duration_seconds:g} 秒；"
                f"当前输入约为 {duration:.2f} 秒。"
            )
        if max_duration_seconds is None:
            max_duration_seconds = cls.MAX_INPUT_DURATION_SECONDS
        if duration > max_duration_seconds + 0.001:
            raise ValueError(
                f"官方{operation_name}接口最多接受 {max_duration_seconds:g} 秒视频；"
                f"当前输入约为 {duration:.2f} 秒。"
            )

        buffer = BytesIO()
        try:
            save_to(buffer, format=Types.VideoContainer.MP4)
        except Exception as exc:
            raise RuntimeError(f"无法将输入视频转换为 MP4：{exc}") from exc
        video_bytes = buffer.getvalue()
        if not video_bytes:
            raise RuntimeError("输入视频转换为 MP4 后为空文件。")
        if len(video_bytes) > VIDEO_MAX_BYTES:
            raise RuntimeError("输入视频超过 512 MB，无法发送到中转站。")
        return video_bytes


class GrokVideoExtensionGW(GrokVideoEditorGW):
    """Extend an input ComfyUI video with the fixed Grok Imagine model."""

    MODEL = "grok-imagine-video"
    MIN_INPUT_DURATION_SECONDS = 2.0
    MAX_INPUT_DURATION_SECONDS = 15.0
    MIN_EXTENSION_DURATION_SECONDS = 2
    MAX_EXTENSION_DURATION_SECONDS = 10

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (
                    "VIDEO",
                    {
                        "tooltip": "需要从末帧继续延伸的源视频；官方要求 MP4 且时长为 2～15 秒。",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "dynamicPrompts": True,
                        "defaultInput": True,
                        "tooltip": "描述源视频结束后需要继续发生的内容。",
                    },
                ),
                "api_key": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "password": True,
                        "tooltip": "api.lumuyi.online 中转站的 API Key。注意：工作流文件可能会保存此值。",
                    },
                ),
                "duration": (
                    "INT",
                    {
                        "default": 6,
                        "min": cls.MIN_EXTENSION_DURATION_SECONDS,
                        "max": cls.MAX_EXTENSION_DURATION_SECONDS,
                        "step": 1,
                        "display": "slider",
                        "tooltip": "新增延续片段的时长，不包含源视频；官方支持 2～10 秒。",
                    },
                ),
            },
        }

    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    OUTPUT_TOOLTIPS = ("包含源视频和新增延续片段的 ComfyUI 原生视频。",)
    FUNCTION = "extend_video"
    CATEGORY = "ChatGPT GW"
    DESCRIPTION = (
        "使用固定 grok-imagine-video 模型从源视频末帧继续生成 2～10 秒内容；"
        "输出为原视频与延续片段组成的完整视频。"
    )

    def extend_video(
        self,
        video: Any,
        prompt: str,
        api_key: str,
        duration: int,
    ):
        prompt = prompt.strip()
        api_key = api_key.strip()
        if video is None:
            raise ValueError("请连接需要扩展的视频。")
        if not prompt:
            raise ValueError("视频扩展提示词不能为空。")
        if not api_key:
            raise ValueError(
                "API Key 不能为空，请填写 api.lumuyi.online 中转站的 Key。"
            )
        try:
            duration_value = int(duration)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"无效的视频扩展时长：{duration}") from exc
        if (
            duration_value < self.MIN_EXTENSION_DURATION_SECONDS
            or duration_value > self.MAX_EXTENSION_DURATION_SECONDS
        ):
            raise ValueError("视频扩展时长必须在 2 到 10 秒之间。")

        video_bytes = self._comfy_video_to_mp4_bytes(
            video,
            min_duration_seconds=self.MIN_INPUT_DURATION_SECONDS,
            max_duration_seconds=self.MAX_INPUT_DURATION_SECONDS,
            operation_name="视频扩展",
        )
        encoded = base64.b64encode(video_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "model": self.MODEL,
            "prompt": prompt,
            "duration": duration_value,
            "video": {
                "url": f"data:video/mp4;base64,{encoded}",
            },
        }
        return self._submit_video_payload(
            payload,
            api_key,
            "Grok 视频扩展失败",
            request_url=VIDEO_EXTENSIONS_URL,
        )


NODE_CLASS_MAPPINGS = {
    "ChatGPTPromptOptimizerGW": ChatGPTPromptOptimizerGW,
    "GrokPromptOptimizerGW": GrokPromptOptimizerGW,
    "ChatGPTImagePromptReverseGW": ChatGPTImagePromptReverseGW,
    "GrokImagePromptReverseGW": GrokImagePromptReverseGW,
    "ChatGPTImageGeneratorGW": ChatGPTImageGeneratorGW,
    "GrokImageGeneratorGW": GrokImageGeneratorGW,
    "ChatGPTImageEditorGW": ChatGPTImageEditorGW,
    "GrokImageEditorGW": GrokImageEditorGW,
    "GrokVideoGeneratorGW": GrokVideoGeneratorGW,
    "GrokReferenceVideoGeneratorGW": GrokReferenceVideoGeneratorGW,
    "GrokVideoEditorGW": GrokVideoEditorGW,
    "GrokVideoExtensionGW": GrokVideoExtensionGW,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ChatGPTPromptOptimizerGW": "ChatGPT 提示词优化（GW）",
    "GrokPromptOptimizerGW": "Grok 提示词优化（GW）",
    "ChatGPTImagePromptReverseGW": "ChatGPT 图片反推提示词（GW）",
    "GrokImagePromptReverseGW": "Grok 图片反推提示词（GW）",
    "ChatGPTImageGeneratorGW": "GPT Image 2 文生图（GW）",
    "GrokImageGeneratorGW": "Grok 文生图（GW）",
    "ChatGPTImageEditorGW": "GPT Image 2 图片合成/修改（GW）",
    "GrokImageEditorGW": "Grok 图片合成/修改（GW）",
    "GrokVideoGeneratorGW": "Grok 视频（GW）",
    "GrokReferenceVideoGeneratorGW": "Grok 参考图生视频（GW）",
    "GrokVideoEditorGW": "Grok 视频编辑（GW）",
    "GrokVideoExtensionGW": "Grok 视频扩展（GW）",
}
