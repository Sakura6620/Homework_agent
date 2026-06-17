import base64
from pathlib import Path

from openai import OpenAI
from loguru import logger

from models.base_client import BaseModelClient


class QwenVLClient(BaseModelClient):
    """通义千问 Qwen-VL 视觉模型客户端（通过 DashScope OpenAI 兼容接口）"""

    def __init__(self):
        super().__init__("qwen_vl")
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def chat(self, messages: list, **kwargs) -> str:
        def _call():
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                timeout=self.timeout,
                **kwargs,
            )
            return response.choices[0].message.content

        return self._retry_call(_call)

    def recognize_image(self, image_path: str, prompt: str = None) -> str:
        """识别图片内容，返回模型输出的文本"""
        if prompt is None:
            prompt = (
                "请仔细识别这张手写作业图片的内容。"
                "按照以下JSON格式输出：\n"
                '{"questions": [{"question_id": 1, '
                '"question_text": "题目内容", '
                '"student_answer": "学生的解答"}]}'
            )

        image_data = self._encode_image(image_path)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        logger.info(f"Qwen-VL 识别图片: {image_path}")
        return self.chat(messages)

    def _encode_image(self, image_path: str) -> str:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"图片文件不存在: {image_path}")

        suffix = path.suffix.lower()
        mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
        mime_type = mime_map.get(suffix, "image/jpeg")

        with open(path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"
