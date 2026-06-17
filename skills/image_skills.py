import json

from loguru import logger

from models.qwen_client import QwenVLClient
from models.glm_client import GLMClient
from utils.exceptions import OCRError


class ImageSkills:
    """图像类技能：OCR 识别与版面理解"""

    def __init__(self):
        self._primary_client = None
        self._fallback_client = None

    @property
    def primary_client(self):
        if self._primary_client is None:
            self._primary_client = QwenVLClient()
        return self._primary_client

    @property
    def fallback_client(self):
        if self._fallback_client is None:
            self._fallback_client = GLMClient()
        return self._fallback_client

    def ocr_recognize(self, image_path: str) -> dict:
        """
        对手写作业图片进行 OCR 识别，返回结构化结果。
        失败时自动降级到 GLM-4V。
        """
        prompt = (
            "你是一个专业的手写作业识别助手。请仔细识别这张手写作业图片，"
            "提取每道题的题号、题目内容和学生的手写解答。\n"
            "请严格按照以下JSON格式输出（不要输出其他内容）：\n"
            "```json\n"
            '{"questions": [\n'
            '  {"question_id": 1, "question_text": "题目内容", '
            '"student_answer": "学生解答"},\n'
            '  {"question_id": 2, "question_text": "题目内容", '
            '"student_answer": "学生解答"}\n'
            "]}\n```"
        )

        try:
            result_text = self.primary_client.recognize_image(
                image_path, prompt
            )
            logger.info("Qwen-VL OCR 识别成功")
            return self._parse_result(result_text, image_path)
        except Exception as e:
            logger.warning(f"Qwen-VL 识别失败，降级到 GLM-4V: {e}")
            try:
                result_text = self.fallback_client.recognize_image(
                    image_path, prompt
                )
                logger.info("GLM-4V OCR 识别成功（降级）")
                return self._parse_result(result_text, image_path)
            except Exception as e2:
                raise OCRError(f"所有视觉模型识别失败: {e2}")

    def _parse_result(self, text: str, image_path: str) -> dict:
        """解析模型输出的 JSON 结果"""
        try:
            text = text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]

            result = json.loads(text.strip())
            result["source_image"] = image_path
            result["confidence"] = 0.9
            result["ocr_warnings"] = []
            return result
        except (json.JSONDecodeError, IndexError) as e:
            logger.warning(f"JSON 解析失败，返回原始文本: {e}")
            return {
                "questions": [],
                "raw_text": text,
                "source_image": image_path,
                "confidence": 0.3,
                "ocr_warnings": ["模型输出格式异常，需人工处理"],
            }
